"""Transformers/PEFT integration for eager, causal, single-device inference."""

from contextlib import nullcontext

import torch

from .core import Values


class Session:
    """A single request with a StaticCache. The context owns the model exclusively.

    Load the first adapter into a PEFT causal LM before entering. Additional
    LoRAs may be loaded between calls. Admit each one after loading it. There
    is no concurrent model use, padding or beam search in this small example.
    """

    def __init__(self, model, capacity):
        from transformers import StaticCache

        if model.training:
            raise ValueError("Use model.eval() first")
        cfg = model.config
        if cfg.model_type not in ("qwen2", "qwen3", "llama") or getattr(
            cfg, "use_sliding_window", False
        ):
            raise ValueError("Expected full causal Qwen2, Qwen3 or Llama attention")
        if not 1 <= capacity <= cfg.max_position_embeddings:
            raise ValueError("Invalid session capacity")
        self.model = model
        self.layers = model.get_base_model().model.layers
        self.device = model.get_input_embeddings().weight.device
        self.n = len(self.layers)
        self.h = cfg.num_key_value_heads
        self.g = cfg.num_attention_heads // self.h
        self.d = self.layers[0].self_attn.head_dim
        self.cache = StaticCache(config=cfg, max_cache_len=capacity)
        self.capacity = capacity
        self.length = 0
        self.frames = {None: None}
        self.hooks = []
        self.projections = ()
        self.frame = None
        self.broken = False

    def admit(self, name, frame):
        """Bind an already loaded PEFT adapter. Pass a Values object or a .safetensors path."""
        if name not in self.model.peft_config:
            raise KeyError(name)
        if name in self.frames:
            raise ValueError("Already admitted")
        if not isinstance(frame, Values):
            frame = Values.load(frame)
        if frame.mat.shape != (self.n, self.h, self.d, self.d) or frame.bias.shape != (
            self.n,
            self.h,
            1,
            self.d,
        ):
            raise ValueError("Dimensions do not match the current model")
        if frame.inv.shape != frame.mat.shape or not all(
            torch.isfinite(t).all() for t in (frame.mat, frame.inv, frame.bias)
        ):
            raise ValueError("Invalid affine coordinates")
        if self.hooks:
            # PEFT may wrap a previously bare projection when loading a LoRA
            # with different targets. Hooks must surround the complete update.
            self._bind()
            for p in self.model.parameters():
                self.original_grad.setdefault(id(p), p.requires_grad)
        self.frames[name] = frame.to(self.device)

    def _writer(self, i):
        def transform(module, args, y):
            if self.frame is None:
                return y
            b, t, _ = y.shape
            z = y.reshape(b, t, self.h, self.d).transpose(1, 2)
            v = self.frame.encode(i, None, None, z)[2]
            return v.transpose(1, 2).reshape_as(y)

        return transform

    def _reader(self, i):
        def transform(module, args):
            if self.frame is None:
                return None
            y = args[0]
            b, t, _ = y.shape
            z = y.reshape(b, t, self.h * self.g, self.d).transpose(1, 2)
            output = self.frame.decode(i, z).transpose(1, 2).reshape_as(y)
            return (output, *args[1:])

        return transform

    def _bind(self):
        projections = tuple((layer.self_attn.v_proj, layer.self_attn.o_proj) for layer in self.layers)
        if projections == self.projections:
            return
        installed = []
        try:
            for i, (value, output) in enumerate(projections):
                installed.append(value.register_forward_hook(self._writer(i)))
                installed.append(output.register_forward_pre_hook(self._reader(i)))
        except BaseException:
            for hook in installed:
                hook.remove()
            self.broken = True
            raise
        for hook in self.hooks:
            hook.remove()
        self.hooks = installed
        self.projections = projections

    def __enter__(self):
        if self.hooks or getattr(self.model, "_value_frames_active", False):
            raise RuntimeError("Another session owns this model")
        self.previous = self.model.active_adapter
        self.original_grad = {id(p): p.requires_grad for p in self.model.parameters()}
        self.model._value_frames_active = True
        try:
            self._bind()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, typ, value, traceback):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.projections = ()
        self.frame = None
        del self.model._value_frames_active
        self.model.set_adapter(self.previous)
        for p in self.model.parameters():
            if id(p) in self.original_grad:
                p.requires_grad_(self.original_grad[id(p)])

    @torch.inference_mode()
    def append(self, ids, adapter=None):
        """Append a [1, length] token block. Return next-token logits of shape [1, vocab]."""
        if not self.hooks or self.broken:
            raise RuntimeError("Enter a healthy session first")
        if ids.ndim != 2 or ids.shape[0] != 1 or not 0 < ids.shape[1] <= self.capacity - self.length:
            raise ValueError("Invalid token block or capacity exceeded")
        if adapter not in self.frames:
            raise KeyError("Admit this adapter first")
        pos = torch.arange(self.length, self.length + ids.shape[1], device=self.device)
        if adapter is not None and self.model.active_adapter != adapter:
            self.model.set_adapter(adapter)
        ctx = self.model.disable_adapter() if adapter is None else nullcontext()
        self.frame = self.frames[adapter]
        try:
            with ctx:
                out = self.model(
                    input_ids=ids.to(self.device),
                    past_key_values=self.cache,
                    use_cache=True,
                    cache_position=pos,
                    position_ids=pos[None],
                    logits_to_keep=1,
                )
            if out.past_key_values is not self.cache:
                raise RuntimeError("The model replaced the static cache")
        except BaseException:
            self.broken = True
            raise
        finally:
            self.frame = None
        self.length += ids.shape[1]
        return out.logits[:, -1].float()
