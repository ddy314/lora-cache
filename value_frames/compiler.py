"""Compile a frame into an unmerged, ordinary PEFT LoRA with output biases."""

from pathlib import Path

import torch
from safetensors.torch import save_file

from .core import Values


def factors(mat, rank, tolerance=2e-5):
    """M-I = U V and inv(M)-I = L V. Fail if the supplied rank loses information."""
    d = mat.shape[-1]
    if rank < 1 or rank > d:
        raise ValueError("Rank must be between one and the head dimension")
    delta = mat.double() - torch.eye(d, device=mat.device, dtype=torch.float64)
    u, s, v = torch.linalg.svd(delta, full_matrices=False)
    if rank < d and torch.any(s[..., rank] > tolerance):
        raise ValueError("The requested rank cannot represent this frame")
    scale = s[..., :rank].sqrt()
    u = u[..., :rank] * scale.unsqueeze(-2)
    v = v[..., :rank, :] * scale.unsqueeze(-1)
    eye = torch.eye(rank, dtype=u.dtype, device=u.device)
    left = -torch.linalg.solve((v @ u + eye).mT, u.mT).mT
    return tuple(t.to(mat.dtype) for t in (u, v, left))


def fold_factors(wv, bv, wo, mat, bias, groups, rank):
    """Extra LoRA factors for the V and O projections in torch [out,in] layout.

    wv and wo include the native adapter. Triples are A, B, bias for a
    residual B @ A with multiplier one, added to that adapter.
    """
    h, d, _ = mat.shape
    if type(rank) is int:
        ranks = [rank] * h
    else:
        ranks = rank.tolist() if isinstance(rank, torch.Tensor) else rank
    if (
        not isinstance(ranks, (tuple, list))
        or len(ranks) != h
        or not all(type(r) is int and 0 <= r <= d for r in ranks)
    ):
        raise ValueError("Expected one rank in [0, d] for each KV head")
    k = max(1, max(ranks))
    u, v, left = factors(mat, k)
    if min(ranks) < k:
        mask = torch.arange(k, device=mat.device) < torch.tensor(ranks, device=mat.device)[:, None]
        if ((~mask) * u.double().square().sum(-2)).amax() > 2e-5:
            raise ValueError("The supplied head ranks lose frame information")
        # Leave the tensor operations batched. Only live directions reach the checkpoint.
        u = u * mask[:, None, :]
        v = v * mask[..., None]
        left = left * mask[:, None, :]
    if bv is None:
        bv = wv.new_zeros(h * d)
    # inv(M)^T Wv - Wv = V^T L^T Wv for each KV head.
    av = (left.mT @ wv.reshape(h, d, -1)).flatten(0, 1)
    bv_extra = torch.block_diag(*v.mT.unbind(0))
    z = bv.reshape(h, 1, d) - bias
    cv = ((z @ left) @ v - bias).reshape(-1)
    # Wo M^T - Wo = (Wo V^T) U^T on each query head, including GQA.
    ao = torch.block_diag(*u.mT.repeat_interleave(groups, 0).unbind(0))
    bo = torch.einsum("ahgd,hkd->ahgk", wo.reshape(-1, h, groups, d), v).flatten(1)
    co = wo @ bias.expand(-1, groups, -1).reshape(-1)
    if min(ranks) < k:
        keep_v = mask.flatten()
        keep_o = mask.repeat_interleave(groups, 0).flatten()
        av, bv_extra = av[keep_v], bv_extra[:, keep_v]
        ao, bo = ao[keep_o], bo[:, keep_o]
    return (av, bv_extra, cv), (ao, bo, co)


def _linear(module, adapter, dtype):
    base = module.get_base_layer() if hasattr(module, "get_base_layer") else module
    if type(base) is not torch.nn.Linear:
        raise ValueError("The PEFT compiler accepts dense Linear projections")
    if getattr(module, "merged", False):
        raise ValueError("Unmerge the input adapter before compilation")
    if hasattr(module, "lora_A") and adapter in module.lora_A:
        a, b = module.lora_A[adapter], module.lora_B[adapter]
        if a.bias is not None or b.bias is not None:
            raise ValueError("Input LoRA must be bias free")
        return a.weight.to(dtype), b.weight.to(dtype) * module.scaling[adapter]
    return (
        torch.empty(0, base.in_features, device=base.weight.device, dtype=dtype),
        torch.empty(base.out_features, 0, device=base.weight.device, dtype=dtype),
    )


@torch.no_grad()
def compile_adapter(model, adapter, frame, destination, *, rank=8, dtype=None):
    """Write a standalone PEFT checkpoint. The input adapter and model stay intact.

    This representation uses PEFT's lora_bias and rank_pattern. Use the result
    with set_adapter and an unmodified cache. Do not also apply Session hooks.
    rank accepts a common head rank or an integer [layers, KV heads] allocation.
    """
    from peft import LoraConfig

    if adapter not in model.peft_config:
        raise KeyError(adapter)
    if model.training or getattr(model, "_value_frames_active", False):
        raise ValueError("Compile outside an active session in eval mode")
    config = model.peft_config[adapter]
    if (
        not isinstance(config, LoraConfig)
        or config.use_dora
        or config.modules_to_save
        or config.bias != "none"
        or config.lora_bias
        or config.fan_in_fan_out
        or getattr(config, "target_parameters", None)
    ):
        raise ValueError("Expected a bias-free linear LoRA")
    cfg = model.config
    if cfg.model_type not in ("qwen2", "qwen3", "llama") or getattr(cfg, "use_sliding_window", False):
        raise ValueError("Expected full causal Qwen2, Qwen3 or Llama attention")
    root = model.get_base_model()
    device = root.get_input_embeddings().weight.device
    groups = cfg.num_attention_heads // cfg.num_key_value_heads
    h, d = cfg.num_key_value_heads, root.model.layers[0].self_attn.head_dim
    shape = (len(root.model.layers), h)
    if not isinstance(frame, Values):
        frame = Values.load(frame)
    if frame.mat.shape != (*shape, d, d) or frame.bias.shape != (*shape, 1, d):
        raise ValueError("Frame shape does not match the backbone")
    if not all(torch.isfinite(t).all() for t in (frame.mat, frame.inv, frame.bias)):
        raise ValueError("Non-finite frame")
    if dtype is None:
        dtype = root.get_input_embeddings().weight.dtype
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("Choose a supported floating point output dtype")
    if type(rank) is int:
        ranks_by_layer = [rank] * len(root.model.layers)
    else:
        ranks_by_layer = rank.tolist() if isinstance(rank, torch.Tensor) else rank
        if not isinstance(ranks_by_layer, (tuple, list)) or len(ranks_by_layer) != len(
            root.model.layers
        ):
            raise ValueError("Expected one rank allocation per layer")
        if not all(isinstance(layer, (tuple, list)) for layer in ranks_by_layer):
            raise ValueError("The allocation must list ranks by layer and head")
    work = torch.float32
    frame = frame.to(device, work)
    target = Path(destination)
    if target.exists():
        raise FileExistsError("Choose a new directory for the compiled adapter")
    names = {mod: name for name, mod in root.named_modules()}
    sizes = {}
    state = {}

    def add(module, a, b, bias):
        key = names[module]
        if a.shape[0] == 0:  # PEFT requires a positive rank even for a pure bias change.
            a, b = a.new_zeros((1, a.shape[1])), b.new_zeros((b.shape[0], 1))
        sizes[key] = a.shape[0]
        for suffix, x in [("lora_A.weight", a), ("lora_B.weight", b), ("lora_B.bias", bias)]:
            state[f"base_model.model.{key}.{suffix}"] = (
                x.detach().to(device="cpu", dtype=dtype).contiguous()
            )

    for i, layer in enumerate(root.model.layers):
        v, o = layer.self_attn.v_proj, layer.self_attn.o_proj
        av, bv = _linear(v, adapter, work)
        ao, bo = _linear(o, adapter, work)
        bias = v.bias.to(work) if v.bias is not None else None
        extras = fold_factors(
            v.weight.to(work) + bv @ av,
            bias,
            o.weight.to(work) + bo @ ao,
            frame.mat[i],
            frame.bias[i],
            groups,
            ranks_by_layer[i],
        )
        for mod, a, b, (first, second, c) in zip((v, o), (av, ao), (bv, bo), extras, strict=True):
            add(mod, torch.cat((a, first)), torch.cat((b, second), dim=1), c)
    for mod, name in names.items():
        if hasattr(mod, "lora_embedding_A") and adapter in mod.lora_embedding_A:
            raise ValueError("Embedding adapters are outside the supported interface")
        if name not in sizes and hasattr(mod, "lora_A") and adapter in mod.lora_A:
            a, b = _linear(mod, adapter, work)
            add(mod, a, b, b.new_zeros(b.shape[0]))
    default = min(sizes.values())
    overrides = {k: v for k, v in sizes.items() if v != default}
    out_config = LoraConfig(
        task_type="CAUSAL_LM",
        base_model_name_or_path=config.base_model_name_or_path,
        r=default,
        lora_alpha=default,
        target_modules=sorted(sizes),
        bias="none",
        rank_pattern=overrides,
        alpha_pattern=overrides,
        lora_bias=True,
        lora_dropout=0.0,
        inference_mode=True,
    )
    target.mkdir(parents=True, exist_ok=False)
    out_config.save_pretrained(target)
    save_file(state, str(target / "adapter_model.safetensors"), metadata={"format": "pt"})
    return sizes
