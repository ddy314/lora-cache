"""Fit one adapter from unlabeled text using standard PEFT modules."""

from dataclasses import dataclass
from typing import Iterable

import torch

from .budget import Allocation, RankMenu, directions
from .core import Values, fit
from .observations import add_moments, normalise, rows


@dataclass(frozen=True)
class Block:
    """Unpadded [batch, length] tokens with a shared cut, at zero-based positions.

    At each sampled query the half-open span [0, cut) comes from the other
    model. The remaining visible tokens come from the receiving model.
    """

    ids: torch.Tensor
    cut: int
    stride: int = 1

    def select(self, device):
        if self.ids.ndim != 2 or self.ids.shape[0] == 0 or self.ids.dtype != torch.long:
            raise ValueError("Expected a nonempty batch of token IDs (torch.long)")
        if not 0 < self.cut < self.ids.shape[1] or self.stride < 1:
            raise ValueError("Need both prefix and suffix, and a positive stride")
        queries = torch.arange(self.cut, self.ids.shape[1], self.stride, device=device)
        return self.ids.to(device), queries, torch.full_like(queries, self.cut)


def _capture(body, ids, pos):
    """Return native post-RoPE keys, values and the requested queries."""
    observed = {}
    b, t = ids.shape
    positions = torch.arange(t, device=ids.device).view(1, -1)
    cos, sin = body.rotary_emb(body.embed_tokens.weight, positions)
    cos, sin = [x[:, None].index_select(2, pos) for x in (cos, sin)]

    def sample(i, att):
        def gather(module, args, projection):
            # Normalization precedes RoPE for Qwen3.
            q = projection.view(b, t, -1, att.head_dim).index_select(1, pos)
            if hasattr(att, "q_norm"):
                q = att.q_norm(q)
            q = q.transpose(1, 2)
            if q.shape[-1] != cos.shape[-1]:
                raise ValueError("Expected full-dimensional rotary embeddings")
            left, right = q.chunk(2, dim=-1)
            observed[i] = q * cos + torch.cat((-right, left), -1) * sin

        return gather

    hooks = []
    try:
        for i, layer in enumerate(body.layers):
            att = layer.self_attn
            hooks.append(att.q_proj.register_forward_hook(sample(i, att)))
        cache = body(
            input_ids=ids, position_ids=positions, use_cache=True, return_dict=True
        ).past_key_values
    finally:
        for h in hooks:
            h.remove()
    if len(observed) != len(body.layers) or len(cache.layers) != len(body.layers):
        raise RuntimeError("Model did not expose a full causal attention stack")
    return observed, cache


@torch.inference_mode()
def calibrate(
    model,
    adapter: str,
    blocks: Iterable[Block],
    *,
    second: Iterable[Block] | None = None,
    rank=8,
    ridge=0.05,
    radius=0.65,
) -> Values:
    """Fit a bidirectional value frame against the disabled-adapter base.

    Use an eval-mode PEFT causal LM on one device, outside a Session. Supply
    representative input IDs without padding or labels. Supply second to give
    two streams equal weight after separately normalizing their read moments.
    """
    if not (isinstance(rank, int) and rank >= 0 and 0 < radius < 1 and ridge > 0):
        raise ValueError("Need nonnegative rank, positive ridge and 0 < radius < 1")
    moments = _mixture(model, adapter, blocks, second)
    mat, bias, _ = fit(moments, rank=rank, lam=ridge, cap=radius)
    return Values.create(mat, bias)


@torch.inference_mode()
def calibrate_budgeted(
    model,
    adapter: str,
    blocks: Iterable[Block],
    *,
    second: Iterable[Block] | None = None,
    ceiling=64,
    max_head_rank=8,
    ridge=0.05,
    radius=0.65,
) -> Allocation:
    """Fit maps under a ceiling on the exported ranks of both V and O in each layer.

    Use compile_adapter(model, adapter, result.values, path, rank=result.ranks).
    The budget includes the original adapter columns of each projection.
    """
    cfg = model.config
    groups = cfg.num_attention_heads // cfg.num_key_value_heads

    def width(projection):
        if adapter in getattr(projection, "lora_A", {}):
            return projection.lora_A[adapter].out_features
        return 0

    caps = []
    for layer in model.get_base_model().model.layers:
        att = layer.self_attn
        caps.append(directions(ceiling, width(att.v_proj), width(att.o_proj), groups))
    menu = RankMenu(
        _mixture(model, adapter, blocks, second), max_head_rank=max_head_rank, ridge=ridge, radius=radius
    )
    return menu.choose(caps)


def _mixture(model, adapter, blocks, second):
    primary = _stream(model, adapter, blocks)
    if second is None:
        return primary
    other = _stream(model, adapter, second)
    return {k: (v + other[k]) * 0.5 for k, v in primary.items()}


def _stream(model, adapter, blocks):
    if model.training or getattr(model, "_value_frames_active", False):
        raise ValueError("Call model.eval() and close any active Session before calibration")
    if adapter not in model.peft_config:
        raise KeyError(adapter)
    cfg = model.config
    if cfg.model_type not in ("qwen2", "qwen3", "llama") or getattr(cfg, "use_sliding_window", False):
        raise ValueError("Expected full causal Qwen2, Qwen3 or Llama attention")
    if any(
        getattr(layer.self_attn.v_proj, "merged", False) for layer in model.get_base_model().model.layers
    ):
        raise ValueError("Use unmerged adapters")
    body = model.get_base_model().model
    device = body.embed_tokens.weight.device
    before = model.active_adapter
    flags = {id(p): p.requires_grad for p in model.parameters()}
    stats = {}
    try:
        model.set_adapter(adapter)
        for block in blocks:
            ids, pos, cut = block.select(device)
            if ids.shape[1] > cfg.max_position_embeddings:
                raise ValueError("Calibration block exceeds the context limit")
            with model.disable_adapter():
                q0, base = _capture(body, ids, pos)
            q1, expert = _capture(body, ids, pos)
            for i, (a, b) in enumerate(zip(base.layers, expert.layers, strict=True)):
                x0 = (a.keys, a.values)
                x1 = (b.keys, b.values)
                for q, own, other, reverse in ((q1[i], x1, x0, False), (q0[i], x0, x1, True)):
                    add_moments(stats, i, *rows(q, own, other, pos, cut, reverse))
            del base, expert, q0, q1
    finally:
        model.set_adapter(before)
        for p in model.parameters():
            p.requires_grad_(flags[id(p)])
    if not stats:
        raise ValueError("At least one calibration block is required")
    for i in range(len(body.layers)):
        if not torch.all(stats["mm", i] > 0):
            raise ValueError("No prefix attention on a head. Supply more representative blocks")
    return normalise(stats, len(body.layers))
