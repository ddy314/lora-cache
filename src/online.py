"""Incremental, single-cache inference with calibrated value coordinates.

The caller names the expert for the new block only. No history of earlier
experts is kept by LiveCache. The caller retains its own token transcript.
"""

from pathlib import Path

import torch

from src.values import Values


def from_disk(dec, name, root="tmp/frames"):
    if name == "base":
        return None
    path = Path(root) / dec.name / f"{name}.safetensors"
    values = Values.load(path)
    if tuple(values.mat.shape) != (dec.n, dec.h, dec.d, dec.d):
        raise ValueError(f"Incompatible frames for {name}")
    return values.to(dec.device)


class LiveCache:
    def __init__(self, decoder, capacity, batch_size=1):
        self.dec = decoder
        self.kv = decoder.cache(batch_size, capacity)
        self.length = 0
        self.frames = {"base": None}

    def admit(self, expert, frame):
        if expert not in self.dec.adapters:
            raise KeyError(f"Load the adapter {expert} first")
        if expert in self.frames:
            raise ValueError(f"Already admitted {expert}")
        self.frames[expert] = frame

    @torch.inference_mode()
    def append(self, ids, expert, *, hidden=False):
        b, t = ids.shape
        if not t or b != self.kv.shape[2] or self.length + t > self.kv.shape[-2]:
            raise ValueError("Invalid block or cache capacity exceeded")
        frame = self.frames[expert]
        z, _ = self.dec.forward(
            ids,
            expert,
            self.kv,
            self.length,
            initial=frame if self.length == 0 else None,
            read=frame if self.length else None,
            hidden=hidden,
        )
        self.length += t
        return z

    @property
    def occupied(self):
        return self.kv[..., : self.length, :]


def fold_layer(wv, bv, wo, bo, mat, bias, inv, groups):
    """Fold a KV-head-wise affine change into V and O. Linear weights are [out, in]."""
    h, d, _ = mat.shape
    proj = wv.reshape(h, d, -1)
    if bv is None:
        bv = wv.new_zeros(h * d)
    if bo is None:
        bo = wo.new_zeros(wo.shape[0])
    wv_new = (inv.mT @ proj).reshape_as(wv)
    bv_new = ((bv.reshape(h, 1, d) - bias) @ inv).reshape_as(bv)
    out = wo.T.reshape(h, groups, d, -1)
    wo_new = (mat[:, None] @ out).reshape(wo.shape[1], -1).T.contiguous()
    bo_new = bo + (bias[:, None] @ out).sum((0, 1, 2))
    return (wv_new, bv_new), (wo_new, bo_new)


def effective(mod, blocks):
    weight = mod.weight.float()
    bias = None if mod.bias is None else mod.bias.float()
    if mod in blocks:
        a, b, scale = blocks[mod]
        weight = weight + scale * (b.float() @ a.float())
    return weight, bias


@torch.no_grad()
def compile_projections(dec, name, frame=None):
    """Dense reference compiler. Additional resident weights are counted separately."""
    blocks = dec.adapters[name]
    result = blocks.copy()
    for i, layer in enumerate(dec.body.layers):
        v, o = layer.self_attn.v_proj, layer.self_attn.o_proj
        vpair = effective(v, blocks)
        opair = effective(o, blocks)
        if frame is not None:
            vpair, opair = fold_layer(*vpair, *opair, frame.mat[i], frame.bias[i], frame.inv[i], dec.g)
        for mod, pair in [(v, vpair), (o, opair)]:
            result[mod] = tuple(None if p is None else p.to(dec.dtype) for p in pair)
    return result
