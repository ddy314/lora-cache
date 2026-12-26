"""Fitting and composing per-adapter coordinates."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from src.frames import Frame


def frame_bank(model, experts, options, device="cuda", root="tmp/mom", source="base"):
    out = {}
    for name in experts:
        if name == source:
            continue
        mom = load_file(str(Path(root) / model / f"{source}_{name}.safetensors"))
        for label, opt in options.items():
            f = Frame.from_moments(mom, **opt)
            out[name, label] = f.to(device)
    anyframe = next(iter(out.values()))
    ident = torch.eye(anyframe.mat.shape[-1], device=device).expand_as(anyframe.mat).contiguous()
    base = Frame(ident, torch.zeros_like(anyframe.bias), ident)
    for label in options:
        out[source, label] = base
    return out


def transfer(cache, reader, writer, part="kv"):
    """Materialized oracle for development. The online decoder does not call this method."""
    out = torch.empty_like(cache)
    for i, kind in enumerate("kv"):
        x = cache[:, i]
        if kind not in part:
            out[:, i].copy_(x)
            continue
        mat = writer.inv[:, i] @ reader.mat[:, i]
        b = reader.bias[:, i] - writer.bias[:, i] @ mat
        out[:, i].copy_(x.float() @ mat[:, None] + b[:, None])
    return out


def scores(native, test, gold=None):
    ln = torch.log_softmax(native.float(), -1)
    lt = torch.log_softmax(test.float(), -1)
    out = {
        "kl": (ln.exp() * (ln - lt)).sum(-1),
        "tv": 0.5 * (ln.exp() - lt.exp()).abs().sum(-1),
        "flip": (ln.argmax(-1) != lt.argmax(-1)).float(),
    }
    if gold is not None:
        out.update(nll=-lt.gather(-1, gold[..., None]).squeeze(-1))
    return out
