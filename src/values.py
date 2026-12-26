"""Calibration data choices for the reported experiments."""

import torch
from safetensors.torch import load_file

from value_frames import Values, fit


def estimate(model, name, loss="both", rank=8, lam=0.05, cap=0.65, kind="rrr", center=True):
    if loss == "token":
        mom = load_file(f"tmp/mom/{model}/base_{name}.safetensors")
        mom = {k: v[:, 1] for k, v in mom.items()}
    elif loss.startswith("chat"):
        mom = load_file(f"tmp/chat/{model}/{loss}_{name}.safetensors")
    elif loss == "mixed_token":
        a = load_file(f"tmp/mom/{model}/base_{name}.safetensors")
        b = load_file(f"tmp/chat/{model}/chat_token_{name}.safetensors")
        mom = {k: (a[k][:, 1] + b[k]) * 0.5 for k in a}
    elif loss == "mix":
        a = load_file(f"tmp/read/{model}/both_{name}.safetensors")
        b = load_file(f"tmp/chat/{model}/chat_{name}.safetensors")
        mom = {k: (a[k] + b[k]) * 0.5 for k in a}
    else:
        mom = load_file(f"tmp/read/{model}/{loss}_{name}.safetensors")
    mat, bias, _ = fit(mom, rank, lam, cap, center, kind)
    return Values.create(mat, bias)


OPTIONS = {
    "frame": {"rank": 8, "loss": "mix"},
    "matched": {"rank": 8, "loss": "mixed_token"},
    "read": {"rank": 4},
    "chat": {"rank": 4, "loss": "chat"},
    "chat8": {"rank": 8, "loss": "chat"},
    "chat16": {"rank": 16, "loss": "chat"},
    "chat0": {"rank": 0, "loss": "chat"},
    "chat_token": {"rank": 4, "loss": "chat_token"},
    "mix": {"rank": 4, "loss": "mix"},
    "mix8": {"rank": 8, "loss": "mix"},
    "token": {"rank": 4, "loss": "token"},
    "offset": {"rank": 0},
    "linear": {"rank": 4, "center": False},
    "full": {"rank": 256},
    "forward": {"rank": 4, "loss": "forward"},
    "reverse": {"rank": 4, "loss": "reverse"},
    "svd": {"rank": 4, "kind": "naive"},
    "r1": {"rank": 1},
    "r8": {"rank": 8},
    "r16": {"rank": 16},
    "r32": {"rank": 32},
}


def bank_for(dec, methods, experts=None, *, exported=False):
    experts = experts or [x for x in dec.adapters if x != "base"]
    ident = Values.identity(dec.n, dec.h, dec.d).to(dec.device)
    bank = {"ident": {k: ident for k in [*experts, "base"]}}
    primary = "frame" if "frame" in methods else "read"
    additional = {rule + str(r) for rule in ("select", "even") for r in (32, 64, 128)}
    for tag in dict.fromkeys(primary if m == "self" else m for m in methods):
        if tag not in OPTIONS and not (exported and tag in additional):
            continue
        bank[tag] = {"base": ident}
        for x in experts:
            if exported:
                folder = dec.name if tag == "frame" else f"{dec.name}-{tag}"
                f = Values.load(f"tmp/frames/{folder}/{x}.safetensors")
            else:
                f = estimate(dec.name, x, **OPTIONS[tag])
            assert torch.isfinite(f.inv).all()
            bank[tag][x] = f.to(dec.device)
    if "self" in methods:
        bank["self"] = bank[primary]
    return bank
