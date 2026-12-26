"""Freeze the small per-adapter maps used for deployment. No base weights are saved."""

import argparse
import hashlib
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from src.records import emit, publish
from src.tasks import experts
from src.values import OPTIONS, Values, estimate


def export(model):
    out = Path("tmp/frames") / model
    out.mkdir(parents=True, exist_ok=True)
    info = []
    for expert in experts(model):
        start = time.monotonic()
        val = estimate(model, expert, **OPTIONS["frame"])
        elapsed = time.monotonic() - start
        path = out / (expert + ".safetensors")
        val.save(path)
        reread = Values.load(path)
        assert torch.equal(reread.mat, val.mat) and torch.equal(reread.bias, val.bias)
        payload = path.read_bytes()
        if os.environ.get("DRIVE_DIR"):
            publish(Path(os.environ["DRIVE_DIR"]) / "frames" / model / path.name, payload)
        m = val.mat.double()
        d = m.shape[-1]
        delta = m - torch.eye(d)
        sv = torch.linalg.svdvals(delta)
        op = sv[..., 0]
        assert op.max() <= 0.650001 and sv[..., 8].max() < 1e-6
        summary = dict(
            name=expert,
            shape=list(m.shape),
            max_op=op.max().item(),
            clipped=(op > 0.649999).double().mean().item(),
            mean_op=op.mean().item(),
            tail=sv[..., 8].max().item(),
            condition=torch.linalg.cond(m).max().item(),
            bytes=len(payload),
            seconds=elapsed,
            digest=hashlib.sha256(
                load_file(str(path))["mat"].numpy().tobytes() + val.bias.numpy().tobytes()
            ).hexdigest(),
        )
        print(summary, flush=True)
        info.append(summary)
    emit(f"{model}/frames.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    export(p.parse_args().model)
