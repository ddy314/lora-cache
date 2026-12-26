"""Estimate paired per-head sufficient statistics from disjoint calibration texts."""

import argparse
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.frames import fit
from src.records import emit


def flat(z):
    # Large, almost constant key coordinates cause cancellation in single precision.
    return z.transpose(2, 3).flatten(3, 4).double()


def stats(root, source, target, n, device):
    moments = {}
    count = 0
    files = sorted(root.glob(source + "_*.safetensors"))
    for f in files:
        if count >= n:
            break
        data = load_file(f, device=device)
        other = load_file(f.with_name(f.name.replace(source + "_", target + "_")), device=device)
        assert torch.equal(data["ids"], other["ids"])
        x, y = [flat(a["kv"][:, :, : n - count]) for a in (data, other)]
        count += min(n - count, data["ids"].shape[0])
        for name, t in [
            ("x", x.sum(-2, True)),
            ("y", y.sum(-2, True)),
            ("xx", x.mT @ x),
            ("xy", x.mT @ y),
            ("yy", y.mT @ y),
        ]:
            if name not in moments:
                moments[name] = t.double()
            else:
                moments[name] += t
    assert count == n
    return {k: (v / (data["ids"].shape[1] * n)).cpu() for k, v in moments.items()}


def run(args):
    root = Path("tmp/cal") / args.model
    dest = Path("tmp/mom") / args.model
    dest.mkdir(parents=True, exist_ok=True)
    for target in args.experts:
        t = time.monotonic()
        mom = stats(root, args.source, target, args.count, args.device)
        save_file(mom, str(dest / f"{args.source}_{target}.safetensors"))
        xx, xy, yy = (mom[k] for k in ("xx", "xy", "yy"))
        gap = (xx + yy - xy - xy.mT).diagonal(dim1=-2, dim2=-1).sum(-1)
        denom = yy.diagonal(dim1=-2, dim2=-1).sum(-1)
        shift = (mom["x"] - mom["y"]).square().sum((-1, -2))
        caps = {}
        for rank in [0, 1, 4, 16, 128]:
            M, b, s = fit(mom, rank=rank)
            M, b = M.double(), b.double()
            rem = yy + M.mT @ xx @ M - xy.mT @ M - M.mT @ xy - b.mT @ b
            ratio = rem.diagonal(dim1=-2, dim2=-1).sum(-1).sum((0, 2)) / gap.sum((0, 2))
            caps[str(rank)] = ratio.tolist()
        report = {
            "relative_mse": (gap.sum((0, 2)) / denom.sum((0, 2))).tolist(),
            "shift_share": (shift.sum((0, 2)) / gap.sum((0, 2))).tolist(),
            "residual_by_rank": caps,
            "n": args.count,
        }
        print(target, report, round(time.monotonic() - t, 1), flush=True)
        emit(f"{args.model}/diagnostics/{args.source}_{target}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("experts", nargs="+")
    p.add_argument("--source", default="base")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
