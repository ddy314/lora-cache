"""Compare calibration criteria on a small development set separate from task data."""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from src.decoder import Decoder
from src.methods import scores
from src.records import emit
from src.values import Values, estimate


@torch.inference_mode()
def run(args):
    options = {
        "raw": None,
        "token": dict(loss="token"),
        "offset": dict(rank=0),
        "r1": dict(rank=1),
        "r4": dict(rank=4),
        "both": {},
        "r16": dict(rank=16),
        "r32": dict(rank=32),
        "full": dict(rank=128),
        "fwd": dict(loss="forward"),
        "rev": dict(loss="reverse"),
        "linear": dict(center=False),
        "shrink": dict(lam=0.25),
        "weak": dict(lam=0.005),
        "orth": dict(kind="orthogonal", cap=None),
    }
    frames = {}
    for r in args.experts:
        for label, opt in options.items():
            if opt is None:
                continue
            frames[r, label] = estimate(args.model, r, **opt).to("cuda")
    dec = Decoder(args.model, args.experts)
    base = Values.identity(dec.n, dec.h, dec.d).to("cuda")
    for label in options:
        frames["base", label] = base
    print("decoder ready")
    report = defaultdict(list)
    for j in range(args.index, args.index + args.batches):
        raw = {}
        for n in ["base", *args.experts]:
            a = load_file(str(Path("tmp/cal") / args.model / f"{n}_{j:03d}.safetensors"), device="cuda")
            raw[n] = a["kv"]
        k = a["ids"].shape[1] - args.length
        ids = a["ids"][:, k:]
        caches = dec.cache(len(ids) * min(len(options), args.group), k + args.length)
        for w, r in args.pairs:
            start = time.monotonic()
            ref = dec.logits(dec.forward(ids, r, raw[r], k, hidden=True)[0])
            row = {}
            for fi in range(0, len(options), args.group):
                keys = list(options)[fi : fi + args.group]
                for f, label in enumerate(keys):
                    z = caches[:, :, f * len(ids) : (f + 1) * len(ids), :, :k]
                    z[:, 0].copy_(raw[w][:, 0, :, :, :k])
                    v = raw[w][:, 1, :, :, :k]
                    z[:, 1].copy_(
                        frames[r, label].rebase(frames[w, label]).read(v) if label != "raw" else v
                    )
                batch = ids.repeat(len(keys), 1)
                pred = dec.forward(batch, r, caches[:, :, : len(batch)], k, hidden=True)[0]
                for label, p in zip(keys, pred.chunk(len(keys), 0)):
                    vals = scores(ref, dec.logits(p))
                    row[label] = [v.mean().item() for v in vals.values()]
            report[f"{w}/{r}"].append(row)
            print(
                j,
                w,
                r,
                {q: round(v[0], 6) for q, v in row.items()},
                round(time.monotonic() - start, 2),
                flush=True,
            )
        emit(f"{args.model}/devread.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("experts", nargs="+")
    p.add_argument("--index", type=int, default=16)
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("--length", type=int, default=16)
    p.add_argument("--group", type=int, default=8)
    args = p.parse_args()
    args.pairs = [(w, r) for r in args.experts for w in ["base", *args.experts] if w != r]
    run(args)
