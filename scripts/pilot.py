"""Development-only measurements on the last eight calibration stream chunks."""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from src.decoder import Decoder
from src.methods import frame_bank, scores, transfer
from src.records import emit


@torch.inference_mode()
def run(args):
    opt = {
        "mean": {"rank": 0},
        "r1": {"rank": 1},
        "r8": {"rank": 8},
        "r32": {"rank": 32},
        "full": {"rank": 128},
        "rot": {"rank": 128, "center": False, "kind": "complex"},
    }
    variants = "raw mean/k mean/v mean r1 r8 r8/v r8/k r32 full rot/k".split()
    frames = frame_bank(args.model, args.experts, opt)
    dec = Decoder(args.model, args.experts)
    print("decoder ready")
    report = defaultdict(list)
    for j in range(args.index, args.index + args.batches):
        raw = {}
        for n in ["base", *args.experts]:
            a = load_file(str(Path("tmp/cal") / args.model / f"{n}_{j:03d}.safetensors"), device="cuda")
            raw[n] = a["kv"]
        k = a["ids"].shape[1] - args.length
        ids = a["ids"][:, k:]
        caches = dec.cache(len(ids) * len(variants), k + args.length)
        for w, r in args.pairs:
            start = time.monotonic()
            for f, v in enumerate(variants):
                label, _, part = v.partition("/")
                piece = (
                    raw[w]
                    if label == "raw"
                    else transfer(raw[w], frames[r, label], frames[w, label], part or "kv")
                )
                caches[:, :, f * len(ids) : (f + 1) * len(ids), :, :k].copy_(piece[..., :k, :])
            base = dec.cache(len(ids), k + args.length)
            base[..., :k, :].copy_(raw[r][..., :k, :])
            ref = dec.logits(dec.forward(ids, r, base, k, hidden=True)[0])
            pred = dec.forward(ids.repeat(len(variants), 1), r, caches, k, hidden=True)[0]
            row = {}
            for variant, p in zip(variants, pred.chunk(len(variants), 0)):
                vals = scores(ref, dec.logits(p))
                row[variant] = [v.mean().item() for v in vals.values()]
            report[f"{w}/{r}"].append(row)
            print(
                j,
                w,
                r,
                {q: round(v[0], 6) for q, v in row.items()},
                round(time.monotonic() - start, 2),
                flush=True,
            )
        emit(f"{args.model}/dev.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("experts", nargs="+")
    p.add_argument("--index", type=int, default=16)
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("--length", type=int, default=16)
    args = p.parse_args()
    args.pairs = [(w, r) for r in args.experts for w in ["base", *args.experts] if w != r]
    run(args)
