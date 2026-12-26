"""Paired interventions at fixed gold prefixes. No fitted hyperparameters are updated."""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts.evaluate import group_by_length, prepare
from src.decoder import Decoder, rotate
from src.methods import scores
from src.records import emit
from src.tasks import experts, pairs, select
from src.values import OPTIONS, bank_for

RANKS = [0, 1, 2, 4, 16, 32, 256]
VARIANTS = [
    "native",
    "raw",
    "oracleK",
    "oracleV",
    "frame",
    "oracleKframe",
    "matched",
    "chat8",
    "r8",
    "naive8",
    "nobias8",
    "encode",
    "decode",
    "wrong",
] + [f"mix{r}" for r in RANKS]


CAPACITY = ["native", "raw", "frame", "pair8", "free8", "pair16", "free16"]
DIRECTED = ("pair8", "free8", "pair16", "free16", "pairD", "ridgeKV")


def capacity_fits(model):
    """Reuse both collections from pairfit.py, leaving the original files unchanged."""
    from safetensors.torch import save_file

    from scripts.pairfit import combine
    from value_frames.core import fit

    path = Path("tmp/pairs") / model
    for task in ("sql", "tool", "qa"):
        reader, writers = pairs(model, task)
        for writer in writers:
            mom = combine(path, writer, reader, "read")
            stem = f"{writer}_{reader}"
            old = load_file(str(path / f"{stem}.safetensors"))
            out = {}
            for method, k, radius in [
                ("pair8", 8, 0.65),
                ("free8", 8, None),
                ("pair16", 16, 0.65),
                ("free16", 16, None),
            ]:
                mat, bias, _ = fit(mom, k, 0.05, radius)
                out[method + "_mat"] = mat
                out[method + "_bias"] = bias
            for name in ("pair8_mat", "pair8_bias"):
                torch.testing.assert_close(out[name], old[name], rtol=1e-6, atol=1e-7)
            save_file(out, str(path / f"{stem}_capacity.safetensors"))
            print("calibrated", writer, reader, flush=True)


def make_bank(d):
    OPTIONS.update({f"mix{r}": dict(loss="mix", rank=r) for r in RANKS})
    OPTIONS.update(
        naive8=dict(loss="mix", rank=8, kind="naive"), nobias8=dict(loss="mix", rank=8, center=False)
    )
    return bank_for(d, VARIANTS)


def conversions(bank, w, r, method):
    label = method if method in bank else "frame"
    f = bank[label]
    if method == "wrong":
        return f[w].rebase(f[r])
    if method == "encode":
        return f["base"].rebase(f[w])
    if method == "decode":
        return f[r]
    return f[r].rebase(f[w])


def patch(buf, method, native, raw, transform, ordered, d):
    n = raw.shape[-2]
    dst = buf[..., :n, :]
    if method in ["native", "raw"]:
        dst.copy_(native if method == "native" else raw)
        return
    dst[:, 0].copy_(native[:, 0] if method in ["oracleK", "oracleKframe"] else raw[:, 0])
    if method in DIRECTED:
        mat = ordered[method + "_mat"]
        bias = ordered[method + "_bias"]
        if method == "ridgeKV":
            c, s = [z.float() for z in d.positions(n)]
            for i in range(d.n):
                plain = rotate(raw[i, 0].float(), c, -s)
                dst[i, 0].copy_(rotate(plain @ mat[i, 0] + bias[i, 0], c, s))
            mat, bias = mat[:, 1], bias[:, 1]
        for i in range(d.n):
            dst[i, 1].copy_(raw[i, 1].float() @ mat[i] + bias[i])
    elif method == "oracleV":
        dst[:, 1].copy_(native[:, 1])
    elif method == "oracleK":
        dst[:, 1].copy_(raw[:, 1])
    else:
        for i in range(len(raw)):
            dst[i, 1].copy_(raw[i, 1].float() @ transform.mat[i] + transform.bias[i])


def measure(x, lens, cue, gold, d, r, w, bank, group):
    b, p = x.shape
    n = max(map(len, gold))
    batch = torch.zeros((b, n - 1), dtype=torch.long)
    for i, t in enumerate(gold):
        batch[i, : len(t) - 1] = torch.tensor(t[:-1])
    suffix = torch.cat([cue, batch.to(d.device)], 1)
    t = suffix.shape[1]
    tag = "_capacity" if "free16" in VARIANTS else ""
    ordered = (
        load_file(f"tmp/pairs/{d.name}/{w}_{r}{tag}.safetensors", device=d.device)
        if "pair8" in VARIANTS
        else None
    )
    native = d.forward(x, r)[1]
    raw = d.forward(x, w)[1]
    s = torch.arange(p + t, device=d.device)
    mask = (s < lens[:, None]) | (s >= p)
    mask = mask[:, None, None, :] & (s <= p + s[:t, None])
    buf = d.cache(group * b, p + t)
    ref = None
    out = {}
    for j in range(0, len(VARIANTS), group):
        methods = VARIANTS[j : j + group]
        pad = methods + [methods[-1]] * (group - len(methods))
        for i, label in enumerate(pad):
            tr = (
                None
                if label in ["native", "raw", "oracleK", "oracleV"]
                else conversions(bank, w, r, label)
            )
            patch(buf[:, :, i * b : (i + 1) * b], label, native, raw, tr, ordered, d)
        h, _ = d.forward(
            suffix.repeat(group, 1),
            r,
            buf,
            p,
            hidden=True,
            pos=d.positions(t, lens[:, None].repeat(group, 1)),
            mask=mask.repeat(group, 1, 1, 1),
        )
        h = h[:, cue.shape[1] - 1 :].view(group, b, n, -1)
        if ref is None:
            ref = h[0].clone()
        loc = []
        for k in range(0, b * n, 32):
            z = h.flatten(1, 2)[:, k : k + 32]
            logits = d.logits(ref.flatten(0, 1)[k : k + 32])
            loc.append(
                torch.stack([torch.stack(list(scores(logits, d.logits(v)).values()), -1) for v in z])
            )
        trace = torch.cat(loc, 1).view(group, b, n, 3)
        for i, m in enumerate(methods):
            out[m] = [trace[i, k, : len(tokens)].mean(0).tolist() for k, tokens in enumerate(gold)]
    return out


@torch.inference_mode()
def run(a):
    if getattr(a, "capacity", False):
        capacity_fits(a.model)
    d = Decoder(a.model, experts(a.model))
    folder = "ordered" if a.ordered else "intervene"
    if getattr(a, "budgeted", False):
        from scripts.compress import VARIANTS as limited
        from value_frames import Values

        folder = "limited"
        VARIANTS[:] = ["native", "raw", "frame", *limited]
        bank = bank_for(d, ["frame"], exported=True)
        for label in limited:
            bank[label] = {
                k: Values.load(Path("tmp/frames") / (a.model + "-" + label) / (k + ".safetensors")).to(
                    d.device
                )
                for k in experts(a.model)
            }
    elif getattr(a, "capacity", False):
        folder = "capacity"
        VARIANTS[:] = CAPACITY
        bank = bank_for(d, ["frame"])
    elif a.ordered:
        VARIANTS[:] = ["native", "raw", "frame", "matched", "pair8", "pairD", "ridgeKV"]
        bank = bank_for(d, VARIANTS)
    else:
        bank = make_bank(d)
    cue = len(d.tok.encode("<|im_start|>assistant\n", add_special_tokens=False))
    for task in a.tasks:
        reader, writers = pairs(a.model, task)
        selected = select(d.tok, task, "common", a.count)
        groups = list(group_by_length(selected, writers, cue, a.token_budget, a.max_batch))
        path = Path(a.model) / folder / f"{task}.json"
        completed = []
        if (Path("results") / path).is_file():
            cache = json.loads((Path("results") / path).read_text())
            assert cache["args"] == vars(a) and cache["methods"] == VARIANTS
            completed = cache["rows"]
        skip = len(completed)
        start = time.monotonic()
        for j, (p, b, w, chunk) in enumerate(groups):
            if skip:
                assert skip >= len(chunk)
                skip -= len(chunk)
                continue
            b = len(chunk)
            x, lens, y = prepare(chunk, b, p, d, cue)
            gold = [
                (d.tok.encode(c.target, add_special_tokens=False) + [d.tok.eos_token_id])[: a.probes]
                for _, c, _ in chunk
            ]
            v = measure(x, lens, y, gold, d, reader, w, bank, a.group)
            for s, (i, c, _) in enumerate(chunk):
                completed.append(
                    dict(
                        index=i,
                        uid=c.uid,
                        writer=w,
                        reader=reader,
                        steps=len(gold[s]),
                        scores={m: v[m][s] for m in VARIANTS},
                    )
                )
            if j % 8 == 0 or j + 1 == len(groups):
                emit(path, dict(args=vars(a), methods=VARIANTS, rows=completed))
                print(
                    task,
                    j + 1,
                    len(groups),
                    len(completed),
                    round(time.monotonic() - start, 1),
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--tasks", nargs="+", default=["sql", "tool", "qa"])
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--probes", type=int, default=16)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--token-budget", type=int, default=4600)
    p.add_argument("--max-batch", type=int, default=12)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--ordered", action="store_true")
    mode.add_argument("--budgeted", action="store_true", default=argparse.SUPPRESS)
    mode.add_argument("--capacity", action="store_true", default=argparse.SUPPRESS)
    run(p.parse_args())
