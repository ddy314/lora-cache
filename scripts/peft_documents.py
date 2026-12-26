"""Measure both fidelity and full-request latency on delayed questions in stock PEFT."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from scripts.document import documents
from scripts.peft_timing import measure, setup
from src.judge import qa_score
from src.methods import scores
from src.records import emit

METHODS = ("replay", "raw", "hooks", "compiled")


def truncate(ids, eos):
    z = ids[0].tolist()
    return z[: z.index(eos) + 1] if eos in z else z


def run(a):
    if getattr(a, "compact", False):
        methods = ("replay", "raw", "compiled", "compact")
        if a.tag == "peft-documents":
            a.tag = "peft-budget"
    else:
        methods = METHODS
    lm, frames, tok, writer, reader = setup(a)
    pool = [entry for group in documents(tok) for entry in group]
    if a.truncate or a.count != len(pool) or a.steps != 16 or a.device == "cpu":
        assert a.tag not in ("peft-documents", "peft-budget")
    for i, (uid, digest, x, y, gold) in enumerate(pool[: a.count]):
        rel = Path(a.model) / a.tag / f"{i:03d}.json"
        target = Path("results") / rel
        if target.exists():
            prior = json.loads(target.read_text())
            assert prior["uid"] == uid and prior["args"] == vars(a)
            continue
        if a.truncate:
            x = x[: a.truncate]
        prefix, cue = [torch.tensor([t], device=a.device) for t in (x, y)]
        if i == 0 or i == 32:
            # Warm each path once per length stratum. No warm-up enters the records.
            for k in methods:
                measure(lm, frames, prefix, cue, k, a, False)
        logits = {}
        times = {}
        responses = {}
        order = list(methods)
        random.Random(8381 + i).shuffle(order)
        for k in order:
            times[k], z = measure(lm, frames, prefix, cue, k, a, True, first_logits=logits)
            responses[k] = truncate(z, tok.eos_token_id)
        stats = {}
        for k in methods:
            text = tok.decode(responses[k], skip_special_tokens=True).strip()
            f1, em = max(qa_score(text, r) for r in gold)
            probes = scores(logits["replay"], logits[k])
            stats[k] = dict(
                time=times[k],
                same=responses[k] == responses["replay"],
                f1=f1,
                em=em,
                stop=responses[k][-1] == tok.eos_token_id,
                n=len(responses[k]),
                digest=hashlib.sha256((uid + json.dumps(responses[k])).encode()).hexdigest(),
                **{key: val.item() for key, val in probes.items()},
            )
        row = dict(
            uid=uid,
            document=digest,
            tokens=len(x),
            question=len(y),
            methods=stats,
            order=order,
            writer=writer,
            reader=reader,
            switch_prefix_verified=True,
            args=vars(a),
        )
        emit(rel, row)
        print(i + 1, len(x), {k: round(times[k]["first"], 1) for k in methods}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["q05", "q7"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--truncate", type=int)
    p.add_argument("--tag", default="peft-documents")
    p.add_argument("--compact", action="store_true", default=argparse.SUPPRESS)
    run(p.parse_args())
