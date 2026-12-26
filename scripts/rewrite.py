"""Compare repeated directed rewrites with a per-writer archive and with one shared frame.

Use exactly the role schedules and batch layouts of scripts/dialogue.py. The raw
control is recomputed at every read as a check on matching across runs.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from scripts.dialogue import capacity, compare, probes, seed_with
from src.decoder import Decoder
from src.dialogues import conversations
from src.online import from_disk
from src.ragged import Ragged
from src.records import emit
from src.tasks import experts

SCHEDULES = ("audited-dialogue", "audited-alternate")
FIELDS = ("raw", "chain8", "chainD", "chainF", "archive8", "archiveD")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def mappings(d, names):
    bank = {k: from_disk(d, k) for k in names}
    maps = {}
    for a, b in itertools.permutations(names, 2):
        obj = load_file(str(Path("tmp/pairs") / d.name / f"{a}_{b}.safetensors"))
        for k in ("8", "D"):
            maps[a, b, k] = tuple(obj["pair" + k + "_" + v].to(d.device) for v in ("mat", "bias"))
        tr = bank[b].rebase(bank[a])
        maps[a, b, "F"] = (tr.mat, tr.bias)
    return maps


def translate(kv, transform, lo, hi):
    """In-place, values only. Each row is rounded once per invocation."""
    mat, bias = transform
    for i in range(0, len(kv), 4):
        sl = slice(i, i + 4)
        target = kv[sl, 1, :, :, lo:hi]
        target.copy_(target.float() @ mat[sl, None] + bias[sl, None])


def distortion(fresh, other, count):
    """Per dialogue squared value distortion relative to clean energy, no padding."""
    valid = fresh.valid[:, :count]
    num = torch.zeros(len(valid), device=valid.device)
    den = torch.zeros_like(num)
    for i in range(0, len(fresh.kv), 4):
        sl = slice(i, i + 4)
        ref = fresh.kv[sl, 1, :, :, :count].float()
        err = other.kv[sl, 1, :, :, :count].float() - ref

        def norm2(x):
            return (x.square().sum((0, 2, 4)) * valid).sum(-1)

        num += norm2(err)
        den += norm2(ref)
    assert (den > 0).all()
    return (num / den).tolist()


def archived_read(state, scratch, blocks, spans, who, variant, maps):
    """Materialize a temporary reader view and commit only the new native rows."""
    seed_with(scratch, state)
    start = state.span
    for source, left, right in spans:
        if source != who:
            translate(scratch.kv, maps[source, who, variant], left, right)
    h = scratch.append(blocks, who)
    state.span = scratch.span
    state.length.copy_(scratch.length)
    state.valid.copy_(scratch.valid)
    state.kv[..., start : state.span, :].copy_(scratch.kv[..., start : state.span, :])
    return h


def measure(d, rows, audit, maps):
    names = audit["roles"]
    owner = audit["owner"]
    assert [x.digest for x in rows] == [x["sha"] for x in audit["rows"]]
    b = len(rows)
    alloc = capacity(rows)
    native = {name: Ragged(d, b, alloc) for name in names}
    start = [x.blocks[0] for x in rows]
    for name in names:
        native[name].append(start, name)
    store = {tag: Ragged(d, b, alloc) for tag in FIELDS}
    scratch = Ragged(d, b, alloc)
    for z in store.values():
        seed_with(z, native[owner])
    first = native[owner].span
    spans = [(owner, 0, first)]
    output = [dict(uid=z.uid, sha=z.digest, turns=[]) for z in rows]
    previous = owner
    for t in range(1, len(rows[0].blocks)):
        who = names[t % 3]
        assert previous != who
        start = spans[-1][2]
        blocks = [x.blocks[t] for x in rows]
        for name in names:
            h = native[name].append(blocks, name)
            if who == name:
                ref = probes(d, h, rows, t - 1)
        counts = [x.probes[t - 1] for x in rows]
        result = {}
        drift = {}
        for tag, state in store.items():
            if tag.startswith("archive"):
                y = archived_read(state, scratch, blocks, spans, who, tag[-1], maps)
                current = scratch
            else:
                if tag != "raw":
                    translate(state.kv, maps[previous, who, tag[-1]], 0, start)
                y = state.append(blocks, who)
                current = state
            if owner == who:
                drift[tag] = distortion(native[owner], current, first)
            assert torch.equal(state.valid, native[who].valid) and torch.equal(
                state.length, native[who].length
            )
            result[tag] = compare(d, ref, probes(d, y, rows, t - 1), counts)
        for j, z in enumerate(output):
            orig = audit["rows"][j]["turns"][t - 1]
            assert orig["reader"] == who and orig["probes"] == counts[j]
            np.testing.assert_allclose(result["raw"][j], orig["metrics"]["raw"], rtol=1e-5, atol=3e-6)
            values = {k: v[j] for k, v in result.items()}
            if t == 1:
                assert values["chain8"] == values["archive8"] and values["chainD"] == values["archiveD"]
            errors = {k: v[j] for k, v in drift.items()}
            if who == owner:
                assert all(errors[k] == 0 for k in ("raw", "archive8", "archiveD"))
            z["turns"].append(dict(step=t, reader=who, probes=counts[j], metrics=values, drift=errors))
        spans.append((who, start, native[who].span))
        previous = who
    return output


@torch.inference_mode()
def run(a):
    names = experts(a.model)
    roles = [names[i] for i in ((2, 0, 3) if a.model == "q7" else (2, 0, 1))]
    d = Decoder(a.model, roles)
    maps = mappings(d, roles)
    for task in a.tasks:
        turns = 8 if task == "coqa" else 4
        lookup = {r.uid: r for r in conversations(d.tok, task, 96, turns)}
        for tag in SCHEDULES:
            path = Path(a.model) / tag / task
            src = Path("results") / path
            meta = read(src / "manifest.json")
            assert meta["turns"] == turns and meta["roles"] == roles and meta["args"]["count"] == 96
            folder = Path(a.model) / "rewrite" / tag / task
            t0 = time.monotonic()
            seen = set()
            for i in range(meta["groups"]):
                file = f"{i:04d}.json"
                batch = read(src / file)
                rows = [lookup[x["uid"]] for x in batch["rows"]]
                seen.update(x.uid for x in rows)
                out = Path("results") / folder / file
                if out.exists():
                    old = read(out)
                    assert old["roles"] == batch["roles"] and old["owner"] == batch["owner"]
                    assert [x.digest for x in rows] == [r["sha"] for r in old["rows"]]
                    continue
                records = measure(d, rows, batch, maps)
                emit(folder / file, dict(roles=batch["roles"], owner=batch["owner"], rows=records))
                if i % 4 == 0 or i + 1 == meta["groups"]:
                    print(
                        tag,
                        task,
                        i + 1,
                        meta["groups"],
                        len(records),
                        capacity(rows),
                        round(time.monotonic() - t0, 1),
                        torch.cuda.max_memory_allocated(),
                        flush=True,
                    )
            assert len(seen) == 96
            emit(
                folder / "manifest.json",
                dict(
                    groups=meta["groups"],
                    turns=turns,
                    roles=roles,
                    device=torch.cuda.get_device_name(),
                    schedule=tag,
                    methods=FIELDS,
                    count=96,
                    raw_checked=True,
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["q05", "q7"])
    p.add_argument("--tasks", nargs="+", choices=["coqa", "bfcl"], default=["coqa", "bfcl"])
    run(p.parse_args())
