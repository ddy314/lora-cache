"""Separate effects of changing the past trajectory and the current read rule."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.dialogue import capacity, compare, probes, rows_for, seed_with
from src.decoder import Decoder
from src.dialogues import conversations
from src.online import from_disk
from src.ragged import Ragged
from src.records import emit
from src.tasks import experts

SCHEDULES = ("audited-dialogue", "audited-alternate")
FIELDS = ("RR", "FR", "RF", "FF")  # First letter = read rule. Second = past trajectory.


class Capture:
    """Pass through a real write, retaining its unrounded-input native values."""

    def __init__(self, frame):
        self.frame = frame
        self.native = []

    def encode(self, layer, query, key, value):
        assert layer == len(self.native)
        self.native.append(value)
        return self.frame.encode(layer, query, key, value)

    def decode(self, layer, output):
        return self.frame.decode(layer, output)


def references(d, rows, roles):
    out = {}
    for name in roles:
        cache = Ragged(d, len(rows), capacity(rows))
        for t in range(len(rows[0].blocks)):
            states = cache.append([x.blocks[t] for x in rows], name)
            if t and rows_for(roles, t) == name:
                out[t] = probes(d, states, rows, t - 1)
        del cache
    return out


def replace_block(caches, tap, start, *, opening=False):
    """Only RR and FF writes survive. Store each producer's new block in both bases."""
    rr, fr, rf, ff = (caches[k] for k in FIELDS)
    end = rr.span
    part = slice(start, end)
    assert len(tap.native) == rr.d.n
    if opening:
        # Both live histories start from identical native states. At later
        # turns the values come straight from the producer, before encoding.
        assert torch.equal(rr.kv[:, 0, :, :, part], ff.kv[:, 0, :, :, part])
        assert all(torch.equal(v, rr.kv[i, 1, :, :, part]) for i, v in enumerate(tap.native))
        seed_with(fr, ff)
        seed_with(rf, rr)
    else:
        for c in (fr, rf, ff):
            assert c.span == end and torch.equal(c.length, rr.length)
            assert torch.equal(c.valid, rr.valid)
        fr.kv[:, 0, :, :, part].copy_(rr.kv[:, 0, :, :, part])
        rf.kv[:, 0, :, :, part].copy_(ff.kv[:, 0, :, :, part])
        for i, v in enumerate(tap.native):
            rf.kv[i, 1, :, :, part].copy_(v)
            raw = rr.kv[i, 1, :, :, part]
            fr.kv[i, 1, :, :, part].copy_(tap.frame.encode(i, None, None, raw)[2])
    tap.native.clear()


def measure(d, rows, original, bank, ref):
    roles, owner = original["roles"], original["owner"]
    assert [x.digest for x in rows] == [x["sha"] for x in original["rows"]]
    taps = {name: Capture(bank[name]) for name in roles}
    frame_sets = {"RR": None, "FR": bank, "RF": None, "FF": taps}
    caches = {k: Ragged(d, len(rows), capacity(rows), frame_sets[k]) for k in FIELDS}
    start = [x.blocks[0] for x in rows]
    for kind in ("RR", "FF"):
        caches[kind].append(start, owner)
    replace_block(caches, taps[owner], 0, opening=True)
    entries = [dict(uid=r.uid, sha=r.digest, turns=[]) for r in rows]
    for step in range(1, len(rows[0].blocks)):
        who = rows_for(roles, step)
        blocks = [x.blocks[step] for x in rows]
        counts = [x.probes[step - 1] for x in rows]
        begin = caches["RR"].span
        scores = {}
        for key, cache in caches.items():
            y = probes(d, cache.append(blocks, who), rows, step - 1)
            scores[key] = compare(d, ref[step], y, counts)
        if step == 1:
            assert scores["RR"] == scores["RF"] and scores["FR"] == scores["FF"]
        replace_block(caches, taps[who], begin)
        for i, row in enumerate(entries):
            prior = original["rows"][i]["turns"][step - 1]
            assert prior["reader"] == who and prior["probes"] == counts[i]
            for k, base in (("RR", "raw"), ("FF", "frame")):
                np.testing.assert_allclose(scores[k][i], prior["metrics"][base], atol=3e-6, rtol=1e-5)
            row["turns"].append({k: scores[k][i] for k in FIELDS})
    return {"owner": owner, "rows": entries}


def read(p):
    return json.loads(p.read_text())


@torch.inference_mode()
def run(model):
    experts_ = experts(model)
    roles = [experts_[2], experts_[0], experts_[3 if model == "q7" else 1]]
    d = Decoder(model, roles)
    bank = {s: from_disk(d, s) for s in roles}
    path = Path("results") / model
    for task, turns in (("coqa", 8), ("bfcl", 4)):
        data = {r.uid: r for r in conversations(d.tok, task, 96, turns)}
        meta = [read(path / tag / task / "manifest.json") for tag in SCHEDULES]
        groups = meta[0]["groups"]
        assert all(m["groups"] == groups and m["roles"] == roles for m in meta)
        dest = Path(model) / "history" / task
        seen = set()
        t0 = time.monotonic()
        for i in range(groups):
            filename = f"{i:04d}.json"
            records = {s: read(path / s / task / filename) for s in SCHEDULES}
            orig = records[SCHEDULES[0]]
            schedule = orig["roles"]
            rows = [data[x["uid"]] for x in orig["rows"]]
            assert all(rec["roles"] == schedule for rec in records.values())
            seen.update(r.uid for r in rows)
            target = Path("results") / dest / filename
            if target.exists():
                prev = read(target)
                assert prev["roles"] == schedule
                for s in SCHEDULES:
                    assert [r.digest for r in rows] == [x["sha"] for x in prev[s]["rows"]]
                    assert prev[s]["owner"] == records[s]["owner"]
                continue
            ref = references(d, rows, schedule)
            result = {s: measure(d, rows, records[s], bank, ref) for s in SCHEDULES}
            emit(dest / filename, {"roles": schedule, **result})
            if i % 4 == 0 or i + 1 == groups:
                print(
                    task,
                    i + 1,
                    groups,
                    round(time.monotonic() - t0, 2),
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
        assert len(seen) == len(data) == 96
        emit(
            dest / "manifest.json",
            dict(
                groups=groups,
                count=96,
                turns=turns,
                roles=roles,
                fields=FIELDS,
                diagonals_checked=True,
                device=torch.cuda.get_device_name(),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("q05", "q7"))
    run(p.parse_args().model)
