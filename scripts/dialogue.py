"""Continue one physical cache across successive recorded exchanges."""

import json
import time
from argparse import ArgumentParser
from pathlib import Path

import torch

from src.decoder import Decoder
from src.dialogues import conversations
from src.exposure import exposure
from src.methods import scores
from src.online import from_disk
from src.ragged import Ragged
from src.records import emit
from src.tasks import experts


def rows_for(roles, t):
    return roles[t % len(roles)]


def pack(rows, budget, max_b):
    cur = []
    for r in sorted(rows, key=lambda t: t.length):
        if cur and (len(cur) == max_b or capacity(cur + [r]) * (len(cur) + 1) > budget):
            yield cur
            cur = []
        cur.append(r)
    if cur:
        yield cur


def capacity(rows):
    return sum(max(len(z) for z in chunks) for chunks in zip(*(s.blocks for s in rows)))


def seed_with(c, source):
    c.span = source.span
    c.kv[..., : c.span, :].copy_(source.kv[..., : c.span, :])
    c.length.copy_(source.length)
    c.valid.copy_(source.valid)


def probes(d, h, rows, index):
    return torch.cat([u[x.prefix - 1 : x.prefix - 1 + x.probes[index]] for u, x in zip(h, rows)], 0)


def compare(d, ref, h, counts):
    values = []
    for z, w in zip(ref.split(32), h.split(32)):
        x = scores(d.logits(z), d.logits(w))
        values.append(torch.stack(list(x.values()), -1))
    traces = torch.cat(values).split(counts)
    return [t.mean(0).tolist() for t in traces]


def measure(d, roles, bank, rows, nturn, owners, measure_mass=False):
    b = len(rows)
    alloc = capacity(rows)
    native = {n: Ragged(d, b, alloc) for n in roles}
    start = [x.blocks[0] for x in rows]
    for n in roles:
        native[n].append(start, n)
    runs = []
    for offset in owners:
        owner = roles[offset]
        frame = Ragged(d, b, alloc, bank)
        raw = Ragged(d, b, alloc)
        oracle = Ragged(d, b, alloc, bank)
        records = [
            dict(
                uid=x.uid,
                sha=x.digest,
                n=x.length,
                prefix=len(x.blocks[0]),
                domain=x.domain,
                nbytes=x.length * d.n * d.h * d.d * 4,
                turns=[],
            )
            for x in rows
        ]
        frame.append(start, owner)
        seed_with(raw, native[owner])
        seed_with(oracle, frame)
        runs.append((frame, raw, oracle, frame.kv.data_ptr(), records))
    spans = [(roles[0], 0, native[roles[0]].span)]
    for t in range(1, nturn + 1):
        who = rows_for(roles, t)
        blocks = [x.blocks[t] for x in rows]
        queries = []
        cursor0 = native[who].span
        for n in roles:
            save = (lambda i, q: queries.append(q)) if measure_mass and n == who else None
            z = native[n].append(blocks, n, save_query=save)
            if n == who:
                ref = probes(d, z, rows, t - 1)
        counts = [x.probes[t - 1] for x in rows]
        spans.append((who, cursor0, native[who].span))
        for owner, (frame, raw, oracle, base_ptr, records) in zip(owners, runs):
            before = frame.snapshot()
            cursor = frame.span
            lengths = frame.length.view(-1).tolist()
            results = {}
            for label, system in [("raw", raw), ("frame", frame), ("clean", oracle)]:
                h = system.append(blocks, who)
                v = probes(d, h, rows, t - 1)
                results[label] = compare(d, ref, v, counts)
            assert frame.unchanged(before) and frame.kv.data_ptr() == base_ptr
            assert torch.equal(frame.length, native[who].length) and torch.equal(
                frame.valid, native[who].valid
            )
            del before
            # Oracle control only. Substitute the producer's fresh replay for the
            # just-written block to break propagation through previous handoffs.
            a = bank[who]
            for i in range(d.n):
                latest = native[who].kv[i, :, :, :, cursor : frame.span]
                z = oracle.kv[i, :, :, :, cursor : frame.span]
                z[0].copy_(latest[0])
                z[1].copy_((latest[1].float() - a.bias[i]) @ a.inv[i])
            if measure_mass:
                spans[0] = (roles[owner], 0, spans[0][2])
                stats = exposure(d, rows, native, who, bank, spans, queries, t)
            for j, x in enumerate(records):
                x["turns"].append(
                    dict(
                        step=t,
                        reader=who,
                        history=lengths[j],
                        probes=counts[j],
                        metrics={k: v[j] for k, v in results.items()},
                    )
                )
                if measure_mass:
                    x["turns"][-1]["attention"] = stats[j]
    return [r[-1] for r in runs]


@torch.inference_mode()
def main(a):
    names = experts(a.model)
    # A fixed schedule stresses the cache. It is not a proposed routing policy.
    if a.model == "q7":
        roles = [names[i] for i in (2, 0, 3)]
    else:
        roles = [names[i] for i in (2, 0, 1)]
    d = Decoder(a.model, roles)
    bank = {n: from_disk(d, n) for n in roles}
    for task in a.tasks:
        turns = 8 if task == "coqa" else 4
        rows = conversations(d.tok, task, a.count, turns)
        groups = list(pack(rows, a.budget, a.max_batch))
        roots = {"original": 0, "alternate": 2}
        if a.condition != "both":
            roots = {a.condition: roots[a.condition]}
        dirs = {
            i: Path(a.model) / (a.tag + ("dialogue" if i == 0 else "alternate")) / task
            for i in roots.values()
        }
        t0 = time.monotonic()
        for j, group in enumerate(groups):
            idx = j % len(roles)
            schedule = roles[idx:] + roles[:idx]
            output = {}
            for i, root in dirs.items():
                rel = root / f"{j:04d}.json"
                if (Path("results") / rel).is_file():
                    prev = json.loads((Path("results") / rel).read_text())
                    assert prev["roles"] == schedule and [r["sha"] for r in prev["rows"]] == [
                        c.digest for c in group
                    ]
                else:
                    output[i] = rel
            if not output:
                continue
            all_records = measure(d, schedule, bank, group, turns, list(output), a.mass)
            for (i, rel), records in zip(output.items(), all_records):
                emit(rel, dict(roles=schedule, owner=schedule[i], rows=records))
            if j % 4 == 0 or j + 1 == len(groups):
                print(
                    task,
                    j + 1,
                    len(groups),
                    len(records),
                    capacity(group),
                    round(time.monotonic() - t0, 2),
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
        for i, root in dirs.items():
            emit(
                root / "manifest.json",
                dict(
                    args=vars(a),
                    groups=len(groups),
                    roles=roles,
                    device=torch.cuda.get_device_name(),
                    turns=turns,
                    prefix_unchanged=True,
                    one_allocation=True,
                ),
            )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--tasks", nargs="+", default=["coqa", "bfcl"])
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--budget", type=int, default=7800)
    p.add_argument("--max-batch", type=int, default=10)
    p.add_argument("--condition", choices=["original", "alternate", "both"], default="both")
    p.add_argument("--mass", action="store_true")
    p.add_argument("--tag", default="")
    main(p.parse_args())
