"""Generate every continuation from its own state, then score the same receiver path."""

import gc
import hashlib
import json
import time
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import torch

from src.batch import ServingBatch
from src.decoder import Decoder
from src.judge import judge
from src.records import emit
from src.tasks import experts, pairs, select
from src.values import bank_for

DEFAULT_METHODS = "native raw tail32 pre neutral rebase matched r8 frame self".split()
LIMITS = {"qa": 32, "tool": 112, "sql": 96}
BUCKETS = [128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 6144, 8192]


def group_by_length(examples, writers, cue, cap, max_b):
    pending = defaultdict(list)
    for i, (case, ids) in enumerate(examples):
        p = next(v for v in BUCKETS if v >= len(ids) - cue)
        pending[p, writers[i % len(writers)]].append((i, case, ids))
    for (p, w), z in sorted(pending.items()):
        b = min(max_b, max(1, cap // (p + 128)))
        for j in range(0, len(z), b):
            yield p, b, w, z[j : j + b]


def follow(d, batch, cue, generated, n):
    ref = generated[batch.first]
    n = min(n, ref.shape[1])
    h = batch.block(torch.cat((cue, ref[:, : n - 1]), dim=1))[:, cue.shape[1] - 1 :]
    h = h.view(len(batch.methods), batch.b, n, -1)
    # Compute the full vocabulary distribution only at requested positions.
    all_scores = []
    flat = h.flatten(1, 2)
    for start in range(0, flat.shape[1], 32):
        part = flat[:, start : start + 32]
        lp = d.logits(part[batch.first]).log_softmax(-1)
        pr = lp.exp()
        top = lp.argmax(-1)
        chunk = []
        for q in part:
            lq = d.logits(q).log_softmax(-1)
            kl = (pr * (lp - lq)).sum(-1).clamp_min(0)
            tv = 0.5 * (pr - lq.exp()).abs().sum(-1)
            flip = (top != lq.argmax(-1)).float()
            chunk.append(torch.stack((kl, tv, flip), -1))
        all_scores.append(torch.stack(chunk))
    return torch.cat(all_scores, 1).reshape(len(batch.methods), batch.b, n, 3).cpu().tolist()


def prepare(chunk, b, p, d, q):
    rows = chunk + [chunk[-1]] * (b - len(chunk))
    x = torch.zeros(b, p, dtype=torch.long)
    lens, tail = [], []
    for j, (_, case, ids) in enumerate(rows):
        x[j, : len(ids) - q] = torch.tensor(ids[:-q])
        lens.append(len(ids) - q)
        tail.append(ids[-q:])
    return x.to(d.device), torch.tensor(lens, device=d.device), torch.tensor(tail, device=d.device)


def trim(tokens, eos):
    if eos in tokens:
        return tokens[: tokens.index(eos) + 1]
    return tokens


def measure(d, s, chunk, writer, limit, a):
    x, lens, cue = prepare(chunk, s.b, s.length, d, a.cue)
    s.prefix(x, lens, writer)
    marker = "frame" if "frame" in s.methods else "read" if "read" in s.methods else "native"
    if a.check:
        before = s.view(marker).clone()
    outputs = s.generate(cue, limit)
    common = outputs
    if a.lock_probes:
        common = torch.nn.functional.pad(common, (0, limit - common.shape[-1]))
    trace = follow(d, s, cue, common, a.probes)
    if a.check:
        assert torch.equal(before, s.view(marker))
    out = outputs.cpu().tolist()
    result = []
    for j, (i, case, tokens) in enumerate(chunk):
        row = dict(
            uid=case.uid,
            index=i,
            sha=case.digest,
            cluster=case.cluster,
            writer=writer,
            reader=s.reader,
            tokens=len(tokens),
            methods={},
        )
        native = trim(out[s.first][j], s.eos)
        n = min(a.probes, len(native))
        for v, m in enumerate(s.methods):
            seq = trim(out[v][j], s.eos)
            text = d.tok.decode(seq, skip_special_tokens=True).strip()
            rec = dict(
                text=text,
                steps=len(seq),
                eos=(seq[-1] == s.eos),
                same=int(seq == native),
                trace=trace[v][j][:n],
                **judge(case, text),
            )
            if a.lock_probes:
                rec["tokens_sha256"] = hashlib.sha256(json.dumps(seq).encode()).hexdigest()
            if a.cut:
                short = seq[: a.cut]
                rec["short"] = {
                    "steps": len(short),
                    "eos": short[-1] == s.eos,
                    "same": int(short == native[: a.cut]),
                    **judge(case, d.tok.decode(short, skip_special_tokens=True).strip()),
                }
            row["methods"][m] = rec
        result.append(row)
    return result


def fingerprint(args, task, selected):
    blob = {
        "model": args.model,
        "task": task,
        "split": args.split,
        "count": args.count,
        "methods": args.methods,
        "cue": args.cue,
        "seed": args.seed,
        "limit": args.limit,
        "probes": args.probes,
        "offset": args.offset,
        "token_budget": args.token_budget,
        "max_batch": args.max_batch,
        "generation": args.generation or LIMITS[task],
        "uids": [(x.uid, x.digest) for x, _ in selected],
    }
    if args.cut:
        blob["cut"] = args.cut
    if args.lock_probes:
        blob["lock_probes"] = True
    if args.exported:
        blob["exported"] = True
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def run(a):
    names = experts(a.model)
    d = Decoder(a.model, names)
    if not a.cue:
        a.cue = len(d.tok.encode("<|im_start|>assistant\n", add_special_tokens=False))
    bank = bank_for(d, a.methods, exported=a.exported)
    for task in a.tasks:
        reader, writers = pairs(a.model, task)
        if a.reader:
            reader = a.reader
            writers = [n for n in names if n != reader]
        if a.writer:
            writers = [a.writer]
        out = Path(a.model) / a.tag / task
        selected = select(d.tok, task, a.split, a.count, a.limit, a.offset, a.seed)
        identity = fingerprint(a, task, selected)
        groups = list(group_by_length(selected, writers, a.cue, a.token_budget, a.max_batch))
        t0 = time.monotonic()
        limit = a.generation or LIMITS[task]
        print("prepared", a.model, task, len(groups), identity, flush=True)
        idx = None
        batch = None
        for gi, (p, b, w, z) in enumerate(groups):
            rel = out / f"{gi:04d}.json"
            path = Path("results") / rel
            if path.exists():
                saved = json.loads(path.read_text())
                assert saved["fingerprint"] == identity and [r["uid"] for r in saved["rows"]] == [
                    c.uid for i, c, t in z
                ]
                assert all(r["writer"] == w and r["reader"] == reader for r in saved["rows"])
                continue
            if idx != (p, b):
                del batch
                gc.collect()
                torch.cuda.empty_cache()
                batch = ServingBatch(
                    d, reader, bank, a.methods, b, p, max(limit + a.cue, 40), not a.no_graph
                )
                idx = (p, b)
            rows = measure(d, batch, z, w, limit, a)
            emit(rel, dict(fingerprint=identity, rows=rows))
            if gi % 4 == 0 or gi == len(groups) - 1:
                print(
                    task,
                    gi + 1,
                    len(groups),
                    p,
                    b,
                    w,
                    round(time.monotonic() - t0, 2),
                    torch.cuda.max_memory_allocated(),
                    [
                        (
                            m,
                            round(
                                sum(
                                    sum(o[0] for o in r["methods"][m]["trace"])
                                    / len(r["methods"][m]["trace"])
                                    for r in rows
                                )
                                / len(rows),
                                5,
                            ),
                        )
                        for m in a.methods
                    ],
                    flush=True,
                )
        del batch
        emit(
            out / "manifest.json",
            dict(
                fingerprint=identity,
                args=vars(a),
                task=task,
                groups=len(groups),
                reader=reader,
                writers=writers,
                device=torch.cuda.get_device_name(),
                torch=torch.__version__,
                generation=limit,
            ),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("tasks", nargs="+", choices=LIMITS)
    p.add_argument("--tag", required=True)
    p.add_argument("--split", choices=["common", "main", "dev", "extra"], default="common")
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--seed", type=int, default=27419)
    p.add_argument("--cue", type=int, default=0)
    p.add_argument("--limit", type=int, default=3072)
    p.add_argument("--probes", type=int, default=16)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--max-batch", type=int, default=12)
    p.add_argument("--token-budget", type=int, default=5400)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--generation", type=int)
    p.add_argument("--cut", type=int)
    p.add_argument("--lock-probes", action="store_true")
    p.add_argument("--exported", action="store_true")
    p.add_argument("--reader")
    p.add_argument("--writer")
    p.add_argument("--check", action="store_true")
    p.add_argument("--no-graph", action="store_true")
    run(p.parse_args())
