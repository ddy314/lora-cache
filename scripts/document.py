"""A stored long document. The reader sees the question only after the handoff."""

import argparse
import hashlib
import json
import random
import time
import zipfile
from pathlib import Path

import torch

from src.corpus import DATA, qa_prompt
from src.decoder import Decoder
from src.judge import qa_score
from src.methods import scores
from src.online import LiveCache, from_disk
from src.records import emit
from src.tasks import experts, pairs


def documents(tok, per_bin=32, seed=3847):
    with zipfile.ZipFile(DATA / "longbench/data.zip") as z:
        data = [json.loads(line) for line in z.read("data/multifieldqa_en.jsonl").splitlines()]
    random.Random(seed).shuffle(data)
    seen = set()
    groups = [[], []]
    for rec in data:
        content = rec["context"]
        uid = hashlib.sha256(content.encode()).hexdigest()
        if uid in seen:
            continue
        seen.add(uid)
        start = qa_prompt(content, "").rsplit("\n\nQuestion: ", 1)[0]
        suffix = qa_prompt(content, rec["input"])[len(start) :]
        prefix = tok.encode(start, add_special_tokens=False)
        tail = tok.encode(suffix, add_special_tokens=False)
        if not 4096 <= len(prefix) < 16384:
            continue
        k = int(len(prefix) >= 8192)
        if len(groups[k]) < per_bin:
            groups[k].append((rec["_id"], uid, prefix, tail, rec["answers"]))
    assert all(len(g) == per_bin for g in groups)
    return groups


def trial(d, tokens, cue, gold, writer, reader, frames, kind, a):
    who = reader if kind == "native" else writer
    cache = LiveCache(d, len(tokens) + len(cue) + a.limit)
    for n in set([who, reader]):
        cache.admit(n, frames[n] if kind == "frame" else None)
    for part in tokens.split(a.chunk, dim=0):
        cache.append(part[None, :], who)
    prefix = cache.occupied.cpu()
    address = cache.kv.data_ptr()
    last = cache.append(cue[None, :], reader)
    output = []
    # First generate freely. The replay branch supplies the common probe path.
    for j in range(a.limit):
        z = d.logits(last)[0, -1]
        t = z.argmax(-1)
        output.append(t)
        if int(t) == d.tok.eos_token_id:
            break
        last = cache.append(t.view(1, 1), reader)
    text = d.tok.decode(torch.stack(output).tolist(), skip_special_tokens=True).strip()
    f1, em = max(qa_score(text, x) for x in gold)
    assert address == cache.kv.data_ptr() and torch.equal(
        prefix, cache.occupied[..., : len(tokens), :].cpu()
    )
    return dict(ids=torch.stack(output).tolist(), score=f1, em=em), cache


def follow(d, cache, kind, reader, path, cue, n):
    # This is a diagnostic fork after generation. The stored document stays intact.
    fixed = torch.cat([cue, torch.tensor(path[:-1], device=d.device)])
    h, _ = d.forward(fixed[None, :], reader, cache.kv, n, read=cache.frames[reader], hidden=True)
    return d.logits(h[0, len(cue) - 1 :])


@torch.inference_mode()
def run(a):
    d = Decoder(a.model, experts(a.model))
    r, writers = pairs(a.model, "qa")
    bank = {s: from_disk(d, s) for s in [r, *writers]}
    groups = documents(d.tok, a.count)
    start = time.monotonic()
    for b, group in enumerate(groups):
        for j, (uid, cluster, x, y, gold) in enumerate(group):
            w = writers[j % len(writers)]
            rel = Path(a.model) / "document" / f"{b}-{j:03d}.json"
            if (Path("results") / rel).exists():
                prior = json.loads((Path("results") / rel).read_text())
                assert prior["uid"] == uid and prior["writer"] == w and prior["args"] == vars(a)
                continue
            row = dict(
                uid=uid,
                document=cluster,
                writer=w,
                reader=r,
                tokens=len(x),
                question=len(y),
                length_bin=b,
                methods={},
                args=vars(a),
                unchanged=True,
            )
            tokens = torch.tensor(x, device=d.device)
            cue = torch.tensor(y, device=d.device)
            for tag in ["native", "raw", "frame"]:
                pred, cache = trial(d, tokens, cue, gold, w, r, bank, tag, a)
                if tag == "native":
                    path = pred["ids"]
                out = follow(d, cache, tag, r, path, cue, len(x))
                if tag == "native":
                    ref = out
                vals = scores(ref, out)
                row["methods"][tag] = dict(
                    same=int(pred["ids"] == path),
                    score=pred["score"],
                    em=pred["em"],
                    steps=len(pred["ids"]),
                    **{k: v.mean().item() for k, v in vals.items()},
                )
                del cache
            emit(rel, row)
            print(
                b,
                j + 1,
                len(x),
                w,
                round(time.monotonic() - start, 1),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--count", type=int, default=32, help="Independent documents per length bin")
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--chunk", type=int, default=4096)
    run(p.parse_args())
