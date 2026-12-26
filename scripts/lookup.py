"""Two evidence calls and a short answer, with genuine closed-loop page feedback."""

import hashlib
import json
import time
from argparse import ArgumentParser
from pathlib import Path

import torch

from src.decoder import Decoder
from src.judge import qa_score
from src.lookup import sample
from src.online import from_disk
from src.ragged import Ragged, final_hidden
from src.records import emit
from src.tasks import experts


def endpoints(d, blocks, cache, who, limit):
    h = cache.append(blocks, who)
    output = cache.greedy(final_hidden(h, blocks), who, limit)
    text = [d.tok.decode(row, skip_special_tokens=True).strip() for row in output]
    return output, text


def evaluate(d, bank, roles, rows, debug):
    first, second, third = roles
    b = len(rows)
    enc = lambda s: d.tok.encode(s, add_special_tokens=False)
    eos = d.tok.eos_token_id
    cue = [enc("<|im_start|>assistant\n") for _ in rows]
    prompts = [enc(x.prompt()) for x in rows]
    # The first selection precedes any handoff, so every branch sees the same call.
    init = Ragged(d, b, 640)
    out, text = endpoints(d, prompts, init, first, 48)
    del init
    prefix = []
    records = []
    for u, x, y, s in zip(prompts, rows, out, text):
        i, page = x.lookup(s)
        tail = enc(x.response(page, True))
        prefix.append(u + y + ([] if y[-1] == eos else [eos]) + tail)
        records.append(
            dict(
                id=x.uid,
                first=i,
                supports=x.supports,
                first_eos=y[-1] == eos,
                history=len(prefix[-1]),
                methods={},
            )
        )
        if debug:
            print("first", repr(s[:130]))
    for label in ["native", "raw", "frame"]:
        cache = Ragged(d, b, 4096, bank if label == "frame" else None)
        cache.append(prefix, second if label == "native" else first)
        old = cache.snapshot()
        out, text = endpoints(d, cue, cache, second, 48)
        assert cache.unchanged(old)
        del old
        additions = []
        for rec, x, y, raw in zip(records, rows, out, text):
            if debug:
                print("next", label, repr(raw[:110]))
            i, page = x.lookup(raw, rec["first"])
            supports = set(x.supports)
            found = len(supports & {rec["first"], i})
            rec["methods"][label] = dict(
                second=i,
                second_eos=y[-1] == eos,
                found=found,
                valid_pair=bool(i and rec["first"] and i != rec["first"]),
            )
            additions.append(([] if y[-1] == eos else [eos]) + enc(x.response(page, False)))
        if label == "native":
            full = [p + q + y + z for p, q, y, z in zip(prefix, cue, out, additions)]
            del cache
            cache = Ragged(d, b, 4096)
            cache.append(full, third)
        else:
            cache.append(additions, second)
        old = cache.snapshot()
        n = cache.length.view(-1).tolist()
        ids, text = endpoints(d, cue, cache, third, 32)
        assert cache.unchanged(old)
        del cache, old
        for x, rec, ans, y, length in zip(rows, records, text, ids, n):
            if debug:
                print("final", label, repr(ans[:72]))
            f, em = qa_score(ans, x.answer)
            rec["methods"][label].update(
                f1=f,
                em=em,
                final_eos=y[-1] == eos,
                history=length,
                digest=hashlib.sha256(json.dumps(y).encode()).hexdigest(),
            )
    return records


@torch.inference_mode()
def main(a):
    names = experts(a.model)
    roles = [names[0], names[3] if a.model == "q7" else "base", names[2]]
    d = Decoder(a.model, roles)
    frames = {n: from_disk(d, n) for n in roles}
    rows = sample(a.count + a.offset)[a.offset :]
    root = Path(a.model) / a.tag
    start = time.monotonic()
    for j in range(0, a.count, a.batch):
        sub = rows[j : j + a.batch]
        f = root / f"{j:04d}.json"
        if (Path("results") / f).is_file():
            rec = json.loads((Path("results") / f).read_text())
            assert rec["roles"] == roles and [r["id"] for r in rec["rows"]] == [x.uid for x in sub]
            continue
        rec = evaluate(d, frames, roles, sub, a.debug)
        emit(f, dict(rows=rec, roles=roles))
        print(
            j + len(rec),
            a.count,
            round(time.monotonic() - start, 1),
            torch.cuda.max_memory_allocated(),
            sum(bool(r["first"]) for r in rec),
            flush=True,
        )
    emit(
        root / "manifest.json",
        dict(args=vars(a), roles=roles, device=torch.cuda.get_device_name(), prefix_unchanged=True),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--tag", default="lookup")
    p.add_argument("--debug", action="store_true")
    main(p.parse_args())
