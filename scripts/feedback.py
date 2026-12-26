"""Follow rejected tool calls on held-out questions and cross the resulting transcripts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from scripts.lookup import endpoints
from src.decoder import Decoder
from src.judge import parse_call, qa_score
from src.lookup import sample
from src.online import from_disk
from src.ragged import Ragged
from src.records import emit
from src.tasks import experts

METHODS = ("native", "raw", "frame")
NEUTRAL = "No page text is available."


def digest(z):
    text = z if isinstance(z, str) else json.dumps(z)
    return hashlib.sha256(text.encode()).hexdigest()


def classify(text, example):
    call = parse_call(text)
    if not call:
        return "format"
    if call["name"] != "read_page":
        return "function"
    if set(call["arguments"]) != {"title"}:
        return "arguments"
    if call["arguments"]["title"] not in example.titles:
        return "title"
    return "accepted"


def info(x, seq, text, eos, last=None):
    index, page = x.lookup(text, last)
    reason = classify(text, x)
    assert (reason == "accepted") == bool(index)
    row = dict(
        choice=index,
        status=reason,
        n=len(seq),
        eos=seq[-1] == eos,
        digest=digest(seq),
        reply=digest(page),
    )
    return row, page


def force(cache, sequences, who):
    """Consume exactly the recorded tokens one at a time, including the stop token.

    Use the four-step stopping granularity of Ragged.greedy. Inactive slots are
    invisible. They can hold arbitrary padding and are excluded from byte checks.
    """
    count = 4 * ((max(map(len, sequences)) + 3) // 4)
    if cache.span + count > len(cache.index):
        raise ValueError("Insufficient space for the recorded request")
    ids = torch.zeros(len(sequences), count, dtype=torch.long)
    for i, seq in enumerate(sequences):
        ids[i, : len(seq)] = torch.tensor(seq)
    ids = ids.to(cache.d.device)
    lengths = torch.tensor([len(s) for s in sequences], device=cache.d.device)
    for j in range(count):
        t = cache.span
        alive = j < lengths[:, None]
        cache.valid[:, t : t + 1] = alive
        cache.d.forward(
            ids[:, j : j + 1],
            who,
            cache.kv,
            start=t,
            read=cache.bank.get(who),
            mask=cache.valid[:, None, None, : t + 1],
            pos=cache.d.positions(1, cache.length),
        )
        cache.length.add_(alive)
        cache.span += 1


def snapshot_call(cache, start):
    keep = cache.valid[:, start : cache.span].clone()
    return (start, cache.span, keep, cache.kv[..., start : cache.span, :].clone())


def check_call(cache, snapshot):
    start, end, keep, values = snapshot
    assert cache.span == end and torch.equal(keep, cache.valid[:, start:end])
    current = cache.kv[..., start:end, :]
    assert torch.all((current == values) | ~keep[None, None, :, None, :, None])


@torch.inference_mode()
def evaluate(d, bank, roles, examples):
    first, second, third = roles
    b = len(examples)
    eos = d.tok.eos_token_id
    enc = lambda s: d.tok.encode(s, add_special_tokens=False)
    close = lambda y: [] if y[-1] == eos else [eos]
    cue = [enc("<|im_start|>assistant\n") for x in examples]
    prompts = [enc(x.prompt()) for x in examples]
    begin = Ragged(d, b, 640)
    initial, txt = endpoints(d, prompts, begin, first, 48)
    del begin
    prefix = []
    rows = []
    for inp, x, y, t in zip(prompts, examples, initial, txt, strict=True):
        call, page = info(x, y, t, eos)
        prefix.append(inp + y + close(y) + enc(x.response(page, True)))
        rows.append(
            dict(
                id=x.uid,
                sha=digest(x.prompt()),
                supports=x.supports,
                first=call,
                prefix=len(prefix[-1]),
                second={},
                outcomes={},
            )
        )

    def opened(policy):
        c = Ragged(d, b, 4096, bank if policy == "frame" else None)
        c.append(prefix, second if policy == "native" else first)
        return c

    def answer(c, name):
        old = c.snapshot()
        n = c.length.flatten().tolist()
        tokens, text = endpoints(d, cue, c, third, 32)
        assert c.unchanged(old)
        for x, r, y, t, length in zip(examples, rows, tokens, text, n, strict=True):
            f, em = qa_score(t, x.answer)
            r["outcomes"][name] = dict(
                f1=f, em=em, digest=digest(y), n=len(y), eos=y[-1] == eos, history=length
            )

    transcripts = {}
    for policy in METHODS:
        c = opened(policy)
        old = c.snapshot()
        start = c.span
        calls, txt = endpoints(d, cue, c, second, 48)
        assert c.unchanged(old)
        del old
        extra = []
        for x, r, y, t in zip(examples, rows, calls, txt, strict=True):
            a = r["first"]["choice"]
            request, page = info(x, y, t, eos, a)
            v = request["choice"]
            request.update(pair=bool(a and v and v != a), found=len({a, v} & set(x.supports)))
            r["second"][policy] = request
            extra.append(close(y) + enc(x.response(page, False)))
        if policy == "native":
            full = [p + q + y + z for p, q, y, z in zip(prefix, cue, calls, extra, strict=True)]
            del c
            c = Ragged(d, b, 4096)
            c.append(full, third)
        else:
            transcripts[policy] = (calls, extra, snapshot_call(c, start))
            c.append(extra, second)
        answer(c, policy)
        del c

    # Each off-diagonal forces the other second request into the live computation.
    # Each neutral reply is applied after forced re-entry of the method's own call.
    for writer, other in (("raw", "frame"), ("frame", "raw")):
        calls, extra, state = transcripts[writer]
        hidden = [
            close(y) + enc(x.response(NEUTRAL, False)) for y, x in zip(calls, examples, strict=True)
        ]
        for target, blocks, label in (
            (other, extra, writer + "_on_" + other),
            (writer, hidden, writer + "_hidden"),
        ):
            c = opened(target)
            old = c.snapshot()
            c.append(cue, second)
            force(c, calls, second)
            if target == writer:
                check_call(c, state)
            c.append(blocks, second)
            assert c.unchanged(old)
            del old
            answer(c, label)
            del c
    return rows


def check_pilot(model, rows):
    old = json.loads((Path("results") / model / "lookup" / "0000.json").read_text())["rows"]
    for a, b in zip(rows, old, strict=True):
        assert a["id"] == b["id"] and a["first"]["choice"] == b["first"]
        for k in METHODS:
            assert a["second"][k]["choice"] == b["methods"][k]["second"]
            assert all(
                a["outcomes"][k][j] == b["methods"][k][j] for j in ("history", "digest", "em", "f1")
            )
    print("Recreated all original outcomes on the first batch", flush=True)


def run(a):
    config = json.loads(Path("configs/feedback.json").read_text())
    start, count, batch = config["offset"], config["count"], 8
    if a.pilot:
        start, count = 0, batch
    xs = sample(start + count, seed=config["seed"])[start:]
    if not a.pilot:
        assert [[x.uid, digest(x.prompt())] for x in xs] == config["cases"]
    names = experts(a.model)
    roles = [names[0], names[3] if a.model == "q7" else "base", names[2]]
    d = Decoder(a.model, roles)
    bank = {k: from_disk(d, k) for k in roles}
    root = Path(a.model) / "feedback"
    t0 = time.monotonic()
    for j in range(0, count, batch):
        current = xs[j : j + batch]
        rel = root / f"{j:04d}.json"
        f = Path("results") / rel
        if f.is_file() and not a.pilot:
            saved = json.loads(f.read_text())
            assert saved["roles"] == roles and [r["id"] for r in saved["rows"]] == [
                x.uid for x in current
            ]
            continue
        data = evaluate(d, bank, roles, current)
        if a.pilot:
            check_pilot(a.model, data)
            return
        emit(rel, dict(roles=roles, rows=data))
        print(
            j + len(current),
            count,
            round(time.monotonic() - t0, 1),
            torch.cuda.max_memory_allocated(),
            flush=True,
        )
    emit(
        root / "manifest.json",
        dict(
            args=dict(model=a.model, count=count, offset=start, batch=batch, seed=config["seed"]),
            roles=roles,
            device=torch.cuda.get_device_name(),
            neutral=NEUTRAL,
            prefix_unchanged=True,
            own_call_verified=True,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["q05", "q7"])
    parser.add_argument(
        "--pilot", action="store_true", help="Replay eight old questions and check the ordinary paths"
    )
    run(parser.parse_args())
