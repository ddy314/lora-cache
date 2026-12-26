"""Alternative calibration using unlabeled prompts and frozen base continuations."""

import hashlib
import json
import random
import time
from argparse import ArgumentParser
from pathlib import Path

import torch
from safetensors.torch import save_file

from src.corpus import parquet, qa_prompt, train_examples
from src.decoder import Decoder
from src.readout import add_moments, normalise
from src.records import emit
from src.tasks import experts


def stream(dec, amount, seed):
    rng = random.Random(seed)
    samples = []
    for name in ["qa", "tool", "sql"]:
        if name == "qa":
            pool = [qa_prompt(x["passage"], x["question"] + "?") for x in parquet("boolq", "train")]
        else:
            pool = [s for _, s, _ in train_examples(name)]
        rng.shuffle(pool)
        seen = set()
        for prompt in pool:
            ids = dec.tok.encode(prompt, add_special_tokens=False)
            if not 64 <= len(ids) <= 768 or prompt in seen:
                continue
            samples.append(ids)
            seen.add(prompt)
            if len(seen) == amount:
                break
        assert len(seen) == amount
    return sorted(samples, key=len)


def complete(dec, prompts, n):
    b, p = len(prompts), max(map(len, prompts))
    ids = torch.zeros(b, p, dtype=torch.long)
    for j, x in enumerate(prompts):
        ids[j, : len(x)] = torch.tensor(x)
    ids = ids.to(dec.device)
    lens = torch.tensor(list(map(len, prompts)), device=dec.device)
    r = torch.arange(b, device=dec.device)
    z = dec.cache(b, p + n)
    h, _ = dec.forward(ids, cache=z, hidden=True)
    y = dec.logits(h[r, lens - 1]).argmax(-1)[:, None]
    ar = torch.arange(p + n, device=dec.device)
    gen = [y]
    for i in range(n - 1):
        idx = ar[: p + i + 1]
        mask = (idx < lens[:, None]) | (idx >= p)
        h, _ = dec.forward(
            y, cache=z, start=p + i, pos=dec.positions(1, lens[:, None] + i), mask=mask[:, None, None, :]
        )
        y = dec.logits(h).argmax(-1)
        gen.append(y)
    return [x + y for x, y in zip(prompts, torch.cat(gen, 1).tolist())]


def observations(q, own, other, pos, cut, valid, reverse):
    _, b, h, t, d = own.shape
    g = q.shape[1] // h
    idx = torch.arange(t, device=q.device)
    seen = (idx <= pos[..., None])[:, None].repeat(1, 1, g, 1)
    early = (idx < cut[:, None])[:, None, None]
    z = q.reshape(b, h, -1, d).float()

    def score(k):
        return (z @ k.float().mT * (d**-0.5)).masked_fill(~seen, -torch.inf)

    orig = score(own[0])
    teacher = orig.softmax(-1) @ own[1].float()
    att = torch.where(early, score(other[0]), orig).softmax(-1)
    pa = att * early
    y = teacher - (att - pa) @ own[1].float()
    x = pa @ other[1].float()
    if reverse:
        x, y = y, x
    weight = valid[:, None, :, None].repeat(1, 1, g, 1)
    return [(w * weight).transpose(0, 1).flatten(1, 2) for w in (x, y, pa.sum(-1, keepdim=True))]


@torch.inference_mode()
def run(a):
    names = experts(a.model)
    d = Decoder(a.model, names)
    cue = len(d.tok.encode("<|im_start|>assistant\n", add_special_tokens=False))
    samples = stream(d, a.per_task, a.seed)
    root = Path("tmp/chat") / a.model
    root.mkdir(parents=True, exist_ok=True)
    file = root / "continuations.json"
    start = time.monotonic()
    if file.exists():
        data = json.loads(file.read_text())
        assert len(data) == len(samples) and all(u[: -a.length] == v for u, v in zip(data, samples))
    else:
        data = []
        for j in range(0, len(samples), a.generate_batch):
            data.extend(complete(d, samples[j : j + a.generate_batch], a.length))
            if j % 32 == 0:
                print("base", j, round(time.monotonic() - start, 1))
        file.write_text(json.dumps(data))
    print("base done", round(time.monotonic() - start, 1))
    seconds = {}
    for name in names:
        t0 = time.monotonic()
        mom, token = {}, {}
        for j in range(0, len(data), a.batch):
            rows = data[j : j + a.batch]
            b, p = len(rows), max(map(len, rows))
            ids = torch.zeros(b, p, dtype=torch.long)
            for i, x in enumerate(rows):
                ids[i, : len(x)] = torch.tensor(x)
            ids = ids.to(d.device)
            cut = torch.tensor([len(r) - a.length - cue for r in rows], device=d.device)
            pos = cut[:, None] + torch.arange(cue + a.length - 1, device=d.device)
            end = ids.gather(1, pos) == d.tok.eos_token_id
            valid = end.int().cumsum(1) == 0

            def run_part(which):
                buf = []

                def save(i, q):
                    buf.append(
                        q.gather(2, pos[:, None, :, None].expand(-1, q.shape[1], -1, q.shape[-1]))
                    )

                _, cache = d.forward(ids, which, save_query=save)
                return buf, cache

            qa, ka = run_part("base")
            qb, kb = run_part(name)
            pre = (torch.arange(p, device=d.device) < cut[:, None])[:, None, :, None]
            for i in range(d.n):
                add_moments(mom, i, *observations(qb[i], kb[i], ka[i], pos, cut, valid, False))
                add_moments(mom, i, *observations(qa[i], ka[i], kb[i], pos, cut, valid, True))
                x, y = ((z[i, 1] * pre).transpose(0, 1).flatten(1, 2) for z in (ka, kb))
                add_moments(
                    token, i, x, y, pre.float().transpose(0, 1).flatten(1, 2).expand(d.h, -1, -1)
                )
            del ka, kb, qa, qb
            if j % 64 == 0:
                print(name, j, round(time.monotonic() - t0, 1), torch.cuda.max_memory_allocated())
        for label, m in [("chat", mom), ("chat_token", token)]:
            save_file(normalise(m, d.n), str(root / f"{label}_{name}.safetensors"))
        seconds[name] = time.monotonic() - t0
        print("done", name, seconds[name])
    emit(
        f"{a.model}/chat-calibration.json",
        dict(
            args=vars(a),
            cue=cue,
            seconds=seconds,
            tokens=sum(map(len, data)),
            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--per-task", type=int, default=64)
    p.add_argument("--length", type=int, default=24)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--generate-batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=5538)
    run(p.parse_args())
