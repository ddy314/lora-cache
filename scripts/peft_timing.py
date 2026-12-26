"""Time a full, resident PEFT handoff with the standard Transformers static cache."""

import argparse
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer, StaticCache

from scripts.compiled import ensure_unchanged, load, snapshot
from scripts.document import documents
from src.records import emit
from src.tasks import experts
from value_frames import Session, Values


def elapsed(sync, start):
    sync()
    end = time.perf_counter_ns()
    return (end - start) * 1e-6, end


@torch.inference_mode()
def measure(lm, frames, prefix, cue, kind, a, verify, *, first_logits=None):
    device = prefix.device
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    if kind not in ("replay", "raw", "hooks", "compiled", "compact"):
        raise ValueError(f"Unknown timing path {kind}")
    tag = {"compiled": "f", "compact": "c"}.get(kind, "n")
    writer, reader = tag + "0", tag + "1"
    cap = prefix.shape[1] + cue.shape[1] + a.steps
    lm.set_adapter(writer)
    if kind == "hooks":
        session = Session(lm, cap)
        for name, z in frames.items():
            session.admit(name, z)
        cache = session.cache
    else:
        session = None
        cache = StaticCache(config=lm.config, max_cache_len=cap)
    pos = 0

    def append(ids, who):
        nonlocal pos
        if session is not None:
            return session.append(ids, who)
        positions = pos + torch.arange(ids.shape[1], device=device)
        out = lm(
            input_ids=ids,
            past_key_values=cache,
            cache_position=positions,
            position_ids=positions[None],
            use_cache=True,
            logits_to_keep=1,
        )
        if out.past_key_values is not cache:
            raise AssertionError("Static cache replaced")
        pos += ids.shape[1]
        return out.logits[:, -1].float()

    with session if session is not None else nullcontext():
        sync()
        t0 = time.perf_counter_ns()
        for chunk in prefix.split(a.chunk, dim=1):
            append(chunk, writer)
        write, _ = elapsed(sync, t0)
        if verify and kind != "replay":
            prior = snapshot(cache, prefix.shape[1])
        sync()
        t1 = time.perf_counter_ns()
        if session is None:
            lm.set_adapter(reader)
        if kind == "replay":
            # Reusing allocated memory avoids charging a second allocation.
            cache.reset()
            pos = 0
            for chunk in prefix.split(a.chunk, dim=1):
                append(chunk, reader)
        logits = append(cue, reader)
        token = logits.argmax(-1, keepdim=True)
        first, t2 = elapsed(sync, t1)
        output = [token]
        for _ in range(1, a.steps):
            token = append(token, reader).argmax(-1, keepdim=True)
            output.append(token)
        rest, _ = elapsed(sync, t2)
        assert (session.length if session else pos) == cap - 1
        if verify and kind != "replay":
            ensure_unchanged(cache, prior)
        emitted = torch.cat(output, dim=1)
        if first_logits is not None:
            first_logits[kind] = logits
    return dict(write=write, first=first, remaining=rest, total=write + first + rest), emitted


def setup(a):
    path = Path("tmp/models") / a.model
    names = experts(a.model)
    w, r = names[0], names[2]
    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    folders = {
        "n0": path.parent / w,
        "n1": path.parent / r,
        "f0": Path("tmp/compiled") / a.model / w,
        "f1": Path("tmp/compiled") / a.model / r,
    }
    if getattr(a, "compact", False):
        folders.update(
            {
                f"c{i}": Path("tmp/compiled") / (a.model + "-select64") / name
                for i, name in enumerate([w, r])
            }
        )
    lm = load(path, folders, a.device, dtype)
    frames = {
        f"n{i}": Values.load(Path("tmp/frames") / a.model / (s + ".safetensors")).to(a.device)
        for i, s in enumerate([w, r])
    }
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return lm, frames, tok, w, r


def run(a):
    lm, frames, tok, w, r = setup(a)
    pool = [entry for group in documents(tok) for entry in group]
    uid, doc, x, y, _ = min(pool, key=lambda entry: abs(len(entry[2]) - 8192))
    if a.truncate:
        x = x[: a.truncate]
    prefix, cue = [torch.tensor([z], device=a.device) for z in [x, y]]
    rng = random.Random(8512)
    output = []
    steady = {}
    for j in range(a.warm + a.reps):
        order = ["replay", "raw", "hooks", "compiled"]
        rng.shuffle(order)
        row = {}
        for k in order:
            row[k], text = measure(lm, frames, prefix, cue, k, a, j == 0)
            if k in steady:
                assert torch.equal(text, steady[k]), k
            else:
                steady[k] = text
        if j >= a.warm:
            output.append(row)
        print(j + 1, len(x), {k: round(v["first"], 2) for k, v in row.items()}, flush=True)
    emit(
        Path(a.model) / (a.tag + ".json"),
        dict(
            args=vars(a),
            uid=uid,
            document=doc,
            n=len(x),
            question=len(y),
            switch_prefix_verified=True,
            deterministic=True,
            writer=w,
            reader=r,
            replicates=output,
            device=torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["q05", "q7"])
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--reps", type=int, default=11)
    p.add_argument("--warm", type=int, default=2)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--truncate", type=int)
    p.add_argument("--tag", default="peft-time")
    run(p.parse_args())
