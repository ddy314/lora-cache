"""Batch-one latency with loaded adapters. All clocks stop after CUDA synchronization."""

import gc
import json
import random
import statistics
import time
from argparse import ArgumentParser
from pathlib import Path

import torch

from src.corpus import stream
from src.decoder import Decoder
from src.online import compile_projections, from_disk
from src.records import emit
from src.tasks import experts


def ms(call):
    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    call()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - t0) * 1.0e-6


def prefill(d, x, who, cache, chunk, frame=None):
    start = 0
    for tokens in x.split(chunk, 1):
        h, _ = d.forward(
            tokens,
            who,
            cache,
            start,
            initial=frame if start == 0 else None,
            read=frame if start else None,
        )
        start += tokens.shape[1]
    return h


def first_token(d, x, cue, w, r, fw, fr, a):
    n = x.shape[1]
    full = torch.cat([x, cue], 1)
    raw, code, work = [d.cache(1, full.shape[1]) for _ in range(3)]
    prefill(d, x, w, raw, a.chunk)
    prefill(d, x, w, code, a.chunk, fw)
    # Witnesses for the immutable prefix. Keep them off the benchmark device.
    prior = code[..., :n, :].cpu()
    ptr = code.data_ptr()
    relative = fr.rebase(fw)

    def select(h):
        return d.logits(h).argmax(-1)

    def replay():
        return select(prefill(d, full, r, work, a.chunk))

    def cold():
        return prefill(d, x, w, work, a.chunk)

    def cold_frame():
        return prefill(d, x, w, work, a.chunk, fw)

    def direct():
        return select(d.forward(cue, r, raw, n)[0])

    def frame():
        return select(d.forward(cue, r, code, n, read=fr)[0])

    def tail32():
        return select(d.forward(full[:, n - 32 :], r, work, n - 32)[0])

    def translated():
        # The keys are already resident. Only the value scan is charged.
        for i in range(d.n):
            v = raw[i, 1, :, :, :n]
            work[i, 1, :, :, :n].copy_(v.float() @ relative.mat[i] + relative.bias[i])
        return select(d.forward(cue, r, work, n)[0])

    methods = {
        "replay": replay,
        "raw": direct,
        "frame": frame,
        "tail32": tail32,
        "materialize": translated,
        "write": cold,
        "write_frame": cold_frame,
    }
    rng = random.Random(a.seed + n)
    history = []
    for j in range(a.warm + a.reps):
        order = list(methods)
        rng.shuffle(order)
        row = {}
        for label in order:
            if label == "tail32":
                work[..., :n, :].copy_(raw[..., :n, :])
            if label == "materialize":
                work[:, 0, :, :, :n].copy_(raw[:, 0, :, :, :n])
            row[label] = ms(methods[label])
        if j >= a.warm:
            history.append(row)
        if j == a.warm or j + 1 == a.warm + a.reps:
            print("switch", n, j + 1, {k: round(v, 2) for k, v in row.items()}, flush=True)
    assert code.data_ptr() == ptr and torch.equal(code[..., :n, :].cpu(), prior)
    return history


def graph_trial(d, x, cue, w, r, fw, fr, a, kind):
    """One fixed-shape CUDA graph, 16 greedy steps from an already processed cue."""
    n = x.shape[1]
    use = kind in ("frame", "fold")
    active = fr if kind == "frame" else None
    cache = d.cache(1, n + cue.shape[1] + a.steps).zero_()
    prefill(d, x, w, cache, a.chunk, fw if use else None)
    if kind in ("merge", "fold"):
        d.adapters["compiled"] = compile_projections(d, r, fr if use else None)
        r = "compiled"
    h, _ = d.forward(cue, r, cache, n, read=active)
    origin = d.logits(h).argmax(-1)
    tok = origin.clone()
    cursor = torch.tensor([n + cue.shape[1]], device=d.device)
    ar = torch.arange(cache.shape[-2], device=d.device)

    def step():
        mask = (ar <= cursor)[None, None, None, :]
        z, _ = d.forward(tok, r, cache, slot=cursor, pos=d.positions(1, cursor), mask=mask, read=active)
        tok.copy_(d.logits(z).argmax(-1))
        cursor.add_(1)

    def reset():
        cursor.fill_(n + cue.shape[1])
        tok.copy_(origin)

    def generate():
        for _ in range(a.steps):
            graph.replay()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
        reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    result = []
    for j in range(a.warm + a.reps):
        reset()
        elapsed = ms(generate) / a.steps
        assert cursor.item() == cache.shape[-2]
        if j >= a.warm:
            result.append(elapsed)
    print("decode", n, kind, round(statistics.median(result), 3), flush=True)
    if r == "compiled":
        del d.adapters["compiled"]
    return result


@torch.inference_mode()
def run(a):
    w, r = experts(a.model)[:2]
    d = Decoder(a.model, [w, r])
    fw, fr = from_disk(d, w), from_disk(d, r)
    tokens = stream(d.tok, 72, 512).flatten().to(d.device)
    cue = torch.tensor(
        [d.tok.encode("<|im_start|>assistant\n", add_special_tokens=False)], device=d.device
    )
    for n in a.lengths:
        rel = Path(a.model) / a.tag / f"{n}.json"
        if (Path("results") / rel).exists():
            saved = json.loads((Path("results") / rel).read_text())
            assert all(saved["args"][k] == v for k, v in vars(a).items() if k != "lengths")
            continue
        assert n + cue.shape[1] + a.steps <= d.model.config.max_position_embeddings
        torch.cuda.reset_peak_memory_stats()
        x = tokens[:n][None, :]
        trials = first_token(d, x, cue, w, r, fw, fr, a)
        out = {}
        order = ["raw", "frame", "merge", "fold"]
        random.Random(a.seed + n + 1).shuffle(order)
        for kind in order:
            gc.collect()
            torch.cuda.empty_cache()
            out[kind] = graph_trial(d, x, cue, w, r, fw, fr, a, kind)
        wo = 0
        for layer in d.body.layers:
            for mod in (layer.self_attn.v_proj, layer.self_attn.o_proj):
                wo += mod.weight.numel() + mod.out_features
        emit(
            rel,
            dict(
                args=vars(a),
                device=torch.cuda.get_device_name(),
                torch=torch.__version__,
                n=n,
                writer=w,
                reader=r,
                cue=cue.shape[1],
                switch=trials,
                decode=out,
                prefix_unchanged=True,
                cache_bytes=d.n * d.h * d.d * 4 * n,
                map_bytes=sum(z.numel() * z.element_size() for z in [fr.mat, fr.bias, fr.inv]),
                dense_compiled_bytes=wo * 2,
                peak=torch.cuda.max_memory_allocated(),
            ),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 4096, 8192, 16384])
    p.add_argument("--warm", type=int, default=2)
    p.add_argument("--reps", type=int, default=11)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--seed", type=int, default=459)
    p.add_argument("--tag", default="time")
    p.add_argument("--chunk", type=int, default=4096)
    run(p.parse_args())
