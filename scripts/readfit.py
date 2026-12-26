"""Build readout statistics separately for each expert versus the frozen base."""

import argparse
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from src.corpus import stream
from src.decoder import Decoder
from src.readout import add_moments, normalise, rows
from src.records import emit


@torch.inference_mode()
def main(a):
    dec = Decoder(a.model, a.experts)
    ids = stream(dec.tok, a.total, a.length)[: a.count].to(dec.device)
    path = Path("tmp/read") / a.model
    path.mkdir(exist_ok=True, parents=True)
    for name in a.experts:
        start = time.monotonic()
        moments = [{}, {}]
        token = {}
        for j, batch in enumerate(ids.split(a.batch)):
            pos = torch.arange(32 + j % a.stride, a.length, a.stride, device=ids.device)
            # A query at the seam, or inside a short resident suffix.
            gap = (torch.arange(len(pos), device=ids.device) * 13 + 7 * j) % 32
            cut = pos - gap

            def run(expert):
                queries = []

                def capture(i, q):
                    queries.append(q.index_select(2, pos))

                _, kv = dec.forward(batch, expert, save_query=capture)
                return kv, queries

            k0, q0 = run("base")
            k1, q1 = run(name)
            for i in range(dec.n):
                if a.save_token:
                    x, y = (k[i].transpose(1, 2).flatten(2, 3) for k in (k0, k1))
                    add_moments(token, i, x, y, torch.ones_like(x[..., :1]))
                add_moments(moments[0], i, *rows(q1[i], k1[i], k0[i], pos, cut, False))
                add_moments(moments[1], i, *rows(q0[i], k0[i], k1[i], pos, cut, True))
            del k0, k1, q0, q1
            if j % 4 == 0:
                print(
                    name,
                    j,
                    round(time.monotonic() - start, 1),
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
        if a.save_token:
            out = Path("tmp/mom") / a.model
            out.mkdir(parents=True, exist_ok=True)
            save_file(normalise(token, dec.n), str(out / f"base_{name}.safetensors"))
            del token
        for label, m in [
            ("forward", moments[0]),
            ("reverse", moments[1]),
            ("both", {k: v + moments[1][k] for k, v in moments[0].items()}),
        ]:
            data = normalise(m, dec.n)
            save_file(data, str(path / f"{label}_{name}.safetensors"))
        report = dict(
            expert=name,
            count=a.count,
            length=a.length,
            stride=a.stride,
            batch=a.batch,
            seconds=time.monotonic() - start,
            peak=torch.cuda.max_memory_allocated(),
        )
        print("done", report, flush=True)
        emit(f"{a.model}/diagnostics/read_{name}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("experts", nargs="+")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--total", type=int, default=72)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--save-token", action="store_true")
    main(p.parse_args())
