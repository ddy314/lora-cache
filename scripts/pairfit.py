"""Ordered-pair controls with the same input texts and cuts as value frames.

Direct maps operate on the writer's cache at a switch. No invertibility is
needed for deployment, so dense controls have neither a rank cap nor a norm cap.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from scripts.chatfit import observations
from src.corpus import stream
from src.decoder import Decoder, rotate
from src.frames import fit
from src.readout import add_moments, normalise, rows
from src.records import emit
from src.tasks import experts, pairs


def calibration(d, kind):
    if kind == "packed":
        data = stream(d.tok, 72, 512)[:64].to(d.device)
        for j, x in enumerate(data.split(4)):
            pos = torch.arange(32 + j % 4, 512, 4, device=d.device)
            cut = pos - (torch.arange(len(pos), device=d.device) * 13 + 7 * j) % 32
            yield x, pos, cut, None
    else:
        data = json.loads(Path(f"tmp/chat/{d.name}/continuations.json").read_text())
        cue = len(d.tok.encode("<|im_start|>assistant\n", add_special_tokens=False))
        for j in range(0, len(data), 4):
            text = data[j : j + 4]
            b, p = len(text), max(map(len, text))
            ids = torch.zeros((b, p), dtype=torch.long)
            for i, x in enumerate(text):
                ids[i, : len(x)] = torch.tensor(x)
            ids = ids.to(d.device)
            cut = torch.tensor([len(z) - 24 - cue for z in text], device=d.device)
            pos = cut[:, None] + torch.arange(cue + 24 - 1, device=d.device)
            valid = (ids.gather(1, pos) == d.tok.eos_token_id).int().cumsum(1) == 0
            yield ids, pos, cut, valid


def capture(d, name, x, pos):
    qs = []

    def cb(i, q):
        if pos.ndim == 1:
            qs.append(q.index_select(2, pos))
        else:
            qs.append(q.gather(2, pos[:, None, :, None].expand(-1, q.shape[1], -1, q.shape[-1])))

    return d.forward(x, name, save_query=cb)[1], qs


def collect(d, kind, edges, path):
    start = time.monotonic()
    tables = {key: ({}, {}) for key in edges}
    for j, (x, pos, cut, valid) in enumerate(calibration(d, kind)):
        b, t = x.shape
        needed = {s for edge in edges for s in edge}
        data = {n: capture(d, n, x, pos) for n in experts(d.name) if n in needed}
        c, s = [a.float() for a in d.positions(t)]
        if valid is not None:
            mask = (torch.arange(t, device=x.device) < cut[:, None])[:, None, :, None]
        else:
            mask = torch.ones((b, 1, t, 1), dtype=torch.bool, device=x.device)
        weights = mask.transpose(0, 1).flatten(1, 2).expand(2, d.h, -1, -1).float()
        for i in range(d.n):

            def unrotate(values):
                src = values[i].float()
                src[0] = rotate(src[0], c, -s)
                return (src * mask).transpose(1, 2).flatten(2, 3)

            tok = {n: unrotate(k) for n, (k, _) in data.items()}
            for (w, r), (read, token) in tables.items():
                q = data[r][1][i]
                own, other = data[r][0][i], data[w][0][i]
                obs = (
                    rows(q, own, other, pos, cut, False)
                    if valid is None
                    else observations(q, own, other, pos, cut, valid, False)
                )
                add_moments(read, i, *obs)
                add_moments(token, i, tok[w], tok[r], weights)
        del data
        if j % 4 == 0:
            print(kind, j, round(time.monotonic() - start, 1), torch.cuda.max_memory_allocated())
    for (w, r), objects in tables.items():
        for z, label in zip(objects, ["read", "tok"]):
            save_file(normalise(z, d.n), str(path / f"{w}_{r}_{label}_{kind}.safetensors"))
    return time.monotonic() - start


def combine(path, w, r, label):
    data = [load_file(str(path / f"{w}_{r}_{label}_{k}.safetensors")) for k in ("packed", "chat")]
    return {k: (data[0][k] + data[1][k]) * 0.5 for k in data[0]}


@torch.inference_mode()
def main(a):
    names = experts(a.model)
    edges = []
    for task in ["sql", "qa", "tool"]:
        r, ws = pairs(a.model, task)
        edges.extend((w, r) for w in ws)
    report_name = "pairfit"
    if a.return_legs:
        if a.model != "q7":
            raise ValueError("All three directions are already available on the small bank")
        edges = [(w, "call") for w in ("rag", "tool")]
        report_name = "return-legs"
    path = Path("tmp/pairs") / a.model
    path.mkdir(parents=True, exist_ok=True)
    d = Decoder(a.model, names)
    existing = Path("results") / a.model / (report_name + ".json")
    report = {}
    if existing.exists():
        prev = json.loads(existing.read_text())
        assert prev["edges"] == [list(x) for x in edges]
        report = prev["seconds"]
    for kind in ["packed", "chat"]:
        if not all((path / f"{w}_{r}_tok_{kind}.safetensors").exists() for w, r in edges):
            report[kind] = collect(d, kind, edges, path)
        torch.cuda.empty_cache()
    for w, r in edges:
        z = {}
        for tag, loss, k, radius in [
            ("pair8", "read", 8, 0.65),
            ("pairD", "read", 256, None),
            ("ridgeKV", "tok", 256, None),
        ]:
            mom = combine(path, w, r, loss)
            mat, bias, _ = fit(mom, k, 0.05, radius)
            z[tag + "_mat"] = mat
            z[tag + "_bias"] = bias
        save_file(z, str(path / f"{w}_{r}.safetensors"))
        print(w, r, "done", flush=True)
    emit(f"{a.model}/{report_name}.json", dict(edges=edges, seconds=report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--return-legs", action="store_true")
    main(p.parse_args())
