"""Freeze compact measurements. No benchmark text or adapter weights are copied."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from analysis.records import (
    AUX,
    BASIC,
    CEILING,
    EVIDENCE,
    LIMITS,
    METHODS,
    MODELS,
    ROOT,
    TASKS,
    N,
    read,
    roles,
)
from src.records import publish

# Greedy outputs and per-step teacher-forced errors live in the same row.
# Metrics inherit float32 traces, with float64 used for reductions.
TYPES = {
    "task": pa.string(),
    "index": pa.int16(),
    "uid": pa.string(),
    "sha": pa.string(),
    "cluster": pa.string(),
    "writer": pa.string(),
    "reader": pa.string(),
    "tokens": pa.int16(),
    "method": pa.string(),
    "text_hash": pa.binary(32),
    "steps": pa.int16(),
    "eos": pa.bool_(),
    "same": pa.int8(),
    "score": pa.float64(),
    "valid": pa.int8(),
    "em": pa.int8(),
    "name": pa.int8(),
    "n": pa.int16(),
    "kl": pa.float64(),
    "tv": pa.float64(),
    "flip": pa.float64(),
    "kl_sum": pa.float64(),
    "tv_sum": pa.float64(),
    "first_kl": pa.float32(),
    "first_tv": pa.float32(),
    "first_flip": pa.int8(),
    "any_flip": pa.int8(),
    "kl_trace": pa.list_(pa.float32()),
    "tv_trace": pa.list_(pa.float32()),
    "flip_trace": pa.list_(pa.int8()),
    "short_score": pa.int8(),
    "short_valid": pa.int8(),
    "short_same": pa.int8(),
    "short_eos": pa.bool_(),
    "short_steps": pa.int16(),
}


def one(task, row, method):
    r = row["methods"][method]
    base = {k: row[k] for k in ("uid", "sha", "index", "cluster", "reader", "writer", "tokens")}
    path = np.asarray(r["trace"], dtype=np.float64)
    assert np.isfinite(path).all() and (path[:, 0] >= 0).all()
    assert np.array_equal(path.astype(np.float32), path)
    kl, tv, flip = path.T
    assert ((tv >= 0) & (tv <= 1.000001)).all() and np.isin(flip, [0, 1]).all()
    short = {"short_" + k: v for k, v in r.get("short", {}).items()}
    assert all(k in TYPES for k in short)
    return dict(
        task=task,
        **base,
        method=method,
        n=len(kl),
        **{k: r[k] for k in ("score", "steps", "eos", "same", "valid", "name", "em") if k in r},
        text_hash=hashlib.sha256((row["sha"] + "\n" + r["text"]).encode()).digest(),
        kl=kl.mean(),
        tv=tv.mean(),
        flip=flip.mean(),
        kl_sum=kl.sum(),
        tv_sum=tv.sum(),
        first_kl=kl[0],
        first_tv=tv[0],
        first_flip=int(flip[0]),
        any_flip=int(flip.max()),
        kl_trace=kl.tolist(),
        tv_trace=tv.tolist(),
        flip_trace=flip.astype(int).tolist(),
        **short,
    )


def generation(root, target, model, tag="main"):
    pool = read(ROOT / "configs/common.json")
    manifests = {}
    records = []
    for task in TASKS if tag in ("main", "ceiling") else ("sql",):
        path = root / tag / task
        meta = read(path / "manifest.json")
        manifests[task] = meta
        args = meta["args"]
        assert args["model"] == model and args["tag"] == tag and args["split"] == "common"
        assert args["seed"] == pool["seed"] and args["count"] == N
        if tag in ("main", "ceiling"):
            assert (
                meta["generation"] == LIMITS[task] and args["check"] and args["probes"] >= LIMITS[task]
            )
            order = METHODS if tag == "main" else CEILING
            assert meta["reader"] == roles(model)[TASKS.index(task)]
        else:
            assert meta["generation"] == 256 and args["cut"] == 96
            order = ("native",) if tag == "long-base" else BASIC
            assert meta["reader"] == tag[5:]
        assert set(args["methods"]) == set(order)
        writers = meta["writers"]
        if tag != "long-base":
            assert writers == [w for w in roles(model) if w != meta["reader"]]
        assert len(list(path.glob("[0-9]*.json"))) == meta["groups"]
        rows = []
        for n in range(meta["groups"]):
            batch = read(path / f"{n:04d}.json")
            assert batch["fingerprint"] == meta["fingerprint"]
            rows.extend(batch["rows"])
        assert len(rows) == N
        for i, r in enumerate(sorted(rows, key=lambda r: r["index"])):
            assert r["index"] == i and [r["uid"], r["sha"]] == pool["tasks"][task][i]
            assert set(r["methods"]) == set(order)
            assert r["reader"] == meta["reader"] and r["writer"] == writers[i % len(writers)]
            n = min(args["probes"], r["methods"]["native"]["steps"])
            for m in order:
                z = one(task, r, m)
                assert z["n"] == n
                records.append(z)
    table = pa.Table.from_pylist(records, schema=pa.schema(TYPES))
    out = io.BytesIO()
    pq.write_table(
        table,
        out,
        compression="zstd",
        compression_level=9,
        row_group_size=N * len(order),
        use_dictionary=["task", "uid", "sha", "cluster", "reader", "writer", "method", "text_hash"],
    )
    publish(target / (tag + ".parquet"), out.getvalue())
    print(model, tag, len(records), "rows", sum(z["n"] for z in records), "prediction sites", flush=True)
    return manifests


def batches(folder):
    files = sorted(folder.glob("[0-9]*.json"))
    meta = read(folder / "manifest.json")
    assert len(files) == meta.get("groups", len(files))
    assert meta["prefix_unchanged"]
    result = [read(f) for f in files]
    assert sum(len(z["rows"]) for z in result) == meta["args"]["count"]
    return dict(meta=meta, batches=result)


def pack(model, source, target, primary_only=False, *, seed_study=None):
    path = source / model
    folder = target / model
    meta = {"main": generation(path, folder, model)}
    if not primary_only:
        for tag in ["parity", "calibration", "chat-calibration", "frames", "width"]:
            meta[tag] = read(path / (tag + ".json"))
        if (path / "calibration-other.json").is_file():
            meta["calibration-other"] = read(path / "calibration-other.json")
        if model != "q7":
            meta["train"] = {s: read(path / "train" / (s + ".json")) for s in roles(model)}
        meta["diagnostics"] = {p.stem: read(p) for p in sorted((path / "diagnostics").glob("*.json"))}
        if model in AUX:
            for tag in ["audited-dialogue", "audited-alternate"]:
                meta[tag] = {t: batches(path / tag / t) for t in ("coqa", "bfcl")}
        if seed_study is not None:
            assert model == "q05"
            assert all(u["args"]["seed"] == seed_study for u in meta["train"].values())
        elif model in AUX:
            if model == "q05":
                meta["ceiling"] = generation(path, folder, model, "ceiling")
                meta["compiled64"] = read(path / "compiled64.json")
            for key in ("compiled", "compression"):
                meta[key] = read(path / (key + ".json"))
            meta["devread"] = read(path / "devread.json")
            meta["pairfit"] = read(path / "pairfit.json")
            for tag in ["intervene", "ordered"] + (["limited", "capacity"] if model == "q05" else []):
                meta[tag] = {t: read(path / tag / (t + ".json")) for t in TASKS}
            meta["rewrite"] = {}
            for tag in ["audited-dialogue", "audited-alternate"]:
                meta["rewrite"][tag] = {}
                for task in ["coqa", "bfcl"]:
                    src = path / "rewrite" / tag / task
                    info = read(src / "manifest.json")
                    files = sorted(src.glob("[0-9]*.json"))
                    assert len(files) == info["groups"]
                    batches_out = [read(f) for f in files]
                    assert sum(len(z["rows"]) for z in batches_out) == info["count"] == 96
                    meta["rewrite"][tag][task] = dict(meta=info, batches=batches_out)
            if model == "q05":
                meta["history"] = {}
                for task in ("coqa", "bfcl"):
                    folder_in = path / "history" / task
                    info = read(folder_in / "manifest.json")
                    parts = [read(q) for q in sorted(folder_in.glob("[0-9]*.json"))]
                    assert len(parts) == info["groups"]
                    meta["history"][task] = dict(meta=info, batches=parts)
            for key in ("lookup", "feedback") if model == "q05" else ("lookup",):
                meta[key] = batches(path / key)
            meta["time"] = {p.stem: read(p) for p in sorted((path / "time").glob("*.json"))}
            meta["document"] = [read(p) for p in sorted((path / "document").glob("[01]-*.json"))]
            assert len(meta["document"]) == 64
        if model == "q7":
            meta["return-legs"] = read(path / "return-legs.json")
            meta["peft-time"] = read(path / "peft-time.json")
            for key in ("peft-documents",):
                meta[key] = [read(f) for f in sorted((path / key).glob("[0-9]*.json"))]
                assert len(meta[key]) == 64
            for tag in ("long-sql", "long-sql2", "long-base"):
                meta[tag] = generation(path, folder, model, tag)
    payload = json.dumps(meta, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()
    assert all(t not in payload for t in (b'"prompt":', b'"text":', b'"answer":', b'"question_text":'))
    eof = io.BytesIO()
    with gzip.GzipFile(fileobj=eof, mode="wb", compresslevel=9, mtime=0) as gz:
        gz.write(payload)
    publish(folder / "studies.json.gz", eof.getvalue())


def write_manifest(root):
    parts = []
    for folder in MODELS:
        for path in sorted((root / folder).glob("*")):
            sha = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
            parts.append(f"{sha}  {path.relative_to(root)}\n")
    publish(root / "SHA256SUMS", "".join(parts).encode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--source", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=EVIDENCE)
    ap.add_argument(
        "--primary-only", action="store_true", help="Use a separate output directory for incomplete runs"
    )
    ap.add_argument("--seed-study", type=int, choices=(2203, 3203, 4203))
    a = ap.parse_args()
    if a.seed_study is not None and (a.models != ["q05"] or a.primary_only):
        ap.error("--seed-study requires --models q05 and the paired dialogues")
    if (a.primary_only or a.seed_study is not None) and a.out.resolve() == EVIDENCE:
        ap.error("Select --out for an incomplete run")
    for name in a.models:
        pack(name, a.source, a.out, a.primary_only, seed_study=a.seed_study)
    write_manifest(a.out)
