"""Offline invariant checks on the compact study records. No model dependencies."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from analysis.records import (
    AUX,
    BASIC,
    EVIDENCE,
    LENGTHS,
    LIMITS,
    METHODS,
    MODELS,
    ROOT,
    TASKS,
    N,
    Study,
    aux,
    load_table,
    lookup_rows,
    paired_roles,
    read,
    roles,
)
from src.spectral import audit


def checksums(root):
    expected = {f"{m}/{s}" for m in MODELS for s in ("main.parquet", "studies.json.gz")}
    expected |= {f"q7/long-{tag}.parquet" for tag in ("sql", "sql2", "base")}
    done = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert name in expected and name not in done
        with (root / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == digest, name
        done.add(name)
    assert done == expected


def traces(table):
    n = table["n"].to_numpy()
    assert np.all(n >= 1)
    for metric in ["kl", "tv", "flip"]:
        a = table[metric + "_trace"].combine_chunks()
        offsets = a.offsets.to_numpy()
        v = a.values.to_numpy().astype(float)
        assert np.array_equal(np.diff(offsets), n)
        assert np.isfinite(v).all() and (v >= 0).all()
        if metric == "flip":
            assert np.isin(v, [0, 1]).all()
            assert np.array_equal(np.maximum.reduceat(v, offsets[:-1]), table["any_flip"].to_numpy())
        else:
            assert np.allclose(
                np.add.reduceat(v, offsets[:-1]),
                table[metric + "_sum"].to_numpy(),
                rtol=1e-12,
                atol=1e-11,
            )
        if metric == "kl":
            kl = v
        if metric == "tv":
            assert (v <= 1.000001).all()
            # Account for FP32 roundoff when the distributions nearly agree.
            assert (2 * v * v <= kl + 1e-5).all()
        assert np.array_equal(v[offsets[:-1]], table["first_" + metric].to_numpy())
        assert np.allclose(
            np.add.reduceat(v, offsets[:-1]) / n, table[metric].to_numpy(), rtol=1e-12, atol=1e-11
        )
    return int(n.sum())


def index(model, tag, root):
    pool = read(ROOT / "configs/common.json")
    table = load_table(model, tag, root)
    meta = aux(model, root)[tag]
    tasks = TASKS if tag == "main" else ["sql"]
    order = METHODS if tag == "main" else BASIC if tag != "long-base" else ("native",)
    assert table.num_rows == len(tasks) * len(order) * N
    count = traces(table)
    for t, task in enumerate(tasks):
        rows = table.slice(t * len(order) * N, len(order) * N)
        manifest = meta[task]
        args = manifest["args"]
        assert (
            args["model"] == model
            and args["tag"] == tag
            and args["count"] == N
            and args["split"] == "common"
        )
        assert args["seed"] == pool["seed"] and args["limit"] == pool["limit"] and args["offset"] == 0
        assert set(args["methods"]) == set(order)
        assert args["check"] or tag == "long-base"
        if model == "sm17":
            assert len(manifest["parts"]) == 3 and args["lock_probes"] and args["exported"]
        bound = LIMITS[task] if tag == "main" else 256
        assert manifest["generation"] == bound
        reader = roles(model)[t] if tag == "main" else tag[5:]
        writers = [s for s in roles(model) if s != reader] if tag != "long-base" else ["rag"]
        assert manifest["reader"] == reader and manifest["writers"] == writers

        def col(k):
            return rows[k].to_numpy().reshape(N, -1)

        for k, values in [
            ("index", np.arange(N)),
            ("uid", [x[0] for x in pool["tasks"][task]]),
            ("sha", [x[1] for x in pool["tasks"][task]]),
            ("task", [task] * N),
            ("reader", [reader] * N),
            ("writer", [writers[j % len(writers)] for j in range(N)]),
        ]:
            assert np.all(col(k) == np.array(values)[:, None]), (model, task, k)
        assert np.all(col("method") == order)
        for k in ["tokens", "cluster", "n"]:
            assert np.all(col(k) == col(k)[:, :1])
        tokens = col("tokens")
        assert np.all((tokens >= 64) & (tokens <= 3072))
        n = col("n")
        steps = col("steps")
        assert (n == np.minimum(steps[:, :1], args["probes"])).all()
        if tag == "main":
            assert (n == steps[:, :1]).all() and all(
                rows[k].null_count == len(rows)
                for k in ["short_score", "short_same", "short_steps", "short_eos", "short_valid"]
            )
        else:
            assert (col("short_steps") == np.minimum(96, steps)).all()
            assert (col("short_eos") == (col("eos") & (steps <= 96))).all()
            for k in ["score", "valid"]:
                assert np.all((steps > 96) | (col(k) == col("short_" + k)))
        assert ((steps >= 1) & (steps <= bound)).all()
        assert (col("eos") | (steps == bound)).all()
        same = col("same").astype(bool)
        assert same[:, 0].all() and np.isin(col("same"), [0, 1]).all()
        for k in ["kl", "tv", "flip"]:
            assert (col(k)[:, 0] == 0).all()
        for k in ["score", "steps", "eos", "text_hash"]:
            assert np.all((col(k) == col(k)[:, :1]) | ~same), (model, task, k)
        assert ((0 <= col("score")) & (col("score") <= 1)).all()
        if task == "qa":
            assert np.isin(col("em"), [0, 1]).all() and (col("em") <= col("score")).all()
        else:
            assert np.isin(col("valid"), [0, 1]).all() and (col("score") <= col("valid")).all()
        if task == "tool":
            assert (col("name") <= col("valid")).all() and (col("score") <= col("name")).all()
    print(model, tag, table.num_rows, "output records,", count, "paired predictions", flush=True)


def provenance(m, root):
    meta = aux(m, root)
    assert meta["calibration"]["shape"] == [72, 512]
    assert meta["calibration"]["hf_hidden_max"] == 0 and meta["calibration"]["hf_logit_max"] == 0
    assert meta["calibration"]["impl_split_kl"] < 0.02
    assert meta["chat-calibration"]["args"]["per_task"] == 64
    parity = meta["parity"]
    assert parity["prefix_unchanged"] and parity["one_allocation"]
    assert set(parity["adapters"]) == set(roles(m))
    assert all(x["prefix_equal"] and x["peft"]["kl"] < 0.005 for x in parity["adapters"].values())
    assert len(parity["virtual"]) == 4
    assert [x["name"] for x in meta["frames"]] == roles(m)
    for x in meta["frames"]:
        assert x["max_op"] <= 0.650001 and x["tail"] < 1e-6
        assert x["condition"] <= (1 + 0.65) / (1 - 0.65) + 1.0e-4
        assert len(x["digest"]) == 64
    if m != "q7":
        assert set(meta["train"]) == set(roles(m))
        for sub in meta["train"].values():
            assert len(sub["loss"]) == len(sub["tokens"]) == 128 and min(sub["tokens"]) > 0
            assert np.isfinite(sub["loss"]).all() and len(sub["examples"]) == 1024
            assert len(sub["sha256"]) == 64 and sub["parameters"] > 0
    z = meta["width"]
    assert z["n"] == 4096 and z["experts"] == ["base", *roles(m)]
    assert z["ranks"] == [16 if m in ("q4", "q7") else 8] * len(roles(m))
    assert len(z["records"]) == z["layers"] * z["heads"]
    assert meta["frames"][0]["shape"] == [z["layers"], z["heads"], z["d"], z["d"]]
    for i, r in enumerate(z["records"]):
        assert i == r["layer"] * z["heads"] + r["head"] and r["base_min"] > 0
        previous = r["raw"]
        for k in z["extra"]:
            free, anchor = (r[t][str(k)] for t in ["free", "anchored"])
            assert 0 <= free <= anchor + 1e-7 and anchor <= previous + 1e-7
            previous = anchor


def studies(m, root):
    data = aux(m, root)
    common = read(ROOT / "configs/common.json")["tasks"]
    for t, task in enumerate(TASKS):
        names = roles(m)
        reader = names[t]
        writers = [n for n in names if n != reader]
        merged = {}
        for tag in ["ordered", "intervene"]:
            sub = data[tag][task]
            assert sub["args"]["probes"] == 16 and sub["args"]["count"] == 128
            assert len(sub["rows"]) == 128
            for i, row in enumerate(sorted(sub["rows"], key=lambda x: x["index"])):
                assert row["uid"] == common[task][i][0] and row["index"] == i
                assert row["reader"] == reader and row["writer"] == writers[i % len(writers)]
                assert 1 <= row["steps"] <= 16 and set(row["scores"]) == set(sub["methods"])
                assert row["scores"]["native"] == [0.0, 0.0, 0.0]
                for name, values in row["scores"].items():
                    assert np.isfinite(values).all()
                    if (i, name) in merged:
                        np.testing.assert_allclose(merged[i, name], values, atol=2e-6)
                    merged[i, name] = values
    assert len(data["pairfit"]["edges"]) == 3 * (len(roles(m)) - 1)
    for task, nt in [("coqa", 8), ("bfcl", 4)]:
        for kind, idx in [("audited-dialogue", 0), ("audited-alternate", 2)]:
            cases = []
            item = data[kind][task]
            assert item["meta"]["one_allocation"] and item["meta"]["prefix_unchanged"]
            for batch in item["batches"]:
                schedule = batch["roles"]
                assert schedule[idx] == batch["owner"]
                for row in batch["rows"]:
                    cases.append(row["uid"])
                    assert len(row["turns"]) == nt
                    for t, step in enumerate(row["turns"], 1):
                        assert step["step"] == t and step["reader"] == schedule[t % 3]
                        assert 1 <= step["probes"] <= 16
                        a = step["attention"]
                        assert 0 <= a["foreign"] <= 1.000001 and 0 <= a["initial"] <= 1.000001
                        assert all(x >= 0 and np.isfinite(x) for x in a.values())
                        if t == 1:
                            assert step["metrics"]["frame"] == step["metrics"]["clean"]
            assert len(cases) == len(set(cases)) == 96
        pairs = list(paired_roles(m, task, root))
        assert len(pairs) == (480 if task == "coqa" else 192)
        for a, b in pairs:
            x, y = a["attention"], b["attention"]
            assert abs(x["foreign"] - y["foreign"] - x["initial"]) < 2e-6
    assert data["lookup"]["meta"]["prefix_unchanged"]
    examples = list(lookup_rows(m, root))
    assert len(examples) == len({z["id"] for z in examples}) == 256
    assert not set(u for u, _ in common["qa"]).intersection(z["id"] for z in examples)
    for z in examples:
        assert len(set(z["supports"])) == 2
        for v in z["methods"].values():
            assert 0 <= z["first"] <= 10 and 0 <= v["second"] <= 10
            assert v["found"] == len(set(z["supports"]) & {z["first"], v["second"]})
            assert v["valid_pair"] == bool(z["first"] and v["second"] and z["first"] != v["second"])
    docs = data["document"]
    assert len(docs) == len({x["document"] for x in docs}) == 64
    for j, x in enumerate(docs):
        assert x["unchanged"] and j // 32 == x["length_bin"] == int(x["tokens"] >= 8192)
        assert 4096 <= x["tokens"] < 16384 and x["question"] > 0
        assert x["methods"]["native"]["same"] and x["methods"]["native"]["kl"] == 0
        assert set(x["methods"]) == set(BASIC)
    timing = data["time"]
    assert set(map(int, timing)) == set(LENGTHS)
    for k, r in timing.items():
        assert r["n"] == int(k) and r["prefix_unchanged"]
        assert r["args"]["steps"] == 16 and len(r["switch"]) == 11 and r["args"]["warm"] == 2
        assert set(r["decode"]) == {"raw", "frame", "merge", "fold"}
        assert all(len(z) == 11 and min(z) > 0 for z in r["decode"].values())
        assert all(len(x) == 7 and min(x.values()) > 0 for x in r["switch"])
        L, h, d, _ = data["frames"][0]["shape"]
        assert r["cache_bytes"] == L * h * d * int(k) * 4 and r["map_bytes"] == 4 * L * h * d * (
            2 * d + 1
        )


def verify(root=EVIDENCE):
    if not __debug__:
        raise RuntimeError("Run verification without Python optimization")
    checksums(root)
    for m in MODELS:
        index(m, "main", root)
        provenance(m, root)
        if m in AUX:
            studies(m, root)
    for name in ["long-sql", "long-sql2", "long-base"]:
        index("q7", name, root)
    assert list(x["id"] for x in lookup_rows("q05", root)) == list(
        x["id"] for x in lookup_rows("q7", root)
    )
    assert [[x["uid"], x["document"]] for x in aux("q05", root)["document"]] == [
        [x["uid"], x["document"]] for x in aux("q7", root)["document"]
    ]
    s = Study(root)
    assert s("kl").shape == (4, 3, 512, 10)
    assert len({(task, uid) for task, ids in zip(TASKS, s.ids, strict=True) for uid in ids}) == 1536
    assert all(audit(transverse=flag)["timeline"][-1]["disjoint"] == 96 for flag in [False, True])
    print("Verified all hashes, fixed assignments, aggregates, paired studies and spectral examples.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=EVIDENCE)
    verify(p.parse_args().root)
