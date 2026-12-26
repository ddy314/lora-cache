"""Offline invariant checks on the compact study records. No model dependencies."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.compute as pc

from analysis.records import (
    AUX,
    BASIC,
    CEILING,
    EVIDENCE,
    LAYOUTS,
    LENGTHS,
    LIMITS,
    METHODS,
    MODELS,
    REWRITES,
    ROOT,
    TASKS,
    N,
    Study,
    aux,
    load_table,
    lookup_rows,
    paired_histories,
    paired_roles,
    read,
    rewrite_rows,
    roles,
)
from src.spectral import audit, output_zero, parity_audit


def checksums(root):
    expected = {f"{m}/{s}" for m in MODELS for s in ("main.parquet", "studies.json.gz")}
    expected |= {f"q7/long-{tag}.parquet" for tag in ("sql", "sql2", "base")}
    expected.add("q05/ceiling.parquet")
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
    full = tag in ("main", "ceiling")
    tasks = TASKS if full else ["sql"]
    if full:
        order = METHODS if tag == "main" else CEILING
    else:
        order = BASIC if tag != "long-base" else ("native",)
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
        if tag == "ceiling":
            assert args["exported"] and model in AUX
        bound = LIMITS[task] if full else 256
        assert manifest["generation"] == bound
        reader = roles(model)[t] if full else tag[5:]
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
        if full:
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


def redone(model, root=EVIDENCE):
    """Verify the four shared arms before comparing smaller maps in their own run."""
    original = load_table(model, "main", root)
    fresh = load_table(model, "ceiling", root)
    assert original.num_rows == fresh.num_rows == N * len(TASKS) * len(METHODS)
    checks = ("native", "raw", "frame", "self")
    for k in checks:
        previous = original.filter(pc.equal(original["method"], k))
        current = fresh.filter(pc.equal(fresh["method"], k))
        assert current.num_rows == N * len(TASKS)
        for key in (
            "uid",
            "sha",
            "writer",
            "reader",
            "tokens",
            "task",
            "cluster",
            "steps",
            "eos",
            "same",
            "score",
            "text_hash",
        ):
            assert current[key].equals(previous[key]), (model, k, key)
    for task in TASKS:
        meta = aux(model, root)
        a, b = [meta[tag][task]["args"] for tag in ("main", "ceiling")]
        assert all(a[k] == b[k] for k in ("cue", "probes", "max_batch", "limit", "token_budget", "seed"))
    print(model, "repeated replay, raw, frame and self generations matched.", flush=True)


def provenance(m, root):
    meta = aux(m, root)
    assert meta["calibration"]["shape"] == [72, 512]
    assert meta["calibration"]["hf_hidden_max"] == 0 and meta["calibration"]["hf_logit_max"] == 0
    assert meta["calibration"]["impl_split_kl"] < 0.02
    if "calibration-other" in meta:
        check = meta["calibration-other"]
        assert check["device"] != meta["calibration"]["device"]
        for field in ("model", "shape", "token_sha256"):
            assert check[field] == meta["calibration"][field]
        assert check["hf_hidden_max"] == check["hf_logit_max"] == 0
        assert 0 <= check["impl_split_kl"] < 0.02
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
    layers, heads, _, dim = LAYOUTS[m]
    assert (z["layers"], z["heads"], z["d"]) == (layers, heads, dim)
    assert len(z["records"]) == z["layers"] * z["heads"]
    assert meta["frames"][0]["shape"] == [z["layers"], z["heads"], z["d"], z["d"]]
    for i, r in enumerate(z["records"]):
        assert i == r["layer"] * z["heads"] + r["head"] and r["base_min"] > 0
        previous = r["raw"]
        for k in z["extra"]:
            free, anchor = (r[t][str(k)] for t in ["free", "anchored"])
            assert 0 <= free <= anchor + 1e-7 and anchor <= previous + 1e-7
            previous = anchor


def studies(m, root, *, capacity=True):
    data = aux(m, root)
    common = read(ROOT / "configs/common.json")["tasks"]
    for t, task in enumerate(TASKS):
        names = roles(m)
        reader = names[t]
        writers = [n for n in names if n != reader]
        merged = {}
        checks = ["ordered", "intervene"]
        if m == "q05":
            checks.append("limited")
        if capacity and m == "q05":
            checks.append("capacity")
        for tag in checks:
            sub = data[tag][task]
            if tag == "capacity":
                assert sub["methods"] == ["native", "raw", "frame", "pair8", "free8", "pair16", "free16"]
                old = data["ordered"][task]["args"]
                assert all(
                    sub["args"][k] == old[k] for k in ("max_batch", "group", "token_budget", "tasks")
                )
                assert sub["args"]["capacity"] and not sub["args"]["ordered"]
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
        history = list(rewrite_rows(m, task, root))
        assert len(history) == nt * 96 * 2
        for z in history:
            values = z["metrics"]
            if z["step"] == 1:
                assert not z["returning"]
                assert values["chain8"] == values["archive8"]
                assert values["chainD"] == values["archiveD"]
            vals = np.array(list(values.values()))
            assert vals.shape == (len(REWRITES), 3) and np.isfinite(vals).all()
            assert (vals >= -1e-6).all() and (vals[:, 1:] <= 1.000001).all()
            if z["returning"]:
                assert set(z["drift"]) == set(REWRITES[:-1])
                assert all(z["drift"][k] == 0 for k in ("raw", "archive8", "archiveD"))
                assert all(np.isfinite(x) and x >= 0 for x in z["drift"].values())
        pairs = list(paired_roles(m, task, root))
        assert len(pairs) == (480 if task == "coqa" else 192)
        for a, b in pairs:
            x, y = a["attention"], b["attention"]
            assert abs(x["foreign"] - y["foreign"] - x["initial"]) < 2e-6
    if m == "q7":
        assert data["return-legs"]["edges"] == [["rag", "call"], ["tool", "call"]]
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
    check_allocation(m, data)
    check_compilation(m, data)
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


def check_allocation(m, data):
    """Exhaust the finite rank menus without using the fitter or its dynamic program."""
    assert m in AUX
    layers, heads, groups, _ = LAYOUTS[m]
    original = data["width"]["ranks"][0]
    z = data["compression"]
    assert z["backbone"] == m and z["rank"] == original and z["groups"] == groups
    assert z["ceilings"] == [32, 64, 128] and set(z["experts"]) == set(roles(m))
    grid = np.indices((9,) * heads).reshape(heads, -1).T
    files = {item["name"]: item["digest"] for item in data["frames"]}
    short = data.get("compiled64")
    full = data["compiled"]
    for name, x in z["experts"].items():
        assert x["reference"] == files[name]
        menu = np.array(x["menu"])
        assert menu.shape == (layers, heads, 9) and np.isfinite(menu).all()
        assert (menu >= 0).all() and (menu[..., 0] == 0).all()
        for ceiling in z["ceilings"]:
            slots = min((ceiling - original) // groups, ceiling - original)
            possible = grid[grid.sum(-1) <= slots]
            best = menu[:, np.arange(heads), possible].sum(-1).max(-1)
            for rule in ("select", "even"):
                c = x["cases"][rule + str(ceiling)]
                r = np.array(c["ranks"])
                assert c["directions"] == slots and c["ceiling"] == ceiling
                assert r.shape == (layers, heads) and np.isin(r, np.arange(9)).all()
                assert (r.sum(-1) <= slots).all() and len(bytes.fromhex(c["digest"])) == 32
                assert np.array_equal(original + r.sum(-1), c["v"])
                assert np.array_equal(original + groups * r.sum(-1), c["o"])
                value = np.take_along_axis(menu, r[..., None], axis=2).sum((1, 2))
                assert np.isclose(value.sum(), c["gain"], atol=1e-10)
                if rule == "select":
                    np.testing.assert_allclose(value, best, atol=1e-10, rtol=1e-10)
                else:
                    q, t = divmod(min(slots, 8 * heads), heads)
                    positions = (np.arange(heads) - np.arange(layers)[:, None]) % heads
                    assert np.array_equal(r, q + (positions < t))
            if short and name in short["experts"] and ceiling == 64:
                c = x["cases"]["select64"]
                f = short["experts"][name]
                assert f["ranks"] == sorted(set([original, *c["v"], *c["o"]]))
                assert max(f["ranks"]) <= 64 and 0 < f["bytes"] < full["experts"][name]["bytes"]
    if m == "q7":
        assert short is None
        return
    assert short["args"]["compact"] and short["prefix_unchanged"]
    assert short["sites"] == 64 and set(short["experts"]) == set(full["experts"])
    assert all(short[k] == full[k] for k in ("sizes", "dtype", "input_sha256", "backbone"))
    assert all(np.isfinite(x) and x >= 0 for x in short["comparison"].values())
    assert 0 <= short["comparison"]["tv"] <= 1 and 0 <= short["comparison"]["flip"] <= 1
    if m == "q05":
        assert short["comparison"]["tv"] < 1.0e-5


def check_compilation(m, data):
    comp = data["compiled"]
    assert comp["backbone"] == m and comp["prefix_unchanged"]
    assert comp["input_sha256"] == data["width"]["sha256"]
    assert len(comp["sizes"]) == 8 and sum(comp["sizes"]) == 512
    assert comp["sites"] == comp["args"]["count"] * len(comp["sizes"]) == 64
    expect = set(roles(m)[:3])
    assert set(comp["experts"]) == expect
    _, h, g, _ = LAYOUTS[m]
    r = data["width"]["ranks"][0]
    for x in comp["experts"].values():
        assert x["ranks"] == sorted({r, r + 8 * h, r + 8 * g * h})
        assert x["bytes"] > 0 and x["seconds"] > 0
    stats = comp["comparison"]
    assert all(x >= 0 and np.isfinite(x) for x in stats.values())
    assert 0 <= stats["flip"] <= 1 and 0 <= stats["tv"] <= 1
    assert np.isclose(stats["flip"] * comp["sites"], round(stats["flip"] * comp["sites"]))
    if m == "q05":
        assert comp["dtype"] == "torch.float32" and stats["tv"] < 1.0e-5
        return
    assert comp["dtype"] == "torch.bfloat16"
    latency = data["peft-time"]
    a = latency["args"]
    assert latency["deterministic"] and latency["switch_prefix_verified"]
    assert a["steps"] == 16 and a["reps"] == len(latency["replicates"]) == 11 and a["warm"] == 2
    assert a["truncate"] is None and a["chunk"] == 2048
    assert latency["writer"] == roles(m)[0] and latency["reader"] == roles(m)[2]
    doc = min(data["document"], key=lambda x: abs(x["tokens"] - 8192))
    assert doc["uid"] == latency["uid"] and doc["document"] == latency["document"]
    assert doc["tokens"] == latency["n"] and doc["question"] == latency["question"]
    verify_documents(data, "peft-documents", "hooks")
    for row in latency["replicates"]:
        assert set(row) == {"replay", "raw", "hooks", "compiled"}
        for v in row.values():
            assert min(v.values()) > 0 and set(v) == {"write", "first", "remaining", "total"}
            assert np.isclose(v["total"], v["write"] + v["first"] + v["remaining"])


def verify_documents(data, filename, feature):
    methods = {"replay", "raw", feature, "compiled"}
    for doc, trial in zip(data["document"], data[filename], strict=True):
        assert all(doc[key] == trial[key] for key in ("uid", "document", "tokens", "question"))
        assert trial["switch_prefix_verified"] and trial["args"].get("compact", False) == (
            feature == "compact"
        )
        assert trial["args"]["device"] == "cuda" and trial["args"]["steps"] == 16
        assert trial["args"]["chunk"] == 2048 and trial["args"]["truncate"] is None
        assert trial["writer"] == "tool" and trial["reader"] == "rag"
        assert set(trial["order"]) == set(trial["methods"]) == methods
        ref = trial["methods"]["replay"]
        assert ref["kl"] == ref["tv"] == ref["flip"] == 0 and ref["same"]
        for rec in trial["methods"].values():
            assert 0 <= rec["em"] <= rec["f1"] <= 1 and 1 <= rec["n"] <= 16
            assert rec["kl"] >= -1.0e-6 and rec["tv"] <= 1.000001
            assert rec["flip"] in (0, 1) and rec["same"] == (rec["digest"] == ref["digest"])
            if rec["same"]:
                assert not rec["flip"] and all(rec[q] == ref[q] for q in ["n", "stop", "em", "f1"])
            v = rec["time"]
            assert min(v.values()) > 0 and np.isclose(
                v["total"], v["write"] + v["first"] + v["remaining"]
            )


def check_feedback(m, root):
    from analysis.feedback import EXTRA, feedback_rows

    config = read(ROOT / "configs/feedback.json")
    subset = aux(m, root)["feedback"]
    meta = subset["meta"]
    assert meta["args"] == dict(count=512, seed=3358, model=m, offset=1024, batch=8)
    assert meta["own_call_verified"] and meta["prefix_unchanged"]
    assert meta["neutral"] == "No page text is available."
    names = roles(m)
    assert meta["roles"] == [names[0], names[3] if m == "q7" else "base", names[2]]
    assert all(b["roles"] == meta["roles"] and len(b["rows"]) == 8 for b in subset["batches"])
    test = list(feedback_rows(m, root))
    assert len(test) == len({x["id"] for x in test}) == len({x["sha"] for x in test}) == 512
    assert [[x["id"], x["sha"]] for x in test] == config["cases"]
    earlier = {u for u, _ in read(ROOT / "configs/common.json")["tasks"]["qa"]}
    earlier.update(x["id"] for x in lookup_rows(m, root))
    assert not earlier.intersection(x["id"] for x in test)
    for x in test:
        supports = set(x["supports"])
        assert len(supports) == 2 and min(supports) >= 1 and max(supports) <= 10
        assert set(x["second"]) == set(BASIC) and set(x["outcomes"]) == set(BASIC + EXTRA)
        for rec in (x["first"], *x["second"].values()):
            assert 0 <= rec["choice"] <= 10
            assert rec["status"] in ("format", "function", "arguments", "title", "accepted")
            assert (rec["status"] == "accepted") == bool(rec["choice"])
            assert 1 <= rec["n"] <= 48 and (rec["eos"] or rec["n"] == 48)
            assert len(rec["digest"]) == len(rec["reply"]) == 64
        a = x["first"]["choice"]
        for k, w in x["second"].items():
            b = w["choice"]
            assert w["found"] == len({a, b} & supports) and w["pair"] == bool(a and b and a != b)
        for k, out in x["outcomes"].items():
            assert 0 <= out["em"] <= out["f1"] <= 1 and out["em"] in (0, 1)
            assert 1 <= out["n"] <= 32 and (out["eos"] or out["n"] == 32)
            assert x["prefix"] < out["history"] < 4096 and len(out["digest"]) == 64
        for base, crossed in (("raw", "raw_on_frame"), ("frame", "frame_on_raw")):
            assert x["outcomes"][base]["history"] == x["outcomes"][crossed]["history"]
        for a1 in BASIC:
            for a2 in BASIC:
                p, q = x["second"][a1], x["second"][a2]
                if p["digest"] == q["digest"]:
                    assert p == q
                if p["choice"] == q["choice"]:
                    assert p["reply"] == q["reply"]
    print(m, "verified disjoint tool panel,", len(test), "complete crossed transcripts.", flush=True)


def verify(root=EVIDENCE):
    if not __debug__:
        raise RuntimeError("Run verification without Python optimization")
    checksums(root)
    for m in MODELS:
        index(m, "main", root)
        provenance(m, root)
        if m in AUX:
            studies(m, root)
        if m == "q05":
            index(m, "ceiling", root)
            redone(m, root)
            check_feedback(m, root)
            for task, count in (("coqa", 480), ("bfcl", 192)):
                assert len(list(paired_histories(m, task, root))) == count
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
    assert parity_audit()["widths"] == [65, 94]
    assert output_zero()["timeline"][-1]["widths"] == [64, 96]
    print("Verified all hashes, fixed assignments, aggregates, paired studies and spectral examples.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=EVIDENCE)
    verify(p.parse_args().root)
