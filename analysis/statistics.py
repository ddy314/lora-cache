"""Paired inference for fixed checkpoint banks. Intervals use the percentile method."""

import numpy as np

from analysis.records import (
    AUX,
    BASIC,
    CEILING,
    EVIDENCE,
    METHODS,
    MODELS,
    REWRITES,
    TASKS,
    N,
    Study,
    aux,
    load_table,
    lookup_rows,
    paired_histories,
    paired_roles,
    rewrite_rows,
)

REPS = 10000
SEED = 82067


def interval(x):
    lo, hi = np.quantile(x, [0.025, 0.975], axis=0)
    return lo, hi


def estimate(mean, draws):
    lo, hi = interval(draws)
    return [float(mean), float(lo), float(hi)]


def weights(rng, labels, reps=REPS):
    """Draw clusters, count every row in a selected cluster, normalize per replicate."""
    _, ix = np.unique(labels, return_inverse=True)
    k = ix.max() + 1
    counts = rng.multinomial(k, np.ones(k) / k, size=reps)
    mass = counts[:, ix].astype(float)
    return mass / mass.sum(axis=1, keepdims=True)


def paired(x, labels=None, seed=SEED):
    """Interval for a paired difference supplied as one number per row."""
    return np.array(
        estimate(
            np.mean(x),
            weights(np.random.default_rng(seed), labels if labels is not None else np.arange(len(x)))
            @ x,
        )
    )


def primary(s, clustered=False, reps=REPS):
    """Shared resampling indices for all methods and backbones within each task."""
    rng = np.random.default_rng(SEED)
    keys = ("kl", "same", "tv", "flip", "score", "eos", "first_kl")
    nr = len(s.models)
    ai = METHODS.index("raw")
    bi = METHODS.index("frame")
    values = np.stack([s(k) for k in keys], axis=-1)
    boot = []
    cells = {}
    for t, task in enumerate(TASKS):
        w = weights(rng, s.clusters[t] if clustered else np.arange(N), reps)
        data = values[:, t].transpose(1, 0, 2, 3)
        res = (w @ data.reshape(N, -1)).reshape(reps, *data.shape[1:])
        boot.append(res)
        for i, model in enumerate(s.models):

            def contrast(k):
                j = keys.index(k)
                diff = data[:, i, bi, j] - data[:, i, ai, j]
                return estimate(diff.mean(), res[:, i, bi, j] - res[:, i, ai, j])

            cells[f"{model}-{task}"] = {k: contrast(k) for k in keys}
    # Each task has the same number of prompts and the same weight.
    mean = values.mean(axis=(0, 1, 2))
    b = np.stack(boot, 1).mean(axis=(1, 2))
    output = {"cells": cells, "contrasts": {}, "pooled": {}}
    for j, key in enumerate(keys):
        if key == "score":  # Different task scales, no cross-task score average.
            continue
        output["pooled"][key] = {m: estimate(mean[i, j], b[:, i, j]) for i, m in enumerate(METHODS)}
        output["contrasts"][key] = {
            m: estimate(mean[bi, j] - mean[i, j], b[:, bi, j] - b[:, i, j])
            for i, m in enumerate(METHODS)
            if i != bi
        }
    output["relative_kl"] = {
        m: estimate(1 - mean[bi, 0] / mean[i, 0], 1 - b[:, bi, 0] / b[:, i, 0])
        for i, m in enumerate(METHODS)
        if m not in ("frame", "native", "self")
    }
    if not clustered:
        extra = {}
        for i, model in enumerate(s.models):
            for t, task in enumerate(TASKS):
                sub = values[i, t]
                for j in np.unique(s.writers[i, t]):
                    mask = s.writers[i, t] == j
                    gap = sub[mask, bi, 0] - sub[mask, ai, 0]
                    extra[f"{model}/{task}/{j}"] = [len(gap), float(gap.mean())]
        output["directions"] = extra
    assert nr == values.shape[0]
    return output


def owner_effect(model, task, root=EVIDENCE):
    pairs = list(paired_roles(model, task, root))
    names = ["raw", "frame", "clean", "initial", "foreign", "mixed", "tv", "energy", "k", "r", "f"]

    def row(z):
        a = z["attention"]
        return [z["metrics"][k][0] for k in ("raw", "frame", "clean")] + [
            a[k] for k in ("initial", "foreign", "foreign_mixed", "tv", "energy", "keys", "raw", "frame")
        ]

    data = np.asarray([[row(foreign), row(local)] for foreign, local in pairs])
    ids = np.asarray([a["uid"] for a, b in pairs])
    effect = data[:, :, 0] - data[:, :, 1]
    assert np.allclose(data[:, 0, 3], data[:, 1, 3], atol=1e-6)
    assert np.allclose(data[:, 0, 4] - data[:, 1, 4], data[:, 0, 3], atol=1e-6)
    return dict(
        n=len(data),
        units=len(set(ids)),
        foreign=dict(zip(names, data[:, 0].mean(0).tolist(), strict=True)),
        local=dict(zip(names, data[:, 1].mean(0).tolist(), strict=True)),
        gain_foreign=paired(effect[:, 0], ids).tolist(),
        gain_local=paired(effect[:, 1], ids).tolist(),
        interaction=paired(effect[:, 0] - effect[:, 1], ids).tolist(),
    )


def directed(info):
    """Hold the writer, continuation and reference fixed across directed fits."""
    names = ("frame", "pair8", "free8", "pair16", "free16", "pairD", "ridgeKV")
    if "capacity" not in info:
        names = ("frame", "pair8", "pairD", "ridgeKV")
    differences = []
    for task in TASKS:
        cases = [{} for _ in range(128)]
        for tag in ("ordered", "capacity"):
            if tag not in info:
                continue
            for row in info[tag][task]["rows"]:
                target = cases[row["index"]]
                for method, v in row["scores"].items():
                    if method in target:
                        np.testing.assert_allclose(target[method], v[0], atol=2e-6)
                    else:
                        target[method] = v[0]
        differences.append([[c[k] - c["frame"] for k in names] for c in cases])
    x = np.asarray(differences)
    rng = np.random.default_rng(SEED)
    draws = np.mean([weights(rng, np.arange(128)) @ t for t in x], axis=0)
    mean = x.mean((0, 1))
    return {name: estimate(mean[i], draws[:, i]) for i, name in enumerate(names)}


def followup(model, root=EVIDENCE):
    info = aux(model, root)
    lookup = list(lookup_rows(model, root))

    def look(x, m):
        result = x["methods"][m]
        ref = x["methods"]["native"]
        return [
            bool(x["first"]),
            result["valid_pair"],
            result["found"] == 2,
            result["second"] == ref["second"],
            result["digest"] == ref["digest"],
            result["f1"],
            result["em"],
        ]

    live = np.array([[look(x, m) for m in BASIC] for x in lookup], dtype=float)

    def aggregate(keys, z):
        means = z.mean(0)
        return {
            k: {
                **dict(zip(BASIC, means[:, i].tolist(), strict=True)),
                "change": paired(z[:, 2, i] - z[:, 1, i]).tolist(),
            }
            for i, k in enumerate(keys)
        }

    retrieval = aggregate(
        ["first", "valid_pair", "both", "same_second", "same_answer", "f1", "em"], live
    )
    docs = info["document"]
    keys = ["kl", "tv", "flip", "same", "score", "em", "steps"]
    docdata = np.array([[[x["methods"][m][k] for k in keys] for m in BASIC] for x in docs])
    document = {
        "all": aggregate(keys, docdata),
        "short": aggregate(keys, docdata[:32]),
        "long": aggregate(keys, docdata[32:]),
        "range": [min(x["tokens"] for x in docs), max(x["tokens"] for x in docs)],
    }
    controls = {}
    for tag in ("intervene", "ordered", "capacity"):
        if tag not in info:
            continue
        sub = info[tag]
        for task in (*TASKS, "all"):
            cases = [x for t in TASKS if task in [t, "all"] for x in sub[t]["rows"]]
            metrics = {
                m: np.array([x["scores"][m] for x in cases]).mean(0).tolist()
                for m in sub["sql"]["methods"]
            }
            controls.setdefault(task, {})
            for k, val in metrics.items():
                if k in controls[task]:
                    assert np.allclose(val, controls[task][k], atol=2e-6)
                controls[task][k] = val
    return dict(
        owner={t: owner_effect(model, t, root) for t in ("coqa", "bfcl")},
        rewrite={t: rewriting(model, t, root) for t in ("coqa", "bfcl")},
        lookup=retrieval,
        document=document,
        controls=controls,
        directed=directed(info),
    )


def geometry(model, root=EVIDENCE):
    data = aux(model, root)["width"]
    rows = data["records"]

    def summarize(sub):
        denom = sum(x["raw"] for x in sub)
        return {
            mode: {str(j): sum(z[mode][str(j)] for z in sub) / denom for j in data["extra"]}
            for mode in ["free", "anchored"]
        }

    return dict(
        extra=sum(data["ranks"]),
        d=data["d"],
        first=summarize([x for x in rows if x["layer"] == 0]),
        later=summarize([x for x in rows if x["layer"] > 0]),
        per_layer=[summarize([x for x in rows if x["layer"] == j]) for j in range(data["layers"])],
    )


def seconds(model, root=EVIDENCE):
    info = aux(model, root)

    def quant(v):
        return np.quantile(v, [0.5, 0.25, 0.75]).tolist()

    def summarize(rec):
        return dict(
            switch={k: quant([t[k] for t in rec["switch"]]) for k in rec["switch"][0]},
            decode={k: quant(v) for k, v in rec["decode"].items()},
            **{k: rec[k] for k in ["cache_bytes", "map_bytes", "dense_compiled_bytes", "device"]},
        )

    return {n: summarize(rec) for n, rec in info["time"].items()}


def longer(root=EVIDENCE):
    result = {}
    for reader in ("sql", "sql2", "base"):
        tab = load_table("q7", "long-" + reader, root)
        data = {}
        for k in (
            "score",
            "short_score",
            "eos",
            "short_eos",
            "valid",
            "short_valid",
            "steps",
            "short_steps",
            "same",
            "short_same",
        ):
            x = tab[k].to_numpy().reshape(N, -1).astype(float)
            data[k] = dict(zip(BASIC[: x.shape[1]], x.mean(0).tolist(), strict=True))
            if x.shape[1] == 3:
                data[k]["change"] = paired(x[:, 2] - x[:, 1]).tolist()
        top = tab["score"].to_numpy().reshape(N, -1).astype(float)
        low = tab["short_score"].to_numpy().reshape(N, -1).astype(float)
        data["gain"] = dict(zip(BASIC[: top.shape[1]], (top - low).mean(0).tolist(), strict=True))
        result[reader] = data
    return result


def full(root=EVIDENCE):
    s = Study(root)
    return dict(
        bootstrap=dict(reps=REPS, seed=SEED),
        primary=primary(s),
        cluster=primary(s, True),
        geometry={m: geometry(m, root) for m in MODELS},
        timing={m: seconds(m, root) for m in AUX},
        followup={m: followup(m, root) for m in AUX},
        history={m: {t: history_effect(m, t, root) for t in ("coqa", "bfcl")} for m in ("q05",)},
        longer=longer(root),
        peft_docs=peft_documents(root),
        budget={m: budgets(m, root) for m in ("q05",)},
        ceiling={m: budgeted_generation(m, root) for m in ("q05",)},
    )


def sensitivity(s):
    """Check alternative weighting rules and distribution tails on the same cases."""
    scores = {}
    for name in METHODS:
        kl = s("kl", name)
        pooled = s("kl_sum", name).sum() / s("n", name).sum()
        # Drop the highest five percent within each cell, per method.
        cut = int(N * 0.95)
        low = np.sort(kl, axis=2)[:, :, :cut]
        scores[name] = dict(
            weighted=float(pooled),
            lower95=float(low.mean()),
            p50=float(np.median(kl)),
            p90=float(np.quantile(kl, 0.90)),
            p99=float(np.quantile(kl, 0.99)),
            first=float(s("first_kl", name).mean()),
            worst=float(kl.max()),
            mean=float(kl.mean()),
        )
    diff = s("kl", "raw") - s("kl", "frame")
    leave_one_out = (diff.sum() - diff) / float(diff.size - 1)
    return dict(
        metrics=scores,
        win=float((diff > 0).mean()),
        ties=float((diff == 0).mean()),
        median_gain=float(np.median(diff)),
        loo_min=float(leave_one_out.min()),
        loo_max=float(leave_one_out.max()),
        cell_means=diff.mean(axis=2).tolist(),
        leave_bank_out=[float(np.delete(diff, i, axis=0).mean()) for i in range(len(s.models))],
    )


def rewriting(model, task, root=EVIDENCE):
    rows = list(rewrite_rows(model, task, root))
    groups = {
        "first": [x for x in rows if x["step"] == 1],
        "other": [x for x in rows if x["step"] > 1 and not x["returning"]],
        "return": [x for x in rows if x["returning"]],
        "all": rows,
    }
    results = {}
    rng = np.random.default_rng(SEED)
    for kind, items in groups.items():
        # Each dialogue contributes the same number of measurements per group.
        u, indices, n = np.unique([x["uid"] for x in items], return_inverse=True, return_counts=True)
        assert n.min() == n.max() and len(u) == 96
        vals = np.asarray([[x["metrics"][tag] for tag in REWRITES] for x in items])
        sums = np.zeros((len(u), *vals.shape[1:]))
        np.add.at(sums, indices, vals)
        means = sums / n[:, None, None]
        samples = weights(rng, u) @ means[:, :, 0]
        y = means.mean(0)
        kl = {key: estimate(y[j, 0], samples[:, j]) for j, key in enumerate(REWRITES)}
        change = {
            key: estimate(y[j, 0] - y[-1, 0], samples[:, j] - samples[:, -1])
            for j, key in enumerate(REWRITES[:-1])
        }
        # The same directed fit, either applied repeatedly or read from
        # the original writer. Use the same conversation resamples as above.
        direct = {}
        for suffix in ("8", "D"):
            a = REWRITES.index("chain" + suffix)
            b = REWRITES.index("archive" + suffix)
            direct[suffix] = estimate(y[a, 0] - y[b, 0], samples[:, a] - samples[:, b])
        results[kind] = dict(
            n=len(items),
            kl=kl,
            minus_frames=change,
            chain_minus_keep=direct,
            tv=dict(zip(REWRITES, y[:, 1].tolist(), strict=True)),
            flip=dict(zip(REWRITES, y[:, 2].tolist(), strict=True)),
        )
    z = groups["return"]
    results["drift"] = {k: float(np.mean([x["drift"][k] for x in z])) for k in REWRITES[:-1]}
    # Show both schedules separately, so a return on one cannot mask an inheritance on the other.
    results["steps"] = {}
    for sched in ("audited-dialogue", "audited-alternate"):
        steps = []
        for t in range(1, max(x["step"] for x in rows) + 1):
            block = [x for x in rows if x["schedule"] == sched and x["step"] == t]
            assert len(block) == 96 and len({x["returning"] for x in block}) == 1
            a = np.asarray([[x["metrics"][tag][0] for tag in REWRITES] for x in block])
            steps.append(
                dict(
                    returning=block[0]["returning"],
                    step=t,
                    kl=dict(zip(REWRITES, a.mean(0).tolist(), strict=True)),
                )
            )
        results["steps"][sched] = steps
    return results


def peft_documents(root=EVIDENCE, *, compact=False):
    rows = aux("q7", root)["peft-budget" if compact else "peft-documents"]
    order = (
        ("replay", "raw", "compiled", "compact") if compact else ("replay", "raw", "hooks", "compiled")
    )
    rng = np.random.default_rng(SEED)
    result = {}
    for n, sub in [("all", rows), ("short", rows[:32]), ("long", rows[32:])]:
        results = {}
        for metric in ("kl", "tv", "flip", "same", "f1", "em", "first", "total"):

            def value(x, k):
                r = x["methods"][k]
                return r["time"][metric] if metric in ("first", "total") else r[metric]

            vals = np.array([[value(x, k) for k in order] for x in sub], dtype=float)
            if metric in ("first", "total"):
                ratios = vals[:, 0, None] / vals
                results[metric] = {
                    k: np.quantile(vals[:, i], [0.5, 0.25, 0.75]).tolist() for i, k in enumerate(order)
                }
                results[metric + "_ratio"] = {
                    k: np.quantile(ratios[:, i], [0.5, 0.25, 0.75]).tolist() for i, k in enumerate(order)
                }
            else:
                w = weights(rng, np.arange(len(sub)))
                results[metric] = dict(zip(order, vals.mean(0).tolist(), strict=True))
                for j in [2, 3]:
                    diff = vals[:, j] - vals[:, 1]
                    results[metric][order[j] + "_minus_raw"] = estimate(diff.mean(), w @ diff)
                if compact and metric not in ("first", "total"):
                    diff = vals[:, 3] - vals[:, 2]
                    results[metric]["compact_minus_compiled"] = estimate(diff.mean(), w @ diff)
        result[n] = results
    return result


def budgets(model, root=EVIDENCE):
    """Paired, task-stratified comparisons on recorded answers at fixed rank ceilings."""
    z = aux(model, root)
    common = z["limited"]
    methods = common[TASKS[0]]["methods"]
    y = np.array(
        [
            [
                [r["scores"][k][0] for k in methods]
                for r in sorted(common[task]["rows"], key=lambda x: x["index"])
            ]
            for task in TASKS
        ]
    )
    assert y.shape == (3, 128, 9) and methods[:3] == list(BASIC)
    rng = np.random.default_rng(SEED)
    draw = np.mean([weights(rng, np.arange(y.shape[1])) @ t for t in y], axis=0)
    mean = y.mean(axis=(0, 1))
    results = {}
    for j, k in enumerate(methods):
        results[k] = dict(
            kl=estimate(mean[j], draw[:, j]),
            by_task=dict(zip(TASKS, y[:, :, j].mean(1).tolist(), strict=True)),
        )
        if k in BASIC:
            continue
        results[k]["retained"] = estimate(
            (mean[1] - mean[j]) / (mean[1] - mean[2]),
            (draw[:, 1] - draw[:, j]) / (draw[:, 1] - draw[:, 2]),
        )
        fitted = [e["cases"][k] for e in z["compression"]["experts"].values()]
        results[k]["calibration_gain"] = sum(r["gain"] for r in fitted)
        results[k]["directions"] = max(sum(row) for r in fitted for row in r["ranks"])
        results[k]["max_rank"] = max(max(max(r["o"]), max(r["v"])) for r in fitted)
        if k.startswith("select"):
            even = methods.index(k.replace("select", "even"))
            results[k]["minus_even"] = estimate(mean[j] - mean[even], draw[:, j] - draw[:, even])
    files = {}
    for key in ("compiled", "compiled64"):
        rec = z[key]
        size = np.array([f["bytes"] for f in rec["experts"].values()])
        files[key] = dict(
            mib=size.mean() / 2**20,
            max_rank=max(max(f["ranks"]) for f in rec["experts"].values()),
            **rec["comparison"],
        )
    return dict(probes=results, files=files)


def direction_profile(s):
    """Describe tails within ordered transfers, retaining every handoff in the main estimate."""
    profiles = []
    for i, m in enumerate(s.models):
        for j, t in enumerate(TASKS):
            for who in np.unique(s.writers[i, j]):
                selection = s.writers[i, j] == who
                gap = s("kl", "frame")[i, j, selection] - s("kl", "raw")[i, j, selection]
                interval = paired(gap)
                restart = (gap.sum() - gap) / (len(gap) - 1)
                k = np.flatnonzero(selection)[np.argmax(gap)]
                profiles.append(
                    dict(
                        model=m,
                        task=t,
                        writer=who,
                        reader=s.readers[i, j, 0],
                        n=len(gap),
                        better=int((gap < 0).sum()),
                        worse=int((gap > 0).sum()),
                        frames_minus_raw=interval[0],
                        lo=interval[1],
                        hi=interval[2],
                        median=float(np.median(gap)),
                        loo_low=float(restart.min()),
                        loo_high=float(restart.max()),
                        high_uid=s.ids[j, k],
                        high_n=int(s("n", "native")[i, j, k]),
                        high=float(gap.max()),
                        high_first_raw=float(s("first_kl", "raw")[i, j, k]),
                        high_first_frame=float(s("first_kl", "frame")[i, j, k]),
                    )
                )
    return profiles


def budgeted_generation(model, root=EVIDENCE):
    """Ten methods in the original batch geometry, including six rank allocations."""
    table = load_table(model, "ceiling", root)
    ref = load_table(model, "main", root)
    keys = ("kl", "same", "tv", "flip", "score")
    y = np.stack([table[k].to_numpy().reshape(len(TASKS), N, len(CEILING)) for k in keys], axis=-1)
    rng = np.random.default_rng(SEED)
    draw = np.mean(
        [
            (weights(rng, np.arange(N)) @ t.reshape(N, -1)).reshape(REPS, len(CEILING), len(keys))
            for t in y
        ],
        axis=0,
    )
    mean = y.mean(axis=(0, 1))
    out = {}
    raw, frame = CEILING.index("raw"), CEILING.index("frame")
    for i, k in enumerate(CEILING):
        rec = out[k] = dict(
            kl=estimate(mean[i, 0], draw[:, i, 0]),
            same=estimate(mean[i, 1], draw[:, i, 1]),
            tasks={
                t: dict(zip(keys, y[j, :, i].mean(0).tolist(), strict=True)) for j, t in enumerate(TASKS)
            },
        )
        if k in METHODS:
            previous = ref["kl"].to_numpy().reshape(len(TASKS), N, len(METHODS))[:, :, METHODS.index(k)]
            rec["max_repeat_kl_change"] = float(abs(y[:, :, i, 0] - previous).max())
        if k.startswith(("even", "select")):
            rec["retained"] = estimate(
                (mean[raw, 0] - mean[i, 0]) / (mean[raw, 0] - mean[frame, 0]),
                (draw[:, raw, 0] - draw[:, i, 0]) / (draw[:, raw, 0] - draw[:, frame, 0]),
            )
            comparators = [("frame", frame)]
            if k.startswith("select"):
                comparators.append(("even", CEILING.index(k.replace("select", "even"))))
            for name, a in comparators:
                rec["minus_" + name] = {
                    key: estimate(mean[i, j] - mean[a, j], draw[:, i, j] - draw[:, a, j])
                    for j, key in enumerate(keys[:2])
                }
    return out


def decompose_history(values):
    """Split live KL reduction into changes in the current rule and past trajectory."""
    rr, fr, rf, ff = np.moveaxis(np.asarray(values), -1, 0)
    return dict(
        RR=rr,
        FR=fr,
        RF=rf,
        FF=ff,
        total=rr - ff,
        read_on_raw=rr - fr,
        read_on_frame=rf - ff,
        history_with_raw=rr - rf,
        history_with_frame=fr - ff,
        read=((rr - fr) + (rf - ff)) / 2,
        history=((rr - rf) + (fr - ff)) / 2,
    )


def history_effect(model, task, root=EVIDENCE):
    ids, observed = zip(*paired_histories(model, task, root), strict=True)
    values = np.asarray(observed)
    assert values.shape == ((480 if task == "coqa" else 192), 2, 4)
    assert len(set(ids)) == 96
    draws = weights(np.random.default_rng(SEED), ids)
    parts = decompose_history(values)
    np.testing.assert_allclose(parts["total"], parts["read"] + parts["history"], atol=1e-12)
    out = {}
    for name, v in parts.items():
        paired_values = np.column_stack((v, v[:, 0] - v[:, 1]))
        boot = draws @ paired_values
        for i, k in enumerate(("foreign", "local", "interaction")):
            out.setdefault(k, {})[name] = estimate(paired_values[:, i].mean(), boot[:, i])
    return out


def setup_costs(records):
    """One-time preparation vs. the measured time saved on a complete resident PEFT request."""
    timing = records["peft-time"]
    reader = timing["reader"]
    fit = next(x for x in records["frames"] if x["name"] == reader)
    packed = records["diagnostics"]["read_" + reader]["seconds"]
    chat = records["chat-calibration"]["seconds"][reader]
    calibration = packed + chat + fit["seconds"]
    export = records["compiled"]["experts"][reader]["seconds"]
    total = {
        key: float(np.median([e[key]["total"] for e in timing["replicates"]]))
        for key in ("replay", "compiled")
    }
    saved = (total["replay"] - total["compiled"]) / 1000
    return dict(
        reader=reader,
        tokens=timing["n"],
        packed_seconds=packed,
        chat_seconds=chat,
        fit_seconds=fit["seconds"],
        calibration_seconds=calibration,
        export_seconds=export,
        seconds_saved_per_request=saved,
        equivalent_requests=(calibration + export) / saved if saved > 0 else None,
    )
