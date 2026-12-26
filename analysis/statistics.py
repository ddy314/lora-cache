"""Paired inference for fixed checkpoint banks. Intervals use the percentile method."""

import numpy as np

from analysis.records import (
    AUX,
    BASIC,
    EVIDENCE,
    METHODS,
    MODELS,
    TASKS,
    N,
    Study,
    aux,
    load_table,
    lookup_rows,
    paired_roles,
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
    for tag in ("intervene", "ordered"):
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
        lookup=retrieval,
        document=document,
        controls=controls,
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
        longer=longer(root),
    )
