"""Quantify second-call recovery and separate its transcript from how it is cached."""

from collections import Counter
from math import comb

import numpy as np

from analysis.records import BASIC, EVIDENCE, aux, lookup_rows
from analysis.statistics import SEED, estimate, weights

CROSSED = ("raw_on_frame", "frame_on_raw")
HIDDEN = ("raw_hidden", "frame_hidden")
EXTRA = (*CROSSED, *HIDDEN)


def discordance(raw, frame):
    """Two-sided conditional binomial test with null success probability 1/2."""
    x, y = np.asarray(raw), np.asarray(frame)
    if x.shape != y.shape or x.ndim != 1 or not np.isin(x, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected two matched vectors of binary outcomes")
    win = int(np.sum(y > x))
    loss = int(np.sum(x > y))
    n = win + loss
    p = min(1.0, (2 * sum(comb(n, j) for j in range(min(win, loss) + 1))) / (2**n))
    return dict(gained=win, lost=loss, p=p)


def factorial(data):
    """Use column names to make the direction of each switch explicit."""
    a, b = data["raw"], data["frame"]
    c, d = data["frame_on_raw"], data["raw_on_frame"]
    via_call = ((c - a) + (b - d)) / 2
    via_cache = ((d - a) + (b - c)) / 2
    assert np.allclose(via_call + via_cache, b - a)
    unseen = data["frame_hidden"] - data["raw_hidden"]
    return dict(
        live=b - a,
        transcript=via_call,
        cache=via_cache,
        transcript_on_raw=c - a,
        transcript_on_frame=b - d,
        cache_on_raw=d - a,
        cache_on_frame=b - c,
        hidden=unseen,
        live_minus_hidden=(b - a) - unseen,
    )


def feedback_rows(model, root=EVIDENCE):
    for batch in aux(model, root)["feedback"]["batches"]:
        yield from batch["rows"]


def summarize(rows, *, crossed):
    values = []
    for row in rows:
        first = row["first"]["choice"] if crossed else row["first"]
        requests = row["second"] if crossed else row["methods"]
        results = row["outcomes"] if crossed else row["methods"]
        item = {"first": float(first > 0)}
        for key in BASIC:
            z = requests[key]
            choice = z["choice" if crossed else "second"]
            item["accepted", key] = float(choice > 0)
            item["any", key] = float(z["found"] > 0)
            item["both", key] = float(z["found"] == 2)
            item["distinct", key] = float(choice > 0 and first > 0 and choice != first)
            item["second", key] = float(choice == requests["native"]["choice" if crossed else "second"])
            item["same", key] = float(results[key]["digest"] == results["native"]["digest"])
        for key, r in results.items():
            for m in ("em", "f1"):
                item[m, key] = r[m]
        values.append(item)
    x = {k: np.array([v[k] for v in values]) for k in values[0]}
    masks = {"all": np.ones(len(rows), bool), "rejected": x["first"] == 0, "accepted": x["first"] == 1}
    result = {}
    rng = np.random.default_rng(SEED)
    for label, mask in masks.items():
        n = int(mask.sum())
        if not n:
            raise ValueError(f"No observations for {label}")
        group = result[label] = dict(n=n)
        w = weights(rng, np.arange(n))
        for name in ("accepted", "distinct", "any", "both", "second", "same", "em", "f1"):
            keys = (*BASIC, *EXTRA) if crossed and name in ("em", "f1") else BASIC
            obs = {k: x[name, k][mask] for k in keys}
            diff = obs["frame"] - obs["raw"]
            stats = group[name] = {k: float(v.mean()) for k, v in obs.items()}
            stats["change"] = estimate(diff.mean(), w @ diff)
            if name != "f1":
                stats["counts"] = {k: int(v.sum()) for k, v in obs.items()}
                stats.update(discordance(obs["raw"], obs["frame"]))
            if crossed and name in ("em", "f1"):
                stats["contrast"] = {k: estimate(v.mean(), w @ v) for k, v in factorial(obs).items()}
        if crossed:
            choices = [r for r, keep in zip(rows, mask, strict=True) if keep]
            group["reasons"] = {"first": dict(Counter(r["first"]["status"] for r in choices))}
            for k in BASIC:
                group["reasons"][k] = dict(Counter(r["second"][k]["status"] for r in choices))
    return result


def recovery(model, root=EVIDENCE):
    data = dict(initial=summarize(list(lookup_rows(model, root)), crossed=False))
    if model == "q05":
        data["new"] = summarize(list(feedback_rows(model, root)), crossed=True)
    return data
