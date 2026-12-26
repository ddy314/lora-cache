"""Compare sample changes in the 0.5B training data with all test prompts held fixed."""

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.records import EVIDENCE, ROOT, TASKS, Study, aux, dialogue_rows
from analysis.statistics import owner_effect
from scripts.analyze import spreadsheet
from scripts.compare import metrics
from scripts.replications import validate
from scripts.verify import provenance
from src.records import publish

ORIGINAL = 1203
ADDITIONAL = (2203, 3203, 4203)


def training(seed, folder):
    ref = aux("q05")
    data = aux("q05", folder)
    provenance("q05", folder)
    overlaps = {}
    for task in TASKS:
        name = "q05-" + task
        x = ref["train"][name]
        y = data["train"][name]
        args = {"checkpoint": False, **x["args"], "seed": seed}
        assert {"checkpoint": False, **y["args"]} == args
        assert y["parameters"] == x["parameters"]
        assert len(set(y["examples"])) == len(set(x["examples"])) == 1024
        overlaps[task] = len(set(y["examples"]) & set(x["examples"]))
        if seed != ORIGINAL:
            assert x["sha256"] != y["sha256"] and x["examples"] != y["examples"]
        defaults = {"lock_probes": False, "cut": None, "exported": False}
        a, b = ({**defaults, **d["main"][task]["args"]} for d in (ref, data))
        assert a == b, task
    assert data["calibration"]["token_sha256"] == ref["calibration"]["token_sha256"]
    for key in ("args", "sha256", "tokens", "cue"):
        assert data["chat-calibration"][key] == ref["chat-calibration"][key], key
    effects = {}
    for corpus, turns in (("coqa", 8), ("bfcl", 4)):
        for tag in ("audited-dialogue", "audited-alternate"):
            m = data[tag][corpus]["meta"]
            assert m["prefix_unchanged"] and m["one_allocation"]
            assert all(m[k] == ref[tag][corpus]["meta"][k] for k in ("args", "roles", "turns", "groups"))
        n = 0
        for a, b in zip(dialogue_rows("q05", corpus), dialogue_rows("q05", corpus, folder), strict=True):
            assert all(a[k] == b[k] for k in a if k not in {"metrics", "attention"})
            assert np.isfinite(list(b["metrics"].values())).all()
            assert 0.0 <= b["attention"]["foreign"] <= 1.000001
            n += 1
        assert n == 96 * turns * 2
        effects[corpus] = owner_effect("q05", corpus, folder)
        assert effects[corpus]["units"] == 96
    s = Study(root=folder, models=("q05",))
    return dict(
        seed=seed,
        overlap=overlaps,
        primary=metrics(s),
        roles=effects,
        hashes={k: obj["sha256"] for k, obj in data["train"].items()},
        torch=data["calibration"]["torch"],
    )


def run(folder, seeds=ADDITIONAL):
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    out = {str(ORIGINAL): training(ORIGINAL, EVIDENCE)}
    for seed in seeds:
        root = folder / ("seed-" + str(seed))
        validate(root)
        obj = training(seed, root)
        for prev in out.values():
            assert all(prev["hashes"][k] != obj["hashes"][k] for k in obj["hashes"])
        out[str(seed)] = obj
    return out


def records(result):
    for z in result.values():
        main = z["primary"]
        row = dict(seed=z["seed"])
        for task in TASKS:
            row[task + "_overlap"] = z["overlap"][task]
        for k in ("raw_kl", "frame_kl", "raw_same", "frame_same"):
            row[k] = main[k]
        for k in ("change", "reduction", "coqa", "bfcl"):
            estimate = main[k] if k in main else z["roles"][k]["interaction"]
            row[k], row[k + "_lo"], row[k + "_hi"] = estimate
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "replications")
    p.add_argument("--out", type=Path, default=ROOT / "reports")
    p.add_argument("--seeds", type=int, choices=ADDITIONAL, nargs="+", default=ADDITIONAL)
    a = p.parse_args()
    if tuple(a.seeds) != ADDITIONAL and a.out.resolve() == ROOT / "reports":
        p.error("Use a separate output directory for a partial replication")
    results = run(a.root, a.seeds)
    rows = list(records(results))
    for r in rows:
        print(r["seed"], "KL reduction", r["reduction"], "agreement change", r["change"], flush=True)
    spreadsheet(a.out / "training-seeds.csv", rows)
    raw = json.dumps(results, allow_nan=False, sort_keys=True, indent=2) + "\n"
    publish(a.out / "training-seeds.json", raw.encode())
