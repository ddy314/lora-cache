"""Recompute two 0.5B replications without loading models or predictions as text."""

import argparse
import json
from pathlib import Path

from analysis.records import EVIDENCE, ROOT, TASKS, aux
from analysis.statistics import owner_effect
from scripts.compare import compare
from scripts.frozen import digest
from scripts.verify import index, provenance, studies
from src.records import publish


def validate(folder):
    files = {"q05/main.parquet", "q05/studies.json.gz"}
    for row in (folder / "SHA256SUMS").read_text().splitlines():
        value, key = row.split("  ")
        if key not in files or digest(folder / key) != value:
            raise ValueError(f"Wrong file or hash in {folder} for {key}")
        files.remove(key)
    if files:
        raise ValueError(f"Missing records in {folder}")
    index("q05", "main", folder)


def run(folder=ROOT / "replications"):
    if not __debug__:
        raise RuntimeError("Run validation without Python optimization")
    out = {}
    original = aux("q05")
    for label in ("retrained", "frozen"):
        root = folder / label
        validate(root)
        current = aux("q05", root)
        for t in TASKS:
            a, b = (d["main"][t]["args"] for d in (original, current))
            assert b["exported"] == (label == "frozen")
            # Recording switches added later defaulted to off in the original run.
            old_flags = {"cut": None, "lock_probes": False, "exported": label == "frozen", **a}
            assert old_flags == b, (label, t, set(b) ^ set(old_flags))
        record = compare("q05", root, EVIDENCE)
        if label == "retrained":
            provenance("q05", root)
            # The retraining replication preceded the additional per-pair rank fits.
            studies("q05", root, capacity=False)
            record["owner_interactions"] = {
                t: {
                    "original": owner_effect("q05", t)["interaction"],
                    "repeat": owner_effect("q05", t, root)["interaction"],
                }
                for t in ("bfcl", "coqa")
            }
            details = {}
            for name, x in current["train"].items():
                old = original["train"][name]
                assert {"checkpoint": False, **old["args"]} == x["args"]
                assert all(old[k] == x[k] for k in ("examples", "parameters", "tokens"))
                details[name] = dict(
                    examples=len(x["examples"]), repeat_sha256=x["sha256"], original_sha256=old["sha256"]
                )
            record["training"] = details
        out[label] = record
        z = record["repeat"]
        print(
            label,
            record["text_matches"],
            "matching texts out of",
            record["rows"],
            f"KL reduction {100 * z['reduction'][0]:.2f}%   agreement change {100 * z['change'][0]:+.2f} pp",
            flush=True,
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/replications.json")
    args = parser.parse_args()
    publish(args.output, (json.dumps(run(), indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
