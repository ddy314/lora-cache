"""Compare a fresh main run to the archived run, preserving prompt and method order."""

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.records import EVIDENCE, METHODS, MODELS, TASKS, N, Study, aux, load_table
from analysis.statistics import primary
from scripts.verify import index
from src.records import publish


def metrics(study):
    result = primary(study)
    return dict(
        raw_kl=result["pooled"]["kl"]["raw"][0],
        frame_kl=result["pooled"]["kl"]["frame"][0],
        reduction=result["relative_kl"]["raw"],
        raw_same=result["pooled"]["same"]["raw"][0],
        frame_same=result["pooled"]["same"]["frame"][0],
        change=result["contrasts"]["same"]["raw"],
        tasks={
            task: {
                method: {key: float(study(key, method)[0, i].mean()) for key in ("kl", "same", "score")}
                for method in ("native", "raw", "frame")
            }
            for i, task in enumerate(TASKS)
        },
    )


def compare(model, root, reference=EVIDENCE):
    old, new = [load_table(model, root=folder) for folder in (reference, root)]
    for key in ("uid", "sha", "index", "cluster", "reader", "writer", "tokens", "task", "method"):
        if not old[key].equals(new[key]):
            raise ValueError(f"Runs use different {key} fields")
    original, repeat = (Study(root=folder, models=(model,)) for folder in (reference, root))
    counts = np.array(old["text_hash"].to_pylist(), dtype=object) == np.array(
        new["text_hash"].to_pylist(), dtype=object
    )
    counts = counts.reshape(len(TASKS), N, len(METHODS))
    return dict(
        model=model,
        torch=[aux(model, f)["main"]["tool"]["torch"] for f in (reference, root)],
        rows=old.num_rows,
        table_identical=old.equals(new),
        text_matches=int(counts.sum()),
        matches_by_method=dict(zip(METHODS, counts.sum((0, 1)).tolist(), strict=True)),
        original=metrics(original),
        repeat=metrics(repeat),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("repeat", type=Path)
    ap.add_argument("--reference", type=Path, default=EVIDENCE)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    index(a.model, "main", a.repeat)
    record = compare(a.model, a.repeat, a.reference)
    if a.output:
        publish(a.output, (json.dumps(record, indent=2, allow_nan=False) + "\n").encode())
    print("Matching decoded texts", record["text_matches"], "of", record["rows"])
    for key in ("original", "repeat"):
        m = record[key]
        print(
            key,
            f"KL reduction {100 * m['reduction'][0]:.2f}%   agreement change {100 * m['change'][0]:+.2f} pp",
        )
