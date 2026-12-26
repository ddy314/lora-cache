"""Join memory-limited, matched replay partitions. Require identical native outcomes."""

import json
from pathlib import Path

from src.records import emit


def join(task, base=Path("results/sm17")):
    parts = ["slice1", "slice2", "slice3"]
    folders = [base / p / task for p in parts]
    manifests = [json.loads((p / "manifest.json").read_text()) for p in folders]
    common = {k: v for k, v in manifests[0].items() if k not in ("args", "fingerprint")}
    assert all({k: v for k, v in x.items() if k in common} == common for x in manifests)
    shared = {k: v for k, v in manifests[0]["args"].items() if k not in ("methods", "tag")}
    assert all({k: v for k, v in x["args"].items() if k in shared} == shared for x in manifests)
    assert shared["lock_probes"] and shared["exported"]
    bundle = "+".join(x["fingerprint"] for x in manifests)
    methods = list(dict.fromkeys(k for x in manifests for k in x["args"]["methods"]))
    dst = Path("sm17/main") / task
    for k in range(common["groups"]):
        f = f"{k:04d}.json"
        data = [json.loads((p / f).read_text()) for p in folders]
        for z, meta in zip(data, manifests, strict=True):
            assert z["fingerprint"] == meta["fingerprint"]
        output = []
        for rows in zip(*(x["rows"] for x in data), strict=True):
            original = rows[0]
            for other in rows[1:]:
                assert all(other[k] == v for k, v in original.items() if k != "methods")
                assert original["methods"]["native"] == other["methods"]["native"], (
                    task,
                    f,
                    original["uid"],
                )
                original["methods"].update(other["methods"])
            assert set(original["methods"]) == set(methods)
            output.append(original)
        emit(dst / f, dict(fingerprint=bundle, rows=output))
    emit(
        dst / "manifest.json",
        dict(
            **common,
            fingerprint=bundle,
            args=dict(**shared, methods=methods, tag="main"),
            parts=manifests,
        ),
    )


if __name__ == "__main__":
    for task in ["qa", "sql", "tool"]:
        join(task)
        print("Identical native outputs on all three partitions.", task)
