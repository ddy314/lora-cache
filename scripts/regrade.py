"""Re-evaluate free generations from a model rerun against pinned, local data."""

import argparse

from analysis.records import AUX, MODELS, ROOT, TASKS, read
from src.judge import judge
from src.tasks import cases


def run(models, tasks, allow_missing=False):
    pool = read(ROOT / "configs/common.json")["tasks"]
    for task in tasks:
        chosen = {s for s, _ in pool[task]}
        source = {q.uid: q for q in cases(task) if q.uid in chosen}
        assert len(source) == len(chosen)
        for model in models:
            tags = ["main"] + (
                ["long-sql", "long-sql2", "long-base"] if model == "q7" and task == "sql" else []
            )
            if model in AUX:
                tags.append("ceiling")
            for tag in tags:
                folder = ROOT / "results" / model / tag / task
                if allow_missing and not (folder / "manifest.json").is_file():
                    continue
                meta = read(folder / "manifest.json")
                seen = set()
                count = 0
                for k in range(meta["groups"]):
                    for row in read(folder / f"{k:04d}.json")["rows"]:
                        q = source[row["uid"]]
                        assert (
                            q.uid not in seen and q.digest == row["sha"] and q.cluster == row["cluster"]
                        )
                        seen.add(q.uid)
                        for name, z in row["methods"].items():
                            check = judge(q, z["text"])
                            assert all(z[k] == v for k, v in check.items()), (
                                model,
                                tag,
                                task,
                                q.uid,
                                name,
                            )
                            count += 1
                assert seen == chosen
                print(model, tag, task, "regraded", count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--allow-missing", action="store_true")
    a = p.parse_args()
    run(a.models, a.tasks, a.allow_missing)
