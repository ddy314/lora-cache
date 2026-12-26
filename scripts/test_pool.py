"""Freeze common test IDs before running cross-adapter generation."""

import json
import statistics
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from src.judge import judge
from src.tasks import cases


def freeze(names, limit, count, seed):
    tokenizers = [Tokenizer.from_file(f"tmp/models/{n}/tokenizer.json") for n in names]
    main = {}
    for task in ["tool", "sql", "qa"]:
        rows = cases(task, "main", seed)
        keep = []
        lengths = []
        clusters = set()
        for c in rows:
            ll = [len(t.encode(c.prompt, add_special_tokens=False).ids) for t in tokenizers]
            if min(ll) < 64 or max(ll) > limit:
                continue
            assert judge(c, c.target)["score"] == 1, c.uid
            keep.append([c.uid, c.digest])
            lengths.append(ll)
            clusters.add(c.cluster)
            if len(keep) == count:
                break
        print(
            task,
            len(rows),
            len(keep),
            len(clusters),
            [round(statistics.mean(s), 1) for s in zip(*lengths)],
        )
        assert len(keep) == count
        main[task] = keep
    file = Path("configs/common.json")
    body = dict(seed=seed, limit=limit, tasks=main)
    file.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["q05", "q4", "sm17"])
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--limit", type=int, default=3072)
    parser.add_argument("--seed", type=int, default=27419)
    a = parser.parse_args()
    freeze(a.models, a.limit, a.count, a.seed)
