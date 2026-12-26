"""Read the paper data without PyTorch, a network connection, or model weights."""

import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
MODELS = ("q05", "sm17", "q4", "q7")
SIZES = ("0.5B", "1.7B", "4B", "7B")
BACKBONES = ("Qwen2.5", "SmolLM2", "Qwen3", "Qwen2.5")
# Layers, KV heads, number of query heads per KV head, head dimension.
LAYOUTS = dict(q05=(24, 2, 7, 64), sm17=(24, 32, 1, 64), q4=(36, 8, 4, 128), q7=(28, 4, 7, 128))
TASKS = ("tool", "sql", "qa")
TASK_NAMES = ("BFCL", "Spider", "HotpotQA")
METHODS = ("native", "raw", "tail32", "pre", "neutral", "rebase", "matched", "r8", "frame", "self")
ALLOCATIONS = tuple(rule + str(r) for r in (32, 64, 128) for rule in ("even", "select"))
CEILING = ("native", "raw", *ALLOCATIONS, "frame", "self")
LABELS = (
    "Replay",
    "Raw",
    "Last 32",
    "Reproject",
    "Base",
    "Base + proj.",
    "Token fit",
    "Packed",
    "Frames",
    "Self",
)
LIMITS = {"tool": 112, "sql": 96, "qa": 32}
N = 512
AUX = ("q05", "q7")
BASIC = ("native", "raw", "frame")
LENGTHS = (256, 1024, 4096, 8192, 16384)
METRICS = (
    "kl",
    "tv",
    "flip",
    "same",
    "score",
    "steps",
    "eos",
    "valid",
    "name",
    "em",
    "n",
    "first_kl",
    "kl_sum",
    "first_flip",
    "any_flip",
    "first_tv",
    "tv_sum",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def roles(model):
    if model == "q7":
        return ["tool", "sql", "rag", "call", "sql2"]
    return [f"{model}-{task}" for task in TASKS]


@lru_cache(maxsize=None)
def aux(model, root=EVIDENCE):
    with gzip.open(root / model / "studies.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def load_table(model, tag="main", root=EVIDENCE, columns=None):
    return pq.read_table(root / model / (tag + ".parquet"), columns=columns)


class Study:
    """Arrays have axes backbone, task, item, method. IDs follow common.json."""

    def __init__(self, root=EVIDENCE, models=MODELS):
        self.models = models
        common = read(ROOT / "configs/common.json")["tasks"]
        self.ids = np.array([[u for u, _ in common[task]] for task in TASKS])
        self.clusters = None
        measures = []
        writers, readers, tokens = [], [], []
        for model in models:
            shape = len(TASKS), N, len(METHODS)
            table = load_table(
                model, root=root, columns=["cluster", "writer", "reader", "tokens", "uid", *METRICS]
            )

            def get(k):
                return table[k].to_numpy().reshape(shape)

            assert np.all(get("uid") == self.ids[..., None])
            c = get("cluster")[..., 0]
            if self.clusters is not None:
                assert np.array_equal(c, self.clusters)
            self.clusters = c
            writers.append(get("writer")[..., 0])
            readers.append(get("reader")[..., 0])
            tokens.append(get("tokens")[..., 0])
            measures.append(np.stack([get(k) for k in METRICS], axis=-1).astype(float))
        self.writers = np.array(writers)
        self.readers = np.array(readers)
        self.tokens = np.array(tokens)
        self.data = np.stack(measures)

    def __call__(self, metric, method=None):
        a = self.data[..., METRICS.index(metric)]
        return a if method is None else a[..., METHODS.index(method)]


def dialogue_rows(model, task, root=EVIDENCE):
    data = aux(model, root)
    for kind in ("audited-dialogue", "audited-alternate"):
        for batch in data[kind][task]["batches"]:
            for row in batch["rows"]:
                for turn in row["turns"]:
                    yield dict(
                        kind=kind,
                        owner=batch["owner"],
                        uid=row["uid"],
                        sha=row["sha"],
                        prefix=row["prefix"],
                        domain=row["domain"],
                        **turn,
                    )


def paired_roles(model, task, root=EVIDENCE):
    """One row pair per eligible (dialogue, turn), ordered foreign then own."""
    pairs = {}
    for r in dialogue_rows(model, task, root):
        if r["step"] % 3 == 1:
            continue
        key = r["uid"], r["step"]
        pair = pairs.setdefault(key, {})
        local = r["owner"] == r["reader"]
        assert local not in pair
        pair[local] = r
    for key, pair in sorted(pairs.items()):
        a, b = pair[False], pair[True]
        assert a["owner"] != b["owner"]
        assert all(a[k] == b[k] for k in ("uid", "sha", "reader", "step", "history", "probes"))
        yield a, b


def lookup_rows(model, root=EVIDENCE):
    for batch in aux(model, root)["lookup"]["batches"]:
        yield from batch["rows"]


REWRITES = ("raw", "chain8", "chainD", "chainF", "archive8", "archiveD", "frame")


def rewrite_rows(model, task, root=EVIDENCE):
    data = aux(model, root)
    for kind in ("audited-dialogue", "audited-alternate"):
        old = data[kind][task]
        alt = data["rewrite"][kind][task]
        meta = alt["meta"]
        assert meta["raw_checked"] and meta["schedule"] == kind and meta["count"] == 96
        assert meta["methods"] == list(REWRITES[:-1])
        assert meta["groups"] == old["meta"]["groups"] and meta["turns"] == old["meta"]["turns"]
        for b, z in zip(old["batches"], alt["batches"], strict=True):
            assert z["owner"] == b["owner"] and z["roles"] == b["roles"]
            for row, candidate in zip(b["rows"], z["rows"], strict=True):
                assert row["uid"] == candidate["uid"] and row["sha"] == candidate["sha"]
                for turn, c in zip(row["turns"], candidate["turns"], strict=True):
                    assert all(turn[k] == c[k] for k in ("step", "reader", "probes"))
                    assert np.allclose(turn["metrics"]["raw"], c["metrics"]["raw"], rtol=1e-5, atol=3e-6)
                    assert set(c["metrics"]) == set(REWRITES[:-1])
                    returning = z["owner"] == c["reader"]
                    assert returning == bool(c["drift"])
                    metrics = dict(c["metrics"], frame=turn["metrics"]["frame"])
                    yield dict(
                        schedule=kind,
                        uid=row["uid"],
                        reader=c["reader"],
                        step=c["step"],
                        returning=returning,
                        metrics=metrics,
                        drift=c["drift"],
                    )


def paired_histories(model, task, root=EVIDENCE):
    """Both trajectories for each eligible dialogue turn, with original scores verified."""
    data = aux(model, root)
    group = data["history"][task]
    meta = group["meta"]
    tags = ("audited-dialogue", "audited-alternate")
    fields = ("RR", "FR", "RF", "FF")
    assert meta["fields"] == list(fields) and meta["diagonals_checked"]
    assert meta["groups"] == len(group["batches"]) and meta["count"] == 96
    cases = {}
    for name in tags:
        original = data[name][task]
        assert meta["roles"] == original["meta"]["roles"]
        assert meta["turns"] == original["meta"]["turns"]
        for prev, batch in zip(original["batches"], group["batches"], strict=True):
            changed = batch[name]
            assert prev["owner"] == changed["owner"] and prev["roles"] == batch["roles"]
            for old, new in zip(prev["rows"], changed["rows"], strict=True):
                assert (old["uid"], old["sha"]) == (new["uid"], new["sha"])
                assert len(new["turns"]) == meta["turns"]
                for ref, z in zip(old["turns"], new["turns"], strict=True):
                    assert set(z) == set(fields)
                    values = np.asarray([z[f] for f in fields])
                    assert values.shape == (4, 3) and np.isfinite(values).all()
                    assert values.min() >= -1e-6 and values[:, 1:].max() <= 1.000001
                    diag = [ref["metrics"][k] for k in ("raw", "frame")]
                    np.testing.assert_allclose(values[[0, 3]], diag, atol=3e-6, rtol=1e-5)
                    if ref["step"] == 1:
                        assert z["RR"] == z["RF"] and z["FR"] == z["FF"]
                    key = (name, old["uid"], ref["step"])
                    assert key not in cases
                    cases[key] = values[:, 0]
    assert len(cases) == 192 * meta["turns"]
    for pair in paired_roles(model, task, root):
        yield pair[0]["uid"], np.stack([cases[(r["kind"], r["uid"], r["step"])] for r in pair])
