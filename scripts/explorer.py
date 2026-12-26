"""Build a bilingual, offline explorer. Only aggregates enter the HTML."""

import argparse
import csv
import json
from pathlib import Path

from analysis.records import BACKBONES, LABELS, METHODS, MODELS, ROOT, SIZES, TASKS, read
from src.records import publish


def model_data(reports):
    estimates = read(reports / "estimates.json")
    cells = {m: {t: {} for t in TASKS} for m in MODELS}
    with (reports / "cells.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            cells[r["model"]][r["task"]][r["method"]] = {
                k: float(r[k]) for k in ("kl", "tv", "flip", "same", "score")
            }
    assert all(set(ms) == set(METHODS) for ts in cells.values() for ms in ts.values())
    return dict(
        models=[dict(id=m, name=BACKBONES[i], size=SIZES[i]) for i, m in enumerate(MODELS)],
        methods=dict(zip(METHODS, LABELS, strict=True)),
        pooled=estimates["primary"]["pooled"],
        primary=estimates["primary"]["relative_kl"]["raw"],
        cells=cells,
        n=estimates["reference_predictions"],
        sql=estimates["longer"],
        overlap=estimates["sql_base"],
        setup=estimates["peft-setup"],
        sql_budget={m: v["all"]["question"] for m, v in estimates["sql_budget"].items()},
        timing=estimates["peft-time"],
        docs=estimates["peft_docs"]["all"],
        owner={m: estimates["followup"][m]["owner"] for m in ("q05", "q7")},
        history=estimates["history"],
        contexts=estimates["timing"]["q7"],
        recovery={
            m: {
                dataset: {
                    group: {k: rec[k] for k in ("n", "any", "f1", "em")} for group, rec in study.items()
                }
                for dataset, study in estimates["recovery"][m].items()
            }
            for m in ("q05", "q7")
        },
        rank={
            m: dict(
                free={
                    k: {t: rec[t] for t in ("kl", "same")} for k, rec in estimates["ceiling"][m].items()
                },
                share=estimates["ceiling"][m]["select64"]["retained"],
                files=estimates["budget"][m]["files"],
                limits={
                    str(r): estimates["budget"][m]["probes"][f"select{r}"]["max_rank"]
                    for r in (32, 64, 128)
                },
            )
            for m in estimates["ceiling"]
        },
    )


def generate(reports, out):
    raw = (ROOT / "analysis/explorer.html").read_text()
    assert raw.count("__DATA__") == 1
    body = json.dumps(model_data(reports), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    publish(out, raw.replace("__DATA__", body.replace("<", "\\u003c")).encode())
    print("Wrote local results explorer", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=ROOT / "reports")
    p.add_argument("--out", type=Path, default=ROOT / "artifacts/explorer.html")
    a = p.parse_args()
    generate(a.reports, a.out)
