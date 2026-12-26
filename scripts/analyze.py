"""Recompute confidence intervals, export plot data and produce the study summary."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from analysis.feedback import recovery
from analysis.outcomes import conditional, paired_outcomes, sql_base, sql_budget, sql_execution
from analysis.records import AUX, EVIDENCE, METHODS, MODELS, ROOT, TASKS, Study, aux
from analysis.statistics import direction_profile, full, sensitivity, setup_costs
from src.records import publish
from src.spectral import audit, output_zero, parity_audit


def spreadsheet(path, rows):
    dest = io.StringIO(newline="")
    writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    publish(path, dest.getvalue().encode())


def compact(s, summary):
    data = []
    for i, model in enumerate(MODELS):
        for j, task in enumerate(TASKS):
            for method in METHODS:
                item = dict(model=model, task=task, method=method, n=s.tokens.shape[-1])
                for k in [
                    "kl",
                    "tv",
                    "flip",
                    "same",
                    "score",
                    "steps",
                    "eos",
                    "em",
                    "valid",
                    "name",
                    "first_kl",
                ]:
                    m = s(k, method)[i, j]
                    item[k] = "" if np.isnan(m).all() else float(m.mean())
                trace = s("kl_sum", method)[i, j]
                sizes = s("n", method)[i, j]
                item["weighted_by_steps"] = float(trace.sum() / sizes.sum())
                item["kl_median"] = float(np.median(s("kl", method)[i, j]))
                item["kl_p90"] = float(np.quantile(s("kl", method)[i, j], 0.9))
                data.append(item)
    changes = []
    for k, cell in summary["primary"]["cells"].items():
        model, task = k.split("-")
        for key, triplet in cell.items():
            if key == "score" or key in ("kl", "same", "flip", "tv"):
                x, lo, hi = triplet
                _, a, b = summary["cluster"]["cells"][k][key]
                changes.append(
                    dict(
                        model=model,
                        task=task,
                        metric=key,
                        frames_minus_raw=x,
                        prompt_lo=lo,
                        prompt_hi=hi,
                        cluster_lo=a,
                        cluster_hi=b,
                    )
                )
    return data, changes


def timing(summary):
    rows = []
    for model in AUX:
        for length, r in sorted(summary["timing"][model].items(), key=lambda z: int(z[0])):
            for kind in ["switch", "decode"]:
                for tag, (med, l, h) in r[kind].items():
                    rows.append(
                        dict(
                            model=model,
                            device=r["device"],
                            length=length,
                            stage=kind,
                            method=tag,
                            median_ms=med,
                            q1_ms=l,
                            q3_ms=h,
                        )
                    )
    return rows


def differences(s):
    result = []
    for i, model in enumerate(MODELS):
        for j, task in enumerate(TASKS):
            for writer in np.unique(s.writers[i, j]):
                sub = s.writers[i, j] == writer
                for m in METHODS:
                    x = dict(
                        model=model,
                        task=task,
                        writer=writer,
                        reader=s.readers[i, j, 0],
                        method=m,
                        n=int(sub.sum()),
                    )
                    for k in ("kl", "tv", "flip", "score", "same", "eos", "steps"):
                        x[k] = float(s(k, m)[i, j, sub].mean())
                    result.append(x)
    return result


def generate(root, dest):
    summary = full(root)
    s = Study(root)
    summary["sensitivity"] = sensitivity(s)
    summary["code_diagnostics"] = {
        k: audit(transverse=flag) for k, flag in [("inside", False), ("transverse", True)]
    }
    summary["code_diagnostics"]["output_zero"] = output_zero()
    summary["code_diagnostics"]["unequal_rank"] = parity_audit()
    summary["reference_predictions"] = int(s("n", "native").sum())
    summary["direction_wins"] = sum(float(v[1]) < 0 for v in summary["primary"]["directions"].values())
    summary["mean_agreement_switches"] = int(s("same", "frame").sum() - s("same", "raw").sum())
    summary["peft-setup"] = setup_costs(aux("q7", root))
    summary["peft-time"] = {}
    for metric in ["write", "first", "remaining", "total"]:
        summary["peft-time"][metric] = {}
        for name in ["replay", "raw", "compiled", "hooks"]:
            timings = [x[name][metric] for x in aux("q7", root)["peft-time"]["replicates"]]
            summary["peft-time"][metric][name] = np.quantile(timings, [0.5, 0.25, 0.75]).tolist()
    data, changes = compact(s, summary)
    grades, summary["grade_changes"] = paired_outcomes(s, root)
    summary["conditional"] = dict(prompt=conditional(s), cluster=conditional(s, clustered=True))
    summary["recovery"] = {m: recovery(m, root) for m in AUX}
    summary["sql_budget"], budgets = sql_budget(root)
    summary["sql_execution"] = sql_execution(s, root)
    summary["sql_base"] = sql_base(root)
    spreadsheet(dest / "sql-base.csv", summary["sql_base"])
    spreadsheet(dest / "sql-budget.csv", budgets)
    spreadsheet(dest / "outcomes.csv", grades)
    spreadsheet(dest / "cells.csv", data)
    spreadsheet(dest / "contrasts.csv", changes)
    spreadsheet(dest / "writers.csv", differences(s))
    spreadsheet(dest / "directions.csv", direction_profile(s))
    spreadsheet(dest / "timings.csv", timing(summary))
    publish(
        dest / "estimates.json",
        (json.dumps(summary, allow_nan=False, sort_keys=True, indent=2) + "\n").encode(),
    )
    main = summary["primary"]
    print("KL reduction", main["relative_kl"]["raw"])
    print("Agreement change", main["contrasts"]["same"]["raw"])
    print("Count of writer-reader pairs with lower KL", summary["direction_wins"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=EVIDENCE)
    p.add_argument("--out", type=Path, default=ROOT / "reports")
    args = p.parse_args()
    generate(args.root, args.out)
