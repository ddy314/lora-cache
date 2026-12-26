"""Write manuscript tables and in-text estimates directly from paired measurements."""

import argparse
from pathlib import Path

import numpy as np

from analysis.records import (
    AUX,
    BACKBONES,
    BASIC,
    EVIDENCE,
    LABELS,
    LAYOUTS,
    LENGTHS,
    METHODS,
    MODELS,
    ROOT,
    SIZES,
    TASK_NAMES,
    TASKS,
    Study,
    aux,
    read,
)
from src.records import publish

DEST = ROOT / "paper/tables"
RULE = r"\midrule"
BOLD = r"\textbf"
MINT = r"\color{deep}"


def size(m):
    return SIZES[MODELS.index(m)]


def label(m):
    return LABELS[METHODS.index(m)]


def bold(t):
    return BOLD + "{" + str(t) + "}"


def pct(value, n=1):
    return f"{value * 100:.{n}f}"


def mn(value, n=2):
    return f"{value * 1000:.{n}f}"


def pm(v, decimals=1):
    # Use a real minus sign in TeX and suppress numerical negative zero.
    y = round(v, decimals)
    return f"\u0024{(y or 0.0):.{decimals}f}\u0024"


def interval(triplet, multiplier=100, decimals=1, point=True):
    x, l, h = [round(v * multiplier, decimals) or 0.0 for v in triplet]
    center = f"{x:.{decimals}f}" + r"\," if point else ""
    return r"$" + center + f"[{l:.{decimals}f},{h:.{decimals}f}]$"


def header(n, t):
    return r"\multicolumn{" + str(n) + r"}{c}{" + t + "}"


def table(dest, name, fmt, rows):
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + fmt + r"@{}}", r"\toprule"]
    for row in rows:
        if isinstance(row, str):
            lines.append(row)
        else:
            lines.append(" & ".join(map(str, row)) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    publish(dest / (name + ".tex"), ("\n".join(lines) + "\n").encode())


def iter_cells(s):
    for i, m in enumerate(s.models):
        for j, t in enumerate(TASKS):
            yield i, j, m, t, size(m) if not j else "", TASK_NAMES[j]


def mains(s, summary, dest):
    rows = [
        [
            "",
            "",
            header(4, "KL (millinats)"),
            header(2, r"Same (\%)"),
            header(3, r"Task score ($\times100$)"),
        ],
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(l){9-11}",
        [
            "Model",
            "Task",
            "Raw",
            "Last 32",
            "Token",
            "Frames",
            "Raw",
            "Frames",
            "Replay",
            "Raw",
            "Frames",
        ],
        RULE,
    ]
    for i, j, m, t, model, task in iter_cells(s):
        if i and not j:
            rows.append(RULE)

        def val(k, name):
            return s(k, name)[i, j].mean()

        rows.append(
            [
                model,
                task,
                *[mn(val("kl", kind)) for kind in ("raw", "tail32", "matched", "frame")],
                *[pct(val("same", kind)) for kind in BASIC[1:]],
                *[pct(val("score", kind)) for kind in BASIC],
            ]
        )
    table(dest, "main", "ll" + "r" * 9, rows)

    p = summary["primary"]
    pooled = p["pooled"]
    rows = [["History", "KL", "TV", "Flip", "Same"], RULE]
    for name in ("raw", "tail32", "pre", "neutral", "rebase", "matched", "r8", "frame", "self"):
        if name in ("matched", "self"):
            rows.append(RULE)
        cells = [label(name), mn(pooled["kl"][name][0])] + [
            pct(pooled[k][name][0], 2 if k != "same" else 1) for k in ("tv", "flip", "same")
        ]
        rows.append([bold(x) for x in cells] if name == "frame" else cells)
    table(dest, "pooled", "lrrrr", rows)

    rows = [["Model", "Task", "KL reduction", "Cluster CI", "Same", "Task score"], RULE]
    for i, j, m, t, model, task in iter_cells(s):
        if i and not j:
            rows.append(RULE)
        one = p["cells"][m + "-" + t]
        group = summary["cluster"]["cells"][m + "-" + t]

        def improvement(x):
            return [-x[0], -x[2], -x[1]]

        rows.append(
            [
                model,
                task,
                interval(improvement(one["kl"]), 1000),
                interval(improvement(group["kl"]), 1000, point=False),
                interval(one["same"]),
                interval(one["score"]),
            ]
        )
    table(dest, "effects", "llrrrr", rows)

    rows = [
        [
            "Model",
            "Task",
            *[label(k) for k in ("raw", "pre", "neutral", "rebase", "r8", "frame", "self")],
        ],
        RULE,
    ]
    for i, j, m, t, model, task in iter_cells(s):
        if i and not j:
            rows.append(RULE)
        rows.append(
            [
                model,
                task,
                *[
                    mn(s("kl", k)[i, j].mean())
                    for k in ("raw", "pre", "neutral", "rebase", "r8", "frame", "self")
                ],
            ]
        )
    table(dest, "alternatives", "ll" + "r" * 7, rows)

    rows = [["History", "Mean", "Step", "First", "Trimmed", "Median", "90th", "99th", "Max"], RULE]
    data = summary["sensitivity"]["metrics"]
    for name in ("raw", "tail32", "pre", "neutral", "rebase", "matched", "r8", "frame", "self"):
        rows.append(
            [
                label(name),
                *[
                    mn(data[name][k])
                    for k in ("mean", "weighted", "first", "lower95", "p50", "p90", "p99", "worst")
                ],
            ]
        )
    table(dest, "tails", "l" + "r" * 8, rows)


def models(root, summary, dest):
    rows = [
        ["Backbone", "Size", "Experts", "Rank", "Tuned layers", "$L$", "$h$", "$g$", "$d$", "MiB"],
        RULE,
    ]
    precision = [
        ["Model", "PEFT max", "Split KL", "Self KL", "Direct KL", "Fold KL", "Cap (\\%)", "Cond."],
        RULE,
    ]
    shape = [
        ["", "", header(3, "Base exact"), header(3, "Joint fit")],
        r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
        [
            "Model",
            "$b$",
            "First, $+b$",
            "Later, $+0$",
            "Later, $+b$",
            "First, $+b$",
            "Later, $+0$",
            "Later, $+b$",
        ],
        RULE,
    ]
    for m in MODELS:
        data = aux(m, root)
        L, h, g, d = LAYOUTS[m]
        r = data["width"]["ranks"]
        rows.append(
            [
                BACKBONES[MODELS.index(m)],
                size(m),
                len(r),
                r[0],
                "Attention" if r[0] == 8 else "All linear",
                L,
                h,
                g,
                d,
                f"{4 * L * h * d * (2 * d + 1) / 2**20:.2f}",
            ]
        )
        geo = summary["geometry"][m]
        b = str(geo["extra"])
        shape.append(
            [
                size(m),
                b,
                *[
                    pct(geo[group][mode][width], 2)
                    for mode in ("anchored", "free")
                    for group, width in [("first", b), ("later", "0"), ("later", b)]
                ],
            ]
        )
        par = data["parity"]
        comps = list(par["adapters"].values())
        precision.append(
            [
                size(m),
                f"{max(x['peft']['max'] for x in comps):.3f}",
                mn(data["calibration"]["impl_split_kl"], 3),
                mn(np.mean([x["self"]["kl"] for x in comps]), 3),
                mn(np.mean([x["kl"] for x in par["virtual"][1:]]), 3),
                mn(np.mean([x["fold"]["kl"] for x in comps]), 3),
                pct(np.mean([x["clipped"] for x in data["frames"]])),
                f"{max(x['condition'] for x in data['frames']):.2f}",
            ]
        )
    table(dest, "banks", "llrrlrrrrr", rows)
    table(dest, "width", "lr" + "r" * 6, shape)
    table(dest, "precision", "l" + "r" * 7, precision)


def controls(summary, dest):
    panels = [
        ("raw", "Raw reuse"),
        ("oracleK", "Replay keys"),
        ("oracleV", "Replay values"),
        ("oracleKframe", "Replay keys + frames"),
        None,
        ("encode", "Encode only"),
        ("decode", "Decode only"),
        ("wrong", "Reverse direction"),
        ("matched", "Token fit"),
        ("chat8", "Chat only"),
        ("r8", "Packed only"),
        ("nobias8", "No intercept"),
        ("naive8", "Truncate coefficients"),
        None,
        ("mix0", "Offset only"),
        ("mix1", "Rank 1"),
        ("mix2", "Rank 2"),
        ("mix4", "Rank 4"),
        ("frame", "Frames (rank 8)"),
        ("mix16", "Rank 16"),
        ("mix32", "Rank 32"),
        ("mix256", "Full rank"),
        None,
        ("pair8", "Directed rank 8, capped"),
        ("free8", "Directed rank 8"),
        ("pair16", "Directed rank 16, capped"),
        ("free16", "Directed rank 16"),
        ("pairD", "Directed dense"),
        ("ridgeKV", "Directed token KV"),
    ]
    rows = [
        ["", *[header(4, size(m)) for m in AUX]],
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        ["Prefix", *list(TASK_NAMES), "Mean", *list(TASK_NAMES), "Mean"],
        RULE,
    ]
    for entry in panels:
        if entry is None:
            rows.append(RULE)
            continue
        name, desc = entry
        cells = [
            desc,
            *[
                mn(summary["followup"][m]["controls"][t][name][0])
                if name in summary["followup"][m]["controls"][t]
                else ""
                for m in AUX
                for t in [*TASKS, "all"]
            ],
        ]
        rows.append([bold(x) for x in cells] if name == "frame" else cells)
    table(dest, "probes", "l" + "r" * 8, rows)
    rows = [["Fit", "Radius", *[size(m) for m in AUX]], RULE]
    for k, name, cap in [
        ("pair8", "Rank 8", "0.65"),
        ("free8", "Rank 8", "Free"),
        ("pair16", "Rank 16", "0.65"),
        ("free16", "Rank 16", "Free"),
        ("pairD", "Dense", "Free"),
        ("ridgeKV", "Keys and values", "Free"),
    ]:
        rows.append(
            [
                name,
                cap,
                *[
                    interval(summary["followup"][m]["directed"][k], 1000, 2)
                    if k in summary["followup"][m]["directed"]
                    else ""
                    for m in AUX
                ],
            ]
        )
    table(dest, "directed", "llrr", rows)

    rows = [
        [
            "Model",
            "Corpus",
            "Initial",
            "Mass",
            header(2, "Head error"),
            header(3, "Output KL"),
            "KL reduction",
        ],
        r"\cmidrule(lr){5-6}\cmidrule(lr){7-9}",
        ["", "", "", r"(\%)", "Raw", "Frames", "Raw", "Frames", "Reset", "[95\\% CI]"],
        RULE,
    ]
    for m in AUX:
        if m != AUX[0]:
            rows.append(RULE)
        for t, name in [("coqa", "CoQA"), ("bfcl", "BFCL")]:
            d = summary["followup"][m]["owner"][t]
            for kind in ("foreign", "local"):
                z = d[kind]
                rows.append(
                    [
                        size(m) if kind == "foreign" and t == "coqa" else "",
                        name if kind == "foreign" else "",
                        "Other" if kind == "foreign" else "Own",
                        pct(z["foreign"]),
                        *[pct(z[key] / z["energy"], 3) for key in ("r", "f")],
                        *[mn(z[key]) for key in ("raw", "frame", "clean")],
                        interval(d["gain_" + kind], 1000),
                    ]
                )
    table(dest, "ownership", "lll" + "r" * 7, rows)

    rows = [["Model", "Corpus", "Turns", "Other", "Own", "Difference [95\\% CI]"], RULE]
    for m in AUX:
        for t, name in [("coqa", "CoQA"), ("bfcl", "BFCL")]:
            d = summary["followup"][m]["owner"][t]
            rows.append(
                [
                    size(m) if t == "coqa" else "",
                    name,
                    d["n"],
                    pm(d["gain_foreign"][0] * 1e3, 2),
                    pm(d["gain_local"][0] * 1e3, 2),
                    interval(d["interaction"], 1000, 2),
                ]
            )
    table(dest, "interaction", "llrrrr", rows)


def downstream(summary, dest):
    rows = [
        ["Model", "History", "Two pages", "Both support", "Same call", "Same answer", "EM", "F1"],
        RULE,
    ]
    for m in AUX:
        if m != AUX[0]:
            rows.append(RULE)
        z = summary["followup"][m]["lookup"]
        for k in BASIC:
            rows.append(
                [
                    size(m) if k == "native" else "",
                    label(k),
                    *[
                        pct(z[v][k])
                        for v in ("valid_pair", "both", "same_second", "same_answer", "em", "f1")
                    ],
                ]
            )
    table(dest, "lookup", "ll" + "r" * 6, rows)
    rows = [
        ["", "", header(2, "KL"), header(2, r"Same (\%)"), header(3, r"F1 ($\times100$)")],
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-9}",
        ["Model", "Length", "Raw", "Frames", "Raw", "Frames", "Replay", "Raw", "Frames"],
        RULE,
    ]
    for m in AUX:
        if m != AUX[0]:
            rows.append(RULE)
        for k, l in [("short", "4--8k"), ("long", "8--16k"), ("all", "All")]:
            z = summary["followup"][m]["document"][k]
            rows.append(
                [
                    size(m) if k == "short" else "",
                    l,
                    *[mn(z["kl"][v]) for v in BASIC[1:]],
                    *[pct(z["same"][v]) for v in BASIC[1:]],
                    *[pct(z["score"][v]) for v in BASIC],
                ]
            )
    table(dest, "document", "ll" + "r" * 7, rows)

    rows = [
        ["", "", header(4, "96 tokens"), header(4, "256 tokens")],
        r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
        ["Reader", "History", *(["EOS", "Valid", "Score", "Same"] * 2)],
        RULE,
    ]
    for k, nm in [("sql", "SQL 1"), ("sql2", "SQL 2"), ("base", "Base")]:
        if k != "sql":
            rows.append(RULE)
        data = summary["longer"][k]
        for method in BASIC if k != "base" else ["native"]:
            rows.append(
                [
                    nm if method == "native" else "",
                    label(method),
                    *[
                        pct(data[tag + stat][method])
                        for tag in ("short_", "")
                        for stat in ("eos", "valid", "score", "same")
                    ],
                ]
            )
    table(dest, "longer", "ll" + "r" * 8, rows)


def clocks(summary, dest):
    rows = [
        ["", "", header(2, "Write"), header(5, "First token after handoff"), header(4, "Next token")],
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-9}\cmidrule(l){10-13}",
        [
            "Size",
            "$n$",
            "Raw",
            "VF",
            "Replay",
            "Raw",
            "Last 32",
            "Map",
            "VF",
            "Raw",
            "VF",
            "Merge",
            "Fold",
        ],
        RULE,
    ]
    for model in AUX:
        if model != AUX[0]:
            rows.append(RULE)
        for n in LENGTHS:
            rec = summary["timing"][model][str(n)]
            sw = rec["switch"]
            de = rec["decode"]
            rows.append(
                [
                    size(model) if n == LENGTHS[0] else "",
                    f"{n:,}",
                    *[
                        f"{sw[k][0]:.1f}"
                        for k in (
                            "write",
                            "write_frame",
                            "replay",
                            "raw",
                            "tail32",
                            "materialize",
                            "frame",
                        )
                    ],
                    *[f"{de[k][0]:.2f}" for k in ("raw", "frame", "merge", "fold")],
                ]
            )
    table(dest, "time", "l" + "r" * 12, rows)
    rows = [["Implementation", "Write", "First token", "Next 15", "Complete"], RULE]
    for tag, l in [
        ("replay", "Replay"),
        ("raw", "Raw reuse"),
        ("hooks", "Frame hooks"),
        ("compiled", "Compiled LoRA"),
    ]:

        def stat(k):
            x, lo, hi = summary["peft-time"][k][tag]
            return "$" + rf"{x:.0f}\,[{lo:.0f},{hi:.0f}]$"

        rows.append([l, *[stat(k) for k in ("write", "first", "remaining", "total")]])
    table(dest, "peft", "lrrrr", rows)


def deployment(summary, dest):
    rows = [
        ["Size", "Corpus", "Read", "Raw", "Chain 8", "Chain D", "Chain F", "Keep 8", "Keep D", "Frames"],
        RULE,
    ]
    for m in AUX:
        for t, corpus in [("coqa", "CoQA"), ("bfcl", "BFCL")]:
            if m != AUX[0] or t != "coqa":
                rows.append(RULE)
            z = summary["followup"][m]["rewrite"][t]
            names = ("raw", "chain8", "chainD", "chainF", "archive8", "archiveD", "frame")
            for group, title in [
                ("first", "First"),
                ("other", "Later"),
                ("return", "Return"),
                # The all-turn mean in the report mixes different transfer types.
            ]:
                cells = [mn(z[group]["kl"][tag][0]) for tag in names]
                rows.append(
                    [
                        size(m) if group == "first" else "",
                        corpus if group == "first" else "",
                        title,
                        *cells,
                    ]
                )
    table(dest, "rewrite", "lll" + "r" * 7, rows)
    rows = [
        [
            "Size",
            "Corpus",
            "Chain 8",
            "Chain D",
            "Chain F",
            "Chain $-$ Keep (8)",
            "Chain $-$ Keep (D)",
        ],
        RULE,
    ]
    for m in AUX:
        for t, title in [("coqa", "CoQA"), ("bfcl", "BFCL")]:
            z = summary["followup"][m]["rewrite"][t]
            rows.append(
                [
                    size(m) if t == "coqa" else "",
                    title,
                    *[pct(z["drift"][k], 4) for k in ("chain8", "chainD", "chainF")],
                    *[interval(z["return"]["chain_minus_keep"][k], 1000) for k in ("8", "D")],
                ]
            )
    table(dest, "returns", "llrrrrr", rows)
    rows = [["Context", "Method", "KL", "TV", "Flip", "Same", "F1", "First", "Total"], RULE]
    for k, g in [("short", "4--8k"), ("long", "8--16k"), ("all", "All")]:
        if k != "short":
            rows.append(RULE)
        z = summary["peft_docs"][k]
        for name, title in [
            ("replay", "Replay"),
            ("raw", "Raw"),
            ("hooks", "Hooks"),
            ("compiled", "Compiled"),
        ]:
            rows.append(
                [
                    g if name == "replay" else "",
                    title,
                    mn(z["kl"][name]),
                    *[
                        pct(z[key][name], 2 if key == "tv" else 1)
                        for key in ("tv", "flip", "same", "f1")
                    ],
                    *[f"{z[key][name][0]:,.0f}" for key in ("first", "total")],
                ]
            )
    table(dest, "peft-docs", "ll" + "r" * 7, rows)


def retrieval(summary, dest):
    rows = [
        [
            "Model",
            "First",
            "$n$",
            "Cache",
            "Valid",
            "Any",
            "Both",
            "Same call",
            "Same answer",
            "EM",
            "F1",
        ],
        RULE,
    ]
    paths = [
        ["", "", "", header(2, "Raw call"), header(2, "Frame call"), header(2, "Hidden")],
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule{8-9}",
        ["Model", "First", "$n$", "Raw", "Frames", "Raw", "Frames", "Raw", "Frames"],
        RULE,
    ]
    contrasts = [["Model", "First", "Live", "Transcript", "Cache", "Hidden"], RULE]
    counts = [["Model", "First", "Method", "Format", "Function", "Fields", "Title", "Valid"], RULE]
    for m in ("q05",):
        if m != AUX[0]:
            paths.append(RULE)
            contrasts.append(RULE)
            counts.append(RULE)
        group = summary["recovery"][m]["new"]
        for kind, lbl in [("all", "All"), ("rejected", "Rejected"), ("accepted", "Accepted")]:
            if m != AUX[0] or kind != "all":
                rows.append(RULE)
            z = group[kind]
            for k in BASIC:
                left = [size(m) if kind == "all" else "", lbl, z["n"]] if k == "native" else ["", "", ""]
                rows.append(
                    [
                        *left,
                        label(k),
                        *[
                            pct(z[key][k])
                            for key in ("accepted", "any", "both", "second", "same", "em", "f1")
                        ],
                    ]
                )
            title = size(m) if kind == "all" else ""
            keys = ["raw", "raw_on_frame", "frame_on_raw", "frame", "raw_hidden", "frame_hidden"]
            paths.append([title, lbl, z["n"], *[pct(z["f1"][key]) for key in keys]])
            contrasts.append(
                [
                    title,
                    lbl,
                    *[
                        interval(z["f1"]["contrast"][key])
                        for key in ("live", "transcript", "cache", "hidden")
                    ],
                ]
            )
            for j, method in enumerate(["first"] if kind == "all" else BASIC):
                reasons = z["reasons"][method]
                counts.append(
                    [
                        title,
                        "All" if method == "first" else lbl if j == 0 else "",
                        "Initial call" if method == "first" else label(method),
                        *[
                            reasons.get(key, 0)
                            for key in ("format", "function", "arguments", "title", "accepted")
                        ],
                    ]
                )
    table(dest, "newcalls", "llrl" + "r" * 7, rows)
    table(dest, "paths", "ll" + "r" * 7, paths)
    table(dest, "channels", "llrrrr", contrasts)
    table(dest, "reasons", "lll" + "r" * 5, counts)


def free_budget(summary, dest):
    rows = [
        ["", "", header(2, "KL (millinats)"), header(2, "Same (\\%)"), "", ""],
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        ["Model", "Limit", "Even", "Selected", "Even", "Selected", "Retained (\\%)", "KL gap"],
        RULE,
    ]
    for m in ("q05",):
        if m != AUX[0]:
            rows.append(RULE)
        results = summary["ceiling"][m]
        for r in ("32", "64", "128"):
            a, b = results["even" + r], results["select" + r]
            rows.append(
                [
                    size(m) if r == "32" else "",
                    r,
                    mn(a["kl"][0]),
                    mn(b["kl"][0]),
                    pct(a["same"][0]),
                    pct(b["same"][0]),
                    interval(b["retained"]),
                    interval(b["minus_even"]["kl"], 1000, 2),
                ]
            )
    table(dest, "rank-free", "l" + "r" * 7, rows)


def grades(summary, dest):
    stats = summary["conditional"]["prompt"]
    rows = [
        ["", header(2, "Replay passed"), header(2, "Replay failed"), "All"],
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-6}",
        ["History", "Lost", "Rate (\\%)", "Repaired", "Rate (\\%)", "Grade changes"],
        RULE,
    ]
    for m in ("raw", "tail32", "pre", "neutral", "rebase", "matched", "r8", "frame", "self"):
        if m in ("matched", "self"):
            rows.append(RULE)
        row = [label(m)]
        changed = 0
        for k in ("lost", "repaired"):
            count = stats[k]["counts"][m]
            row.extend([count, pct(stats[k]["rates"][m][0], 2)])
            changed += count
        rows.append([*row, changed])
    table(dest, "grades", "lrrrrr", rows)


def ceilings(summary, dest):
    rows = [
        ["Model", "Limit", "$K$", "Rank", "Even", "Selected", "Retained (\\%)", "Selected $-$ even"],
        RULE,
    ]
    for m in ("q05",):
        if m != AUX[0]:
            rows.append(RULE)
        probes = summary["budget"][m]["probes"]
        for limit in ("32", "64", "128"):
            z = probes["select" + limit]
            even = probes["even" + limit]
            rows.append(
                [
                    size(m) if limit == "32" else "",
                    limit,
                    z["directions"],
                    z["max_rank"],
                    mn(even["kl"][0]),
                    mn(z["kl"][0]),
                    interval(z["retained"]),
                    interval(z["minus_even"], 1000, 2),
                ]
            )
    table(dest, "ceiling", "l" + "r" * 7, rows)
    rows = [["Model", "Format", "Allocation", "Max rank", "MiB", "Saved (\\%)", "TV", "Agree"], RULE]
    for m in ("q05",):
        if m != AUX[0]:
            rows.append(RULE)
        group = summary["budget"][m]["files"]
        for k, name in [("compiled", "Eight per head"), ("compiled64", "Limit 64")]:
            z = group[k]
            if z["tv"] < 1e-4:
                mantissa, exp = f"{z['tv']:.2e}".split("e")
                tv = f"\u0024{mantissa}\\times 10^{{{int(exp)}}}\u0024"
            else:
                tv = f"{z['tv']:.5f}"
            rows.append(
                [
                    size(m) if k == "compiled" else "",
                    ("FP32" if m == "q05" else "BF16") if k == "compiled" else "",
                    name,
                    z["max_rank"],
                    f"{z['mib']:.1f}",
                    pct(1 - z["mib"] / group["compiled"]["mib"]) if k == "compiled64" else "",
                    tv,
                    f"{int(round(64 * (1 - z['flip'])))}/64",
                ]
            )
    table(dest, "export", "lll" + "r" * 5, rows)


def numbers(s, summary, root, dest):
    p = summary["primary"]
    changes = p["contrasts"]
    metrics = summary["sensitivity"]
    ptime = summary["peft-time"]
    setup = summary["peft-setup"]
    delay = summary["timing"]["q7"]["16384"]["switch"]
    geo = list(summary["geometry"].values())
    later = [v["later"]["anchored"][str(v["extra"])] for v in geo]
    first = [v["first"]["anchored"][str(v["extra"])] for v in geo]

    def endpoints(x):
        return r"$" + f"{100 * x[1]:.1f}" + r"\%$ to $" + f"{100 * x[2]:.1f}" + r"\%$"

    def val(k, m, n=1):
        return pct(p["pooled"][k][m][0], n)

    def ci(x):
        return r"$" + f"{100 * x[1]:.1f}" + r"$ to $" + f"{100 * x[2]:.1f}" + r"$"

    macros = {
        "rawKL": mn(p["pooled"]["kl"]["raw"][0]),
        "frameKL": mn(p["pooled"]["kl"]["frame"][0]),
        "KLgap": pct(p["relative_kl"]["raw"][0]),
        "KLinterval": endpoints(p["relative_kl"]["raw"]),
        "clusterInterval": endpoints(summary["cluster"]["relative_kl"]["raw"]),
        "vsToken": pct(p["relative_kl"]["matched"][0]),
        "vsTail": pct(p["relative_kl"]["tail32"][0]),
        "vsPacked": pct(p["relative_kl"]["r8"][0]),
        "rawMatch": val("same", "raw"),
        "frameMatch": val("same", "frame"),
        "matchChange": pct(changes["same"]["raw"][0]),
        "matchInterval": ci(changes["same"]["raw"]),
        "rawFlip": val("flip", "raw", 2),
        "frameFlip": val("flip", "frame", 2),
        "extraMatches": str(summary["mean_agreement_switches"]),
        "totalPositions": f"{summary['reference_predictions']:,}",
        "improvedPairs": str(summary["direction_wins"]),
        "totalPairs": str(len(p["directions"])),
        "betterPrompts": pct(metrics["win"]),
        "betterCells": str(sum(v["kl"][0] < 0 for v in p["cells"].values())),
        "sureCells": str(sum(v["kl"][2] < 0 for v in p["cells"].values())),
        "leaveOutMin": mn(min(metrics["leave_bank_out"]), 1),
        "leaveOutMax": mn(max(metrics["leave_bank_out"]), 1),
        "firstMax": pct(np.ceil(max(first) * 10000) / 10000, 2),
        "laterMin": pct(min(later)),
        "laterMax": pct(max(later)),
        "longReplay": f"{delay['replay'][0]:,.0f}",
        "longRaw": f"{delay['raw'][0]:.1f}",
        "longFrame": f"{delay['frame'][0]:.1f}",
        "longMap": f"{delay['materialize'][0]:.1f}",
        "longRatio": f"{delay['replay'][0] / delay['frame'][0]:.1f}",
        "peftTokens": f"{aux('q7', root)['peft-time']['n']:,}",
        "readerCalibration": f"{setup['calibration_seconds']:.1f}",
        "readerExport": f"{setup['export_seconds']:.1f}",
        "equivalentRequests": f"{setup['equivalent_requests']:.0f}",
        "peftRatio": f"{ptime['first']['replay'][0] / ptime['first']['compiled'][0]:.1f}",
        "peftTotalRatio": f"{ptime['total']['replay'][0] / ptime['total']['compiled'][0]:.2f}",
        "peftReplay": f"{ptime['first']['replay'][0]:,.0f}",
        "peftRaw": f"{ptime['first']['raw'][0]:.0f}",
        "peftFrame": f"{ptime['first']['compiled'][0]:.0f}",
        "compiledAgree": str(int(round(64 * (1 - aux("q7", root)["compiled"]["comparison"]["flip"])))),
        "compiledTV": pct(aux("q7", root)["compiled"]["comparison"]["tv"], 2),
        "compiledMB": f"{np.mean([d['bytes'] for d in aux('q7', root)['compiled']['experts'].values()]) / 2**20:.1f}",
        "ownMatch": val("same", "self"),
    }
    assert len(p["directions"]) == 30
    assert s("same", "frame").sum() - s("same", "raw").sum() == summary["mean_agreement_switches"]
    publish(
        dest / "numbers.tex",
        "".join(r"\newcommand{" + "\\" + k + "}{" + v + "}\n" for k, v in macros.items()).encode(),
    )


def history_table(summary, dest):
    rows = [
        ["Size", "Corpus", "Opening", "RR", "FR", "RF", "FF", "Read effect", "History effect"],
        RULE,
    ]
    for m in summary["history"]:
        for task, display in (("coqa", "CoQA"), ("bfcl", "BFCL")):
            if m != AUX[0] or task != "coqa":
                rows.append(RULE)
            for group, label in (
                ("foreign", "Inherited"),
                ("local", "Own"),
                ("interaction", "Difference"),
            ):
                result = summary["history"][m][task][group]
                rows.append(
                    [
                        size(m) if group == "foreign" else "",
                        display if group == "foreign" else "",
                        label,
                        *[pm(1000 * result[k][0], 2) for k in ("RR", "FR", "RF", "FF")],
                        interval(result["read"], 1000, 2),
                        interval(result["history"], 1000, 2),
                    ]
                )
    table(dest, "history", "lll" + "r" * 6, rows)


def seed_table(reports, dest):
    seeds = read(reports / "training-seeds.json")
    rows = [
        [
            "Seed",
            header(3, "Training overlap"),
            header(2, "Single handoff"),
            header(2, "Initial writer"),
        ],
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
        ["", "Tool", "SQL", "QA", "KL reduction", "Same", "CoQA", "BFCL"],
        RULE,
    ]
    for seed in (1203, 2203, 3203, 4203):
        r = seeds[str(seed)]
        p = r["primary"]
        rows.append(
            [
                str(seed),
                *[r["overlap"][k] for k in TASKS],
                interval(p["reduction"]),
                interval(p["change"]),
                *[interval(r["roles"][t]["interaction"], 1000, 1) for t in ("coqa", "bfcl")],
            ]
        )
    table(dest, "seeds", "lrrrrrrr", rows)


def generate(root, reports, dest):
    s = Study(root)
    stats = read(reports / "estimates.json")
    mains(s, stats, dest)
    models(root, stats, dest)
    controls(stats, dest)
    downstream(stats, dest)
    clocks(stats, dest)
    deployment(stats, dest)
    retrieval(stats, dest)
    free_budget(stats, dest)
    grades(stats, dest)
    ceilings(stats, dest)
    seed_table(reports, dest)
    history_table(stats, dest)
    numbers(s, stats, root, dest)
    print(f"Generated {len(list(dest.glob('*.tex')))} LaTeX inputs in {dest}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=EVIDENCE)
    p.add_argument("--reports", type=Path, default=ROOT / "reports")
    p.add_argument("--out", type=Path, default=DEST)
    args = p.parse_args()
    generate(args.root, args.reports, args.out)
