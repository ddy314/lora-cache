"""Generate the paper's quantitative figures from the checked records."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

from analysis.graphics import (
    AQUA,
    BLUE,
    CLOUD,
    DEEP,
    GREY,
    GRID,
    INK,
    LIGHT,
    PALE,
    PEACH,
    RUST,
    SOFT,
    TEAL,
    WASH,
    WHITE,
    arrow,
    axis,
    caption,
    export,
    figure,
    key,
    panel,
    rule,
    style,
    tidy,
)
from analysis.records import EVIDENCE, MODELS, ROOT, SIZES, Study, read


def overview(s):
    fig = figure(48)
    panel(fig, 0.7, 2.7, "a", "One history, three experts")
    panel(fig, 104, 2.7, "b", "Answers identical to full replay")
    rule(fig, 99.7, 1.1, 99.7, 46.5)
    # One standard key slot and one shared-space value slot at each position.
    a = axis(fig, 0, 5.6, 98, 42, True)
    left = 15
    track = 4.1
    spans = [
        (0, 9, "A writes", BLUE, "#DEE8F4"),
        (9, 15, "B adds", RUST, PEACH),
        (15, 19, "C takes over", DEEP, PALE),
    ]
    for i, j, name, color, fill in spans:
        x0, x1 = left + i * track, left + j * track - 0.65
        center = (x0 + x1) / 2
        a.text(center, 3, name, ha="center", va="center", fontsize=7.1, color=color, weight="bold")
        a.plot([x0, x1], [5.4] * 2, lw=1.05, color=color)
        for k in range(i, j):
            x = left + k * track
            a.add_patch(Rectangle((x, 7.25), track - 0.65, 4.25, fc=fill, ec=color, lw=0.62))
            a.add_patch(Rectangle((x, 12.55), track - 0.65, 4.25, fc=TEAL, ec=DEEP, lw=0.42))
    for y, name in [(9.4, "Keys"), (14.7, "Values")]:
        a.text(left - 2, y, name, va="center", ha="right", fontsize=7.0, color=INK)
    end = left + 19 * track - 0.65
    border = left + 15 * track - 0.325
    a.plot([border, border], [6.2, 21.1], color=GREY, lw=0.75, ls=(0, (2.3, 1.8)))
    for lo, hi, label in [
        (left, border - 1.1, "Stored rows stay unchanged"),
        (border + 1.1, end, "New rows"),
    ]:
        a.plot([lo, lo, hi, hi], [18.1, 19.1, 19.1, 18.1], color=LIGHT, lw=0.65)
        a.text((lo + hi) / 2, 21.9, label, ha="center", va="center", color=GREY, fontsize=6.7)
    # A read needs one transform regardless of how many experts wrote history.
    y0 = 29.6
    a.text(2.5, 25.8, "Read by C", va="center", fontsize=6.9, weight="bold", color=DEEP)
    a.plot([17.6, 95], [25.8, 25.8], lw=0.64, color=SOFT)
    for lo, hi, name, color, fg in [
        (2.5, 24.8, "Query from C", CLOUD, INK),
        (31, 62.9, "Ordinary attention", PALE, DEEP),
        (69, 95, "Decode the sum", DEEP, WHITE),
    ]:
        a.add_patch(Rectangle((lo, y0 - 1), hi - lo, 6.5, ec="none", fc=color))
        a.text(
            (lo + hi) / 2,
            y0 + 2.32,
            name,
            ha="center",
            va="center",
            fontsize=7,
            color=fg,
            fontweight="bold" if fg == WHITE else "normal",
        )
    for lo, hi in [(25.5, 30.15), (63.5, 68.1)]:
        arrow(a, (lo, y0 + 2.25), (hi, y0 + 2.25), color=GREY, scale=6.5)
    a.text(
        48.5,
        38.9,
        "Writers share one set of coordinates.",
        fontsize=6.65,
        color=GREY,
        ha="center",
        va="center",
    )
    key(fig, 122, 8.1, "Raw reuse", GREY, "o", False)
    key(fig, 148.7, 8.1, "Value frames", DEEP, "D")
    a = axis(fig, 119, 11, 59.6, 27.8)
    raw = 100 * s("same", "raw").mean(axis=(1, 2))
    frame = 100 * s("same", "frame").mean(axis=(1, 2))
    y = np.arange(len(s.models))[::-1]
    a.set_xlim(35, 89)
    a.set_ylim(-0.54, len(s.models) - 0.46)
    a.set_xticks([40, 50, 60, 70, 80], ["40", "50", "60", "70", "80"])
    a.set_yticks(y, [SIZES[MODELS.index(m)] for m in s.models], fontweight="bold")
    a.tick_params(axis="y", pad=5, length=0, labelsize=7)
    a.spines["left"].set_visible(False)
    a.set_xlabel("Exact sequence agreement (%)", labelpad=2.9)
    tidy(a, "x")
    for j, u, v in zip(y, raw, frame, strict=True):
        a.plot([u, v], [j, j], lw=2.1, color=AQUA, zorder=1)
        a.text(u - 2.3, j, f"{u:.1f}", ha="right", va="center", fontsize=6.7, color=GREY)
        a.text(
            v + 2.5, j, f"{v:.1f}", ha="left", va="center", fontsize=6.8, color=DEEP, fontweight="bold"
        )
    a.plot(raw, y, ls="none", marker="o", ms=4.6, mfc=WHITE, mec=GREY, mew=1.05, zorder=3)
    a.plot(frame, y, ls="none", marker="D", ms=4.65, mfc=DEEP, mec=WHITE, mew=0.55, zorder=3)
    return fig


def dimensions(summary):
    fig = figure(52)
    panel(fig, 0.7, 2.7, "a", "Same spectra, different costs")
    panel(fig, 61.2, 2.7, "b", "Measured cache mismatch")
    panel(fig, 123.9, 2.7, "c", "Fitting the readout")
    key(fig, 11, 8.6, "Inside", DEEP, "o", line=True)
    key(fig, 34, 8.6, "Outside", RUST, "s", False, line=True)
    a = axis(fig, 11.6, 14, 43.4, 27.8)
    data = summary["code_diagnostics"]["inside"]
    k, y0, y1 = np.array(data["tails"]).T
    for y, color, marker in [(y0, DEEP, "o"), (y1, RUST, "s")]:
        a.plot(
            k,
            y / y1[0] * 100,
            color=color,
            markevery=8,
            marker=marker,
            markersize=3.7,
            mfc=WHITE if marker == "s" else color,
            mew=0.9,
        )
    a.set(xlim=(-0.8, 32.8), ylim=(-6, 106), xticks=[0, 8, 16, 24, 32], yticks=[0, 25, 50, 75, 100])
    a.set_xlabel("Extra coordinates per KV head", labelpad=2.7)
    a.set_ylabel("Update energy lost (%)", labelpad=2.5)
    tidy(a)

    key(fig, 72.8, 8.6, "First layer", BLUE, "o", False)
    key(fig, 94.2, 8.6, "Later layers", DEEP, "D")
    a = axis(fig, 73.5, 14, 43.8, 27.8)
    ids = [m for m in MODELS if m in summary["geometry"]]
    ys = np.arange(len(ids))[::-1]
    a.set_xscale("log")
    a.set_xlim(0.007, 105)
    a.set_ylim(-0.59, len(ys) - 0.41)
    a.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    a.minorticks_off()
    a.set_yticks(ys, [SIZES[MODELS.index(m)] for m in ids])
    a.set_xlabel("Residual error at the rank budget (%)", labelpad=2.7)
    a.tick_params(axis="y", length=0, pad=3.5)
    a.spines[["left"]].set_visible(False)
    tidy(a, "x")
    for y, m in zip(ys, ids, strict=True):
        geo = summary["geometry"][m]
        u, v = [100 * geo[g]["anchored"][str(geo["extra"])] for g in ("first", "later")]
        a.plot([u, v], [y, y], color=SOFT, lw=1.7, zorder=1)
        a.plot(u, y, ls="none", marker="o", ms=4.3, mfc=WHITE, mec=BLUE, mew=1, zorder=3)
        a.plot(v, y, ls="none", marker="D", ms=4.5, mfc=DEEP, mec=WHITE, mew=0.45, zorder=3)

    a = axis(fig, 135, 14, 44.3, 27.8)
    labels = ["mix0", "mix1", "mix2", "mix4", "frame", "mix16", "mix32", "mix256"]
    x = np.arange(len(labels))
    a.axvspan(3.6, 4.4, color=PALE, zorder=0, ec="none")
    values = []
    for m, clr, mk, where in [("q05", BLUE, "o", 136.2), ("q7", DEEP, "D", 159.5)]:
        if m not in summary["followup"]:
            continue
        key(fig, where, 8.6, SIZES[MODELS.index(m)], clr, mk, m == "q7", line=True)
        obj = summary["followup"][m]["controls"]["all"]
        y = np.array([obj[q][0] for q in labels]) / obj["raw"][0] * 100
        values.extend(y)
        a.plot(
            x,
            y,
            linestyle="-",
            lw=1.15,
            marker=mk,
            color=clr,
            ms=3.8,
            mfc=WHITE if m == "q05" else clr,
            mec=clr,
            mew=0.9,
        )
    a.set_xticks(x, ["0", "1", "2", "4", "8", "16", "32", "Full"])
    a.set_ylabel("KL relative to raw (%)", labelpad=2.3)
    a.set_xlabel("Rank per KV head", labelpad=2.7)
    a.set_xlim(-0.35, len(x) - 0.67)
    a.set_ylim(0, max(80, np.ceil(max(values) / 20) * 20))
    a.set_yticks(np.arange(0, a.get_ylim()[1] + 0.1, 20))
    tidy(a)
    return fig


def ownership(summary):
    fig = figure(53)
    panel(fig, 0.7, 2.7, "a", "Change the first writer")
    panel(fig, 59.8, 2.7, "b", "Attention to foreign rows")
    panel(fig, 118.8, 2.7, "c", "Effect on the receiver")
    # At turn 2 C reads the same transcript and either owns or inherits the prefix.
    a = axis(fig, 0.6, 6, 55.2, 46, True)
    a.text(11.5, 4, "Initial text", fontsize=6.8, ha="center", va="center", color=GREY)
    a.text(37.2, 4, "Later turns", fontsize=6.8, ha="center", va="center", color=GREY)
    a.add_patch(Rectangle((30.8, 6), 8.5, 26, facecolor=WASH, edgecolor=TEAL, lw=0.75))
    for i, (owner, y) in enumerate([("A", 8), ("C", 19.8)]):
        a.add_patch(Rectangle((1.6, y), 19.6, 7.8, fc=(PEACH if i == 0 else PALE), ec="none"))
        a.text(
            11.4,
            y + 3.95,
            owner,
            fontsize=7.4,
            fontweight="bold",
            ha="center",
            va="center",
            color=RUST if i == 0 else DEEP,
        )
        for j, letter in enumerate("BCAB"):
            x = 22.7 + j * 8.2
            a.add_patch(
                Rectangle((x + 0.65, y), 7, 7.8, facecolor=DEEP if j == 1 else CLOUD, edgecolor="none")
            )
            a.text(
                x + 4.15,
                y + 3.97,
                letter,
                ha="center",
                va="center",
                color=WHITE if j == 1 else INK,
                fontsize=7.3,
                fontweight="bold" if j == 1 else "normal",
            )
    a.text(35.0, 30.0, "Read", fontsize=6.6, color=DEEP, ha="center", va="center", weight="bold")
    a.text(1.6, 35.5, "C inherits the initial text above", va="center", fontsize=6.7, color=INK)
    a.text(1.6, 39.2, "and reads its own text below.", va="center", fontsize=6.7, color=INK)
    measures = []
    for m in ("q05", "q7"):
        if m in summary["followup"]:
            for task, tag in [("coqa", "CoQA"), ("bfcl", "BFCL")]:
                measures.append(
                    (f"{SIZES[MODELS.index(m)]}   {tag}", summary["followup"][m]["owner"][task])
                )
    positions = np.arange(len(measures))[::-1]

    def yaxis(a, labels):
        a.set_ylim(-0.55, len(positions) - 0.45)
        a.set_yticks(positions, [name for name, _ in measures] if labels else [""] * len(measures))
        a.tick_params(axis="y", length=0, pad=3.5)
        a.spines["left"].set_visible(False)
        tidy(a, "x")
        if len(measures) == 4:
            a.axhline(1.5, color=GRID, lw=0.6)

    a = axis(fig, 76.7, 14, 35, 28.8)
    key(fig, 64.3, 8.8, "Own prefix", BLUE, "o", False)
    key(fig, 86, 8.8, "Other writer", DEEP, "D", True)
    for pos, (_, r) in zip(positions, measures, strict=True):
        u, v = (100 * r[z]["foreign"] for z in ("local", "foreign"))
        a.plot([u, v], [pos, pos], color=SOFT, lw=1.65)
        a.plot(u, pos, marker="o", markersize=4.4, color=BLUE, mfc=WHITE, mew=1.0)
        a.plot(v, pos, marker="D", markersize=4.5, color=DEEP, mec=WHITE, mew=0.5)
    yaxis(a, True)
    a.set_xlim(0, 100)
    a.set_xticks([0, 25, 50, 75, 100])
    a.set_xlabel("Attention mass (%)", labelpad=2.7)
    a = axis(fig, 120.6, 14, 58.5, 28.8)
    key(fig, 124.3, 8.8, "Own prefix", BLUE, "o", False)
    key(fig, 149.4, 8.8, "Other writer", DEEP, "D", True)
    bound = []
    for pos, (_, r) in zip(positions, measures, strict=True):
        for tag, delta, c, marker in [
            ("gain_foreign", 0.135, DEEP, "D"),
            ("gain_local", -0.135, BLUE, "o"),
        ]:
            x, l, h = 1000 * np.array(r[tag])
            a.errorbar(
                [x],
                [pos + delta],
                xerr=[[x - l], [h - x]],
                lw=1.1,
                elinewidth=1.05,
                color=c,
                marker=marker,
                markersize=4.3,
                mfc=c if delta > 0 else WHITE,
                mew=0.85,
                capsize=1.55,
            )
            bound.extend((l, h))
    yaxis(a, False)
    a.axvline(0, color=GREY, lw=0.8, linestyle=(0, (2.5, 2.2)), zorder=0.9)
    a.set_xlabel("KL reduction (millinats)", labelpad=2.7)
    a.margins(x=0.07)
    a.locator_params(axis="x", nbins=5)
    return fig


def history(summary):
    fig = figure(56)
    panel(fig, 0.7, 2.7, "a", "0.5B returns to its own passage")
    panel(fig, 61.0, 2.7, "b", "Change the current read")
    panel(fig, 127.6, 2.7, "c", "Change earlier handoffs")
    caption(fig, 37.5, 9.1, "Earlier handoffs", ha="center", size=6.8)
    g = axis(fig, 0.4, 11.1, 57.4, 43, True)
    values = summary["history"]["q05"]["coqa"]["local"]
    for i, method in enumerate(["Raw", "Frames"]):
        g.text(28.1 + 18 * i, 3.1, method, ha="center", va="center", fontsize=6.7)
        g.text(17.2, 12.2 + 12.3 * i, method, ha="right", va="center", fontsize=6.7)
    g.text(2.5, 18.4, "Current read", ha="center", va="center", fontsize=6.8, rotation=90)
    for i, r in enumerate("RF"):
        for j, h in enumerate("RF"):
            cx, cy = 28.1 + 18 * j, 12.2 + 12.3 * i
            c = (BLUE if r == "R" else DEEP) if r == h else CLOUD
            g.add_patch(Rectangle((cx - 8.7, cy - 5.85), 17.4, 11.7, ec="none", fc=c))
            g.text(
                cx,
                cy,
                f"{1000 * values[r + h][0]:.1f}",
                ha="center",
                va="center",
                color=WHITE if r == h else INK,
                fontsize=8.8,
                fontweight="bold" if r == h else "normal",
            )
    g.text(37.1, 38.6, "CoQA KL (millinats)", ha="center", va="center", fontsize=7)

    groups = [
        (f"{SIZES[MODELS.index(m)]}   {display}", summary["history"][m][part])
        for m in summary["history"]
        for part, display in (("coqa", "CoQA"), ("bfcl", "BFCL"))
    ]
    pos = np.arange(len(groups))[::-1]
    limits = [0]
    axes = []
    for metric, x, width in [("read", 78.5, 44.1), ("history", 129, 49.0)]:
        a = axis(fig, x, 14, width, 31.1)
        axes.append(a)
        key(fig, x - 1, 8.8, "Own prefix", BLUE, "o", False)
        key(fig, x + 20, 8.8, "Other writer", DEEP, "D", True)
        for y, (_, rec) in zip(pos, groups, strict=True):
            for name, dy, col, mk in (("foreign", 0.14, DEEP, "D"), ("local", -0.14, BLUE, "o")):
                v, l, h = 1000 * np.array(rec[name][metric])
                limits.extend((l, h))
                a.errorbar(
                    [v],
                    [y + dy],
                    xerr=[[v - l], [h - v]],
                    color=col,
                    marker=mk,
                    mfc=WHITE if dy < 0 else col,
                    markersize=4.2,
                    mew=0.85,
                    capsize=1.55,
                    elinewidth=1,
                )
        a.set_ylim(-0.55, len(groups) - 0.45)
        a.set_yticks(pos, [s for s, _ in groups] if metric == "read" else [""] * len(groups))
        a.tick_params(axis="y", length=0, pad=3.5)
        a.spines["left"].set_visible(False)
        a.axhline(0.5, color=GRID, lw=0.65)
        a.axvline(0, color=GREY, lw=0.8, linestyle=(0, (2.5, 2.2)), zorder=0.9)
        a.set_xlabel("KL reduction (millinats)", labelpad=2.8)
        tidy(a, "x")
    span = max(limits) - min(limits)
    for a in axes:
        a.set_xlim(min(limits) - 0.08 * span, max(limits) + 0.08 * span)
        a.locator_params(axis="x", nbins=5)
    return fig


def feedback(summary, m="q05"):
    """Focus on the first-call rejections, before the two reuse methods diverge."""
    data = summary["recovery"][m]
    studies = [data[tag]["rejected"] for tag in ("initial", "new")]
    fig = figure(51.0)
    panel(fig, 0.7, 2.7, "a", "Support on the next call")
    panel(fig, 62, 2.7, "b", "Crossing calls and caches")
    panel(fig, 121.4, 2.7, "c", "Sources of the F1 change")
    key(fig, 3.2, 8.9, "Replay", GREY, "s", False)
    key(fig, 21.1, 8.9, "Raw", BLUE, "o", False)
    key(fig, 35.6, 8.9, "Frames", DEEP, "D")
    a = axis(fig, 16.8, 14.6, 39.4, 25.3)
    y_ticks = [1, 0]
    top = 100 * max(z["any"][k] for z in studies for k in ("native", "raw", "frame"))
    tick = max(2, 5 * np.ceil(top / 20.0))
    for i, (y, z) in enumerate(zip(y_ticks, studies, strict=True)):
        for k, offset, c, mk in [
            ("native", 0.233, GREY, "s"),
            ("raw", 0, BLUE, "o"),
            ("frame", -0.233, DEEP, "D"),
        ]:
            x = z["any"][k] * 100
            a.plot([0, x], [y + offset] * 2, color=c, alpha=0.74, lw=1.35, solid_capstyle="butt")
            a.plot(
                x,
                y + offset,
                mk,
                color=c,
                ms=4.0,
                mfc=DEEP if mk == "D" else WHITE,
                mew=0.92,
                clip_on=False,
            )
    a.set_ylim(-0.45, 1.45)
    a.set_xlim(0, tick * 4.16)
    a.set_xticks(np.arange(5) * tick)
    a.set_yticks(
        y_ticks, [f"{name}\nn = {z['n']}" for name, z in zip(("Initial", "New"), studies, strict=True)]
    )
    a.spines[["left"]].set_visible(False)
    tidy(a, "x")
    a.tick_params(axis="y", length=0, pad=4)
    a.set_xlabel("Supporting page found (%)", labelpad=2.6)

    z = studies[1]["f1"]
    caption(fig, 97.8, 8.8, "Cache used for the answer", ha="center", size=6.8)
    g = axis(fig, 61, 11.2, 56, 38, True)
    for i, method in enumerate(["Raw", "Frames"]):
        g.text(28.2 + 17.9 * i, 3.2, method, ha="center", va="center", color=INK, fontsize=6.7)
        g.text(17.5, 11.3 + 11.8 * i, method, ha="right", va="center", color=INK, fontsize=6.7)
    g.text(2.45, 17.1, "Call from", ha="center", va="center", fontsize=6.8, rotation=90)
    for j, (keys, colors) in enumerate(
        [(("raw", "raw_on_frame"), (BLUE, CLOUD)), (("frame_on_raw", "frame"), (CLOUD, DEEP))]
    ):
        for i, (k, c) in enumerate(zip(keys, colors, strict=True)):
            cx = 28.2 + 17.9 * i
            cy = 11.3 + 11.8 * j
            g.add_patch(Rectangle((cx - 8.6, cy - 5.6), 17.2, 11.2, ec="none", fc=c))
            g.text(
                cx,
                cy,
                f"{100 * z[k]:.1f}",
                ha="center",
                va="center",
                color=WHITE if i == j else INK,
                fontsize=8.6,
                fontweight="bold" if i == j else "normal",
            )
    g.text(37.2, 34.3, "Answer F1 (points)", ha="center", va="center", fontsize=7)

    caption(fig, 151.1, 8.9, "New questions after a rejection", ha="center", size=6.8)
    a = axis(fig, 143.6, 14, 35.6, 26.1)
    metrics = ("live", "transcript", "cache", "hidden")
    for y, k, cl, mk in zip(
        (3, 2, 1, 0), metrics, (DEEP, TEAL, BLUE, GREY), ("D", "o", "s", "^"), strict=True
    ):
        x, lo, hi = np.array(z["contrast"][k]) * 100
        a.errorbar(
            x,
            y,
            xerr=[[x - lo], [hi - x]],
            color=cl,
            fmt=mk,
            ms=4.0,
            mfc=cl if k in ("live", "transcript") else WHITE,
            elinewidth=1.05,
            mew=0.9,
            capsize=1.75,
        )
    a.axvline(0, color=GREY, lw=0.8, ls=(0, (2.5, 2.2)), zorder=0.9)
    a.set_yticks([3, 2, 1, 0], ["Live", "Transcript", "Cache", "Hidden"])
    a.set_ylim(-0.56, 3.56)
    a.spines["left"].set_visible(False)
    a.margins(x=0.09)
    a.locator_params(axis="x", nbins=4)
    tidy(a, "x")
    a.tick_params(axis="y", length=0, pad=3)
    a.set_xlabel("F1 change (points)", labelpad=2.7)
    return fig


def serving(summary, m="q7"):
    fig = figure(54)
    panel(fig, 0.7, 2.7, "a", "Time to the first token")
    panel(fig, 60.8, 2.7, "b", "Reusing the prefix")
    panel(fig, 121.2, 2.7, "c", "End to end in PEFT")
    data = summary["timing"][m]
    steps = sorted(map(int, data))
    lens = np.array(steps)

    def curve(a, name, color, symbol, solid, ls="-"):
        y, low, high = np.array([data[str(n)]["switch"][name] for n in steps]).T
        a.fill_between(lens, low, high, facecolor=color, alpha=0.14, edgecolor="none", zorder=1)
        a.plot(
            lens,
            y,
            color=color,
            ms=4.0,
            marker=symbol,
            mfc=color if solid else WHITE,
            mec=color,
            mew=0.9,
            ls=ls,
            lw=1.08,
            zorder=2,
        )

    def scale(a):
        a.set_xscale("log", base=2)
        a.set_xlim(lens[0] / 1.25, lens[-1] * 1.23)
        a.set_xticks(lens, ["256", "1k", "4k", "8k", "16k"])
        a.minorticks_off()
        a.set_xlabel("Prefix length (tokens)", labelpad=2.7)
        a.set_ylabel("Time (ms)", labelpad=2.6)
        tidy(a)

    a = axis(fig, 14.2, 14, 41, 29.6)
    key(fig, 12, 8.7, "Replay", RUST, "s", False, line=True)
    key(fig, 35.1, 8.7, "Frames", DEEP, "D", True, line=True)
    curve(a, "replay", RUST, "s", False)
    curve(a, "frame", DEEP, "D", True)
    a.set_yscale("log")
    scale(a)
    lo, hi = a.get_ylim()
    ticks = [t for t in (10, 30, 100, 300, 1000, 3000, 10000) if lo * 0.91 < t < hi * 1.05]
    a.set_yticks(ticks, [f"{t:,}" for t in ticks])
    a = axis(fig, 71.7, 14, 43.5, 29.6)
    key(fig, 64.9, 8.7, "Raw", GREY, "o", False, line=True, ls="--")
    key(fig, 81.7, 8.7, "Map", BLUE, "s", False, line=True)
    key(fig, 98, 8.7, "Frames", DEEP, "D", True, line=True)
    curve(a, "raw", GREY, "o", False, "--")
    curve(a, "materialize", BLUE, "s", False)
    curve(a, "frame", DEEP, "D", True)
    scale(a)
    a.margins(y=0.125)
    a.locator_params(axis="y", nbins=5)
    key(fig, 124.5, 8.7, "First token", BLUE, "o", False)
    key(fig, 149, 8.7, "Full request", DEEP, "D", True)
    a = axis(fig, 138.6, 14, 40.6, 29.6)
    z = summary["peft-time"]
    labels = ["Replay", "Raw", "Hooks", "Compiled"]
    order = ["replay", "raw", "hooks", "compiled"]
    for y, k in enumerate(order[::-1]):
        u, v = (z[phase][k][0] for phase in ("first", "total"))
        a.plot([u, v], [y, y], color=SOFT, lw=1.5, zorder=1)
        for phase, clr, sym in [("first", BLUE, "o"), ("total", DEEP, "D")]:
            x, l, h = z[phase][k]
            a.errorbar(
                x,
                y,
                xerr=[[x - l], [h - x]],
                marker=sym,
                markersize=4.25,
                color=clr,
                mfc=clr if phase == "total" else WHITE,
                mew=0.9,
                elinewidth=1.05,
                capsize=1.65,
                zorder=2,
            )
    a.set_yticks(range(4), labels[::-1])
    a.tick_params(axis="y", length=0, pad=3.4)
    a.spines["left"].set_visible(False)
    a.set_xlabel("Time (s)", labelpad=2.7)
    a.set_ylim(-0.55, 3.55)
    xmax = max(z["total"][k][2] for k in order)
    right = 2000 * np.ceil(xmax / 2000)
    a.set_xlim(-0.035 * right, 1.02 * right)
    a.set_xticks(np.linspace(0, right, 6))
    a.xaxis.set_major_formatter(lambda x, pos: f"{x / 1000:g}")
    tidy(a, "x")
    return fig


def generate(root, reports, assets, source, dpi):
    print("Plot font:", style())
    stats = read(reports / "estimates.json")
    for name, f, d in [
        ("overview", overview, Study(root)),
        ("geometry", dimensions, stats),
        ("ownership", ownership, stats),
        ("feedback", feedback, stats),
        ("history", history, stats),
        ("serving", serving, stats),
    ]:
        export(f(d), assets / name, source, dpi=dpi)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=EVIDENCE)
    p.add_argument("--reports", type=Path, default=ROOT / "reports")
    p.add_argument("--assets", type=Path, default=ROOT / "paper/figures")
    p.add_argument("--source", type=Path, default=ROOT / "artifacts/figures")
    p.add_argument("--dpi", type=int, default=450)
    args = p.parse_args()
    generate(args.root, args.reports, args.assets, args.source, args.dpi)
