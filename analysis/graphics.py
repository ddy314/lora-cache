"""Physical, fixed-size vector graphics with a text-preserving SVG export."""

import hashlib
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

# Emerald / teal, with redundant shape coding for all method comparisons.
TEAL = "#1E847F"
DEEP = "#115B60"
PALE = "#D8EFEA"
AQUA = "#8ECDC1"
WASH = "#EFF8F6"
RUST = "#BE5436"
PEACH = "#F8E6E0"
BLUE = "#446D9C"
GREY = "#6F7D87"
INK = "#1B2528"
LIGHT = "#95A2AB"
SOFT = "#CFD8DC"
GRID = "#E1EAEA"
CLOUD = "#F4F7F7"
WHITE = "#FFFFFF"
WIDTH = 181.0

# If the optional CNS audit toolkit is on PYTHONPATH, audit the same figure
# instance that supplies the manuscript. Its fonts are not redistributed here.
try:
    import cns_figure_kit as cns
except ImportError:
    cns = None


def style():
    for f in Path("/usr/share/fonts/TTF").glob("Arial*.TTF"):
        font_manager.fontManager.addfont(str(f))
    family = None
    for name in ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
        except ValueError:
            continue
        family = name
        break
    if not family:
        raise RuntimeError(
            "Install Arial, Helvetica, Liberation Sans or Nimbus Sans to rebuild the plots"
        )
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "value-frames-v1",
            "font.family": "sans-serif",
            "font.sans-serif": [family],
            "font.size": 7.0,
            "axes.titlesize": 7.6,
            "axes.labelsize": 7.0,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.55,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "text.color": INK,
            "axes.axisbelow": True,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.pad": 2.4,
            "ytick.major.pad": 2.4,
            "lines.linewidth": 1.15,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 6.6,
            "legend.handletextpad": 0.45,
            "legend.borderpad": 0.1,
            "grid.color": GRID,
            "grid.linewidth": 0.55,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "savefig.bbox": None,
            "text.usetex": False,
        }
    )
    return family


def figure(height, width=WIDTH):
    fig = plt.figure(figsize=(width / 25.4, height / 25.4), dpi=144, layout=None)
    fig._width_mm = width
    fig._height_mm = height
    return fig


def axis(fig, x, top, w, h, plain=False):
    W, H = fig._width_mm, fig._height_mm
    a = fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H])
    if plain:
        a.set_xlim(0, w)
        a.set_ylim(h, 0)
        a.set_axis_off()
    return a


def caption(fig, x, y, text, *, size=7, color=INK, ha="left", weight="normal", **kw):
    return fig.text(
        x / fig._width_mm,
        1 - y / fig._height_mm,
        text,
        ha=ha,
        va="center",
        color=color,
        fontsize=size,
        fontweight=weight,
        **kw,
    )


def panel(fig, x, y, key, text):
    caption(fig, x, y, key, size=9.4, weight="bold")
    caption(fig, x + 5.1, y + 0.05, text, size=8.2, weight="bold")


def rule(fig, x0, y0, x1, y1, color=SOFT, lw=0.62):
    fig.add_artist(
        Line2D(
            [x0 / fig._width_mm, x1 / fig._width_mm],
            [1 - y0 / fig._height_mm, 1 - y1 / fig._height_mm],
            transform=fig.transFigure,
            lw=lw,
            color=color,
        )
    )


def key(fig, x, y, text, color, marker="o", solid=True, *, line=False, ls="-"):
    t = fig.transFigure
    a = x / fig._width_mm
    b = 1 - y / fig._height_mm
    if line:
        fig.add_artist(
            Line2D(
                [a - 2.6 / fig._width_mm, a + 2.6 / fig._width_mm],
                [b, b],
                transform=t,
                color=color,
                lw=1,
                ls=ls,
            )
        )
    fig.add_artist(
        Line2D(
            [a],
            [b],
            marker=marker,
            ls="none",
            color=color,
            markerfacecolor=color if solid else WHITE,
            markeredgewidth=0.95,
            markersize=4.2,
            transform=t,
        )
    )
    caption(fig, x + (3.7 if line else 2.3), y + 0.05, text, size=6.7)


def arrow(ax, a, b, color=GREY, lw=0.85, scale=6.8, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle=style,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=scale,
            linewidth=lw,
            color=color,
            joinstyle="miter",
        )
    )


def tidy(a, grid="y"):
    a.grid(axis=grid, color=GRID, lw=0.55)
    a.spines[["left", "bottom"]].set_color(GREY)
    a.tick_params(axis="both", color=GREY)


def signature(fig):
    if cns is not None:
        return cns.plotted_data_signature(fig)
    h = hashlib.sha256()
    for ax in fig.axes:
        for ln in ax.lines:
            h.update(ln.get_xydata().tobytes())
        for group in ax.collections:
            h.update(np.asarray(group.get_offsets()).tobytes())
        for label in ax.texts:
            h.update(label.get_text().encode())
    return h.hexdigest()


def export(fig, out, src, dpi=450):
    out = Path(out)
    src = Path(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    folder = src / out.name
    folder.mkdir(parents=True, exist_ok=True)
    prefix = folder / out.name
    sig = signature(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    b = fig.bbox
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text() or text.get_figure() is None:
            continue
        extent = text.get_window_extent(renderer)
        if extent.width == 0 or extent.height == 0:
            continue
        if extent.x0 < b.x0 - 1 or extent.x1 > b.x1 + 1 or extent.y0 < b.y0 - 1 or extent.y1 > b.y1 + 1:
            # Matplotlib also creates invisible out-of-range tick labels.
            if any(text in ax.get_xticklabels() + ax.get_yticklabels() for ax in fig.axes):
                continue
            raise AssertionError((out.name, text.get_text(), extent.bounds, b.bounds))
    audit = folder / "audit.json"
    formats = (".pdf", ".svg", ".png")

    def checksums():
        return {
            prefix.name + ext: hashlib.sha256(prefix.with_suffix(ext).read_bytes()).hexdigest()
            for ext in formats
        }

    if cns:
        report = cns.export_and_audit(fig, prefix, dpi=dpi, expected_data_sig=sig, strict=True)
        report["outputs"] = {k: Path(f).name for k, f in report["outputs"].items()}
        report["pdf_path"] = prefix.name + ".pdf"
        report["sha256"] = checksums()
        audit.write_text(json.dumps(report, sort_keys=True, indent=2, default=str) + "\n")
    else:
        for ext in formats:
            fig.savefig(prefix.with_suffix(ext), dpi=dpi)
        # A rebuild with different fonts must not inherit a claim about the old files.
        if audit.is_file() and json.loads(audit.read_text()).get("sha256") != checksums():
            audit.unlink()
    assert sig == signature(fig)
    out.with_suffix(".pdf").write_bytes(prefix.with_suffix(".pdf").read_bytes())
    print(out.name, f"{fig._width_mm:g} x {fig._height_mm:g} mm", sig[:12], flush=True)
    plt.close(fig)
