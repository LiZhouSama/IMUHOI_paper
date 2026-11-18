#!/usr/bin/env python3
"""A3 figure: error increase of IMUHOI++ vs. the fraction of flipped contact frames (experiments/05).

Two curves per panel, both on the same flicker mask (3-10 frame runs, nominal 1 / 2 / 5 / 10 / 20 % of the frames,
plotted at the measured fraction of each dataset, e.g. 18.0-18.7 % for the nominal 20 %):
  - GT flicker: ground-truth contact with flicker, increase over exact GT contact;
  - predicted flicker: the VC's own contact inverted on those frames, increase over the real VC.
Bands are the sequence-bootstrap 95 % intervals. The gray line is the real VC's own gap to exact GT contact (the
p00 row), drawn in every panel (dotted). Rows: object and HOI error; columns: datasets. Reads results_ours.json written by
make_contact_sensitivity_ours_table.py; writes flicker_dose_response.{pdf,png} next to it.

The grid, axis, panel, legend and save helpers here are shared with plot_event_shift_response.py and
plot_contact_sensitivity.py.

    python scripts/vc_probe/plot_flicker_dose_response.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_contact_sensitivity_ours_table import DATASETS, FLIP_LEVELS, HOI, OBJ, OUT  # noqa: E402

SURFACE, INK, INK2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
# Categorical slots 1 / 2 of the reference palette (validated light-mode pair); marker and dash differ as well.
SERIES = (("f", "GT contact + flicker (vs. exact GT)", "#2a78d6", "-", "o"),
          ("p", "VC prediction + flicker (vs. real VC)", "#eb6834", "--", "s"))
REAL_GAP = ("Real VC − exact GT", "#8a8984", ":")
ROWS = ((OBJ, "Obj Err increase (cm)"), (HOI, "HOI Err increase (cm)"))  # metric names of the paper's tables
# Column order of the paper's main comparison table (experiments/06_vc_module_ablation/sota_object_table.tex).
PAPER_ORDER = ("omomo", "imhd", "behave", "hodome", "pahoi")
RC_PARAMS = {"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
             "font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.edgecolor": INK2, "axes.labelcolor": INK,
             "xtick.color": INK2, "ytick.color": INK2}


def paper_datasets(results):
    """Datasets present in results, in the paper's column order."""
    assert set(results) <= set(PAPER_ORDER), set(results) - set(PAPER_ORDER)
    return [ds for ds in PAPER_ORDER if ds in results]


def make_grid(n_datasets, n_rows=len(ROWS), sharex=True, sharey="row", height=3.3):
    """Rows x dataset columns at full width; by default shared x and per-row y."""
    plt.rcParams.update(RC_PARAMS)
    return plt.subplots(n_rows, n_datasets, figsize=(min(7.0, 1.45 * n_datasets + 0.5), height), sharex=sharex,
                        sharey=sharey, squeeze=False, facecolor=SURFACE)


def style_axis(ax, real_gap):
    """Recessive grid and axes, the zero line and the real VC's gap to exact GT contact (dotted)."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
    ax.axhline(0, color=INK2, linewidth=0.6, zorder=1)
    ax.axhline(real_gap, color=REAL_GAP[1], linestyle=REAL_GAP[2], linewidth=1.0, zorder=2)


def plot_series(ax, xs, entries, color, dash, marker):
    """One curve with its 95 % band; entries are results_ours.json cells ({"delta", "ci"}) or None for 0."""
    ys = [0.0 if e is None else e["delta"] for e in entries]
    lo = [0.0 if e is None else e["ci"][0] for e in entries]
    hi = [0.0 if e is None else e["ci"][1] for e in entries]
    ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=3)
    ax.plot(xs, ys, color=color, linestyle=dash, linewidth=1.4, marker=marker, markersize=3.8,
            markeredgecolor=SURFACE, markeredgewidth=0.7, zorder=4)


def flicker_xs(fractions, ds):
    """Measured flip fractions in %, 0 first; GT and predicted flicker share the mask, hence the fraction (asserted)."""
    assert fractions[f"{ds}|f"] == fractions[f"{ds}|p"], ds
    return [0.0] + [100 * x for x in fractions[f"{ds}|f"]]


def draw_flicker_panel(ax, res, key, xs):
    """GT and predicted flicker of one dataset (res) on one metric (key)."""
    style_axis(ax, res["p00"][key]["delta"])
    for kind, _, color, dash, marker in SERIES:
        plot_series(ax, xs, [None] + [res[f"{kind}{n:02d}"][key] for n in FLIP_LEVELS], color, dash, marker)
    ax.set_xticks([0, 5, 10, 20])
    ax.set_xlim(-0.8, 20.8)


def legend_handles(series):
    """One handle per series, then the real-VC line and the interval band."""
    handles = [Line2D([], [], color=c, linestyle=d, marker=m, markersize=3.8, linewidth=1.4,
                      markeredgecolor=SURFACE, markeredgewidth=0.7, label=label) for _, label, c, d, m in series]
    handles.append(Line2D([], [], color=REAL_GAP[1], linestyle=REAL_GAP[2], linewidth=1.0, label=REAL_GAP[0]))
    handles.append(Patch(facecolor=INK2, alpha=0.15, label="95% interval"))
    return handles


def add_legend(fig, handles, ncol, top):
    """One legend above the grid; the grid fills the figure below `top` (fraction of the height)."""
    fig.legend(handles=handles, loc="upper center", ncol=ncol, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.4, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, top), w_pad=0.6, h_pad=0.8)


def save(fig, stem, datasets):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, facecolor=SURFACE)
    print("wrote", OUT / f"{stem}.{{pdf,png}}", "for", ", ".join(DATASETS[ds] for ds in datasets))


def finish(fig, axes, datasets, series, xlabel, stem):
    """Titles, labels, one legend above the grid (one row at full width), and the pdf / png."""
    for col, ds in enumerate(datasets):
        axes[0][col].set_title(DATASETS[ds], color=INK, pad=4)
        axes[-1][col].set_xlabel(xlabel)
    for row, (_, ylabel) in enumerate(ROWS):
        axes[row][0].set_ylabel(ylabel)
    handles = legend_handles(series)
    wide = len(datasets) >= 4  # one legend row fits only the full-width figure
    add_legend(fig, handles, len(handles) if wide else 2, 0.93 if wide else 0.86)
    save(fig, stem, datasets)


def main():
    loaded = json.loads((OUT / "results_ours.json").read_text())
    results, fractions = loaded["datasets"], loaded["flip_fraction"]
    datasets = paper_datasets(results)
    fig, axes = make_grid(len(datasets))
    for col, ds in enumerate(datasets):
        xs = flicker_xs(fractions, ds)
        for row, (key, _) in enumerate(ROWS):
            draw_flicker_panel(axes[row][col], results[ds], key, xs)
    finish(fig, axes, datasets, SERIES, "Flipped frames (%)", "flicker_dose_response")


if __name__ == "__main__":
    main()
