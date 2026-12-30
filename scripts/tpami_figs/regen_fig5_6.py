#!/usr/bin/env python3
"""Regenerate single-column 4x3 Fig. 4 (vc_response_curves.pdf) & single-column Fig. 5 (contact_sensitivity_obj.pdf)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/vc_probe"))
import analyze_contact_events as A1  # noqa: E402
import plot_response_curves as prc  # noqa: E402
from plot_event_shift_response import SERIES as SHIFT_SERIES, draw_shift_panel  # noqa: E402
from plot_flicker_dose_response import (  # noqa: E402
    INK,
    RC_PARAMS,
    ROWS,
    SERIES as FLICKER_SERIES,
    SURFACE,
    draw_flicker_panel,
    flicker_xs,
    legend_handles,
)

prc.DATASETS = {"omomo": "OMOMO", "behave": "BEHAVE", "hodome": "HODome", "pahoi": "PAHOI", "imhd": "IMHD\u00b2"}
prc.MODELS = {"imuhoi3b": "IMU-HOI", "imuhoivc": "IMU-HOI++ w/ IMU-HOI contact", "v5ar": "IMU-HOI++"}

ROW_LABELS = {
    "hand_onset": "Hand contact\nonset",
    "hand_offset": "Hand contact\noffset",
    "obj_onset": "Object motion\nonset",
    "obj_offset": "Object motion\noffset",
}

SINGLE_COL_CORNERS = {
    "hand_onset": (0.035, 0.95, "left"),
    "hand_offset": (0.035, 0.36, "left"),
    "obj_onset": (0.965, 0.36, "right"),
    "obj_offset": (0.035, 0.36, "left"),
}


def plot_single_col_transposed(results: list[dict], stem: Path) -> None:
    """Single-column 4-row (event types) x 3-col (datasets) grid at 3.48 in width for IEEEtran."""
    plt.rcParams["pdf.fonttype"] = 42
    n_rows = len(A1.KINDS)
    n_cols = len(results)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.48, 4.35),
        facecolor="white",
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for row, (group, kind) in enumerate(A1.KINDS):
        key = f"{group}_{kind}"
        x_lbl, y_lbl, ha = SINGLE_COL_CORNERS[key]
        for col, res in enumerate(results):
            ax = axes[row, col]
            panel = res["panels"][key]
            A1.style_axes(ax)
            ax.set_facecolor("white")
            ax.tick_params(labelsize=5.8, length=1.8, pad=1.2)
            ax.axvspan(-A1.LOOKAHEAD, 0, color=A1.GRID, alpha=0.62, linewidth=0)
            ax.axvline(0, color=A1.INK2, linewidth=0.55)
            ax.plot(prc.KS, panel["gt"], color=A1.INK2, linewidth=0.8, linestyle=(0, (2.8, 1.4)), label="GT")

            for m, label in prc.MODELS.items():
                r = panel["models"][m]
                ax.fill_between(prc.KS, r["lo"], r["hi"], color=A1.COLORS[m], alpha=0.12, linewidth=0)
                ax.plot(prc.KS, r["mean"], color=A1.COLORS[m], linewidth=1.15, label=label)

            for m in prc.MODELS:
                r = panel["models"][m]
                k0, s = r["peak_k"], r["peak_slope"]
                p0 = r["mean"][k0 + A1.HALF]
                xs = np.array([k0, k0]) + np.array([-1.0, 1.0]) * min(4.0, 0.2 / abs(s))
                ax.plot(xs, p0 + s * (xs - k0), color=A1.INK, linewidth=0.55, zorder=5)
                ax.plot(
                    [k0],
                    [p0],
                    marker="o",
                    markersize=2.3,
                    markerfacecolor="white",
                    markeredgecolor=A1.COLORS[m],
                    markeredgewidth=0.8,
                    zorder=6,
                )

            for i, m in enumerate(reversed(prc.MODELS)):
                text = prc.minus(f"{panel['models'][m]['peak_slope']:+.3f}")
                if m == prc.OURS:
                    text += f" ({panel['ratio']['imuhoi3b'][0]:.1f}\u00d7)"
                ax.text(
                    x_lbl,
                    y_lbl - 0.11 * i,
                    text,
                    transform=ax.transAxes,
                    ha=ha,
                    va="top",
                    fontsize=4.55,
                    color=A1.COLORS[m],
                    fontweight="bold" if m == prc.OURS else "normal",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.2),
                )

            ax.set_xlim(-A1.HALF, A1.HALF)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks([-20, 0, 20])
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_yticklabels(["0", "0.5", "1"])
            if row == 0:
                ax.set_title(prc.DATASETS[res["dataset"]], fontsize=7.2, color=A1.INK, fontweight="bold", pad=3)
            if col == 0:
                ax.set_ylabel(ROW_LABELS[key], fontsize=6.3, color=A1.INK, fontweight="bold", labelpad=2.5)
            if row == n_rows - 1 and col == 1:
                ax.set_xlabel("Frames from GT event", fontsize=6.4, color=A1.INK, labelpad=2.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [0] + list(range(len(handles) - 1, 0, -1))  # GT, IMU-HOI++, IMU-HOI++ w/ IMU-HOI VC, IMU-HOI
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        fontsize=6.2,
        frameon=False,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.53, 1.00),
        handlelength=1.8,
        columnspacing=1.0,
        labelspacing=0.25,
    )
    fig.subplots_adjust(left=0.175, right=0.99, bottom=0.068, top=0.892, hspace=0.14, wspace=0.10)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=350, facecolor="white")
    plt.close(fig)


hpfix_resp = ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/results/response"
out_resp = ROOT / "experiments/03_vc_contact_event_timing/response_curves/vc_response_curves"
plot_single_col_transposed([json.loads((hpfix_resp / f"{d}.json").read_text()) for d in ("omomo", "behave", "hodome")], out_resp)
print("saved", out_resp.with_suffix(".pdf"))

for dst in (ROOT / "experiments/Figures/vc_response_curves.pdf", ROOT / "latex/Figures/vc_response_curves.pdf"):
    if dst.parent.is_dir():
        shutil.copy2(out_resp.with_suffix(".pdf"), dst)
        print("copied ->", dst)

# 2. Fig. 6: Single-column 2x2 (OMOMO short-clip + BEHAVE minute-long) with split legends, unified palette, y >= 0
from matplotlib.lines import Line2D  # noqa: E402
from make_contact_sensitivity_ours_table import EVENT_SHIFTS, FLIP_LEVELS  # noqa: E402

TOP_SERIES = (
    ("on",  "Onset shift",   "#4a63a8", "-",  "o"),
    ("rel", "Release shift", "#cf534b", "--", "s"),
)
BOT_SERIES = (
    ("p", "Predicted contact", "#2a78d6", "-",  "o"),
    ("f", "GT contact",        "#555961", "--", "s"),
)
SHIFTS_ALL = sorted({-k for k in EVENT_SHIFTS} | {0} | set(EVENT_SHIFTS))

sens_dir = ROOT / "experiments/05_contact_error_sensitivity"
loaded = json.loads((sens_dir / "results_ours.json").read_text())
results, fractions = loaded["datasets"], loaded["flip_fraction"]
DS_NAMES = {"omomo": "OMOMO", "imhd": "IMHD\u00b2", "behave": "BEHAVE", "hodome": "HODome", "pahoi": "PAHOI"}
plt.rcParams.update(RC_PARAMS)


def _style_zero_axis(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.65)
        ax.spines[side].set_color("#52514e")


def _plot_clamped_zero(ax, xs, entries, color, dash, marker):
    ys = [0.0 if e is None else max(0.0, float(e["delta"])) for e in entries]
    lo = [0.0 if e is None else max(0.0, float(e["ci"][0])) for e in entries]
    hi = [0.0 if e is None else max(0.0, float(e["ci"][1])) for e in entries]
    ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=2)
    ax.plot(xs, ys, color=color, linestyle=dash, linewidth=1.45, marker=marker, markersize=3.8,
            markeredgecolor=SURFACE, markeredgewidth=0.65, zorder=4, clip_on=False)


def build_sens_single_col(ds_list=("omomo", "behave"), stem="contact_sensitivity_obj"):
    key, ylabel = ROWS[0]
    fig = plt.figure(figsize=(3.48, 3.48), facecolor=SURFACE)
    x0_l, col_w, col_gap = 0.132, 0.398, 0.052
    x0_r = x0_l + col_w + col_gap
    y_top0, ax_h, y_bot0 = 0.578, 0.292, 0.098
    axes_top = [fig.add_axes([x0_l, y_top0, col_w, ax_h]), fig.add_axes([x0_r, y_top0, col_w, ax_h])]
    axes_bot = [fig.add_axes([x0_l, y_bot0, col_w, ax_h]), fig.add_axes([x0_r, y_bot0, col_w, ax_h])]

    for col, ds in enumerate(ds_list):
        ax_t, ax_b, res = axes_top[col], axes_bot[col], results[ds]
        _style_zero_axis(ax_t)
        ax_t.axvline(0, color="#e4e3df", linewidth=0.65, zorder=1)
        for kind, _, color, dash, marker in TOP_SERIES:
            _plot_clamped_zero(ax_t, SHIFTS_ALL, [None if k == 0 else res[f"{kind}{k}"][key] for k in SHIFTS_ALL], color, dash, marker)
        ax_t.set_xticks([-30, -15, 0, 15, 30])
        ax_t.set_xticklabels(["\u221230\nearly", "\u221215", "0", "+15", "+30\nlate"])
        ax_t.set_xlim(-32, 32)
        ax_t.set_ylim(0.0, 10.5)
        ax_t.set_yticks([0, 3, 6, 9])

        _style_zero_axis(ax_b)
        xs = flicker_xs(fractions, ds)
        for kind, _, color, dash, marker in BOT_SERIES:
            _plot_clamped_zero(ax_b, xs, [None] + [res[f"{kind}{n:02d}"][key] for n in FLIP_LEVELS], color, dash, marker)
        ax_b.set_xticks([0, 5, 10, 20])
        ax_b.set_xlim(0.0, 20.6)
        ax_b.set_ylim(0.0, 9.2)
        ax_b.set_yticks([0, 3, 6, 9])

        if col == 1:
            ax_t.set_yticklabels([])
            ax_b.set_yticklabels([])
        else:
            ax_t.set_ylabel(ylabel, fontsize=6.8, labelpad=2.5)
            ax_b.set_ylabel(ylabel, fontsize=6.8, labelpad=2.5)
        ax_t.set_title(DS_NAMES[ds], color=INK, pad=3.5, fontsize=7.4, fontweight="bold")
        ax_t.set_xlabel("Boundary shift (frames)", fontsize=6.6, labelpad=1.8)
        ax_b.set_xlabel("Flipped contact frames (%)", fontsize=6.6, labelpad=2.2)
        ax_t.tick_params(labelsize=6.2, pad=1.6)
        ax_b.tick_params(labelsize=6.2, pad=1.6)

    def _handles(series):
        return [Line2D([], [], color=c, linestyle=d, marker=m, markersize=3.9, linewidth=1.45,
                       markeredgecolor=SURFACE, markeredgewidth=0.65, label=lbl) for _, lbl, c, d, m in series]

    fig.legend(handles=_handles(TOP_SERIES), loc="upper center", bbox_to_anchor=(0.555, 0.998), ncol=2,
               frameon=False, fontsize=6.4, handlelength=1.9, columnspacing=1.8, handletextpad=0.45, labelcolor=INK)
    fig.lines.append(Line2D([0.04, 0.985], [0.452, 0.452], transform=fig.transFigure, color="#e6e5e0", linewidth=0.65))
    fig.legend(handles=_handles(BOT_SERIES), loc="upper center", bbox_to_anchor=(0.555, 0.444), ncol=2,
               frameon=False, fontsize=6.4, handlelength=1.9, columnspacing=1.8, handletextpad=0.45, labelcolor=INK)
    for ext in ("pdf", "png"):
        fig.savefig(sens_dir / f"{stem}.{ext}", dpi=300, facecolor=SURFACE)
    plt.close(fig)
    for dst in (ROOT / f"experiments/Figures/{stem}.pdf", ROOT / f"latex/Figures/{stem}.pdf"):
        if dst.parent.is_dir():
            shutil.copy2(sens_dir / f"{stem}.pdf", dst)
    print("saved", sens_dir / f"{stem}.pdf")


build_sens_single_col(("omomo", "behave"), stem="contact_sensitivity_obj")
