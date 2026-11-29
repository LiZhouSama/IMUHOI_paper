#!/usr/bin/env python3
"""Figure of the interaction-mode analysis: example strips per mode (top) and per-stratum errors (bottom).

Top: the strips of ``render_mode_examples.py`` arranged by a layout (rows x columns of example ids); all strips keep
one scale, so bodies have the same size in every cell.  Under each strip: dataset, object and the Obj / HOI Err of
IMUHOI++ over the shown window.
Bottom: IMUHOI++ Obj Err and HOI Err of the hand-interaction strata on each dataset (pooled over the frames of the
stratum, ``results/strata_errors.csv``), with the 95 % sequence-bootstrap interval and, as reference, the mean over
all hand-contact frames of the dataset (for Obj Err the frame-weighted mean of the one-hand and two-hand strata; HOI
Err is defined on contact frames only).  Small strata (< 5 sequences or < 500 frames) are drawn pale without interval.

    python scripts/b4_modes/plot_mode_figure.py --paper           # the paper figure: interaction_modes.{pdf,png}
    python scripts/b4_modes/plot_mode_figure.py --layout row      # alternative with one strip per motion mode
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3 fonts
plt.rcParams["font.size"] = 7

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/13_interaction_mode_strata"
WIDTH = 7.16  # IEEE two-column text width (in)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DATASETS = (("omomo", "OMOMO"), ("imhd", "IMHD"), ("behave", "BEHAVE"), ("hodome", "HODOME"), ("pahoi", "PAHOI"))
MODES = (("lift_carry", "Lift / carry", "#2a78d6"), ("push_drag", "Push / drag", "#eb6834"),
         ("tilted_drag", "Tilted drag", "#1baf7a"), ("swing", "Swing", "#eda100"))
HANDS = (("single", "One hand", "#b3b2ac"), ("both", "Two hands", "#7f7e79"))
LAYOUTS = {
    "grid": {"rows": (("One hand", ("lift_single_behave", "push_single_omomo", "tilted_single_hodome_b", "swing_single_imhd")),
                      ("Two hands", ("lift_both_pahoi", "push_both_omomo", "tilted_both_hodome", "swing_both_imhd")))},
    "row": {"rows": (("", ("lift_both_omomo", "push_single_behave", "tilted_single_hodome_b", "swing_both_imhd")),)},
}
OBJECT_NAME = {"largebox": "large box", "largetable": "large table", "trolleycase": "trolley case",
               "empty storage box": "storage box", "woodchair": "wooden chair"}


def load_strata() -> dict:
    with open(EXP / "results/strata_errors.csv") as fh:
        return {(r["dataset"], r["stratum"]): r for r in csv.DictReader(fh)
                if r["row"] == "full" and r["aggregation"] == "pooled"}


def contact_mean(strata: dict, ds: str, metric: str) -> float:
    """Pooled error over all hand-contact frames of a dataset."""
    if metric == "hoi":  # HOI Err exists on contact frames only, so the all-frame stratum is the contact mean
        return float(strata[(ds, "all")]["hoi"])
    one, two = strata[(ds, "single")], strata[(ds, "both")]
    n1, n2 = int(one["n_frames"]), int(two["n_frames"])
    return (n1 * float(one["obj"]) + n2 * float(two["obj"])) / (n1 + n2)


def gallery(fig, strips: dict, layout: dict, top: float, left: float, row_label: float, show_hands: bool) -> float:
    """Draw the strips below ``top`` (figure inches from the bottom); returns the y of the lower edge."""
    rows = layout["rows"]
    n_cols = len(rows[0][1])
    cell_w = (WIDTH - left - row_label - 0.04) / n_cols
    images = {i: Image.open(EXP / "figure_pilot/strips" / strips[i]["image"]) for _, ids in rows for i in ids}
    scale = min(cell_w * 0.95 / im.size[0] for im in images.values())  # inches per pixel, one for all strips
    head, foot, gap = 0.20, 0.17, 0.05
    y = top - head
    ax = fig.add_axes([0, 0, 1, 1], frameon=False)
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, fig.get_figheight())
    ax.axis("off")
    for c, (_, name, color) in enumerate(MODES[:n_cols]):
        xc = left + row_label + cell_w * (c + 0.5)
        width = 0.052 * len(name)  # rough text width at 8 pt, to centre swatch + label
        ax.add_patch(Rectangle((xc - width / 2 - 0.13, top - 0.125), 0.085, 0.085, color=color, lw=0))
        ax.text(xc - width / 2, top - 0.085, name, ha="left", va="center", fontsize=8, color=INK)
    for label, ids in rows:
        row_h = max(images[i].size[1] for i in ids) * scale
        for c, i in enumerate(ids):
            im, plan = images[i], strips[i]
            w, h = im.size[0] * scale, im.size[1] * scale
            x0 = left + row_label + cell_w * (c + 0.5) - w / 2
            ax.imshow(np.asarray(im), extent=[x0, x0 + w, y - row_h, y - row_h + h], zorder=2, interpolation="lanczos")
            obj = OBJECT_NAME.get(plan["object"], plan["object"])
            hands = "" if not show_hands else (", one hand" if plan["hands"] == "single" else ", two hands")
            errors = f"{plan['window']['obj_cm']:.1f} / {plan['window']['hoi_cm']:.1f} cm"
            ax.text(left + row_label + cell_w * (c + 0.5), y - row_h - 0.035,
                    f"{dict(DATASETS)[plan['dataset']]}, {obj}{hands}" + ("\n" if show_hands else ":  ") + errors,
                    ha="center", va="top", fontsize=6.2, color=INK2, linespacing=1.25)
        if label:
            xl = left + row_label * 0.45
            ax.text(xl, y - row_h / 2 + 0.07, label, ha="center", va="center", rotation=90, fontsize=8, color=INK)
            color = dict((h[1], h[2]) for h in HANDS)[label]
            ax.add_patch(Rectangle((xl - 0.0425, y - row_h / 2 - 0.36), 0.085, 0.085, color=color, lw=0))
        y -= row_h + (foot + 0.10 if show_hands else foot) + gap
    ax.text(WIDTH / 2, y + gap - 0.03, "IMUHOI++ (color) drawn over the ground truth (gray); key frames from left to right; "
            "numbers: Obj / HOI Err of the shown window", ha="center", va="top", fontsize=6.2, color=INK2)
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, fig.get_figheight())
    return y + gap - 0.14


def bars(fig, strata: dict, top: float, left: float, panel_h: float) -> None:
    slots = [("single", 0.0), ("both", 1.0)] + [(m[0], 2.55 + k) for k, m in enumerate(MODES)]
    colors = {key: color for key, _, color in HANDS + MODES}  # the SAGE environment runs Python 3.8 (no dict |)
    gap_x, right = 0.07, 0.04
    panel_w = (WIDTH - left - right - gap_x * (len(DATASETS) - 1)) / len(DATASETS)
    H = fig.get_figheight()
    limits = {"obj": 50.0, "hoi": 36.0}  # above the largest interval (IMHD two hands 47.1, HODOME tilted drag 34.4)
    for r, (metric, ylabel) in enumerate((("obj", "Obj Err (cm)"), ("hoi", "HOI Err (cm)"))):
        y0 = top - (r + 1) * panel_h - r * 0.13
        for c, (ds, ds_name) in enumerate(DATASETS):
            ax = fig.add_axes([(left + c * (panel_w + gap_x)) / WIDTH, y0 / H, panel_w / WIDTH, panel_h / H])
            for key, x in slots:
                row = strata.get((ds, key))
                if row is None or int(row["n_frames"]) == 0 or not np.isfinite(float(row[metric])):
                    continue
                small = row[f"small_{metric}"] == "True"
                value = float(row[metric])
                ax.bar(x, value, width=0.78, color=colors[key], alpha=0.38 if small else 1.0, linewidth=0, zorder=3)
                if not small and row[f"{metric}_lo"] not in ("", "nan"):
                    ax.plot([x, x], [float(row[f"{metric}_lo"]), float(row[f"{metric}_hi"])], color=INK, linewidth=0.6,
                            zorder=4, solid_capstyle="butt")
            ax.axhline(contact_mean(strata, ds, metric), color=INK2, linewidth=0.7, linestyle=(0, (2, 2)), zorder=5)
            ax.set_xlim(-0.75, slots[-1][1] + 0.75)
            ax.set_ylim(0, limits[metric])
            ax.set_xticks([])
            ax.set_yticks(np.arange(0, limits[metric] + 0.1, 10))
            ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
            ax.tick_params(axis="y", length=2, width=0.5, labelsize=6.5, colors=INK2, pad=1.5, labelleft=c == 0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(INK2)
            ax.spines["bottom"].set_linewidth(0.6)
            if r == 0:
                ax.set_title(ds_name, fontsize=8, pad=3, color=INK)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=7.5, labelpad=2, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=h[2], label=h[1].lower()) for h in HANDS]
    handles += [plt.Rectangle((0, 0), 1, 1, color=m[2], label=m[1].lower()) for m in MODES]
    handles.append(plt.Line2D([], [], color=INK2, linewidth=0.7, linestyle=(0, (2, 2)), label="all contact frames"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False,
               fontsize=7, handlelength=1.1, handleheight=0.8, columnspacing=1.3, handletextpad=0.5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", choices=list(LAYOUTS), default="grid")
    ap.add_argument("--panel_h", type=float, default=0.80, help="height of one bar panel (in)")
    ap.add_argument("--out", type=Path, default=EXP / "figure_pilot")
    ap.add_argument("--paper", action="store_true",
                    help="grid layout written to the experiment folder as interaction_modes.{pdf,png} (Figure 5.4.3)")
    args = ap.parse_args()
    strips = {p["id"]: p for p in json.loads((EXP / "figure_pilot/strips/strips.json").read_text())}
    if args.paper:
        args.layout, args.out = "grid", EXP
    layout = LAYOUTS[args.layout]
    strata = load_strata()
    left, row_label = 0.36, 0.20 if layout["rows"][0][0] else 0.0
    # Two passes: the gallery height depends on the strips, the figure height on the gallery.
    height = 12.0
    for _ in range(2):
        fig = plt.figure(figsize=(WIDTH, height), facecolor="white")
        bottom = gallery(fig, strips, layout, height - 0.03, left - 0.30, row_label, show_hands=not layout["rows"][0][0])
        used = height - bottom
        bars_h = 0.26 + 2 * args.panel_h + 0.13 + 0.30
        if abs(height - (used + bars_h)) < 1e-6:
            break
        plt.close(fig)
        height = used + bars_h
    bars(fig, strata, bottom - 0.26, left, args.panel_h)
    name = "interaction_modes" if args.paper else f"mode_figure_{args.layout}"
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"{name}.{ext}", dpi=400, facecolor="white")
    print(f"[figure] {args.out / name}.png  {WIDTH:.2f} x {height:.2f} in")


if __name__ == "__main__":
    main()
