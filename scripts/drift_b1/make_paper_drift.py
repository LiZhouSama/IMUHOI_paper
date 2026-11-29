#!/usr/bin/env python
"""Paper version of the B1 drift experiment (experiments/08_error_drift_curves): one figure, one table.

drift_long_horizon.{pdf,png}
    Rows Obj Err / HOI Err / Root Err, columns IMHD / BEHAVE / HODOME (the datasets whose test sequences last
    47-60 s), the four pipelines of the paper's main comparison table. Lines: median over test sequences of the
    per-sequence 1-s bin means; bands: interquartile range (IMUHOI++ and IMUHOI only, the swap rows are dashed
    median lines). Curves stop where fewer than max(10, 20 %) of the sequences remain (analyze_drift.py).
paper_table.{tex,md}
    Per dataset: Obj Err at 10 s and 45 s, Obj drift slope, HOI Err at 45 s, HOI drift slope (medians over test
    sequences; slope in cm per 100 frames after the first 2 s). Lowest error per column in bold; slopes are
    descriptive (a method that saturates early, IMUHOI on IMHD, has a small slope) and carry no bold.

Everything is read from drift_metrics.json (analyze_drift.py). Paper spelling, column order and entity colors
follow the paper's other figures: IMUHOI++ blue, IMUHOI yellow and IMUHOI VC + Our OT aqua as in fig:vc_response;
Our VC + IMUHOI OT takes magenta (the 4-color set passes the dataviz validator all-pairs on white; the aqua /
magenta pair is in the 6-8 CVD band, so the two swap rows also differ in dash pattern).

    python scripts/drift_b1/make_paper_drift.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments/08_error_drift_curves"
METRICS = OUT_DIR / "drift_metrics.json"

DATASETS = (("imhd", "IMHD", r"$IMHD^{2}$"), ("behave", "BEHAVE", "BEHAVE"), ("hodome", "HODOME", "HODOME"))
KINDS = (("obj", "Obj Err (cm)"), ("hoi", "HOI Err (cm)"), ("root", "Root Err (cm)"))
# key, paper label, color, line style, IQR band. Listed in the main table's row order (legend order).
SERIES = (
    ("imuhoi3b", "IMUHOI", "#eda100", "-", True),
    ("imuhoivc", "IMUHOI VC + Our OT", "#1baf7a", (0, (4.0, 1.6)), False),
    ("ourvc_imuhoiot", "Our VC + IMUHOI OT", "#e87ba4", (0, (1.2, 1.2)), False),
    ("ours", "IMUHOI++", "#2a78d6", "-", True),
)
DRAW_ORDER = ("imuhoi3b", "ourvc_imuhoiot", "imuhoivc", "ours")  # bottom to top: ours stays visible
SURFACE, INK, INK2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
RC_PARAMS = {"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5,
             "ytick.labelsize": 6.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
             "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2}

# Table columns: (kind, horizon or "slope", header)
TABLE_COLS = (("obj", "10s", "10\\,s"), ("obj", "45s", "45\\,s"), ("obj", "slope", "Slope"),
              ("hoi", "45s", "45\\,s"), ("hoi", "slope", "Slope"))


def load():
    metrics = json.loads(METRICS.read_text())
    for ds, _, _ in DATASETS:
        for key, *_ in SERIES:
            if key not in metrics.get(ds, {}):
                raise SystemExit(f"{ds}/{key} missing in {METRICS}; run analyze_drift.py first")
    return metrics


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(width=0.6, length=2.5, pad=1.5)


def make_figure(metrics):
    plt.rcParams.update(RC_PARAMS)
    fig, axes = plt.subplots(len(KINDS), len(DATASETS), figsize=(7.0, 4.35), sharex="col", squeeze=False,
                             facecolor=SURFACE)
    series = {key: (label, color, dash, band) for key, label, color, dash, band in SERIES}
    for col, (ds, title, _) in enumerate(DATASETS):
        for row, (kind, ylabel) in enumerate(KINDS):
            ax = axes[row][col]
            style(ax)
            top = 0.0
            for key in DRAW_ORDER:  # bands first, under every line
                label, color, dash, band = series[key]
                c = metrics[ds][key][kind]["curve"]
                t = np.asarray(c["t_s"], dtype=float)
                if band:
                    lo, hi = np.asarray(c["q25"], dtype=float), np.asarray(c["q75"], dtype=float)
                    ax.fill_between(t, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=2)
                    top = max(top, np.nanmax(hi))
            for z, key in enumerate(DRAW_ORDER):
                label, color, dash, band = series[key]
                c = metrics[ds][key][kind]["curve"]
                t, med = np.asarray(c["t_s"], dtype=float), np.asarray(c["median"], dtype=float)
                ax.plot(t, med, color=color, linestyle=dash, linewidth=1.3 if band else 1.15,
                        solid_capstyle="round", dash_capstyle="round", zorder=4 + z)
                top = max(top, np.nanmax(med))
            ax.set_ylim(0, top * 1.04)
            ax.set_xlim(0, None)
            if row == 0:
                ax.set_title(title, color=INK, pad=4)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == len(KINDS) - 1:
                ax.set_xlabel("Time (s)", labelpad=1.5)
    handles = [Line2D([], [], color=color, linestyle=dash, linewidth=1.3 if band else 1.15, label=label)
               for _, label, color, dash, band in SERIES]
    handles.append(Patch(facecolor=INK2, alpha=0.15, linewidth=0, label="Interquartile range"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.6, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.955), w_pad=0.8, h_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"drift_long_horizon.{ext}", dpi=300, facecolor=SURFACE)
    plt.close(fig)


def cell(metrics, ds, key, kind, horizon):
    m = metrics[ds][key][kind]
    s = m["slope_cm_per_100f"] if horizon == "slope" else m["horizon"][horizon]
    return float(s["median"]) if s and s["n"] else float("nan")


def make_table(metrics):
    labels = {key: label for key, label, *_ in SERIES}
    # Bold: lowest error per (dataset, error column) across the four rows.
    best = {}
    for ds, _, _ in DATASETS:
        for kind, horizon, _ in TABLE_COLS:
            if horizon != "slope":
                best[(ds, kind, horizon)] = min(cell(metrics, ds, k, kind, horizon) for k, *_ in SERIES)

    def fmt(ds, key, kind, horizon, tex):
        v = cell(metrics, ds, key, kind, horizon)
        text = f"{v:.2f}"
        if text == "-0.00":
            text = "0.00"  # a slope that rounds to zero carries no sign
        if tex and text.startswith("-"):
            text = "$-$" + text[1:]  # typographic minus, not a hyphen
        if horizon != "slope" and v == best[(ds, kind, horizon)]:
            text = rf"\textbf{{{text}}}" if tex else f"**{text}**"
        return text

    n = len(TABLE_COLS)
    lines = [
        "% B1 long-horizon drift (experiments/08_error_drift_curves, scripts/drift_b1/make_paper_drift.py);",
        "% medians over test sequences; same checkpoints as tab:sota_object_metrics (new full, seed 42, final).",
        r"\begin{table*}[t]",
        r"\centering",
        r"\renewcommand{\mw}{3.1cm}  % wide Methods column (the swap rows' names), as in tab:sota_object_metrics",
        r"\caption{Long-horizon drift on the three datasets with minute-long test sequences (median length "
        r"47--60\,s). 10\,s and 45\,s: error of each sequence averaged over the 1-s window ending at that time, "
        r"in cm. Slope: least-squares slope of a sequence's per-frame error after its first 2\,s, in cm per "
        r"100 frames (HOI Err on ground-truth contact frames only). All values are medians over test sequences; "
        r"models and protocol as in Table~\ref{tab:sota_object_metrics}. Lowest error in \textbf{bold}. On IMHD, "
        r"the Obj Err of IMUHOI exceeds 40\,cm within the first 5\,s and then saturates, which keeps its slope "
        r"low.}",
        r"\vspace{-3mm}",
        r"\label{tab:drift}",
        r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\scriptsize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{L*{" + str(n * len(DATASETS)) + r"}{C}}",
        r"\toprule",
        "& " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{head}}}" for _, _, head in DATASETS) + r" \\",
        "".join(rf"\cmidrule(lr){{{2 + i * n}-{1 + (i + 1) * n}}}" for i in range(len(DATASETS))),
        "& " + " & ".join(rf"\multicolumn{{3}}{{c}}{{Obj Err}} & \multicolumn{{2}}{{c}}{{HOI Err}}"
                          for _ in DATASETS) + r" \\",
        "".join(rf"\cmidrule(lr){{{2 + i * n}-{4 + i * n}}}\cmidrule(lr){{{5 + i * n}-{6 + i * n}}}"
                for i in range(len(DATASETS))),
        r"\textbf{Methods}",
        "& " + " & ".join(" & ".join(head for _, _, head in TABLE_COLS) for _ in DATASETS) + r" \\",
        r"\midrule",
    ]
    for i, (key, *_rest) in enumerate(SERIES):
        if key == "imuhoivc":
            lines.append(r"\midrule")
        name = rf"\textbf{{{labels[key]}}}" if key == "ours" else labels[key]
        lines.append(name)
        lines.append("& " + "\n& ".join(" & ".join(fmt(ds, key, kind, h, True) for kind, h, _ in TABLE_COLS)
                                         for ds, _, _ in DATASETS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\vspace{-0.6em}", r"\end{table*}"]
    (OUT_DIR / "paper_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    md = ["| Method | " + " | ".join(f"{name} {kind.upper() if kind == 'hoi' else 'Obj'} {h.replace('s', ' s') if h != 'slope' else 'slope'}"
                                        for _, name, _ in DATASETS for kind, h, _ in TABLE_COLS) + " |",
          "|---|" + "---:|" * (n * len(DATASETS))]
    for key, label, *_ in SERIES:
        md.append(f"| {label} | " + " | ".join(fmt(ds, key, kind, h, False) for ds, _, _ in DATASETS
                                              for kind, h, _ in TABLE_COLS) + " |")
    (OUT_DIR / "paper_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    metrics = load()
    make_figure(metrics)
    make_table(metrics)
    print("wrote", OUT_DIR / "drift_long_horizon.{pdf,png}", "and", OUT_DIR / "paper_table.{tex,md}")


if __name__ == "__main__":
    main()
