#!/usr/bin/env python3
"""Paper figures for the B3 state-recovery probe (CPU only).

  perturbation_recovery.pdf  main text, full width (fig:perturbation). (a) Events in contact at
                             injection: retained fraction r vs time since injection (log axis),
                             IMUHOI / w/o object-state modelling / IMUHOI++, 20 cm. (b) Events
                             without contact: r aligned to the next GT contact onset.
  perturbation_filter.pdf    appendix, full width (fig:perturbation_filter). IMUHOI++ only, events in
                             contact: 10 / 20 / 40 cm and 20 cm with only the fused position displaced
                             (filter state kept).
Paper spelling (IMUHOI, HODOME, row names of tab:ablation_heads) and entity colors follow the other
paper figures (scripts/drift_b1/make_paper_drift.py): IMUHOI++ blue, IMUHOI yellow; the ablation row takes
green, a slot no other paper figure uses (blue/yellow/green passes the dataviz validator all-pairs).

Curves are medians over events with an inter-quartile band; a curve stops where fewer than
half of its events are still observable (short OMOMO / PAHOI sequences).

    python scripts/state_recovery_b3/plot_paper.py [--tag main] [--out experiments/10_state_recovery_b3]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_b3 as A  # noqa: E402

DS_LABEL = {"omomo": "OMOMO", "behave": "BEHAVE", "imhd": "IMHD", "hodome": "HODOME", "pahoi": "PAHOI"}
ROW_LABEL = {"full": "IMUHOI++", "imuhoi": "IMUHOI", "wo_state": "w/o object-state modelling"}
# Same entity colors as the other paper figures (scripts/drift_b1/make_paper_drift.py).
COLOR = {"full": "#2a78d6", "imuhoi": "#eda100", "wo_state": "#008300"}
STYLE = {"full": "-", "imuhoi": "-", "wo_state": (0, (4, 1.6))}
ORDER = ("imuhoi", "wo_state", "full")  # ours drawn last, on top
MAG_COLOR = {"d10": "#86b6ef", "d20": "#2a78d6", "d40": "#104281"}  # ordinal blue ramp 250/450/650
MAG_WIDTH = {"d40": 2.6, "d20": 1.7, "d10": 0.9}
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
MIN_SURVIVAL = 0.5
MIN_ONSET_EVENTS = 30
ONSET_WINDOW = (-30, 90)  # frames around the next contact onset
ECHO_LAG = 59  # frames until the window start reaches a displaced frame (window 60); echoes repeat at multiples


def style_axes(ax):
    ax.grid(True, axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def band(r):
    """Median / IQR per column, NaN where fewer than MIN_SURVIVAL of the events are observable."""
    keep = np.mean(np.isfinite(r), 0) >= MIN_SURVIVAL
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(r, 0)
            q25 = np.nanpercentile(r, 25, 0)
            q75 = np.nanpercentile(r, 75, 0)
    return [np.where(keep, v, np.nan) for v in (med, q25, q75)]


def onset_aligned(events):
    lo, hi = ONSET_WINDOW
    rows = []
    for e in events:
        k_on = e["next_onset"]
        if k_on is None or not 0 < k_on:
            continue
        lags = k_on + np.arange(lo, hi + 1)
        vals = np.full(len(lags), np.nan)
        ok = (lags >= 1) & (lags < len(e["r"]))
        vals[ok] = e["r"][lags[ok]]
        rows.append(vals)
    return np.stack(rows) if rows else np.zeros((0, hi - lo + 1))


def log_time_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(1 / A.FPS * 0.92, 10.6)
    ax.set_xticks([0.1, 0.3, 1, 3, 10])
    ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--out", default=str(A.ROOT / "experiments/10_state_recovery_b3"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 7,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": MUTED,
                         "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6})

    data = {}
    for ds in A.DATASETS:
        for row in A.ROWS:
            data[(ds, row)] = A.event_curves(A.CAMPAIGN / "runs" / args.tag / ds / f"{row}.npz", 300)
    k = np.arange(301)
    t = k / A.FPS
    plotted = {}

    # ---------------- main figure ----------------
    fig = plt.figure(figsize=(7.16, 3.55), constrained_layout=True)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.0], hspace=0.04)
    ax_top = top.subplots(1, len(A.DATASETS), sharey=True)
    ax_bot = bottom.subplots(1, len(A.DATASETS), sharey=True)
    top.suptitle("(a) In contact at injection", x=0.01, ha="left", fontsize=7.5, color=INK, fontweight="bold")
    bottom.suptitle("(b) No contact at injection, aligned to the next contact onset", x=0.01, ha="left",
                    fontsize=7.5, color=INK, fontweight="bold")
    lo, hi = ONSET_WINDOW
    t_on = np.arange(lo, hi + 1) / A.FPS
    ymax_bot = 1.05
    for j, ds in enumerate(A.DATASETS):
        ax = ax_top[j]
        style_axes(ax)
        log_time_axis(ax)
        for m in range(1, 300 // ECHO_LAG + 1):
            ax.axvline(m * ECHO_LAG / A.FPS, color=MUTED, linewidth=0.6, linestyle=":", zorder=1)
        n_contact = None
        for row in ORDER:
            ev = [e for e in data[(ds, row)] if e["variant"] == "d20" and e["stratum"] == "contact"]
            n_contact = len(ev)
            med, q25, q75 = band(np.stack([e["r"] for e in ev]))
            ax.fill_between(t[1:], q25[1:], q75[1:], color=COLOR[row], alpha=0.13, linewidth=0)
            ax.plot(t[1:], med[1:], color=COLOR[row], linestyle=STYLE[row], linewidth=1.3,
                    solid_capstyle="round", zorder=3 if row == "full" else 2)
            plotted[f"contact/{ds}/{row}"] = {"t_s": t[1:].tolist(), "median": med[1:].tolist(),
                                              "q25": q25[1:].tolist(), "q75": q75[1:].tolist(), "n": n_contact}
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(f"{DS_LABEL[ds]} ({n_contact} events)", color=INK)
        if j == 0:
            ax.set_ylabel("Retained fraction $r$")

        ax = ax_bot[j]
        style_axes(ax)
        ax.set_xlim(lo / A.FPS, hi / A.FPS)
        ax.set_xticks([-1, 0, 1, 2, 3])
        if j == 0:
            ax.set_ylabel("Retained fraction $r$")
        aligned = {row: onset_aligned([e for e in data[(ds, row)] if e["variant"] == "d20" and e["stratum"] == "free"])
                   for row in ORDER}
        n_on = len(aligned["full"])
        ax.set_title(f"{DS_LABEL[ds]} ({n_on} events)", color=INK)
        if n_on < MIN_ONSET_EVENTS:
            ax.text(0.5, 0.5, f"only {n_on} events reach\ncontact within 10 s\n(not plotted)", transform=ax.transAxes,
                    ha="center", va="center", color=INK2, fontsize=6.5)
            continue
        ax.axvline(0, color=MUTED, linewidth=0.7, linestyle=":", zorder=1)
        for row in ORDER:
            med, q25, q75 = band(aligned[row])
            ax.fill_between(t_on, q25, q75, color=COLOR[row], alpha=0.13, linewidth=0)
            ax.plot(t_on, med, color=COLOR[row], linestyle=STYLE[row], linewidth=1.3, solid_capstyle="round",
                    zorder=3 if row == "full" else 2)
            ymax_bot = max(ymax_bot, float(np.nanmax(q75)) if np.isfinite(q75).any() else 0)
            plotted[f"onset/{ds}/{row}"] = {"t_s": t_on.tolist(), "median": med.tolist(), "q25": q25.tolist(),
                                            "q75": q75.tolist(), "n": n_on}
    for ax in ax_bot:
        ax.set_ylim(-0.03, min(ymax_bot * 1.02, 1.6))
    top.supxlabel("Time since injection (s)", fontsize=7, color=INK)
    bottom.supxlabel("Time from the next contact onset (s)", fontsize=7, color=INK)
    handles = [Line2D([], [], color=COLOR[row], linestyle=STYLE[row], linewidth=1.5, label=ROW_LABEL[row])
               for row in ("imuhoi", "wo_state", "full")]  # main-table row order
    handles.append(Line2D([], [], color=MUTED, linestyle=":", linewidth=0.9,
                          label="window start reaches a displaced frame (every 59 frames)"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, handlelength=2.6,
               columnspacing=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"perturbation_recovery.{ext}", dpi=220)
    plt.close(fig)

    # ---------------- appendix: magnitude + filter mechanism ----------------
    fig, axes = plt.subplots(1, len(A.DATASETS), figsize=(7.16, 1.95), sharey=True, constrained_layout=True)
    for j, ds in enumerate(A.DATASETS):
        ax = axes[j]
        style_axes(ax)
        log_time_axis(ax)
        ev_all = [e for e in data[(ds, "full")] if e["stratum"] == "contact"]
        for variant in ("d40", "d20", "d10"):
            med, _, _ = band(np.stack([e["r"] for e in ev_all if e["variant"] == variant]))
            ax.plot(t[1:], med[1:], color=MAG_COLOR[variant], linewidth=MAG_WIDTH[variant], solid_capstyle="round")
            plotted[f"mechanism/{ds}/{variant}"] = {"t_s": t[1:].tolist(), "median": med[1:].tolist()}
        med, _, _ = band(np.stack([e["r"] for e in ev_all if e["variant"] == "d20f"]))
        ax.plot(t[1:], med[1:], color=INK2, linewidth=1.1, linestyle=(0, (3, 1.5)))
        plotted[f"mechanism/{ds}/d20f"] = {"t_s": t[1:].tolist(), "median": med[1:].tolist()}
        n = sum(e["variant"] == "d20" for e in ev_all)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(f"{DS_LABEL[ds]} ({n} events)", color=INK)
        if j == 0:
            ax.set_ylabel("Retained fraction $r$")
    fig.supxlabel("Time since injection (s)", fontsize=7, color=INK)
    handles = [Line2D([], [], color=MAG_COLOR[v], linewidth=MAG_WIDTH[v], label=lab)
               for v, lab in (("d10", "10 cm"), ("d20", "20 cm"), ("d40", "40 cm"))]
    handles.append(Line2D([], [], color=INK2, linewidth=1.1, linestyle=(0, (3, 1.5)),
                          label="20 cm, fused position only (filter state kept)"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, handlelength=2.6,
               columnspacing=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"perturbation_filter.{ext}", dpi=220)
    plt.close(fig)

    (out / "paper_curves.json").write_text(json.dumps(plotted))
    print("wrote", out / "perturbation_recovery.pdf", out / "perturbation_filter.pdf", out / "paper_curves.json")


if __name__ == "__main__":
    main()
