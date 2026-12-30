#!/usr/bin/env python3
"""Regenerate Fig. 9 (interaction_modes.pdf) & Fig. 10 (single-col perturbation_recovery.pdf + full supp version)."""
import argparse
from pathlib import Path
import shutil, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--only_fig10", action="store_true", help="Only regenerate Fig. 10 (perturbation_recovery).")
_cli_args, _ = _ap.parse_known_args()

# --- 1. Fig. 8 (formerly Fig. 9): Failure-case studio comparison (delegated to regen_fig8_failures.py) ---
if not _cli_args.only_fig10:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import regen_fig8_failures
    regen_fig8_failures.main()

# --- 2. Fig. 10: Perturbation recovery (single-col 2x2 on BEHAVE & HODome + 5-dataset full for Supp) ---
sys.path.insert(0, str(ROOT / "scripts/state_recovery_b3"))
import analyze_b3 as A
import plot_paper as pp

A.CAMPAIGN = ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/b3_view"
DS_LABEL = {"omomo": "OMOMO", "behave": "BEHAVE", "imhd": "IMHD\u00b2", "hodome": "HODome", "pahoi": "PAHOI"}
VEL_COLOR = "#4a4946"
VEL_STYLE = (0, (4.0, 1.6))
COLOR = {"imuhoi": "#eda100", "full": "#2a78d6"}
ECHO_COLOR = "#9a9994"
ECHO_STYLE = (0, (1.0, 1.4))
ONSET_COLOR = "#b03a2e"
ONSET_STYLE = (0, (3.2, 1.2, 0.9, 1.2))


def symlog_time_axis(ax):
    ax.set_xscale("symlog", linthresh=0.1, linscale=0.55)
    ax.set_xlim(-0.006, 10.6)
    ax.set_xticks([0, 0.1, 0.3, 1, 3, 10])
    ax.set_xticklabels(["0", "0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()


out_b3 = ROOT / "experiments/10_state_recovery_b3"
out_b3.mkdir(parents=True, exist_ok=True)
data_all = {(ds, row): A.event_curves(A.CAMPAIGN / "runs/main" / ds / f"{row}.npz", 300)
            for ds in A.DATASETS for row in ("imuhoi", "full")}
t = np.arange(301) / A.FPS
lo, hi = pp.ONSET_WINDOW
t_on = np.arange(lo, hi + 1) / A.FPS

# (2a) Full 5-dataset version -> perturbation_recovery_full.{pdf,png}
plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.8,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": pp.MUTED,
    "axes.linewidth": 0.6, "xtick.color": pp.INK2, "ytick.color": pp.INK2,
    "axes.labelcolor": pp.INK, "pdf.fonttype": 42, "ps.fonttype": 42,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
fig = plt.figure(figsize=(7.16, 3.72), facecolor="white")
gs_top = fig.add_gridspec(1, len(A.DATASETS), left=0.065, right=0.992, top=0.835, bottom=0.555, wspace=0.10)
gs_bot = fig.add_gridspec(1, len(A.DATASETS), left=0.065, right=0.992, top=0.375, bottom=0.095, wspace=0.10)

ymax_bot = 1.05
ax_bot_list = []
for j, ds in enumerate(A.DATASETS):
    ax = fig.add_subplot(gs_top[0, j])
    pp.style_axes(ax)
    symlog_time_axis(ax)
    for m in range(1, 300 // pp.ECHO_LAG + 1):
        ax.axvline(m * pp.ECHO_LAG / A.FPS, color=ECHO_COLOR, linewidth=0.6, linestyle=ECHO_STYLE, zorder=1)
    ev_full = [e for e in data_all[(ds, "full")] if e["variant"] == "d20" and e["stratum"] == "contact"]
    med_f, _, _ = pp.band(np.stack([e["r"] for e in ev_full]))
    t_end = float(t[np.flatnonzero(np.isfinite(med_f))[-1]])
    ax.plot([0.0, t_end], [1.0, 1.0], color=VEL_COLOR, linestyle=VEL_STYLE, linewidth=1.2, zorder=2)
    for row in ("imuhoi", "full"):
        ev = [e for e in data_all[(ds, row)] if e["variant"] == "d20" and e["stratum"] == "contact"]
        med, q25, q75 = pp.band(np.stack([e["r"] for e in ev]))
        ax.fill_between(t, q25, q75, color=COLOR[row], alpha=0.13, linewidth=0)
        ax.plot(t, med, color=COLOR[row], linestyle="-", linewidth=1.3,
                solid_capstyle="round", zorder=3 if row == "full" else 2.5)
    ax.set_ylim(-0.03, 1.08)
    ax.set_title(f"{DS_LABEL[ds]} ({len(ev_full)} events)", color=pp.INK, pad=2.5)
    if j == 0:
        ax.set_ylabel("Residual error ($r$)")
    else:
        ax.set_yticklabels([])

    ax2 = fig.add_subplot(gs_bot[0, j])
    ax_bot_list.append(ax2)
    pp.style_axes(ax2)
    ax2.set_xlim(lo / A.FPS, hi / A.FPS)
    ax2.set_xticks([-1, 0, 1, 2, 3])
    if j == 0:
        ax2.set_ylabel("Residual error ($r$)")
    else:
        ax2.set_yticklabels([])
    aligned = {row: pp.onset_aligned([e for e in data_all[(ds, row)] if e["variant"] == "d20" and e["stratum"] == "free"])
               for row in ("imuhoi", "full")}
    n_on = len(aligned["full"])
    ax2.set_title(f"{DS_LABEL[ds]} ({n_on} events)", color=pp.INK, pad=2.5)
    if n_on < pp.MIN_ONSET_EVENTS:
        ax2.text(0.5, 0.5, f"only {n_on} events reach\ncontact within 10 s\n(not plotted)", transform=ax2.transAxes,
                 ha="center", va="center", color=pp.INK2, fontsize=6.3)
        continue
    ax2.axvline(0, color=ONSET_COLOR, linewidth=0.85, linestyle=ONSET_STYLE, zorder=1.5)
    med_on_f, _, _ = pp.band(aligned["full"])
    valid_on = np.flatnonzero(np.isfinite(med_on_f))
    ax2.plot([float(t_on[valid_on[0]]), float(t_on[valid_on[-1]])], [1.0, 1.0],
             color=VEL_COLOR, linestyle=VEL_STYLE, linewidth=1.2, zorder=2)
    for row in ("imuhoi", "full"):
        med, q25, q75 = pp.band(aligned[row])
        ax2.fill_between(t_on, q25, q75, color=COLOR[row], alpha=0.13, linewidth=0)
        ax2.plot(t_on, med, color=COLOR[row], linestyle="-", linewidth=1.3, solid_capstyle="round",
                 zorder=3 if row == "full" else 2.5)
        ymax_bot = max(ymax_bot, float(np.nanmax(q75)) if np.isfinite(q75).any() else 0)

for ax2 in ax_bot_list:
    ax2.set_ylim(-0.03, min(ymax_bot * 1.02, 1.6))

fig.text(0.53, 0.488, "Time since injection (s)", ha="center", va="center", fontsize=7.0, color=pp.INK)
fig.text(0.53, 0.022, "Time relative to contact start (s)", ha="center", va="center", fontsize=7.0, color=pp.INK)

handles_full = [
    Line2D([], [], color=VEL_COLOR, linestyle=VEL_STYLE, linewidth=1.35,
           label="Velocity-integrating baselines (DIP*–GlobalPose*, $r\\equiv 1$)"),
    Line2D([], [], color=COLOR["imuhoi"], linestyle="-", linewidth=1.5, label="IMU-HOI"),
    Line2D([], [], color=COLOR["full"], linestyle="-", linewidth=1.5, label="IMU-HOI++"),
]
leg_top_f = fig.legend(handles=handles_full, loc="upper center", bbox_to_anchor=(0.52, 0.998), ncol=3,
                       frameon=False, handlelength=2.3, columnspacing=1.6, fontsize=7.0)
fig.add_artist(leg_top_f)

fig.text(0.012, 0.905, "(a) Injected during hand contact", fontsize=7.5, fontweight="bold", color=pp.INK, va="center")
leg_af = fig.legend(handles=[Line2D([], [], color=ECHO_COLOR, linestyle=ECHO_STYLE, linewidth=1.0,
                                    label="window start reaches a displaced frame (every 59 frames)")],
                    loc="center right", bbox_to_anchor=(0.995, 0.905), frameon=False,
                    handlelength=2.2, handletextpad=0.45, fontsize=6.7)
fig.add_artist(leg_af)

fig.text(0.012, 0.442, "(b) Injected outside contact, aligned to hand contact start",
         fontsize=7.5, fontweight="bold", color=pp.INK, va="center")
leg_bf = fig.legend(handles=[Line2D([], [], color=ONSET_COLOR, linestyle=ONSET_STYLE, linewidth=1.0,
                                    label="hand contact start ($t=0$)")],
                    loc="center right", bbox_to_anchor=(0.995, 0.442), frameon=False,
                    handlelength=2.2, handletextpad=0.45, fontsize=6.7)
fig.add_artist(leg_bf)

for ext in ("pdf", "png"):
    fig.savefig(out_b3 / f"perturbation_recovery_full.{ext}", dpi=300, facecolor="white")
plt.close(fig)

# (2b) Single-column 2x2 main-text version (BEHAVE + HODome) -> perturbation_recovery.{pdf,png} + latex/Figures/
plt.rcParams.update({
    "font.size": 6.8, "axes.titlesize": 7.0, "axes.labelsize": 6.8, "legend.fontsize": 6.2,
    "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "pdf.fonttype": 42, "ps.fonttype": 42,
})
ds_sub = ("behave", "hodome")
fig = plt.figure(figsize=(3.48, 3.62), facecolor="white")
gs_top = fig.add_gridspec(1, 2, left=0.125, right=0.985, top=0.835, bottom=0.545, wspace=0.16)
gs_bot = fig.add_gridspec(1, 2, left=0.125, right=0.985, top=0.365, bottom=0.085, wspace=0.16)

for j, ds in enumerate(ds_sub):
    ax = fig.add_subplot(gs_top[0, j])
    pp.style_axes(ax)
    symlog_time_axis(ax)
    for m in range(1, 300 // pp.ECHO_LAG + 1):
        ax.axvline(m * pp.ECHO_LAG / A.FPS, color=ECHO_COLOR, linewidth=0.6, linestyle=ECHO_STYLE, zorder=1)
    ax.plot([0.0, 10.0], [1.0, 1.0], color=VEL_COLOR, linestyle=VEL_STYLE, linewidth=1.15, zorder=2)
    for row in ("imuhoi", "full"):
        ev = [e for e in data_all[(ds, row)] if e["variant"] == "d20" and e["stratum"] == "contact"]
        med, q25, q75 = pp.band(np.stack([e["r"] for e in ev]))
        ax.fill_between(t, q25, q75, color=COLOR[row], alpha=0.13, linewidth=0)
        ax.plot(t, med, color=COLOR[row], linestyle="-", linewidth=1.3, zorder=3 if row == "full" else 2.5)
    ax.set_ylim(-0.03, 1.08)
    ax.set_title(f"{DS_LABEL[ds]} ({len(ev)})", color=pp.INK, pad=2.5)
    ax.set_xlabel("Time since injection (s)", labelpad=1.5)
    if j == 0:
        ax.set_ylabel("Residual error ($r$)")
    else:
        ax.set_yticklabels([])

    ax2 = fig.add_subplot(gs_bot[0, j])
    pp.style_axes(ax2)
    ax2.set_xlim(lo / A.FPS, hi / A.FPS)
    ax2.set_xticks([-1, 0, 1, 2, 3])
    ax2.axvline(0, color=ONSET_COLOR, linewidth=0.85, linestyle=ONSET_STYLE, zorder=1.5)
    ax2.plot([lo / A.FPS, hi / A.FPS], [1.0, 1.0], color=VEL_COLOR, linestyle=VEL_STYLE, linewidth=1.15, zorder=2)
    aligned = {row: pp.onset_aligned([e for e in data_all[(ds, row)] if e["variant"] == "d20" and e["stratum"] == "free"])
               for row in ("imuhoi", "full")}
    for row in ("imuhoi", "full"):
        med, q25, q75 = pp.band(aligned[row])
        ax2.fill_between(t_on, q25, q75, color=COLOR[row], alpha=0.13, linewidth=0)
        ax2.plot(t_on, med, color=COLOR[row], linestyle="-", linewidth=1.3, zorder=3 if row == "full" else 2.5)
    ax2.set_ylim(-0.03, 1.35)
    ax2.set_title(f"{DS_LABEL[ds]} ({len(aligned['full'])})", color=pp.INK, pad=2.5)
    ax2.set_xlabel("Time relative to contact (s)", labelpad=1.5)
    if j == 0:
        ax2.set_ylabel("Residual error ($r$)")
    else:
        ax2.set_yticklabels([])

method_handles = [
    Line2D([], [], color=VEL_COLOR, linestyle=VEL_STYLE, linewidth=1.25, label="Vel.-int. ($r\\equiv 1$)"),
    Line2D([], [], color=COLOR["imuhoi"], linestyle="-", linewidth=1.4, label="IMU-HOI"),
    Line2D([], [], color=COLOR["full"], linestyle="-", linewidth=1.4, label="IMU-HOI++"),
]
leg_top = fig.legend(handles=method_handles, loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=3,
                     frameon=False, handlelength=1.9, columnspacing=1.0, handletextpad=0.4, fontsize=6.3)
fig.add_artist(leg_top)

fig.text(0.02, 0.905, "(a) Injected during contact", fontsize=7.0, fontweight="bold", color=pp.INK, va="center")
leg_a = fig.legend(handles=[Line2D([], [], color=ECHO_COLOR, linestyle=ECHO_STYLE, linewidth=1.0,
                                   label="59-frame window echo")],
                   loc="center right", bbox_to_anchor=(0.995, 0.905), frameon=False,
                   handlelength=1.9, handletextpad=0.4, fontsize=6.1)
fig.add_artist(leg_a)

fig.text(0.02, 0.435, "(b) Injected outside contact", fontsize=7.0, fontweight="bold", color=pp.INK, va="center")
leg_b = fig.legend(handles=[Line2D([], [], color=ONSET_COLOR, linestyle=ONSET_STYLE, linewidth=1.0,
                                   label="Contact start ($t=0$)")],
                   loc="center right", bbox_to_anchor=(0.995, 0.435), frameon=False,
                   handlelength=1.9, handletextpad=0.4, fontsize=6.1)
fig.add_artist(leg_b)

for ext in ("pdf", "png"):
    fig.savefig(out_b3 / f"perturbation_recovery.{ext}", dpi=300, facecolor="white")
plt.close(fig)

shutil.copy2(out_b3 / "perturbation_recovery.pdf", ROOT / "latex/Figures/perturbation_recovery.pdf")
if (ROOT / "latex/Figures_supp").is_dir():
    shutil.copy2(out_b3 / "perturbation_recovery_full.pdf", ROOT / "latex/Figures_supp/perturbation_recovery_full.pdf")
print("saved", out_b3 / "perturbation_recovery.pdf")
