#!/usr/bin/env python3
"""Regenerate Fig. 6 (drift_long_horizon.pdf) and Fig. 7 (topdown_object_trajectories.pdf) with TPAMI unified style."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import shutil
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import matplotlib.patheffects as pe
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 6.5

INK, INK2, GRID = "#0b0b0b", "#454441", "#e9e8e3"

METHODS_ORDER = (
    ("imu_only",       "IMU-only",             "#c93b76"),
    ("prior_fk_latch", "Prior-Fused FK-Latch", "#1baf7a"),
    ("imuhoi3b",       "IMU-HOI",              "#eda100"),
    ("ours",           "IMU-HOI++",            "#2a78d6"),
)

# Soft pastel bar palette (A: slate-blue, B: sage-green, C: warm-sand, D: soft-lavender)
ABCD_BARS = (
    ("A", "#dce5f1", "#52759c"),
    ("B", "#dfebe1", "#588261"),
    ("C", "#f4e7d4", "#a97b3e"),
    ("D", "#ebe1f2", "#84639d"),
)


def cummean(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x) / np.arange(1, len(x) + 1)


def generate_single_col_drift_figure() -> Path:
    qual_dir = ROOT / "experiments/08_error_drift_curves/qual_sequences"
    rend_dir = qual_dir / "renders"
    meta = json.loads((qual_dir / "metadata.json").read_text())
    curves_npz = np.load(qual_dir / "curves.npz")
    seqs = meta["sequences"]
    single = len(seqs) == 1

    width = 3.48
    height = 2.74 if single else 4.95
    fig = plt.figure(figsize=(width, height), facecolor="white")

    # Column-major fill for ncol=3: Row 1 = IMU-only, Prior-Fused FK-Latch, IMU-HOI; Row 2 = IMU-HOI++, GT
    leg_handles = [
        Line2D([], [], color="#c93b76", linewidth=1.45, label="IMU-only"),
        Line2D([], [], color="#2a78d6", linewidth=1.75, label="IMU-HOI++"),
        Line2D([], [], color="#1baf7a", linewidth=1.45, label="Prior-Fused FK-Latch"),
        Line2D([], [], color="#7f848d", linewidth=1.45, label="GT"),
        Line2D([], [], color="#eda100", linewidth=1.45, label="IMU-HOI"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.50, 0.996),
        ncol=3, frameon=False, fontsize=5.85, handlelength=1.45, columnspacing=0.95,
        handletextpad=0.35, labelspacing=0.28,
    )

    block_tops = (0.818,) if single else (0.908, 0.440)
    block_bots = (0.042,) if single else (0.500, 0.032)
    rows_all = list(METHODS_ORDER) + [("gt", "GT", "#7f848d")]

    for b_idx, seq_info in enumerate(seqs):
        y_top, y_bot = block_tops[b_idx], block_bots[b_idx]
        b_h = y_top - y_bot
        key = seq_info["key"]
        T = int(seq_info["num_frames"])
        t_s = np.arange(T) / 30.0
        t_max = float(t_s[-1])

        fig.text(0.012, y_top + (0.042 if single else 0.022), seq_info["title"], fontsize=6.9, fontweight="bold",
                 color=INK, ha="left", va="center")

        # Left error-time curve axis (clean open top/right spines + subtle horizontal gridlines)
        ax_c = fig.add_axes([0.118, y_bot + (0.095 if single else 0.042), 0.362, b_h - (0.112 if single else 0.056)])
        ax_c.set_facecolor("white")
        ax_c.grid(axis="y", color=GRID, linestyle="-", linewidth=0.5, zorder=0)
        ax_c.set_axisbelow(True)

        cum_curves = {}
        ax_c.plot([0.0, t_max], [0.0, 0.0], color="#7f848d", linewidth=1.40, solid_capstyle="round", clip_on=False, zorder=4)
        for m_key, _, m_col in METHODS_ORDER:
            err_cm = curves_npz[f"{key}/{m_key}/obj_err_cm"]
            cm_curve = cummean(err_cm)
            cum_curves[m_key] = cm_curve
            lw = 1.70 if m_key == "ours" else 1.28
            zord = 7 if m_key == "ours" else (6 if m_key == "imu_only" else 5)
            ax_c.plot(t_s, cm_curve, color=m_col, linewidth=lw, zorder=zord, clip_on=True)

        if seq_info.get("ylim_top"):
            ylim_top = float(seq_info["ylim_top"])
        else:
            bounded_max = max(float(np.max(cum_curves[m][15:])) for m in ("prior_fk_latch", "imuhoi3b", "ours") if m in cum_curves)
            ylim_top = np.ceil((bounded_max * 1.18) / 10.0) * 10.0

        # Pastel shaded vertical reference intervals A, B, C, D
        figma_intervals = seq_info.get("intervals_s")
        for (x0, x1), (ltr, bar_fill, txt_col) in zip(figma_intervals, ABCD_BARS):
            ax_c.axvspan(x0, x1, ymin=0.0, ymax=1.0, facecolor=bar_fill, alpha=0.38,
                         edgecolor="none", linewidth=0.0, zorder=1)
            ax_c.text(
                0.5 * (x0 + x1), ylim_top * 0.935, ltr,
                ha="center", va="center", fontsize=5.8, fontweight="bold",
                color=txt_col, zorder=9,
            )

        # Clean off-scale exit annotation for IMU-only without overlapping A/B/C/D letters or curves
        if "imu_only" in cum_curves:
            imu_c = cum_curves["imu_only"]
            over = np.flatnonzero(imu_c > ylim_top)
            if len(over) > 0:
                exit_t = float(t_s[int(over[0])])
                ax_c.annotate(
                    f"\u2191 {imu_c[-1]:.0f} cm",
                    xy=(exit_t - t_max * 0.015, ylim_top * 0.985),
                    xytext=(max(exit_t - t_max * 0.145, t_max * 0.18), ylim_top * 0.835),
                    fontsize=5.35, fontweight="bold", color="#c93b76",
                    ha="right", va="center", zorder=10,
                    arrowprops=dict(arrowstyle="-|>", color="#c93b76", lw=0.65, shrinkA=1.5, shrinkB=0.5, mutation_scale=6.5),
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#e8c3d3", linewidth=0.45, alpha=0.94),
                )

        ax_c.set_xlim(0.0, t_max)
        ax_c.set_ylim(0.0, ylim_top)
        ax_c.tick_params(labelsize=5.5, length=2.2, width=0.6, pad=1.4, colors=INK2)
        ax_c.set_ylabel("Cumulative Obj Err (cm)", fontsize=6.0, color=INK, labelpad=1.6)
        ax_c.set_xlabel("Time (s)", fontsize=6.0, color=INK, labelpad=1.3)
        ax_c.spines["top"].set_visible(False)
        ax_c.spines["right"].set_visible(False)
        ax_c.spines["left"].set_linewidth(0.65)
        ax_c.spines["left"].set_color(INK2)
        ax_c.spines["bottom"].set_linewidth(0.65)
        ax_c.spines["bottom"].set_color(INK2)

        # Right 4x5 3D human+object keyframe grid with matching pastel column header badges
        gx0, gx1 = 0.494, 0.994
        gy0, gy1 = y_bot + 0.014, y_top - (0.044 if single else 0.024)
        col_w = (gx1 - gx0) / 4.0
        row_h = (gy1 - gy0) / 5.0

        ax_ov = fig.add_axes([gx0, gy0, gx1 - gx0, gy1 - gy0 + (0.088 if single else 0.034)], frameon=False)
        ax_ov.set_xlim(0, 1)
        ax_ov.set_ylim(0, 1)
        ax_ov.axis("off")
        for c_i, (ltr, bar_fill, txt_col) in enumerate(ABCD_BARS):
            cx = (c_i + 0.5) / 4.0
            pill_w, pill_h = 0.175, 0.070
            pill = FancyBboxPatch(
                (cx - pill_w / 2.0, 0.955 - pill_h / 2.0), pill_w, pill_h,
                boxstyle="round,pad=0.008,rounding_size=0.016",
                facecolor=bar_fill, edgecolor="none", alpha=0.52, zorder=3,
            )
            ax_ov.add_patch(pill)
            ax_ov.text(cx, 0.955, ltr, ha="center", va="center",
                       fontsize=5.8, fontweight="bold", color=txt_col, zorder=4)
            if c_i > 0:
                ax_ov.plot([c_i / 4.0, c_i / 4.0], [0.01, 0.890], color="#c8c7c2",
                           linestyle=(0, (3.0, 2.0)), linewidth=0.52, zorder=2)

        for c_i in range(4):
            for r_i, (m_key, _, _) in enumerate(rows_all):
                cell = seq_info["cells"][f"{c_i}_{r_i}"]
                im = mpimg.imread(rend_dir / cell["image"])
                cx0 = gx0 + c_i * col_w + 0.0025
                cy0 = gy1 - (r_i + 1) * row_h + 0.0025
                ax_m = fig.add_axes([cx0, cy0, col_w - 0.005, row_h - 0.005], frameon=False)
                ax_m.axis("off")
                ih, iw = im.shape[:2]
                ax_m.imshow(im, extent=(0, iw, ih, 0), interpolation="lanczos")
                ax_m.set_xlim(-3, iw + 3)
                ax_m.set_ylim(ih + 3, -3)
                ax_m.set_aspect("equal", anchor="C")

    out_dir = ROOT / "experiments/08_error_drift_curves"
    out_pdf = out_dir / "drift_long_horizon.pdf"
    out_png = out_dir / "drift_long_horizon.png"
    fig.savefig(out_pdf, dpi=360, facecolor="white")
    fig.savefig(out_png, dpi=360, facecolor="white")
    plt.close(fig)

    latex_pdf = ROOT / "latex/Figures/drift_long_horizon.pdf"
    if latex_pdf.parent.is_dir():
        shutil.copy2(out_pdf, latex_pdf)
    print("saved", out_pdf)
    return out_png


_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--regen-drift", action="store_true", help="Rebuild drift_long_horizon.pdf via matplotlib instead of keeping the Figma vector export.")
_ap.add_argument("--drift-only", action="store_true", help="Only rebuild drift_long_horizon.pdf and exit without touching Fig. 8.")
_args, _ = _ap.parse_known_args()

# --- 1. Fig. 7: Single-column long-horizon error curves + A-D 3D reconstructions ---
if _args.regen_drift or _args.drift_only:
    generate_single_col_drift_figure()
if _args.drift_only:
    raise SystemExit(0)

# Also preserve aggregate 3-dataset statistical plot under drift_long_horizon_stats.pdf
sys.path.insert(0, str(ROOT / "scripts/drift_b1"))
import make_paper_drift as mpd

mpd.DATASETS = (("imhd", "IMHD\u00b2", r"\text{IMHD}^2"), ("behave", "BEHAVE", "BEHAVE"), ("hodome", "HODome", "HODome"))
mpd.SERIES = (
    ("imuhoi3b", "IMU-HOI", "#eda100", "-", True),
    ("imuhoivc", "IMU-HOI interaction + Our object", "#1baf7a", (0, (4.0, 1.6)), False),
    ("ourvc_imuhoiot", "Our interaction + IMU-HOI object", "#c93b76", (0, (1.6, 1.2)), False),
    ("ours", "IMU-HOI++", "#2a78d6", "-", True),
)
# Redirect mpd output stem so it does not overwrite single-column drift_long_horizon.pdf
_orig_out = ROOT / "experiments/08_error_drift_curves/drift_long_horizon.pdf"
_bak_bytes = _orig_out.read_bytes()
_orig_png = ROOT / "experiments/08_error_drift_curves/drift_long_horizon.png"
_bak_png = _orig_png.read_bytes()
metrics = mpd.load()
mpd.make_figure(metrics)
shutil.move(str(_orig_out), str(ROOT / "experiments/08_error_drift_curves/drift_long_horizon_stats.pdf"))
shutil.move(str(_orig_png), str(ROOT / "experiments/08_error_drift_curves/drift_long_horizon_stats.png"))
_orig_out.write_bytes(_bak_bytes)
_orig_png.write_bytes(_bak_png)
shutil.copy2(_orig_out, ROOT / "latex/Figures/drift_long_horizon.pdf")
print("saved", ROOT / "experiments/08_error_drift_curves/drift_long_horizon_stats.pdf")

# --- 2. Fig. 7: Top-down object trajectories (palette 100% matched to Fig. 2) ---
sys.path.insert(0, str(ROOT / "scripts/bev_traj"))
import plot_bev as pb

pb.DATASETS = {"omomo": "OMOMO", "imhd": "IMHD\u00b2", "behave": "BEHAVE", "hodome": "HODome", "pahoi": "PAHOI"}
pb.METHODS = {
    "dip18": ("DIP*", "#7a5cd6"),
    "tip": ("TIP*", "#e34948"),
    "transpose": ("TransPose*", "#1f9d63"),
    "globalpose": ("GlobalPose*", "#eb6834"),
    "imuhoi": ("IMU-HOI", "#eda100"),
    "ours": ("IMU-HOI++", "#2a78d6"),
}


def generate_topdown_trajectories_figure() -> Path:
    all_data = {ds: pb.load(ds) for ds in pb.DATASETS}
    methods = list(pb.METHODS)
    rows = len(pb.DATASETS)
    n_cols = len(methods)
    width = pb.WIDTH  # 7.16 in (IEEE two-column full width)

    pad_in = 0.042
    spacer_w = 0.006
    right_in = pad_in + 0.020
    panel_est = (width - 0.42) / n_cols
    top_margin_in = 0.285
    bot_margin_in = 0.315
    fig_h = panel_est * rows + top_margin_in + bot_margin_in

    fig = plt.figure(figsize=(width, fig_h), facecolor="white")
    gs_raw = fig.add_gridspec(
        rows,
        n_cols + 1,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, spacer_w, 1.0],
        left=0.045,
        right=1.0 - right_in / width,
        top=1.0 - top_margin_in / fig_h,
        bottom=bot_margin_in / fig_h,
        hspace=0.06,
        wspace=0.05,
    )

    class _GSProxy:
        def __getitem__(self, key):
            r, c = key
            return gs_raw[r, c if c < n_cols - 1 else n_cols]

    gs = _GSProxy()

    handles = [
        Line2D([], [], color=pb.GT_COLOR, linewidth=2.4, label="ground truth"),
        Line2D([], [], color=pb.INK2, linewidth=0.75, label="estimate (method color)"),
        Line2D([], [], marker="^", linestyle="", color=pb.INK, markersize=3.5, label="start"),
        Line2D([], [], marker="s", linestyle="", color=pb.INK, markersize=3.0, label="ground-truth end"),
        Line2D([], [], marker="o", linestyle="", color=pb.INK2, markersize=3.2, label="estimated end"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.0),
        ncol=5,
        frameon=False,
        fontsize=7,
        handlelength=1.6,
        columnspacing=1.5,
    )

    for r_idx, (ds, ds_label) in enumerate(pb.DATASETS.items()):
        pb.draw_row(
            fig, gs, r_idx, all_data[ds], pb.PICKS[ds], "obj", methods, ds_label, titles=(r_idx == 0)
        )

    title_pad = 3.2
    for ax in fig.axes:
        ax.set_zorder(2)
        ax.patch.set_facecolor("white")
        for coll in ax.collections:
            coll.set_sizes(coll.get_sizes() * 1.35)
        t_str = ax.get_title()
        if t_str:
            if t_str == "IMU-HOI++":
                ax.set_title("IMU-HOI++", fontsize=8, pad=title_pad, fontweight="bold", color="#18549e")
            else:
                ax.set_title(t_str, fontsize=8, pad=title_pad, color=pb.INK)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    ours_axes = [fig.axes[r_idx * n_cols + (n_cols - 1)] for r_idx in range(rows)]
    top_pos = ours_axes[0].get_position()
    bot_pos = ours_axes[-1].get_position()
    t_bbox = ours_axes[0].title.get_window_extent(renderer).transformed(fig.transFigure.inverted())
    gap_below_title = (t_bbox.y0 - top_pos.y1) * fig_h

    x0_in = top_pos.x0 * width - pad_in
    x1_in = top_pos.x1 * width + pad_in
    y0_in = bot_pos.y0 * fig_h - pad_in
    y1_in = t_bbox.y1 * fig_h + max(0.044, gap_below_title)

    # Soft oursbg (#eef5fc, matching LaTeX tables) gutter tint behind pure-white panels
    ax_bg = fig.add_axes([0, 0, 1, 1], frameon=False, zorder=0.5)
    ax_bg.set_xlim(0, width)
    ax_bg.set_ylim(0, fig_h)
    ax_bg.axis("off")
    ax_bg.add_patch(
        FancyBboxPatch(
            (x0_in, y0_in),
            x1_in - x0_in,
            y1_in - y0_in,
            boxstyle="round,pad=0.0,rounding_size=0.038",
            facecolor="#eef5fc",
            edgecolor="none",
        )
    )

    # Outer blue column frame around the entire IMU-HOI++ column
    ax_fg = fig.add_axes([0, 0, 1, 1], frameon=False, zorder=10)
    ax_fg.set_xlim(0, width)
    ax_fg.set_ylim(0, fig_h)
    ax_fg.axis("off")
    ax_fg.add_patch(
        FancyBboxPatch(
            (x0_in, y0_in),
            x1_in - x0_in,
            y1_in - y0_in,
            boxstyle="round,pad=0.0,rounding_size=0.038",
            facecolor="none",
            edgecolor="#2a78d6",
            linewidth=1.15,
        )
    )

    pb.OUT.mkdir(parents=True, exist_ok=True)
    out_pdf = pb.OUT / "topdown_object_trajectories_full.pdf"
    for ext in ("pdf", "png"):
        fig.savefig(pb.OUT / f"topdown_object_trajectories_full.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("saved", out_pdf)

    for dst in (
        ROOT / "experiments/Figures/topdown_object_trajectories_full.pdf",
        ROOT / "latex/Figures_supp/topdown_object_trajectories_full.pdf",
    ):
        if dst.parent.is_dir():
            shutil.copy2(out_pdf, dst)
            print("copied ->", dst)
    return out_pdf


OVERLAID_STYLE_SPEC = (
    ("gt",         "Ground Truth", "#1e1e1e", "-",                                   1.38, 0.95, 6.2),
    ("dip18",      "DIP*",         "#7a5cd6", (0, (3.4, 1.35, 1.0, 1.15, 1.0, 1.35)), 0.92, 0.84, 3.0),
    ("tip",        "TIP*",         "#e34948", (0, (1.2, 1.4)),                       0.96, 0.84, 3.1),
    ("transpose",  "TransPose*",   "#1f9d63", (0, (4.0, 1.35, 1.05, 1.35)),          0.92, 0.84, 3.2),
    ("globalpose", "GlobalPose*",  "#eb6834", (0, (2.6, 1.5)),                       0.95, 0.86, 4.0),
    ("imuhoi",     "IMU-HOI",      "#d88e00", (0, (5.0, 1.8)),                       1.06, 0.90, 5.0),
    ("ours",       "IMU-HOI++",    "#2a78d6", "-",                                   1.42, 0.98, 7.5),
)

# Clean late-horizon single-lap windows (t_start_s, t_end_s) for minute-long benchmarks (continuous online run from t=0, no reset)
OVERLAID_SLICE_SPECS = {
    "omomo":  ("5660", None),
    "imhd":   ("20230825__20230825_songzn_bat__bat_holdhead_hit", (46.0, 61.0)),
    "behave": ("Date01_Sub01_monitor_move", (30.7, 42.7)),
    "hodome": ("subject01_keyboard", (27.5, 42.5)),
    "pahoi":  ("1_290", None),
}


def _draw_overlaid_bev_panel(ax, idx: int, ds: str, ds_label: str, data: dict, methods: list[str], compact: bool) -> None:
    name, twin = OVERLAID_SLICE_SPECS[ds]
    gt = data[methods[0]]["seq"][name]["obj_gt"]
    n = min(len(data[m]["seq"][name]["obj_pred"]) for m in methods)
    n = min(n, len(gt))
    s = 0 if twin is None else max(0, int(round(twin[0] * pb.FPS)))
    e = n if twin is None else min(n, int(round(twin[1] * pb.FPS)))

    origin = gt[s, [0, 2]].copy()
    gt_xy = np.column_stack([gt[s:e, 0] - origin[0], -(gt[s:e, 2] - origin[1])])

    preds_xy = {}
    errs_cm = {}
    for m in methods:
        p3 = data[m]["seq"][name]["obj_pred"][s:e]
        preds_xy[m] = np.column_stack([p3[:, 0] - origin[0], -(p3[:, 2] - origin[1])])
        errs_cm[m] = float(np.linalg.norm(p3 - gt[s:e], axis=1).mean() * 100.0)

    centre = (gt_xy.max(0) + gt_xy.min(0)) / 2.0
    gt_half = max(float(np.abs(gt_xy - centre).max()), 0.35)
    reach = max(float(np.abs(p - centre).max()) for p in [gt_xy, *preds_xy.values()])
    half = 1.14 * min(reach, 1.82 * gt_half)
    t0_s, t1_s, tot_s = s / pb.FPS, e / pb.FPS, n / pb.FPS

    ax.set_facecolor("white")
    ax.grid(True, color="#eae9e4", linestyle="-", linewidth=0.48, zorder=0)
    ax.set_axisbelow(True)

    lw_scale = 0.88 if compact else 1.02
    for key, _, color, ls, lw, alpha, zord in OVERLAID_STYLE_SPEC:
        pts = gt_xy if key == "gt" else preds_xy[key]
        is_solid = ls == "-"
        (line_obj,) = ax.plot(
            pts[:, 0],
            pts[:, 1],
            color=color,
            linestyle=ls,
            linewidth=lw * lw_scale,
            alpha=alpha,
            solid_capstyle="round" if is_solid else "butt",
            solid_joinstyle="round",
            dash_joinstyle="round",
            zorder=zord,
        )
        if key == "ours":
            line_obj.set_path_effects(
                [pe.Stroke(linewidth=lw * lw_scale + 0.65, foreground="white", alpha=0.72), pe.Normal()]
            )

    ms_start = 16 if compact else 23
    ms_end = 19 if compact else 26
    ax.scatter(
        gt_xy[0, 0], gt_xy[0, 1], s=ms_start, marker="o",
        facecolor="#111111", edgecolor="white", linewidths=0.75, zorder=9,
    )
    ax.scatter(
        gt_xy[-1, 0], gt_xy[-1, 1], s=ms_end * 1.15, marker="x",
        color="white", linewidths=2.1, zorder=8.8,
    )
    ax.scatter(
        gt_xy[-1, 0], gt_xy[-1, 1], s=ms_end, marker="x",
        color="#111111", linewidths=1.15, zorder=9.2,
    )

    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_aspect("equal", adjustable="box")

    nbins = 4 if compact else 5
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]))

    tick_fs = 5.8 if compact else 6.5
    lbl_fs = 6.2 if compact else 7.0
    ax.tick_params(labelsize=tick_fs, length=2.2, width=0.6, pad=1.5, colors=INK2)
    ax.set_xlabel("x (m)", fontsize=lbl_fs, color=INK, labelpad=1.4)
    ax.set_ylabel("z (m)", fontsize=lbl_fs, color=INK, labelpad=1.1)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK2)
    ax.spines["left"].set_linewidth(0.62)
    ax.spines["bottom"].set_color(INK2)
    ax.spines["bottom"].set_linewidth(0.62)

    badge_txt = f"0\u2013{tot_s:.0f} s" if twin is None else f"t = {t0_s:.0f}\u2013{t1_s:.0f} s / {tot_s:.0f} s"
    ax.text(
        0.97, 0.04, badge_txt, transform=ax.transAxes,
        ha="right", va="bottom", fontsize=5.2 if compact else 5.8, color=INK2, zorder=9.5,
        bbox=dict(
            boxstyle="round,pad=0.18,rounding_size=0.14",
            facecolor="white", edgecolor="#dcdbd6", linewidth=0.45, alpha=0.90,
        ),
    )

    letter = chr(ord("a") + idx)
    err_imuhoi = errs_cm["imuhoi"]
    err_ours = errs_cm["ours"]
    if compact:
        ax.set_title(f"{ds_label} ({err_imuhoi:.1f}\u2192{err_ours:.1f} cm)", fontsize=6.7, color=INK, pad=4.0)
        ax.text(
            -0.21, 1.038, letter, transform=ax.transAxes,
            fontsize=8.0, fontweight="bold", color=INK, ha="left", va="bottom",
        )
    else:
        ax.set_title(f"{ds_label} (Obj: {err_imuhoi:.1f}\u2192{err_ours:.1f} cm)", fontsize=7.3, color=INK, pad=4.5)
        ax.text(
            -0.16, 1.032, letter, transform=ax.transAxes,
            fontsize=8.8, fontweight="bold", color=INK, ha="left", va="bottom",
        )


def generate_overlaid_topdown_alternatives() -> None:
    """Preserve single-panel-per-dataset overlaid trajectory variants (1x5 strip & 3+2 two-row) alongside Variant A."""
    all_data = {ds: pb.load(ds) for ds in pb.DATASETS}
    methods = [k for k, *_ in OVERLAID_STYLE_SPEC if k != "gt"]
    handles = [
        Line2D([], [], color=color, linestyle=ls, linewidth=lw, label=label)
        for _, label, color, ls, lw, _, _ in OVERLAID_STYLE_SPEC
    ]
    ds_items = list(pb.DATASETS.items())

    # 1) 1x5 single-row full-width strip
    fig1 = plt.figure(figsize=(7.16, 2.02), facecolor="white")
    gs1 = fig1.add_gridspec(1, 5, left=0.048, right=0.995, top=0.79, bottom=0.145, wspace=0.28)
    for idx, (ds, ds_label) in enumerate(ds_items):
        _draw_overlaid_bev_panel(fig1.add_subplot(gs1[0, idx]), idx, ds, ds_label, all_data[ds], methods, compact=True)
    fig1.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.995),
        ncol=7, frameon=False, fontsize=6.8, handlelength=2.15, columnspacing=1.15, handletextpad=0.4,
    )
    stem1 = pb.OUT / "topdown_object_trajectories_overlaid_1x5"
    for ext in ("pdf", "png"):
        fig1.savefig(stem1.with_suffix(f".{ext}"), dpi=320, facecolor="white")
    plt.close(fig1)
    if (ROOT / "experiments/Figures").is_dir():
        shutil.copy2(stem1.with_suffix(".pdf"), ROOT / "experiments/Figures" / f"{stem1.name}.pdf")
    print("saved", stem1.with_suffix(".pdf"))

    # 2) 3+2 two-row large-panel layout
    fig2 = plt.figure(figsize=(7.16, 4.55), facecolor="white")
    gs2 = fig2.add_gridspec(2, 6, left=0.058, right=0.992, top=0.885, bottom=0.075, hspace=0.30, wspace=0.42)
    slots = (gs2[0, 0:2], gs2[0, 2:4], gs2[0, 4:6], gs2[1, 1:3], gs2[1, 3:5])
    for idx, ((ds, ds_label), slot) in enumerate(zip(ds_items, slots)):
        _draw_overlaid_bev_panel(fig2.add_subplot(slot), idx, ds, ds_label, all_data[ds], methods, compact=False)
    fig2.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.992),
        ncol=7, frameon=False, fontsize=7.1, handlelength=2.25, columnspacing=1.2, handletextpad=0.42,
    )
    stem2 = pb.OUT / "topdown_object_trajectories_overlaid_2row"
    for ext in ("pdf", "png"):
        fig2.savefig(stem2.with_suffix(f".{ext}"), dpi=320, facecolor="white")
    plt.close(fig2)
    if (ROOT / "experiments/Figures").is_dir():
        shutil.copy2(stem2.with_suffix(".pdf"), ROOT / "experiments/Figures" / f"{stem2.name}.pdf")
    print("saved", stem2.with_suffix(".pdf"))


SINGLE_COL_2X2_STYLE = (
    ("gt",         "Ground Truth", "#1c1c1c", "-",               1.02, 0.96, 6.0),
    ("globalpose", "GlobalPose*",  "#e2572b", (0, (2.4, 1.4)),   0.76, 0.86, 4.0),
    ("imuhoi",     "IMU-HOI",      "#d99000", (0, (4.8, 1.7)),   0.82, 0.90, 5.0),
    ("ours",       "IMU-HOI++",    "#2a78d6", "-",               1.05, 0.98, 7.5),
)

SINGLE_COL_2X2_PICKS = (
    ("omomo",  "OMOMO",  "2652",                       None),
    ("behave", "BEHAVE", "Date05_Sub06_backpack_hand", 240),
    ("hodome", "HODome", "subject09_pan",              None),
    ("pahoi",  "PAHOI",  "1_290",                      None),
)


def generate_single_col_2x2_topdown_figure() -> Path:
    """Single-column (3.48 in) 2x2 overlaid top-down trajectories (GT, GlobalPose*, IMU-HOI, IMU-HOI++)."""
    all_methods_6 = list(pb.METHODS)
    methods_3 = ["globalpose", "imuhoi", "ours"]
    loaded = {ds: pb.load(ds) for ds, _, _, _ in SINGLE_COL_2X2_PICKS}

    width, height = 3.48, 3.58
    fig = plt.figure(figsize=(width, height), facecolor="white")
    gs = fig.add_gridspec(
        2, 2,
        left=0.105, right=0.988,
        top=0.878, bottom=0.088,
        hspace=0.34, wspace=0.28,
    )

    for idx, (ds, ds_label, seq_name, max_frames) in enumerate(SINGLE_COL_2X2_PICKS):
        r, c = divmod(idx, 2)
        ax = fig.add_subplot(gs[r, c])
        data = loaded[ds]

        gt = data["ours"]["seq"][seq_name]["obj_gt"]
        n = min(len(data[m]["seq"][seq_name]["obj_pred"]) for m in all_methods_6)
        n = min(n, len(gt))
        if max_frames is not None:
            n = min(n, int(max_frames))

        origin = gt[0, [0, 2]].copy()
        gt_xy = np.column_stack([gt[:n, 0] - origin[0], -(gt[:n, 2] - origin[1])])

        preds_xy = {}
        errs_cm = {}
        for m in methods_3:
            p3 = data[m]["seq"][seq_name]["obj_pred"][:n]
            preds_xy[m] = np.column_stack([p3[:, 0] - origin[0], -(p3[:, 2] - origin[1])])
            errs_cm[m] = float(np.linalg.norm(p3 - gt[:n], axis=1).mean() * 100.0)

        centre = (gt_xy.max(0) + gt_xy.min(0)) / 2.0
        gt_half = max(float(np.abs(gt_xy - centre).max()), 0.35)
        reach = max(float(np.abs(p - centre).max()) for p in [gt_xy, *preds_xy.values()])
        half = 1.12 * min(reach, pb.CLIP * gt_half)
        dur_s = n / pb.FPS

        ax.set_facecolor("white")
        ax.grid(True, color="#eae9e4", linestyle="-", linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)

        for key, _, color, ls, lw, alpha, zord in SINGLE_COL_2X2_STYLE:
            pts = gt_xy if key == "gt" else preds_xy[key]
            is_solid = ls == "-"
            (ln,) = ax.plot(
                pts[:, 0], pts[:, 1],
                color=color, linestyle=ls, linewidth=lw, alpha=alpha,
                solid_capstyle="round" if is_solid else "butt",
                solid_joinstyle="round",
                dash_joinstyle="round",
                zorder=zord,
            )
            if key == "ours":
                ln.set_path_effects(
                    [pe.Stroke(linewidth=lw + 0.48, foreground="white", alpha=0.76), pe.Normal()]
                )

        ax.scatter(
            gt_xy[0, 0], gt_xy[0, 1], s=13.5, marker="o",
            facecolor="#111111", edgecolor="white", linewidths=0.65, zorder=9,
        )
        ax.scatter(
            gt_xy[-1, 0], gt_xy[-1, 1], s=16.5 * 1.15, marker="x",
            color="white", linewidths=1.75, zorder=8.8,
        )
        ax.scatter(
            gt_xy[-1, 0], gt_xy[-1, 1], s=16.5, marker="x",
            color="#111111", linewidths=0.98, zorder=9.2,
        )

        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] - half, centre[1] + half)
        ax.set_aspect("equal", adjustable="box")

        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(labelsize=5.7, length=2.1, width=0.58, pad=1.4, colors=INK2)
        ax.set_xlabel("x (m)", fontsize=6.1, color=INK, labelpad=1.2)
        ax.set_ylabel("z (m)", fontsize=6.1, color=INK, labelpad=0.9)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(INK2)
        ax.spines["left"].set_linewidth(0.60)
        ax.spines["bottom"].set_color(INK2)
        ax.spines["bottom"].set_linewidth(0.60)

        ax.text(
            0.965, 0.04, f"{dur_s:.0f} s", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.3, color=INK2, zorder=9.5,
            bbox=dict(
                boxstyle="round,pad=0.17,rounding_size=0.13",
                facecolor="white", edgecolor="#dcdbd6", linewidth=0.45, alpha=0.90,
            ),
        )

        letter = f"({chr(ord('a') + idx)})"
        ax.set_title(
            f"{ds_label} ({errs_cm['imuhoi']:.1f}\u2192{errs_cm['ours']:.1f} cm)",
            fontsize=6.5, color=INK, pad=3.8,
        )
        ax.text(
            -0.23, 1.036, letter, transform=ax.transAxes,
            fontsize=7.0, fontweight="bold", color=INK, ha="left", va="bottom",
        )

    handles = [
        Line2D([], [], color=c, linestyle=ls, linewidth=lw + 0.12, label=lbl)
        for _, lbl, c, ls, lw, _, _ in SINGLE_COL_2X2_STYLE
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.996),
        ncol=4,
        frameon=False,
        fontsize=6.1,
        handlelength=1.85,
        columnspacing=0.82,
        handletextpad=0.36,
    )

    stem_2x2 = pb.OUT / "topdown_object_trajectories_2x2"
    for ext in ("pdf", "png"):
        fig.savefig(stem_2x2.with_suffix(f".{ext}"), dpi=360, facecolor="white")
    plt.close(fig)

    out_pdf = stem_2x2.with_suffix(".pdf")
    out_png = stem_2x2.with_suffix(".png")
    sync_pairs = (
        (out_pdf, pb.OUT / "topdown_object_trajectories.pdf"),
        (out_png, pb.OUT / "topdown_object_trajectories.png"),
        (out_pdf, ROOT / "experiments/Figures/topdown_object_trajectories_2x2.pdf"),
        (out_pdf, ROOT / "experiments/Figures/topdown_object_trajectories.pdf"),
        (out_pdf, ROOT / "latex/Figures/topdown_object_trajectories.pdf"),
    )
    for src, dst in sync_pairs:
        if not dst.parent.is_dir():
            continue
        try:
            dst.write_bytes(src.read_bytes())
        except OSError:
            if dst.exists():
                dst.unlink()
            shutil.copyfile(src, dst)
        print("copied ->", dst)
    print("saved", out_pdf)
    return out_pdf


generate_topdown_trajectories_figure()
generate_overlaid_topdown_alternatives()
generate_single_col_2x2_topdown_figure()
