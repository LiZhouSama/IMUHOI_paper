#!/usr/bin/env python3
"""Regenerate Fig. 3 (pose_encoding_map.pdf: 2-row t-SNE + OMOMO prototypes + BEHAVE contact timeline) & Supp Fig. S1 (pose_encoding_phase.pdf)."""
from pathlib import Path
import json, shutil, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/pose_encoding"))
sys.path.insert(0, str(ROOT / "scripts/b4_modes"))
import pe_common as C
import plot_encoding_map as pem
import partition_io as PIO

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
C.DATASETS = {"omomo": "OMOMO", "imhd": "IMHD\u00b2", "behave": "BEHAVE", "hodome": "HODome", "pahoi": "PAHOI"}
# Colorblind-safe phase palette: separate 'approach' (teal #1baf7a) from 'onset' (purple-violet #7a5cd6)
pem.PHASE_COLORS = {
    "idle": "#96958f", "approach": "#1baf7a", "onset": "#7a5cd6",
    "hold": "#2a78d6", "release": "#e34948", "post-release": "#eda100"
}
# Highlight our trained pose encoding bar in unified IMU-HOI++ blue (#2a78d6)
pem.BAR_REPS = (
    ("pose", "posture only", "#dedcd6"),
    ("in", "encoder input", "#b3b2ac"),
    ("rand", "untrained encoder", "#7f7e79"),
    ("b", "pose encoding", "#2a78d6"),
)
pem.PHASE_BARS = (
    ("in", "input kinematics", "#b3b2ac", -0.2),
    ("b", r"pose feature $\mathbf{b}_t$", "#2a78d6", 0.2),
)

ROW_LABELS_2LINE = (
    "Input body\nkinematics",
    "Learned pose\n" + r"feature $\mathbf{b}_t$",
)
COL_LABELS_1LINE = (
    "Input body kinematics",
    r"Learned pose feature $\mathbf{b}_t$",
)


def draw_sidebar_prototypes(fig, meta_path: Path, rect) -> None:
    """Place the 8 OMOMO prototype renders in a compact 4-row x 2-col right sidebar."""
    picks = json.loads(meta_path.read_text())
    x0, y0, w_tot, h_tot = rect
    # Group by the 4 classes in CONFIG order
    by_cls = {}
    for p in picks:
        by_cls.setdefault(p["class"], []).append(p)

    title_ax = fig.add_axes([x0, y0 + h_tot - 0.035, w_tot, 0.035], frameon=False)
    title_ax.axis("off")
    title_ax.text(0.5, 0.55, "OMOMO prototypes", ha="center", va="center", fontsize=7.5, color=C.INK, fontweight="bold")

    usable_h = h_tot - 0.045
    row_h = usable_h / 4.0
    for r, cls_name in enumerate(C.CONFIG):
        items = by_cls.get(cls_name, [])
        ry = y0 + usable_h - (r + 1) * row_h
        ax = fig.add_axes([x0, ry, w_tot, row_h], frameon=False)
        ax.axis("off")
        imgs = [mpimg.imread(meta_path.parent / "prototypes" / p["image"]) for p in items]
        gap = 18.0
        max_h = max(im.shape[0] for im in imgs)
        cur_x = 0.0
        for im in imgs:
            ih, iw = im.shape[:2]
            ax.imshow(im, extent=(cur_x, cur_x + iw, 0, ih), interpolation="lanczos", zorder=2)
            cur_x += iw + gap
        tot_w = cur_x - gap
        col = C.CONFIG_COLORS[C.CONFIG.index(cls_name)]
        ax.plot([0, tot_w], [-22, -22], color=col, linewidth=1.8, solid_capstyle="round", zorder=3)
        ax.text(tot_w / 2, -40, cls_name, ha="center", va="top", fontsize=6.8, color=C.INK)
        ax.set_xlim(-12, tot_w + 12)
        ax.set_ylim(-170, max_h + 20)
        ax.set_aspect("equal", anchor="C")


def decode_4state(prob_3: np.ndarray) -> np.ndarray:
    """Decode [T, 3] (p_L, p_R, p_m) into 4 states matching C.CONFIG using paper thresholds (0.15 hand, 0.5 motion)."""
    m = prob_3[:, 2] >= 0.5
    l = (prob_3[:, 0] >= 0.15) & m
    r = (prob_3[:, 1] >= 0.15) & m
    st = np.zeros(len(prob_3), dtype=np.int32)
    st[l & ~r] = 1
    st[~l & r] = 2
    st[l & r] = 3
    return st


def draw_runs_bar(ax, states: np.ndarray, y_bot: float, bar_h: float, fps: float = 30.0) -> None:
    s = 0
    n = len(states)
    for i in range(1, n + 1):
        if i == n or states[i] != states[s]:
            col = C.CONFIG_COLORS[int(states[s])]
            ax.add_patch(Rectangle((s / fps, y_bot), (i - s) / fps, bar_h,
                                   facecolor=col, edgecolor="none", zorder=2))
            s = i
    ax.add_patch(Rectangle((0.0, y_bot), n / fps, bar_h,
                           facecolor="none", edgecolor="#c9c8c2", linewidth=0.5, zorder=3))


def make_sidebar_map(results, samples, caches, store, out: Path, prototypes: Path) -> None:
    del prototypes  # Right-hand OMOMO prototypes removed in favor of full-width 2x5 t-SNE + bottom timeline (b)
    datasets = [ds for ds in C.DATASETS if f"{ds}/config/idx" in samples]
    timeline_meta = (C.EXP / "figures/timeline_behave.json")
    probs_root = ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/probs"
    has_timeline = timeline_meta.is_file() and (probs_root / "full/behave/probs/Date07_Sub08_suitcase.pt").is_file()

    height = 4.68 if has_timeline else 2.80
    fig = plt.figure(figsize=(pem.WIDTH, height), facecolor="white")

    dots = [plt.Line2D([], [], marker="o", linestyle="", markersize=4.5, color=c, label=name)
            for name, c in zip(C.CONFIG, C.CONFIG_COLORS)]

    if has_timeline:
        fig.text(0.010, 0.986, "(a) Human-only feature separability across five HOI benchmarks",
                 fontsize=7.9, fontweight="bold", color=C.INK, ha="left", va="top")
        fig.legend(handles=dots, loc="upper center", bbox_to_anchor=(0.525, 0.952), ncol=4, frameon=False, fontsize=7.3,
                   handletextpad=0.18, columnspacing=1.8)
        gs = fig.add_gridspec(
            2, len(datasets), height_ratios=[1.0, 1.0],
            left=0.058, right=0.992, top=0.876, bottom=0.404, hspace=0.085, wspace=0.052
        )
    else:
        fig.legend(handles=dots, loc="upper center", bbox_to_anchor=(0.525, 0.998), ncol=4, frameon=False, fontsize=7.3,
                   handletextpad=0.18, columnspacing=1.8)
        gs = fig.add_gridspec(
            2, len(datasets), height_ratios=[1.0, 1.0],
            left=0.058, right=0.992, top=0.875, bottom=0.030, hspace=0.095, wspace=0.052
        )

    rng = np.random.default_rng(0)
    colors = np.array(C.CONFIG_COLORS)
    for col, ds in enumerate(datasets):
        d, idx, y = caches[ds], samples[f"{ds}/config/idx"], samples[f"{ds}/config/y"].astype(int)
        e = results[ds]["config"]
        class_ids = np.array([C.CONFIG.index(name) for name in e["classes"]])
        order = rng.permutation(len(idx))
        for row, rep in enumerate(("in", "b")):
            ax = fig.add_subplot(gs[row, col])
            pem.scatter(ax, pem.embedding(ds, "config", rep, d, idx, store), colors[class_ids[y]], order, size=1.35)
            ax.text(0.04, 0.045, f"{e[rep]['knn']:.2f}", transform=ax.transAxes, fontsize=7.2, color=C.INK,
                    fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0))
            if row == 0:
                ax.set_title(C.DATASETS[ds], fontsize=8.1, pad=3.2)
            if col == 0:
                ax.set_ylabel(ROW_LABELS_2LINE[row], fontsize=7.4, labelpad=4, linespacing=1.15)

    if has_timeline:
        fig.text(0.010, 0.360,
                 "(b) Contact-state timeline on a continuous test sequence (BEHAVE, suitcase, 47.3 s)",
                 fontsize=7.9, fontweight="bold", color=C.INK, ha="left", va="center")
        stem = "Date07_Sub08_suitcase"
        rec = PIO.load_partition("behave")["sequences"][stem]
        p_ours = torch.load(probs_root / "full/behave/probs" / f"{stem}.pt", map_location="cpu", weights_only=False)["pred_hand_contact_prob"].numpy()
        p_base = torch.load(probs_root / "imuhoi/behave/probs" / f"{stem}.pt", map_location="cpu", weights_only=False)["pred_hand_contact_prob"].numpy()
        gt_raw = np.where(rec["ftype"] <= 2, 0, rec["ftype"] - 2)
        T = min(len(gt_raw), len(p_ours), len(p_base))
        gt = gt_raw[:T]
        s_base = decode_4state(p_base[:T])
        s_ours = decode_4state(p_ours[:T])
        fps = 30.0
        dur = T / fps

        acc_base = float((s_base == gt).mean()) * 100.0
        acc_ours = float((s_ours == gt).mean()) * 100.0
        sw_gt = int((gt[1:] != gt[:-1]).sum())
        sw_base = int((s_base[1:] != s_base[:-1]).sum())
        sw_ours = int((s_ours[1:] != s_ours[:-1]).sum())

        tl_left, tl_right = 0.106, 0.804
        tl_y0, tl_h = 0.065, 0.105
        ax_tl = fig.add_axes([tl_left, tl_y0, tl_right - tl_left, tl_h])
        lanes = [
            ("Ground truth", gt, 2.0, f"{sw_gt} transitions", False),
            ("IMU-HOI", s_base, 1.0, f"{acc_base:.1f}% acc. ({sw_base} switches)", False),
            ("IMU-HOI++", s_ours, 0.0, f"{acc_ours:.1f}% acc. ({sw_ours} switches)", True),
        ]
        bar_h = 0.72
        for label, arr, y0, stat_txt, is_bold in lanes:
            draw_runs_bar(ax_tl, arr, y0, bar_h, fps=fps)
            ax_tl.text(-0.65, y0 + bar_h / 2, label, ha="right", va="center",
                       fontsize=7.3, fontweight="bold" if is_bold else "normal", color=C.INK)
            ax_tl.text(dur + 0.60, y0 + bar_h / 2, stat_txt, ha="left", va="center",
                       fontsize=6.7, fontweight="bold" if is_bold else "normal",
                       color=C.INK if is_bold else C.INK2)

        ax_tl.set_xlim(0.0, dur)
        ax_tl.set_ylim(-0.08, 2.82)
        ax_tl.set_yticks([])
        ax_tl.set_xticks([0, 10, 20, 30, 40, round(dur, 1)])
        ax_tl.set_xticklabels(["0", "10", "20", "30", "40", f"{dur:.1f}"], fontsize=6.5, color=C.INK2)
        ax_tl.tick_params(axis="x", length=2.2, width=0.6, colors=C.INK2, pad=1.8)
        ax_tl.set_xlabel("Time (s)", fontsize=7.2, color=C.INK, labelpad=1.5)
        for side in ("top", "right", "left"):
            ax_tl.spines[side].set_visible(False)
        ax_tl.spines["bottom"].set_color(C.INK2)
        ax_tl.spines["bottom"].set_linewidth(0.6)

        manifest = json.loads(timeline_meta.read_text())
        kf_dir = timeline_meta.parent / "timeline_behave"
        n_kf = len(manifest)
        kf_y0, kf_h = 0.214, 0.132
        slot_w = (tl_right - tl_left) / n_kf

        for i, item in enumerate(manifest):
            sx = tl_left + i * slot_w
            ax_kf = fig.add_axes([sx + 0.004, kf_y0, slot_w - 0.008, kf_h], frameon=False)
            ax_kf.axis("off")
            im = mpimg.imread(kf_dir / item["image"])
            ih, iw = im.shape[:2]
            ax_kf.imshow(im, extent=(0, iw, 0, ih), interpolation="lanczos", zorder=2)
            col = C.CONFIG_COLORS[int(item["state"])]
            ax_kf.plot([-20, iw + 20], [-18, -18], color=col, linewidth=2.0, solid_capstyle="round", zorder=3)
            ax_kf.set_xlim(-25, iw + 25)
            ax_kf.set_ylim(-30, ih + 10)
            ax_kf.set_aspect("equal", anchor="S")

            cx_fig = sx + slot_w / 2.0
            fig.text(cx_fig, kf_y0 - 0.004, f"{item['label']}\n({item['time_s']:.1f} s)",
                     ha="center", va="top", fontsize=6.3, color=C.INK, linespacing=1.12)

            t_s = float(item["time_s"])
            ax_tl.plot([t_s, t_s], [0.0, 2.72], color="#222222", linewidth=0.65,
                       linestyle=(0, (1.8, 1.5)), alpha=0.65, zorder=5)
            tl_x_fig = tl_left + (t_s / dur) * (tl_right - tl_left)
            tl_y_top = tl_y0 + (2.74 + 0.08) / (2.82 + 0.08) * tl_h
            con = ConnectionPatch(
                xyA=(cx_fig, kf_y0 - 0.045), coordsA=fig.transFigure,
                xyB=(tl_x_fig, tl_y_top), coordsB=fig.transFigure,
                color="#666666", linewidth=0.65, linestyle=(0, (2.2, 1.6)), zorder=4
            )
            fig.add_artist(con)

    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400, facecolor="white")
    plt.close(fig)
    print("saved", out.with_suffix(".pdf"))


def make_phase_supp(results, samples, caches, store, out: Path, ds: str = "omomo") -> None:
    """Regenerate pose_encoding_phase.pdf for Supplementary with leading 0.xx and distinct onset/approach colors."""
    d, idx, y = caches[ds], samples[f"{ds}/phase/idx"], samples[f"{ds}/phase/y"].astype(int)
    e = results[ds]["phase"]
    classes = e["classes"]
    colors = np.array([pem.PHASE_COLORS[name] for name in classes])
    fig = plt.figure(figsize=(pem.WIDTH, 2.50), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.38], left=0.008, right=0.995, top=0.815, bottom=0.03, wspace=0.05)
    order = np.random.default_rng(0).permutation(len(idx))
    for col, rep in enumerate(("in", "b")):
        ax = fig.add_subplot(gs[0, col])
        pem.scatter(ax, pem.embedding(ds, "phase", rep, d, idx, store), colors[y], order, size=1.5)
        ax.text(0.04, 0.045, f"{e[rep]['knn']:.2f}", transform=ax.transAxes, fontsize=7.5, color=C.INK, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
        ax.set_title(COL_LABELS_1LINE[col], fontsize=8, pad=3)
    dots = [plt.Line2D([], [], marker="o", linestyle="", markersize=4.2, color=c, label=name)
            for name, c in zip(classes, colors)]
    fig.legend(handles=dots, loc="upper left", bbox_to_anchor=(0.03, 1.005), ncol=6, frameon=False, fontsize=7,
               handletextpad=0.1, columnspacing=1.0)
    sub = gs[0, 2].subgridspec(1, 1)
    ax = fig.add_subplot(sub[0, 0])
    box = ax.get_position()
    ax.set_position([box.x0 + 0.058, box.y0 + 0.125, box.width - 0.062, box.height - 0.125])
    x = np.arange(len(classes))
    for rep, label, color, shift in pem.PHASE_BARS:
        vals = e[rep]["knn_recall"]
        ax.bar(x + shift, vals, width=0.36, color=color, label=label, zorder=3)
        for xi, v in zip(x + shift, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, color=C.INK)
    ax.axhline(e["chance"], color=C.INK2, linewidth=0.7, linestyle=(0, (2, 2)), zorder=2, label="chance")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-0.6, len(classes) - 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([name.replace("post-release", "post-\nrelease") for name in classes], fontsize=6.1)
    ax.tick_params(axis="x", length=0, pad=6.5, colors=C.INK)
    ax.scatter(x, np.full(len(x), -0.045), s=13, c=colors, clip_on=False, zorder=5, linewidths=0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(axis="y", length=2, width=0.5, labelsize=6.5, colors=C.INK2, pad=1.5)
    ax.set_ylabel("Recall of the phase", fontsize=7.5, labelpad=3)
    ax.grid(axis="y", color=C.GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C.INK2)
        ax.spines[side].set_linewidth(0.6)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False, fontsize=7, handlelength=1.2,
              handleheight=0.8, columnspacing=1.1, borderaxespad=0.0)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400, facecolor="white")
    plt.close(fig)
    print("saved", out.with_suffix(".pdf"))


if __name__ == "__main__":
    s2r_pe = ROOT.parent / "IMUHOI_imhdfix/outputs/imhdfix_20261202/s2r/paper/pose_encoding"
    if (s2r_pe / "exp15/results/separability.json").is_file() and (s2r_pe / "cache/embeddings.npz").is_file():
        C.CACHE = s2r_pe / "cache"
        sep_path = s2r_pe / "exp15/results/separability.json"
    else:
        sep_path = C.EXP / "results/separability.json"
    results = json.loads(sep_path.read_text())
    samples = dict(np.load(C.CACHE / "samples.npz"))
    caches = {ds: C.load_cache(ds) for ds in C.DATASETS if ds in results and (C.CACHE / f"{ds}.npz").exists()}
    store = dict(np.load(C.CACHE / "embeddings.npz"))
    figs = C.EXP / "figures"
    make_sidebar_map(results, samples, caches, store, figs / "pose_encoding_map", figs / "prototypes_omomo.json")
    make_phase_supp(results, samples, caches, store, figs / "pose_encoding_phase")
    latex_figs = ROOT / "latex/Figures"
    latex_supp = ROOT / "latex/Figures_supp"
    if latex_figs.exists():
        shutil.copy2(figs / "pose_encoding_map.pdf", latex_figs / "pose_encoding_map.pdf")
        print("copied ->", latex_figs / "pose_encoding_map.pdf")
    if latex_supp.exists():
        shutil.copy2(figs / "pose_encoding_phase.pdf", latex_supp / "pose_encoding_phase.pdf")
        print("copied ->", latex_supp / "pose_encoding_phase.pdf")
