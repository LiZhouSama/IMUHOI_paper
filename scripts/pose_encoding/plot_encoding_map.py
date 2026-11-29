#!/usr/bin/env python3
"""Paper figures of the pose-encoding analysis.

    python scripts/pose_encoding/plot_encoding_map.py            # both figures (embeddings are cached)
    python scripts/pose_encoding/plot_encoding_map.py --only phase

``pose_encoding_map``    five datasets: t-SNE maps of the encoder input (top) and of the pose encoding b_t (middle),
                         coloured by the GT contact configuration, and the cross-subject k-NN accuracy of the four
                         representations (bottom).  With ``render_prototypes.py`` run first, rendered example frames of
                         the OMOMO regions are added below.
``pose_encoding_phase``  OMOMO: the same two maps coloured by the GT contact phase, and the recall of each phase
                         (``pose_encoding_phase_panels``: the same frames with one highlighted phase per panel).
``pose_encoding_phase_all``  the phase figure with one row per dataset (``--phase_datasets`` selects the rows).

The maps are drawn on exactly the frames scored by ``analyze_separability.py`` (same sample), in the space of its k-NN
vote (standardized PCA-32), embedded by t-SNE (perplexity 50, PCA initialisation, seed 0).  The numbers printed in the
figure are read from ``results/separability.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pe_common as C  # noqa: E402

plt.rcParams["pdf.fonttype"] = 42          # embed TrueType, not Type 3 fonts
plt.rcParams["font.size"] = 7
WIDTH = 7.16                               # IEEE two-column text width (in)
PERPLEXITY = 50
# Posture -> full input -> untrained encoder -> trained encoder add the dynamics, the architecture and the training
# step by step: one neutral ramp (the hues are taken by the contact classes of the maps).
BAR_REPS = (("pose", "posture only", "#dedcd6"), ("in", "encoder input", "#b3b2ac"),
            ("rand", "untrained encoder", "#7f7e79"), ("b", "pose encoding", "#1f1f1e"))
PHASE_ACCENT = "#2a78d6"
BACKDROP = "#d9d8d2"
# One-map variant of the phase figure: neutral grey for idle and five hues of the reference palette that pass the
# all-pairs checks on white (with the legend and the per-phase panels of the main variant as the second encoding).
PHASE_COLORS = {"idle": "#96958f", "approach": "#1baf7a", "onset": "#008300", "hold": "#2a78d6", "release": "#e34948",
                "post-release": "#eda100"}
PHASE_BARS = (("in", "encoder input", "#b3b2ac", -0.2), ("b", "pose encoding", "#1f1f1e", 0.2))
IDX = "#idx"                               # suffix of the sample indices stored next to a cached embedding


def embedding(ds: str, label: str, rep: str, d: dict, idx: np.ndarray, store: dict) -> np.ndarray:
    key = f"{ds}/{label}/{rep}"
    if key not in store:
        from sklearn.manifold import TSNE

        Z = C.reduce(d[f"feat_{rep}"][idx])
        store[key] = TSNE(n_components=2, perplexity=PERPLEXITY, init="pca", learning_rate="auto", random_state=0,
                          n_jobs=8).fit_transform(Z).astype(np.float32)
        store[key + IDX] = np.asarray(idx)                 # the sample an embedding belongs to
        print(f"[tsne] {key}: {len(idx)} frames", flush=True)
    return store[key]


def frame_axes(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#c9c8c2")
        side.set_linewidth(0.6)


def scatter(ax, E, colors, order, size=1.3) -> None:
    ax.scatter(E[order, 0], E[order, 1], s=size, c=colors[order], linewidths=0, alpha=0.85, rasterized=True)
    pad = 0.04 * (E.max(0) - E.min(0))
    ax.set_xlim(E[:, 0].min() - pad[0], E[:, 0].max() + pad[0])
    ax.set_ylim(E[:, 1].min() - pad[1], E[:, 1].max() + pad[1])
    frame_axes(ax)


def figure_map(results, samples, caches, store, out: Path, prototypes: Path | None) -> None:
    datasets = [ds for ds in C.DATASETS if f"{ds}/config/idx" in samples]
    has_proto = prototypes is not None and prototypes.exists()
    strip = 1.5 if has_proto else 0.0                        # inches reserved for the example frames
    height = 4.25 + strip
    fig = plt.figure(figsize=(WIDTH, height), facecolor="white")
    gs = fig.add_gridspec(3, len(datasets), height_ratios=[1.0, 1.0, 0.62], left=0.062, right=0.995,
                          top=1 - 0.095 * 4.25 / height, bottom=(0.075 * 4.25 + strip) / height, hspace=0.10, wspace=0.07)
    rng = np.random.default_rng(0)
    colors = np.array(C.CONFIG_COLORS)
    for col, ds in enumerate(datasets):
        d, idx, y = caches[ds], samples[f"{ds}/config/idx"], samples[f"{ds}/config/y"].astype(int)
        e = results[ds]["config"]
        class_ids = np.array([C.CONFIG.index(name) for name in e["classes"]])
        order = rng.permutation(len(idx))
        for row, rep in enumerate(("in", "b")):
            ax = fig.add_subplot(gs[row, col])
            scatter(ax, embedding(ds, "config", rep, d, idx, store), colors[class_ids[y]], order)
            ax.text(0.04, 0.045, f"{e[rep]['knn']:.2f}", transform=ax.transAxes, fontsize=7.5, color=C.INK, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
            if row == 0:
                ax.set_title(C.DATASETS[ds], fontsize=8.5, pad=3)
            if col == 0:
                ax.set_ylabel(("Encoder input", r"Pose encoding $\mathbf{b}_t$")[row], fontsize=8, labelpad=3)
        ax = fig.add_subplot(gs[2, col])
        vals = [e[rep]["knn"] for rep, _, _ in BAR_REPS]
        ax.bar(np.arange(4), vals, width=0.74, color=[c for _, _, c in BAR_REPS], zorder=3)
        lo, hi = e["rand"]["knn_range"]
        ax.plot([2, 2], [lo, hi], color=C.INK, linewidth=0.8, zorder=4)       # range over five initialisations
        ax.axhline(e["chance"], color=C.INK2, linewidth=0.7, linestyle=(0, (2, 2)), zorder=2)
        for i, v in enumerate(vals):
            ax.text(i, max(v, hi if i == 2 else v) + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=6.3, color=C.INK)
        ax.set_ylim(0, 1.08)
        ax.set_xlim(-0.62, 3.62)
        ax.set_xticks([])
        ax.set_yticks([0, 0.5, 1.0])
        ax.tick_params(axis="y", length=2, width=0.5, labelsize=6.5, colors=C.INK2, pad=1.5)
        if col:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("k-NN accuracy", fontsize=7.5, labelpad=3)
        ax.grid(axis="y", color=C.GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(C.INK2)
            ax.spines[side].set_linewidth(0.6)
    dots = [plt.Line2D([], [], marker="o", linestyle="", markersize=4.2, color=c, label=name)
            for name, c in zip(C.CONFIG, C.CONFIG_COLORS)]
    fig.legend(handles=dots, loc="upper center", bbox_to_anchor=(0.52, 1.0), ncol=4, frameon=False, fontsize=7.5,
               handletextpad=0.1, columnspacing=1.6)
    bars = [plt.Rectangle((0, 0), 1, 1, color=c, label=name) for _, name, c in BAR_REPS]
    bars.append(plt.Line2D([], [], color=C.INK2, linewidth=0.7, linestyle=(0, (2, 2)), label="chance"))
    fig.legend(handles=bars, loc="lower center", bbox_to_anchor=(0.52, strip / height), ncol=5,
               frameon=False, fontsize=7.5, handlelength=1.3, handleheight=0.8, columnspacing=1.6)
    if has_proto:
        draw_prototypes(fig, prototypes, [0.062, 0.012 / height, 0.933, (strip - 0.10) / height])
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400, facecolor="white")
    plt.close(fig)
    print("saved", out.with_suffix(".pdf"))


def draw_prototypes(fig, meta_path: Path, rect) -> None:
    """Example frames of the OMOMO regions, all at one scale and standing on one ground line, grouped by class."""
    import matplotlib.image as mpimg

    picks = json.loads(meta_path.read_text())
    ax = fig.add_axes(rect)
    gap, group_gap, label_h = 40.0, 190.0, 150.0
    x, height, centers = 0.0, 0.0, {}
    for i, p in enumerate(picks):
        img = mpimg.imread(meta_path.parent / "prototypes" / p["image"])
        h, w = img.shape[:2]
        if i and p["class"] != picks[i - 1]["class"]:
            x += group_gap
        ax.imshow(img, extent=(x, x + w, 0, h), interpolation="lanczos", zorder=2)
        centers.setdefault(p["class"], []).extend([x, x + w])
        x += w + gap
        height = max(height, h)
    for name, xs in centers.items():
        mid = (min(xs) + max(xs)) / 2
        ax.plot([min(xs), max(xs)], [-38, -38], color=C.CONFIG_COLORS[C.CONFIG.index(name)], linewidth=1.6,
                solid_capstyle="round", zorder=3)
        ax.text(mid, -62, name, ha="center", va="top", fontsize=7.5, color=C.INK)
    ax.set_xlim(-10, x - gap + 10)
    ax.set_ylim(-label_h, height + 10)
    ax.set_aspect("equal", anchor="S")
    ax.axis("off")
    ax.text(0.0, 0.98, "OMOMO: frames closest to the center of each region", transform=ax.transAxes, ha="left", va="top",
            fontsize=7, color=C.INK2)


def figure_phase(results, samples, caches, store, out: Path, ds: str = "omomo") -> None:
    d, idx, y = caches[ds], samples[f"{ds}/phase/idx"], samples[f"{ds}/phase/y"].astype(int)
    e = results[ds]["phase"]
    classes = e["classes"]
    fig = plt.figure(figsize=(WIDTH, 2.62), facecolor="white")
    gs = fig.add_gridspec(2, len(classes), left=0.045, right=0.995, top=0.90, bottom=0.02, hspace=0.07, wspace=0.07)
    order = np.random.default_rng(0).permutation(len(idx))
    for row, rep in enumerate(("in", "b")):
        E = embedding(ds, "phase", rep, d, idx, store)
        recall = e[rep]["knn_recall"]
        for col, name in enumerate(classes):
            ax = fig.add_subplot(gs[row, col])
            hit = y == col
            back = order[~hit[order]]
            ax.scatter(E[back, 0], E[back, 1], s=1.0, c=BACKDROP, linewidths=0, rasterized=True)
            ax.scatter(E[hit, 0], E[hit, 1], s=1.6, c=PHASE_ACCENT, linewidths=0, alpha=0.9, rasterized=True)
            pad = 0.04 * (E.max(0) - E.min(0))
            ax.set_xlim(E[:, 0].min() - pad[0], E[:, 0].max() + pad[0])
            ax.set_ylim(E[:, 1].min() - pad[1], E[:, 1].max() + pad[1])
            frame_axes(ax)
            ax.text(0.05, 0.05, f"{recall[col]:.2f}", transform=ax.transAxes, fontsize=7.5, color=C.INK, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
            if row == 0:
                ax.set_title(name.capitalize(), fontsize=8.5, pad=3)
            if col == 0:
                ax.set_ylabel(("Encoder input", r"Pose encoding $\mathbf{b}_t$")[row], fontsize=8, labelpad=3)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400, facecolor="white")
    plt.close(fig)
    print("saved", out.with_suffix(".pdf"), "| overall k-NN accuracy:",
          {rep: round(e[rep]["knn"], 3) for rep in ("in", "b")})


def figure_phase_colored(results, samples, caches, store, out: Path, ds: str = "omomo") -> None:
    """Paper variant: the two maps with one colour per phase, and the per-phase recall of the k-NN vote."""
    d, idx, y = caches[ds], samples[f"{ds}/phase/idx"], samples[f"{ds}/phase/y"].astype(int)
    e = results[ds]["phase"]
    classes = e["classes"]
    colors = np.array([PHASE_COLORS[name] for name in classes])
    fig = plt.figure(figsize=(WIDTH, 2.50), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.36], left=0.008, right=0.995, top=0.815, bottom=0.03, wspace=0.05)
    order = np.random.default_rng(0).permutation(len(idx))
    for col, rep in enumerate(("in", "b")):
        ax = fig.add_subplot(gs[0, col])
        scatter(ax, embedding(ds, "phase", rep, d, idx, store), colors[y], order, size=1.5)
        ax.text(0.04, 0.045, f"{e[rep]['knn']:.2f}", transform=ax.transAxes, fontsize=7.5, color=C.INK, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
        ax.set_title(("Encoder input", r"Pose encoding $\mathbf{b}_t$")[col], fontsize=8, pad=3)
    dots = [plt.Line2D([], [], marker="o", linestyle="", markersize=4.2, color=c, label=name)
            for name, c in zip(classes, colors)]
    fig.legend(handles=dots, loc="upper left", bbox_to_anchor=(0.03, 1.005), ncol=6, frameon=False, fontsize=7,
               handletextpad=0.1, columnspacing=1.0)
    # Per-phase recall: encoder input next to the pose encoding (same neutral tones as in the map figure).
    sub = gs[0, 2].subgridspec(1, 1)
    ax = fig.add_subplot(sub[0, 0])
    box = ax.get_position()
    ax.set_position([box.x0 + 0.058, box.y0 + 0.125, box.width - 0.062, box.height - 0.125])
    x = np.arange(len(classes))
    pairs = (("in", "encoder input", "#b3b2ac", -0.2), ("b", "pose encoding", "#1f1f1e", 0.2))
    for rep, label, color, shift in pairs:
        vals = e[rep]["knn_recall"]
        ax.bar(x + shift, vals, width=0.36, color=color, label=label, zorder=3)
        for xi, v in zip(x + shift, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}"[1:], ha="center", va="bottom", fontsize=5.8, color=C.INK)
    ax.axhline(e["chance"], color=C.INK2, linewidth=0.7, linestyle=(0, (2, 2)), zorder=2, label="chance")
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.6, len(classes) - 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([name.replace("post-release", "post-\nrelease") for name in classes], fontsize=6.1)
    ax.tick_params(axis="x", length=0, pad=6.5, colors=C.INK)
    ax.scatter(x, np.full(len(x), -0.045), s=13, c=colors, clip_on=False, zorder=5, linewidths=0)   # links ticks to map colours
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(axis="y", length=2, width=0.5, labelsize=6.5, colors=C.INK2, pad=1.5)
    ax.set_ylabel("recall of the phase", fontsize=7.5, labelpad=3)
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


def figure_phase_all(results, samples, caches, store, out: Path, datasets: list) -> None:
    """The phase figure with one row per dataset: the two maps coloured by phase and the recall of each phase.

    Every row is scored on the phases of which its test set holds enough sampled frames (``pe_common.MIN_CLASS_PHASE``);
    the other phases are marked "n/a".  The number in a map is the balanced accuracy over the scored phases.
    """
    datasets = [ds for ds in datasets if f"{ds}/phase/idx" in samples]
    side, gap, top, bottom = 1.34, 0.09, 0.40, 0.29                    # inches
    left, mid, right = 0.25, 0.34, 0.03
    height = top + len(datasets) * side + (len(datasets) - 1) * gap + bottom
    fig = plt.figure(figsize=(WIDTH, height), facecolor="white")
    bar_x0 = left + 2 * side + 0.06 + mid
    slots = np.arange(len(C.PHASE))
    slot_colors = [PHASE_COLORS[name] for name in C.PHASE]
    for row, ds in enumerate(datasets):
        d, idx, y = caches[ds], samples[f"{ds}/phase/idx"], samples[f"{ds}/phase/y"].astype(int)
        e = results[ds]["phase"]
        classes = e["classes"]
        colors = np.array([PHASE_COLORS[name] for name in classes])
        y0 = bottom + (len(datasets) - 1 - row) * (side + gap)
        order = np.random.default_rng(0).permutation(len(idx))
        for col, rep in enumerate(("in", "b")):
            ax = fig.add_axes([(left + col * (side + 0.06)) / WIDTH, y0 / height, side / WIDTH, side / height])
            scatter(ax, embedding(ds, "phase", rep, d, idx, store), colors[y], order, size=1.5)
            ax.text(0.04, 0.045, f"{e[rep]['knn']:.2f}", transform=ax.transAxes, fontsize=7.5, color=C.INK, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
            if row == 0:
                ax.set_title(("Encoder input", r"Pose encoding $\mathbf{b}_t$")[col], fontsize=8, pad=3)
            if col == 0:
                ax.set_ylabel(C.DATASETS[ds], fontsize=8.5, labelpad=3)
        ax = fig.add_axes([bar_x0 / WIDTH, y0 / height, (WIDTH - right - bar_x0) / WIDTH, side / height])
        where = np.array([C.PHASE.index(name) for name in classes])
        for rep, label, color, shift in PHASE_BARS:
            vals = e[rep]["knn_recall"]
            ax.bar(where + shift, vals, width=0.36, color=color, zorder=3)
            for xi, v in zip(where + shift, vals):
                ax.text(xi, v + 0.02, f"{v:.2f}"[1:] if v < 0.995 else "1.0", ha="center", va="bottom", fontsize=5.8, color=C.INK)
        for slot in np.setdiff1d(slots, where):
            ax.text(slot, 0.04, "n/a", ha="center", va="bottom", fontsize=6.2, color=C.INK2)
        ax.axhline(e["chance"], color=C.INK2, linewidth=0.7, linestyle=(0, (2, 2)), zorder=2)
        ax.set_ylim(0, 1.12)
        ax.set_xlim(-0.6, len(slots) - 0.4)
        ax.set_yticks([0, 0.5, 1.0])
        ax.tick_params(axis="y", length=2, width=0.5, labelsize=6.5, colors=C.INK2, pad=1.5)
        ax.set_xticks(slots)
        ax.tick_params(axis="x", length=0, pad=6.5, colors=C.INK)
        ax.set_xticklabels(C.PHASE if row == len(datasets) - 1 else [], fontsize=6.8)
        ax.scatter(slots, np.full(len(slots), -0.05), s=13, c=slot_colors, clip_on=False, zorder=5, linewidths=0)
        ax.grid(axis="y", color=C.GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        for name in ("top", "right"):
            ax.spines[name].set_visible(False)
        for name in ("left", "bottom"):
            ax.spines[name].set_color(C.INK2)
            ax.spines[name].set_linewidth(0.6)
        if row == 0:
            ax.set_title("Recall of each phase", fontsize=8, pad=3)
    dots = [plt.Line2D([], [], marker="o", linestyle="", markersize=4.2, color=c, label=name)
            for name, c in PHASE_COLORS.items()]
    fig.legend(handles=dots, loc="upper left", bbox_to_anchor=(left / WIDTH - 0.012, 1.0), ncol=6, frameon=False,
               fontsize=7, handletextpad=0.1, columnspacing=0.9, borderaxespad=0.15)
    bars = [plt.Rectangle((0, 0), 1, 1, color=color, label=label) for _, label, color, _ in PHASE_BARS]
    bars.append(plt.Line2D([], [], color=C.INK2, linewidth=0.7, linestyle=(0, (2, 2)), label="chance"))
    fig.legend(handles=bars, loc="upper right", bbox_to_anchor=(1 - right / WIDTH, 1.0), ncol=3, frameon=False, fontsize=7,
               handlelength=1.2, handleheight=0.8, columnspacing=1.1, borderaxespad=0.15)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400, facecolor="white")
    plt.close(fig)
    print("saved", out.with_suffix(".pdf"), "| rows:", ", ".join(datasets))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=("map", "phase", "phase_all"))
    ap.add_argument("--no_prototypes", action="store_true")
    ap.add_argument("--phase_datasets", nargs="+", default=list(C.DATASETS), choices=list(C.DATASETS),
                    help="rows of pose_encoding_phase_all")
    ap.add_argument("--phase_name", default="pose_encoding_phase_all")
    args = ap.parse_args()
    results = json.loads((C.EXP / "results/separability.json").read_text())
    samples = dict(np.load(C.CACHE / "samples.npz"))
    caches = {ds: C.load_cache(ds) for ds in C.DATASETS if ds in results and (C.CACHE / f"{ds}.npz").exists()}
    store_path = C.CACHE / "embeddings.npz"
    store = dict(np.load(store_path)) if store_path.exists() else {}
    # An embedding belongs to a sample: drop those whose sample is gone or has changed.
    for key in [k for k in store if not k.endswith(IDX)]:
        sample_key = key.rsplit("/", 1)[0] + "/idx"
        if not (sample_key in samples and key + IDX in store and np.array_equal(store[key + IDX], samples[sample_key])):
            del store[key]
            store.pop(key + IDX, None)
    figures = C.EXP / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    try:
        if args.only in (None, "map"):
            proto = None if args.no_prototypes else figures / "prototypes_omomo.json"
            figure_map(results, samples, caches, store, figures / "pose_encoding_map", proto)
        if args.only in (None, "phase"):
            figure_phase_colored(results, samples, caches, store, figures / "pose_encoding_phase")
            figure_phase(results, samples, caches, store, figures / "pose_encoding_phase_panels")
        if args.only in (None, "phase_all"):
            figure_phase_all(results, samples, caches, store, figures / args.phase_name, args.phase_datasets)
    finally:
        np.savez(store_path, **store)


if __name__ == "__main__":
    main()
