#!/usr/bin/env python3
"""Paper figure: event-aligned contact response curves with peak-slope annotations.

Data, events and bootstrap follow the A1 analysis (analyze_contact_events.py), restricted to three pipelines.  Each
is the published best checkpoint of its dataset, evaluated under the unified online protocol (HP smoothing 7, diff-3
object-velocity init):
  IMUHOI++               VC v5ar + our OT and joint stage                      vc_ablation_<ds>_*/full
  IMUHOI++ w/ IMUHOI VC  IMUHOI's VC + the same HP, OT recipe and joint stage  vc_ablation_<ds>_*/imuhoivc
                         (the VC is the only difference to IMUHOI++)
  IMUHOI                 the original 3-branch pipeline                        vc_ablation_imuhoi3b_20261104/<ds>
The peak slope of a mean curve is its steepest 5-point least-squares slope (probability change per frame) within
[-10, +15] frames of the GT event, in the event's direction.  95 % CIs bootstrap over sequences with the same
resamples for every model, so the ratios are paired.

    python scripts/vc_probe/plot_response_curves.py --dataset omomo
    python scripts/vc_probe/plot_response_curves.py --dataset all            # five datasets + slopes_all.md
    python scripts/vc_probe/plot_response_curves.py --dataset all --replot   # restyle from the saved curves
    python scripts/vc_probe/plot_response_curves.py --grid omomo,behave,hodome  # paper figure, 3 x 4 panels
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_contact_events as A1  # noqa: E402  (selects the Agg backend)
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3 fonts

OUT_ROOT = A1.ROOT / "experiments/03_vc_contact_event_timing/response_curves"
DATA = {**A1.DATA,
        "hodome": A1.ROOT / "process/IMUHOI++cano/processed_split_data_HODOME/test",
        "pahoi": A1.ROOT / "process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
        "imhd": A1.ROOT / "process/IMUHOI++cano/processed_split_data_IMHD/test"}
DATASETS = {"omomo": "OMOMO", "behave": "BEHAVE", "hodome": "HODOME", "pahoi": "PAHOI", "imhd": "IMHD"}  # paper spelling
ABLATION = {"omomo": "vc_ablation_omomo_20261030", "behave": "vc_ablation_behave_20261031",
            "hodome": "vc_ablation_hodome_20261101", "pahoi": "vc_ablation_pahoi_20261101",
            "imhd": "vc_ablation_imhd_20261101"}
# Drawing order (bottom to top); legend and slope labels list them in reverse, ours first.
MODELS = {"imuhoi3b": "IMUHOI", "imuhoivc": "IMUHOI++ w/ IMUHOI VC", "v5ar": "IMUHOI++"}
OURS = "v5ar"
KS = np.arange(-A1.HALF, A1.HALF + 1)
SEARCH = (KS >= -10) & (KS <= 15)
TITLES = {"hand_onset": "hand contact onset", "hand_offset": "hand contact offset",
          "obj_onset": "object motion onset", "obj_offset": "object motion offset"}
YLABELS = {"hand": "P(hand contact)", "obj": "P(object moving)"}
# Free corner of each panel for the slope labels: (x, y, ha) in axes coordinates; per-dataset exceptions.
LABEL_CORNER = {"hand_onset": (0.03, 0.75, "left"), "hand_offset": (0.03, 0.45, "left"),
                "obj_onset": (0.97, 0.45, "right"), "obj_offset": (0.03, 0.45, "left")}
LABEL_CORNER_DS = {"omomo": {"obj_onset": (0.97, 0.40, "right")}, "pahoi": {"obj_onset": (0.03, 0.45, "left")},
                   "imhd": {"hand_onset": (0.97, 0.32, "right")}}
# Panels whose events come from fewer sequences get no significance mark: a sequence bootstrap over a handful of
# clusters (IMHD object events: 2) has almost no distinct resamples.
MIN_SEQS = 10


def run_dir(model, ds):
    """Per-frame probability dump of ``model`` on ``ds``."""
    if model == "imuhoi3b":
        return A1.RUNS / "vc_ablation_imuhoi3b_20261104" / ds / "probs"
    return A1.RUNS / ABLATION[ds] / {"v5ar": "full", "imuhoivc": "imuhoivc"}[model] / "probs"


def load(ds, dirs):
    files = sorted(p.stem for p in dirs[OURS].glob("*.pt"))
    gt, probs = {}, {m: {} for m in dirs}
    for f in files:
        d = torch.load(DATA[ds] / f"{f}.pt", map_location="cpu", weights_only=False)
        t_pub = int(d["obj_trans"].shape[0]) - A1.LOOKAHEAD
        gt[f] = np.stack([d[f"{c}_contact"].numpy().astype(bool)[:t_pub] for c in A1.CHANNELS], axis=1)
        for m, root in dirs.items():
            p = torch.load(root / f"{f}.pt", map_location="cpu", weights_only=False)["pred_hand_contact_prob"]
            if p.shape[0] != t_pub:
                raise ValueError(f"{m}/{f}: {p.shape[0]} published frames, expected {t_pub}")
            probs[m][f] = p.float().numpy()
    return files, gt, probs


def curve_draws(rows, seq_idx, n_seq, W):
    """Mean curve and its sequence-bootstrap draws [N_BOOT, 2 * HALF + 1].  A resample without any event of the
    panel has no mean curve (NaN) and is dropped from the percentiles; only sparse panels (PAHOI onsets, IMHD
    object events) have such resamples."""
    per_seq_sum = np.zeros((n_seq, rows.shape[1]))
    per_seq_n = np.zeros(n_seq)
    np.add.at(per_seq_sum, seq_idx, rows)
    np.add.at(per_seq_n, seq_idx, 1)
    n = W @ per_seq_n
    draws = np.full((W.shape[0], rows.shape[1]), np.nan)
    draws[n > 0] = (W[n > 0] @ per_seq_sum) / n[n > 0, None]
    return rows.mean(0), draws


def slope_series(curves):
    """5-point least-squares derivative along the last axis (probability per frame); NaN on the borders."""
    c = np.asarray(curves, dtype=np.float64)
    s = np.full(c.shape, np.nan)
    s[..., 2:-2] = (2.0 * (c[..., 4:] - c[..., :-4]) + c[..., 3:-1] - c[..., 1:-3]) / 10.0
    return s


def peak_slope(curves, kind):
    """Steepest slope in the event's direction within SEARCH -> (frame offset, slope); works on draws too."""
    s = slope_series(curves)
    sign = 1.0 if kind == "onset" else -1.0
    idx = np.argmax(np.where(SEARCH, sign * s, -np.inf), axis=-1)
    return KS[idx], np.take_along_axis(s, np.expand_dims(idx, -1), -1)[..., 0]


def ci(x):
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


def compute(ds):
    dirs = {m: run_dir(m, ds) for m in MODELS}
    files, gt, probs = load(ds, dirs)
    n_seq = len(files)
    W = A1.boot_weights(n_seq)
    res = {"dataset": ds, "protocol": "unified 7/3", "sequences": n_seq,
           "runs": {m: str(d.relative_to(A1.ROOT)) for m, d in dirs.items()}, "panels": {}}
    for group, kind in A1.KINDS:
        gt_rows, gt_idx = A1.peri_event(files, gt, lambda f, c, k: gt[f][:, c].astype(np.float32), group, kind)
        panel = {"n_events": len(gt_rows), "n_seqs": int(np.unique(gt_idx).size), "gt": gt_rows.mean(0).tolist(),
                 "models": {}, "ratio": {}}
        slope_draws = {}
        for m in MODELS:
            rows, idx = A1.peri_event(files, gt, lambda f, c, k, m=m: probs[m][f][:, c], group, kind)
            mean, draws = curve_draws(rows, idx, n_seq, W)
            k_star, s_star = peak_slope(mean, kind)
            slope_draws[m] = peak_slope(draws, kind)[1]
            panel["valid_draws"] = int(np.isfinite(draws[:, 0]).sum())
            panel["models"][m] = {"mean": mean.tolist(), "lo": np.nanpercentile(draws, 2.5, axis=0).tolist(),
                                  "hi": np.nanpercentile(draws, 97.5, axis=0).tolist(), "peak_k": int(k_star),
                                  "peak_slope": float(s_star), "peak_slope_ci": ci(slope_draws[m])}
        for m in MODELS:
            if m != OURS:
                point = panel["models"][OURS]["peak_slope"] / panel["models"][m]["peak_slope"]
                panel["ratio"][m] = [point] + ci(slope_draws[OURS] / slope_draws[m])
        res["panels"][f"{group}_{kind}"] = panel
    return res


def minus(text):
    return text.replace("-", "−")


def annotate_slopes(ax, panel, key, ds):
    """Tangent segment at each curve's peak slope plus a column of slope values in a free corner."""
    for m in MODELS:
        r = panel["models"][m]
        k0, s = r["peak_k"], r["peak_slope"]
        p0 = r["mean"][k0 + A1.HALF]
        dk = min(4.0, 0.2 / abs(s))
        xs = np.array([k0 - dk, k0 + dk])
        ax.plot(xs, p0 + s * (xs - k0), color=A1.INK, linewidth=0.8, solid_capstyle="round", zorder=5)
        ax.plot([k0], [p0], marker="o", markersize=4, markerfacecolor=A1.SURFACE, markeredgecolor=A1.COLORS[m],
                markeredgewidth=1.4, zorder=6)
    x, y, ha = LABEL_CORNER_DS.get(ds, {}).get(key, LABEL_CORNER[key])
    ax.text(x, y, "peak slope (per frame)", transform=ax.transAxes, ha=ha, va="top", fontsize=6.5, color=A1.INK2)
    for i, m in enumerate(reversed(MODELS)):
        s = panel["models"][m]["peak_slope"]
        text = minus(f"{s:+.3f}")
        if m == OURS:
            text += f"  ({panel['ratio']['imuhoi3b'][0]:.1f}× IMUHOI)"
        ax.text(x, y - 0.075 * (i + 1), text, transform=ax.transAxes, ha=ha, va="top", fontsize=7.5,
                color=A1.COLORS[m], fontweight="bold" if m == OURS else "normal")


def plot(res, stem, slope_panels):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.0), facecolor=A1.SURFACE, sharex=True)
    for ax, (group, kind) in zip(axes.flat, A1.KINDS):
        key = f"{group}_{kind}"
        panel = res["panels"][key]
        A1.style_axes(ax)
        A1.event_axis(ax, kind)
        ax.plot(KS, panel["gt"], color=A1.INK2, linewidth=1.2, linestyle=(0, (4, 2)), label="GT")
        for m, label in MODELS.items():
            r = panel["models"][m]
            ax.fill_between(KS, r["lo"], r["hi"], color=A1.COLORS[m], alpha=0.10, linewidth=0)
            ax.plot(KS, r["mean"], color=A1.COLORS[m], linewidth=2, label=label)
        if key in slope_panels:
            annotate_slopes(ax, panel, key, res["dataset"])
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel(YLABELS[group], fontsize=7.5, color=A1.INK)
        ax.set_title(TITLES[key], fontsize=8.5, color=A1.INK, loc="left")
    axes[0, 0].text(-A1.LOOKAHEAD / 2, 1.0, "window\nsees event", ha="center", va="top", fontsize=6.5, color=A1.INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [0] + list(range(len(handles) - 1, 0, -1))  # GT, then ours first
    fig.legend([handles[i] for i in order], [labels[i] for i in order], fontsize=7.5, frameon=False,
               loc="lower center", ncol=len(order), bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{DATASETS[res['dataset']]}: mean published probability aligned at GT events",
                 fontsize=9, color=A1.INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=300, facecolor=A1.SURFACE)
    plt.close(fig)


def plot_grid(results, stem):
    """Paper version: one row per dataset, one column per event type, drawn at its printed size (full width of a
    two-column page, 7 in) on white; the axis quantity, shading and slope definition go to the caption."""
    fig, axes = plt.subplots(len(results), 4, figsize=(7.0, 1.3 * len(results) + 0.62), facecolor="white",
                             sharex=True, sharey=True, squeeze=False)
    for row, res in enumerate(results):
        for col, (group, kind) in enumerate(A1.KINDS):
            ax, key = axes[row, col], f"{group}_{kind}"
            panel = res["panels"][key]
            A1.style_axes(ax)
            ax.set_facecolor("white")
            ax.tick_params(labelsize=6, length=2, pad=1.5)
            ax.axvspan(-A1.LOOKAHEAD, 0, color=A1.GRID, alpha=0.6, linewidth=0)
            ax.axvline(0, color=A1.INK2, linewidth=0.6)
            ax.plot(KS, panel["gt"], color=A1.INK2, linewidth=0.9, linestyle=(0, (3, 1.5)), label="GT")
            for m, label in MODELS.items():
                r = panel["models"][m]
                ax.fill_between(KS, r["lo"], r["hi"], color=A1.COLORS[m], alpha=0.12, linewidth=0)
                ax.plot(KS, r["mean"], color=A1.COLORS[m], linewidth=1.3, label=label)
            for m in MODELS:  # tangent at the peak slope
                r = panel["models"][m]
                k0, s = r["peak_k"], r["peak_slope"]
                p0 = r["mean"][k0 + A1.HALF]
                xs = np.array([k0, k0]) + np.array([-1.0, 1.0]) * min(4.0, 0.2 / abs(s))
                ax.plot(xs, p0 + s * (xs - k0), color=A1.INK, linewidth=0.6, zorder=5)
                ax.plot([k0], [p0], marker="o", markersize=2.6, markerfacecolor="white",
                        markeredgecolor=A1.COLORS[m], markeredgewidth=0.9, zorder=6)
            x, y, ha = LABEL_CORNER_DS.get(res["dataset"], {}).get(key, LABEL_CORNER[key])
            for i, m in enumerate(reversed(MODELS)):
                text = minus(f"{panel['models'][m]['peak_slope']:+.3f}")
                if m == OURS:
                    text += f" ({panel['ratio']['imuhoi3b'][0]:.1f}×)"
                ax.text(x, y - 0.1 * i, text, transform=ax.transAxes, ha=ha, va="top", fontsize=5.8,
                        color=A1.COLORS[m], fontweight="bold" if m == OURS else "normal")
            ax.set_xlim(-A1.HALF, A1.HALF)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks([-20, -10, 0, 10, 20])  # no labels on the panel edges; -10 = start of the lookahead
            ax.set_yticks([0, 0.5, 1])
            if row == 0:
                ax.set_title(TITLES[key].capitalize(), fontsize=7.5, color=A1.INK)
            if row == len(results) - 1:
                ax.set_xlabel(f"frames from GT {kind}", fontsize=6.5, color=A1.INK, labelpad=1.5)
            if col == 0:
                ax.set_ylabel(DATASETS[res["dataset"]], fontsize=7.5, color=A1.INK, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [0] + list(range(len(handles) - 1, 0, -1))  # GT, then ours first
    fig.legend([handles[i] for i in order], [labels[i] for i in order], fontsize=7, frameon=False,
               loc="upper center", ncol=len(order), bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.6, w_pad=0.4)
    for ext in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=300, facecolor="white")
    plt.close(fig)


def events_cell(panel):
    """GT events (sequences), plus the usable resamples when some contained no event of the panel."""
    text = f"{panel['n_events']} ({panel['n_seqs']})"
    if panel.get("valid_draws", A1.N_BOOT) < A1.N_BOOT:
        text += f", {panel['valid_draws']}/{A1.N_BOOT} draws"
    return text


def ratio_cell(panel, m):
    """Paired ratio with CI: bold when the CI excludes 1, italic (never bold) for a panel with too few sequences."""
    p, lo, hi = panel["ratio"][m]
    text = f"{p:.2f} [{lo:.2f}, {hi:.2f}]"
    if panel["n_seqs"] < MIN_SEQS:
        return f"_{text}_"
    return f"**{text}**" if lo > 1 or hi < 1 else text


SPARSE_NOTE = (f"_italic_ = events from fewer than {MIN_SEQS} sequences: the sequence bootstrap has too few clusters, "
               "no significance claimed.")


def write_table(res, path):
    lines = [f"# Peak slope of the mean response curve: {DATASETS[res['dataset']]} test ({res['protocol']} protocol)",
             "", "Steepest 5-point least-squares slope (probability per frame) within [-10, +15] frames of the GT event.",
             "95 % CI: sequence bootstrap; ratio = IMUHOI++ / other, paired (> 1 = IMUHOI++ steeper; bold = CI "
             "excludes 1).", SPARSE_NOTE, "",
             "| event | GT events (seqs) | " + " | ".join(MODELS[m] for m in reversed(MODELS))
             + " | ratio vs IMUHOI++ w/ IMUHOI VC | ratio vs IMUHOI |", "|---|---|" + "---|" * (len(MODELS) + 2)]
    for key, panel in res["panels"].items():
        cells = []
        for m in reversed(MODELS):
            r = panel["models"][m]
            lo, hi = r["peak_slope_ci"]
            cells.append(f"{r['peak_slope']:+.3f} [{lo:+.3f}, {hi:+.3f}] @ {r['peak_k']:+d} f")
        ratios = [ratio_cell(panel, m) for m in ("imuhoivc", "imuhoi3b")]
        lines.append(f"| {TITLES[key]} | {events_cell(panel)} | " + " | ".join(cells + ratios) + " |")
    lines += ["", "Runs: " + "; ".join(f"`{MODELS[m]}` = `{d}`" for m, d in res["runs"].items())]
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def write_summary(results, path):
    """Every dataset in one table, grouped by event."""
    lines = ["# Peak slope of the mean response curve, all datasets", "",
             "Probability per frame; steepest 5-point slope within [-10, +15] frames of the GT event; published best",
             "checkpoints under the unified 7/3 protocol; events in the sliding-window region [90, T_pub - 30).",
             "Ratio = IMUHOI++ / other with a paired sequence-bootstrap 95 % CI; **bold** = CI excludes 1.",
             SPARSE_NOTE, "",
             "| event | dataset | GT events (seqs) | IMUHOI++ | w/ IMUHOI VC | IMUHOI | ratio vs w/ IMUHOI VC "
             "| ratio vs IMUHOI |", "|---|---|---|---|---|---|---|---|"]
    for key in TITLES:
        for res in results:
            panel = res["panels"][key]
            slopes = [f"{panel['models'][m]['peak_slope']:+.3f}" for m in reversed(MODELS)]
            ratios = [ratio_cell(panel, m) for m in ("imuhoivc", "imuhoi3b")]
            lines.append(f"| {TITLES[key]} | {DATASETS[res['dataset']]} | {events_cell(panel)} | "
                         + " | ".join(slopes + ratios) + " |")
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=(*DATASETS, "all"))
    ap.add_argument("--grid", help="comma-separated datasets for the one-figure paper version vc_response_curves.pdf "
                                   "(reads the saved curves), e.g. omomo,behave,hodome")
    ap.add_argument("--slope-panels", default="all",
                    help="comma-separated panels to annotate (hand_onset, hand_offset, obj_onset, obj_offset) or 'all'")
    ap.add_argument("--replot", action="store_true", help="reuse the saved curves instead of reloading the dumps")
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    if not args.dataset and not args.grid:
        ap.error("give --dataset and/or --grid")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.grid:
        names = [d for d in args.grid.split(",") if d]
        plot_grid([json.loads((args.out / f"{d}.json").read_text()) for d in names], args.out / "vc_response_curves")
    if not args.dataset:
        return
    panels = list(TITLES) if args.slope_panels == "all" else [p for p in args.slope_panels.split(",") if p]
    for ds in (DATASETS if args.dataset == "all" else (args.dataset,)):
        cache = args.out / f"{ds}.json"
        if args.replot:
            res = json.loads(cache.read_text())
        else:
            res = compute(ds)
            cache.write_text(json.dumps(res))
        plot(res, args.out / ds, panels)
        write_table(res, args.out / f"{ds}_slopes.md")
    caches = [args.out / f"{ds}.json" for ds in DATASETS]
    if all(c.exists() for c in caches):
        write_summary([json.loads(c.read_text()) for c in caches], args.out / "slopes_all.md")


if __name__ == "__main__":
    main()
