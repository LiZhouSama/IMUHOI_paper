#!/usr/bin/env python3
"""Paper figure: every ground-truth hand-contact segment as one row of predicted contact probability.

    python scripts/vc_probe/plot_contact_raster.py                          # five datasets, figure + tables
    python scripts/vc_probe/plot_contact_raster.py --datasets behave hodome

One row per GT contact segment of one hand (>= 1 s; union of nothing else: left and right hand are separate rows),
sorted by duration.  The row shows the published contact probability of that hand from 1 s before the GT onset to 1 s
after the GT release; the contact itself is resampled to a fixed width, the two margins keep real time.  A perfect
estimate paints the middle band solid and leaves the margins blank; holes in the band are dropped contacts, ink in the
margins is contact declared before the onset or after the release.  Margin frames that belong to a neighbouring GT
segment of the same hand, or that lie outside the published frames, are masked.

Compared pipelines (published probabilities of the paper re-evaluation, ``paper_hpfix_20261118/runs/probs``):
    IMUHOI++ w/ IMUHOI VC   our pipeline with the VC of IMUHOI (``imuhoivc``): the VC is the only difference
    IMUHOI++                ``full``
GT segments come from the interaction partition of experiments/13 (``ftype`` left / right / both).

Summary per dataset and pipeline (``raster_stats.{json,md}``): mean probability inside the segments and in the
margins, and the number of dropouts per minute of contact (runs below the evaluation threshold 0.15 that start and end
inside a segment, 5 frames away from its ends).  95 % CIs: paired bootstrap over sequences.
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
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/b4_modes"))
import partition_io as PIO  # noqa: E402

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
PROBS = ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/probs"
OUT = ROOT / "experiments/16_contact_segment_raster"
DATASETS = {"omomo": "OMOMO", "imhd": "IMHD", "behave": "BEHAVE", "hodome": "HODOME", "pahoi": "PAHOI"}
RUNS = {"imuhoivc": "IMUHOI++ w/ IMUHOI VC", "full": "IMUHOI++"}
MIN_LEN, MARGIN, NBIN = 30, 30, 90          # frames (30 fps); NBIN columns for the contact itself
THRESHOLD, EDGE = 0.15, 5
N_BOOT = 1000
WIDTH = 7.16
INK, INK2 = "#0b0b0b", "#52514e"
# Sequential ramp of the reference palette (one hue, light -> dark); masked frames take a neutral tone.
CMAP = LinearSegmentedColormap.from_list("prob", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
CMAP.set_bad("#e8e6e0")


def runs_of(binary: np.ndarray):
    """[start, end) of the runs of True."""
    d = np.diff(np.concatenate([[False], binary, [False]]).astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def resample(values: np.ndarray, n: int) -> np.ndarray:
    """Fixed-width version of a segment: bin means when it is longer than n, linear interpolation otherwise."""
    if len(values) >= n:
        edges = np.linspace(0, len(values), n + 1).round().astype(int)
        return np.array([values[a:max(b, a + 1)].mean() for a, b in zip(edges[:-1], edges[1:])])
    return np.interp(np.linspace(0, len(values) - 1, n), np.arange(len(values)), values)


def collect(ds: str):
    """GT segments [(sequence, hand, start, end)] and the published probabilities {run: {sequence: [T, 2]}}."""
    part = PIO.load_partition(ds)["sequences"]
    segments, gt, probs = [], {}, {run: {} for run in RUNS}
    for stem, rec in sorted(part.items()):
        T = int(rec["num_published"])
        ftype = rec["ftype"][:T]
        gt[stem] = np.stack([(ftype == 3) | (ftype == 5), (ftype == 4) | (ftype == 5)], axis=1)
        for run in RUNS:
            p = torch.load(PROBS / run / ds / "probs" / f"{stem}.pt", map_location="cpu", weights_only=False)
            probs[run][stem] = p["pred_hand_contact_prob"].numpy()[:T, :2].astype(np.float64)
        for hand in (0, 1):
            segments += [(stem, hand, int(a), int(b)) for a, b in runs_of(gt[stem][:, hand]) if b - a >= MIN_LEN]
    segments.sort(key=lambda s: (s[3] - s[2], s[0], s[1], s[2]))
    return segments, gt, probs


def margins(p: np.ndarray, g: np.ndarray, a: int, b: int):
    """Probability in the MARGIN frames before a and after b; NaN outside the sequence or inside another GT segment."""
    T = len(p)
    pre, post = np.full(MARGIN, np.nan), np.full(MARGIN, np.nan)
    lo = max(a - MARGIN, 0)
    pre[MARGIN - (a - lo):] = np.where(g[lo:a], np.nan, p[lo:a])
    hi = min(b + MARGIN, T)
    post[:hi - b] = np.where(g[b:hi], np.nan, p[b:hi])
    return pre, post


def image(segments, gt, probs_run) -> np.ndarray:
    rows = []
    for stem, hand, a, b in segments:
        p, g = probs_run[stem][:, hand], gt[stem][:, hand]
        pre, post = margins(p, g, a, b)
        rows.append(np.concatenate([pre, resample(p[a:b], NBIN), post]))
    return np.stack(rows)


def segment_stats(segments, gt, probs_run):
    """Per-segment sums, so that sequence-bootstrap ratios can be formed."""
    rows = []
    for stem, hand, a, b in segments:
        p, g = probs_run[stem][:, hand], gt[stem][:, hand]
        pre, post = margins(p, g, a, b)
        out = np.concatenate([pre, post])
        out = out[~np.isnan(out)]
        core = p[a + EDGE:b - EDGE] >= THRESHOLD
        rows.append((stem, p[a:b].sum(), b - a, out.sum(), len(out), len(runs_of(~core)), len(core)))
    return rows


def summarize(rows) -> np.ndarray:
    arr = np.array([r[1:] for r in rows], dtype=np.float64).sum(0)
    return np.array([arr[0] / arr[1], arr[2] / max(arr[3], 1), arr[4] / max(arr[5] / 30.0 / 60.0, 1e-9)])


def bootstrap(rows_a, rows_b, seed=0):
    """95 % CI of (inside, margin, dropouts per contact-minute) for both pipelines and of b - a, over sequences."""
    rng = np.random.default_rng(seed)
    seqs = sorted({r[0] for r in rows_a})
    index = {s: [i for i, r in enumerate(rows_a) if r[0] == s] for s in seqs}
    a = np.array([r[1:] for r in rows_a], dtype=np.float64)
    b = np.array([r[1:] for r in rows_b], dtype=np.float64)

    def ratios(m):
        t = m.sum(0)
        return np.array([t[0] / t[1], t[2] / max(t[3], 1), t[4] / max(t[5] / 30.0 / 60.0, 1e-9)])

    draws = []
    for _ in range(N_BOOT):
        pick = np.concatenate([index[s] for s in rng.choice(seqs, len(seqs))])
        ra, rb = ratios(a[pick]), ratios(b[pick])
        draws.append(np.concatenate([ra, rb, rb - ra]))
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    return lo.reshape(3, 3), hi.reshape(3, 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--name", default="contact_segment_raster")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = list(RUNS)
    fig = plt.figure(figsize=(WIDTH, 3.75), facecolor="white")
    gs = fig.add_gridspec(len(runs), len(args.datasets), left=0.05, right=0.905, top=0.875, bottom=0.065, hspace=0.2,
                          wspace=0.08)
    stats, im = {}, None
    for col, ds in enumerate(args.datasets):
        segments, gt, probs = collect(ds)
        per_run = {run: segment_stats(segments, gt, probs[run]) for run in runs}
        lo, hi = bootstrap(per_run[runs[0]], per_run[runs[1]])
        values = {run: summarize(per_run[run]) for run in runs}
        stats[ds] = {"segments": len(segments), "sequences": len({s[0] for s in segments}),
                     "median_duration_s": float(np.median([s[3] - s[2] for s in segments]) / 30.0)}
        for i, run in enumerate(runs):
            stats[ds][run] = {k: {"value": float(values[run][j]), "ci": [float(lo[i, j]), float(hi[i, j])]}
                              for j, k in enumerate(("inside", "margin", "dropouts_per_contact_min"))}
        diff = values[runs[1]] - values[runs[0]]
        stats[ds]["difference"] = {k: {"value": float(diff[j]), "ci": [float(lo[2, j]), float(hi[2, j])]}
                                   for j, k in enumerate(("inside", "margin", "dropouts_per_contact_min"))}
        for row, run in enumerate(runs):
            ax = fig.add_subplot(gs[row, col])
            img = image(segments, gt, probs[run])
            im = ax.imshow(np.ma.masked_invalid(img), aspect="auto", cmap=CMAP, vmin=0, vmax=1, interpolation="nearest",
                           extent=(0, img.shape[1], len(segments), 0))
            for x in (MARGIN, MARGIN + NBIN):
                ax.axvline(x, color=INK, linewidth=0.6)
            ax.set_yticks([])
            ax.set_xticks([MARGIN, MARGIN + NBIN])
            ax.set_xticklabels(["onset", "release"] if row == len(runs) - 1 else [])
            ax.tick_params(axis="x", length=2, width=0.5, labelsize=6.3, colors=INK2, pad=1.5)
            for side in ax.spines.values():
                side.set_color("#c9c8c2")
                side.set_linewidth(0.6)
            v = values[run]
            # One line above every panel: mean probability inside the segments / in the 1-s margins.
            ax.text(0.5, 1.015, f"inside {v[0]:.2f}   margins {v[1]:.2f}", transform=ax.transAxes, ha="center",
                    va="bottom", fontsize=6.3, color=INK)
            if row == 0:
                ax.text(0.5, 1.115, DATASETS[ds], transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=INK)
                ax.text(0.985, 0.985, f"{len(segments)} segments", transform=ax.transAxes, ha="right", va="top",
                        fontsize=5.8, color=INK2, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0))
            if col == 0:
                ax.set_ylabel(RUNS[run], fontsize=7.5, labelpad=3)
        print(f"[{ds}] {len(segments)} segments from {stats[ds]['sequences']} sequences | "
              + " | ".join(f"{RUNS[run]}: in {values[run][0]:.3f} out {values[run][1]:.3f} drop {values[run][2]:.1f}/min"
                           for run in runs), flush=True)
    cax = fig.add_axes([0.92, 0.25, 0.012, 0.44])
    bar = fig.colorbar(im, cax=cax)
    bar.set_label("predicted contact probability", fontsize=7, labelpad=3)
    bar.ax.tick_params(labelsize=6, length=2, width=0.5, colors=INK2)
    bar.outline.set_linewidth(0.5)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{args.name}.{ext}", dpi=400, facecolor="white")
    plt.close(fig)
    (OUT / "raster_stats.json").write_text(json.dumps(stats, indent=1))
    lines = ["# Contact probability on GT hand-contact segments", "",
             f"GT segments of one hand >= {MIN_LEN} frames, all published frames. inside: mean published probability on the "
             "segment; margin: mean probability within 1 s before the onset and after the release (frames of a neighbouring "
             f"segment of the same hand excluded); dropouts: runs below {THRESHOLD} strictly inside a segment per minute of "
             "contact. Brackets: 95 % CI, paired bootstrap over sequences.", "",
             "| dataset | segments (sequences) | metric | " + " | ".join(RUNS[r] for r in runs) + " | difference |",
             "|---|---|---|---|---|---|"]
    names = {"inside": "inside (higher is better)", "margin": "margin (lower is better)",
             "dropouts_per_contact_min": "dropouts per contact-minute (lower is better)"}
    for ds in args.datasets:
        s = stats[ds]
        for k, label in names.items():
            cells = [f"{s[r][k]['value']:.3f} [{s[r][k]['ci'][0]:.3f}, {s[r][k]['ci'][1]:.3f}]" for r in runs]
            d = s["difference"][k]
            lines.append(f"| {DATASETS[ds]} | {s['segments']} ({s['sequences']}) | {label} | " + " | ".join(cells)
                         + f" | {d['value']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] |")
    (OUT / "raster_stats.md").write_text("\n".join(lines) + "\n")
    print("saved", OUT / f"{args.name}.pdf")


if __name__ == "__main__":
    main()
