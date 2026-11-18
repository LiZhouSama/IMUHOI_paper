#!/usr/bin/env python3
"""A3 analysis: object and HOI error when the VC contact output is replaced by corrupted GT contact.

Runs come from dump_contact_oracle.py: run_a3.sh (2026-10-28; uniform shift and flicker for IMUHOI++ and the original
three-branch IMUHOI) and vc_contact_oracle_20261105/run_job.sh (2026-11-05; the same for IMU-HOI's VC + our OT, plus
per-event shifts for both pipelines).  Conditions: GT contact (hands + object motion) delayed by K frames
(s-15 .. s15), flicker (f05 / f10 / f20 = about 5 / 10 / 20 % of the frames inverted in 3-10 frame runs), and per
event: on<K> / rel<K> move only the onsets / releases by K frames (+ = later), shrink<K> = onsets +K and releases -K,
extend<K> = onsets -K and releases +K.  Both pipelines get identical corrupted contact.  Degradation = error minus the
error with exact GT contact (s0), per sequence; CIs bootstrap over sequences and the pipeline comparison is paired.
The real VC of each pipeline is the reference line.  Conditions not yet run for both pipelines are skipped.

    python scripts/vc_probe/analyze_contact_oracle.py --dataset behave [--baseline imuhoivc|imuhoi3b]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_contact_events as A  # noqa: E402

# Newest first: a run name present in several roots is read from the first one.
RUN_ROOTS = (A.RUNS / "vc_contact_oracle_20261105", A.RUNS / "vc_contact_oracle_20261028")
RUN_ROOT = RUN_ROOTS[-1]  # the 10-28 runs (kept for other scripts)
SHIFTS = (-15, -10, -5, 0, 5, 10, 15)
FLIPS = (0.0, 0.05, 0.10, 0.20)
EVENT_K = (5, 10, 15)
SHIFT_RUN = {k: f"s{k}" for k in SHIFTS}
FLIP_RUN = {0.0: "s0", 0.05: "f05", 0.10: "f10", 0.20: "f20"}
# Per-event conditions, in table order: (run-name prefix, label, onset sign, release sign) for K in EVENT_K.
EVENT_TYPES = (("on-", "onset early", -1, 0), ("on", "onset late", 1, 0), ("rel-", "release early", 0, -1),
               ("rel", "release late", 0, 1), ("shrink", "shrink", 1, -1), ("extend", "extend", -1, 1))
EVENT_RUNS = tuple(f"{prefix}{k}" for prefix, _, _, _ in EVENT_TYPES for k in EVENT_K)
PIPES = {"ours": "IMUHOI++ (VC-v5ar + OT-v2)", "imuhoi3b": "IMUHOI, original 3-branch",
         "imuhoivc": "IMU-HOI VC + our OT"}
COLORS = {"ours": "#2a78d6", "imuhoi3b": "#eda100", "imuhoivc": "#eda100"}  # same slots as the A1 figures
ABLATION_ROOT = {"omomo": "vc_ablation_omomo_20261030", "behave": "vc_ablation_behave_20261031",
                 "imhd": "vc_ablation_imhd_20261101", "pahoi": "vc_ablation_pahoi_20261101",
                 "hodome": "vc_ablation_hodome_20261101"}
METRICS = (("obj_trans_err_fusion_refine", "obj_trans_err_fusion_published_cm", "object error"),
           ("hoi_err_fusion", "hoi_err_fusion_cm", "HOI error"))
EVENT_STATS = re.compile(r"\[A3\] events onset ([+-]\d+) release ([+-]\d+): (\d+) segments, (\d+) vanished, "
                         r"(\d+) merged; changed (\d+) of (\d+) oracle frames")


def real_eval(pipe, ds):
    """Eval JSON of the pipeline's own VC (no oracle), same protocol as the oracle runs."""
    if pipe == "ours":
        if ds in ("omomo", "behave"):
            return A.EVENT_ROOT / f"{ds}_v5ar/eval.json"
        # IMHD / PAHOI / HODome: the probability dump of the published pipeline (full row of the VC ablation),
        # which reproduces its published evaluation item for item.
        return A.RUNS / ABLATION_ROOT[ds] / "full/eval_dump.json"
    if pipe == "imuhoi3b":
        return A.PILOT_ROOT / f"{ds}_imuhoi/eval.json"
    return A.RUNS / ABLATION_ROOT[ds] / "imuhoivc/eval_dump.json"  # step 3 of run_ablation.sh


def run_path(ds, pipe, name):
    for root in RUN_ROOTS:
        path = root / f"{ds}_{pipe}_{name}.json"
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def load_run(ds, pipe, name):
    path = run_path(ds, pipe, name)
    if path is None:
        raise FileNotFoundError(f"{ds}_{pipe}_{name}")
    result = json.loads(path.read_text())["results"][ds]
    records = json.loads(path.with_name(path.stem + "_records.json").read_text())["datasets"][ds]
    per_seq = {r["seq_path"]: r for r in records}
    return result, per_seq


def event_stats(ds, pipes, name):
    """Segments / vanished / merged / changed frames of a per-event condition, from its run log."""
    for pipe in pipes:
        path = run_path(ds, pipe, name)
        log = path.with_suffix(".log") if path is not None else None
        if log is not None and log.is_file():
            match = EVENT_STATS.search(log.read_text(errors="replace"))
            if match:
                onset, release, segments, vanished, merged, changed, frames = map(int, match.groups())
                return {"onset": onset, "release": release, "segments": segments, "vanished": vanished,
                        "merged": merged, "changed_frames": changed, "frames": frames}
    return None


def per_sequence(per_seq, keys, rec_key):
    return np.array([np.nan if per_seq[k][rec_key] is None else float(per_seq[k][rec_key]) for k in keys])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("omomo", "behave"), required=True)
    ap.add_argument("--baseline", choices=("imuhoivc", "imuhoi3b"), default="imuhoivc")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    ds = args.dataset
    pipes = ("ours", args.baseline)
    # The 10-28 three-branch analysis lives next to its runs; the IMU-HOI-VC one next to the 11-05 runs.
    out_dir = args.out or (RUN_ROOTS[0] if args.baseline == "imuhoivc" else RUN_ROOTS[1]) / f"analysis_{ds}"
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = (["s0"] + [SHIFT_RUN[k] for k in SHIFTS if k] + [FLIP_RUN[f] for f in FLIPS if f]
              + (list(EVENT_RUNS) if args.baseline == "imuhoivc" else []))
    runs, skipped = {}, []
    for name in wanted:
        try:
            loaded = {pipe: load_run(ds, pipe, name) for pipe in pipes}
        except FileNotFoundError as err:
            if name == "s0":
                raise
            skipped.append(str(err))
            continue
        for pipe in pipes:
            runs[(pipe, name)] = loaded[pipe]
    names = [name for name in wanted if (pipes[0], name) in runs]
    if skipped:
        print(f"[A3] skipped (not run for both pipelines yet): {', '.join(skipped)}")
    keys = sorted(runs[("ours", "s0")][1])
    for (pipe, name), (_, per_seq) in runs.items():
        assert sorted(per_seq) == keys, (pipe, name)
    W = A.boot_weights(len(keys))
    real = {pipe: json.loads(real_eval(pipe, ds).read_text())["results"][ds] for pipe in pipes}

    results = {"dataset": ds, "baseline": args.baseline, "sequences": len(keys), "conditions": names,
               "sources": {f"{p}|{n}": str(run_path(ds, p, n)) for p in pipes for n in names},
               "runs": {}, "real": {}, "pairs": {}, "event_stats": {}}
    for pipe in pipes:
        results["real"][pipe] = {m: real[pipe][m] for m, _, _ in METRICS}
        results["real"][pipe]["obj_jitter"] = real[pipe]["obj_jitter"]
        results["real"][pipe]["contact_f1"] = [real[pipe][k] for k in
                                               ("contact_f1_lhand", "contact_f1_rhand", "contact_f1_obj")]
        for name in names:
            agg, per_seq = runs[(pipe, name)]
            row = {"contact_f1": [agg["contact_f1_lhand"], agg["contact_f1_rhand"], agg["contact_f1_obj"]],
                   "obj_jitter": {"value": agg["obj_jitter"],
                                  "delta": agg["obj_jitter"] - runs[(pipe, "s0")][0]["obj_jitter"]}}
            for metric, rec_key, _ in METRICS:
                base = per_sequence(runs[(pipe, "s0")][1], keys, rec_key)
                cur = per_sequence(per_seq, keys, rec_key)
                diff = np.nan_to_num(cur - base)
                valid = (~np.isnan(cur - base)).astype(float)
                draws = (W @ diff) / np.maximum(W @ valid, 1)
                row[metric] = {"value": agg[metric], "delta": float(np.nansum(diff) / max(valid.sum(), 1)),
                               "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}
            results["runs"][f"{pipe}|{name}"] = row
    # Paired pipeline comparison of the degradation: (ours - ours@s0) - (baseline - baseline@s0).
    for name in names:
        if name == "s0":
            continue
        entry = {}
        for metric, rec_key, _ in METRICS:
            d = {}
            for pipe in pipes:
                base = per_sequence(runs[(pipe, "s0")][1], keys, rec_key)
                d[pipe] = per_sequence(runs[(pipe, name)][1], keys, rec_key) - base
            gap = d["ours"] - d[args.baseline]
            valid = (~np.isnan(gap)).astype(float)
            gap = np.nan_to_num(gap)
            draws = (W @ gap) / np.maximum(W @ valid, 1)
            entry[metric] = [float(gap.sum() / max(valid.sum(), 1)), float(np.percentile(draws, 2.5)),
                             float(np.percentile(draws, 97.5))]
        results["pairs"][name] = entry
        if name in EVENT_RUNS:
            results["event_stats"][name] = event_stats(ds, pipes, name)
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    if all(SHIFT_RUN[k] in names for k in SHIFTS) and all(FLIP_RUN[f] in names for f in FLIPS):
        plot(results, out_dir / "contact_sensitivity.png", ds.upper(), pipes)
    write_summary(results, out_dir / "summary.md", ds.upper(), pipes)


def plot(results, path, label, pipes):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2), facecolor=A.SURFACE)
    for row, (metric, _, name) in enumerate(METRICS):
        for col, (xs, run_of, xlabel) in enumerate(
                ((SHIFTS, SHIFT_RUN, "GT contact shifted by K frames (positive = late)"),
                 (FLIPS, FLIP_RUN, "fraction of GT contact frames flipped (3-10 frame runs)"))):
            ax = axes[row, col]
            A.style_axes(ax)
            ax.axhline(0, color=A.INK2, linewidth=0.8)
            lows, highs = [0.0], [0.0]
            for pipe in pipes:
                rows = [results["runs"][f"{pipe}|{run_of[x]}"][metric] for x in xs]
                d = np.array([0.0 if run_of[x] == "s0" else r["delta"] for x, r in zip(xs, rows)])
                lo = np.array([0.0 if run_of[x] == "s0" else r["ci"][0] for x, r in zip(xs, rows)])
                hi = np.array([0.0 if run_of[x] == "s0" else r["ci"][1] for x, r in zip(xs, rows)])
                ax.fill_between(xs, lo, hi, color=COLORS[pipe], alpha=0.12, linewidth=0)
                ax.plot(xs, d, color=COLORS[pipe], linewidth=2, marker="o", markersize=4, label=PIPES[pipe])
                lows.append(lo.min())
                highs.append(hi.max())
            y0, y1 = min(lows), max(highs)
            pad = 0.08 * (y1 - y0 if y1 > y0 else 1.0)
            y0, y1 = y0 - pad, y1 + pad
            # Real-VC reference lines; one far outside the oracle curves is marked at the top edge instead.
            marks = []
            for pipe in pipes:
                gap = results["real"][pipe][metric] - results["runs"][f"{pipe}|s0"][metric]["value"]
                inside = y0 - 2 * pad <= gap <= y1 + 4 * pad
                if inside:
                    y0, y1 = min(y0, gap - pad), max(y1, gap + pad)
                marks.append([gap, inside, pipe])
            ax.set_ylim(y0, y1)
            text_y = []
            for gap, inside, pipe in sorted(marks, key=lambda m: m[0]):
                if inside:
                    ax.axhline(gap, color=COLORS[pipe], linewidth=1.2, linestyle=(0, (4, 2)))
                    y = gap
                    text = f"real VC {gap:+.1f}"
                else:
                    y = y1 - pad
                    text = f"real VC {gap:+.1f} (off scale)"
                    ax.plot([xs[-1]], [y1], marker="^", color=COLORS[pipe], markersize=6, clip_on=False)
                for prev in text_y:
                    if abs(y - prev) < 0.07 * (y1 - y0):
                        y = prev + 0.07 * (y1 - y0)
                text_y.append(y)
                ax.annotate(text, (xs[-1], y), xytext=(6, 0), textcoords="offset points", fontsize=6.5,
                            color=A.INK, va="center", annotation_clip=False)
            ax.set_xlabel(xlabel, fontsize=7.5, color=A.INK)
            if col == 0:
                ax.set_ylabel(f"{name}: increase over exact GT contact (cm)", fontsize=7.5, color=A.INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{label}: object branch under corrupted contact (dashed = each pipeline's real VC)",
                 fontsize=9, color=A.INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 0.88, 0.96))
    fig.savefig(path, dpi=180, facecolor=A.SURFACE)
    plt.close(fig)


def write_summary(results, path, label, pipes):
    base_name = PIPES[pipes[1]]
    lines = [f"# A3 contact-error sensitivity: {label} test", "",
             f"{results['sequences']} sequences, 7/3 protocol, IMUHOI++ vs {base_name}. Rows: GT contact (hands + "
             "object motion) shifted by K frames (sK; on/rel = onsets/releases only, shrink = onsets +K and releases "
             "-K, extend = onsets -K and releases +K) or with flicker (fNN); delta = error minus the error with exact "
             "GT contact (s0), sequence-bootstrap 95% CI.", "",
             "| pipeline | contact | published F1 L / R / obj | Object (cm) | delta Object | HOI (cm) | delta HOI |",
             "|---|---|---|---|---|---|---|"]
    names = results["conditions"]
    for pipe in pipes:
        real = results["real"][pipe]
        lines.append(f"| {PIPES[pipe]} | real VC | " + " / ".join(f"{v:.3f}" for v in real["contact_f1"])
                     + f" | {real['obj_trans_err_fusion_refine']:.2f} | "
                     f"{real['obj_trans_err_fusion_refine'] - results['runs'][f'{pipe}|s0']['obj_trans_err_fusion_refine']['value']:+.2f} | "
                     f"{real['hoi_err_fusion']:.2f} | "
                     f"{real['hoi_err_fusion'] - results['runs'][f'{pipe}|s0']['hoi_err_fusion']['value']:+.2f} |")
        for name in names:
            r = results["runs"][f"{pipe}|{name}"]
            o, h = r["obj_trans_err_fusion_refine"], r["hoi_err_fusion"]
            f1 = " / ".join(f"{v:.3f}" for v in r["contact_f1"])
            cells = [f"{o['value']:.2f}", "-" if name == "s0" else f"{o['delta']:+.2f} [{o['ci'][0]:+.2f}, {o['ci'][1]:+.2f}]",
                     f"{h['value']:.2f}", "-" if name == "s0" else f"{h['delta']:+.2f} [{h['ci'][0]:+.2f}, {h['ci'][1]:+.2f}]"]
            lines.append(f"| {PIPES[pipe]} | {name} | {f1} | " + " | ".join(cells) + " |")
    if all(FLIP_RUN[f] in names for f in FLIPS):
        lines += ["", "Real VC expressed as an equivalent flicker level (linear interpolation of the flicker curve; "
                  "rough):", "", "| pipeline | Object | HOI |", "|---|---|---|"]
        for pipe in pipes:
            cells = []
            for metric, _, _ in METRICS:
                gap = results["real"][pipe][metric] - results["runs"][f"{pipe}|s0"][metric]["value"]
                curve = [0.0] + [results["runs"][f"{pipe}|{FLIP_RUN[f]}"][metric]["delta"] for f in FLIPS[1:]]
                if gap <= 0:
                    cells.append("none (real VC at or below exact GT contact)")
                elif all(np.diff(curve) > 0) and gap <= curve[-1]:
                    cells.append(f"about {np.interp(gap, curve, FLIPS):.3f}")
                else:
                    cells.append("outside the curve")
            lines.append(f"| {PIPES[pipe]} | " + " | ".join(cells) + " |")
    stats = {n: s for n, s in results["event_stats"].items() if s}
    if stats:
        lines += ["", "Per-event conditions: GT contact segments (3 channels, all sequences) that vanish or merge, "
                  "and the fraction of frames changed:", "",
                  "| contact | onset / release shift | segments | vanished | merged | frames changed |",
                  "|---|---|---|---|---|---|"]
        for name, s in stats.items():
            lines.append(f"| {name} | {s['onset']:+d} / {s['release']:+d} | {s['segments']} | {s['vanished']} | "
                         f"{s['merged']} | {s['changed_frames'] / max(s['frames'], 1):.3f} |")
    lines += ["", f"## Degradation of IMUHOI++ minus degradation of {base_name} (paired, cm)", "",
              "| contact | Object | HOI |", "|---|---|---|"]
    for name in names[1:]:
        p = results["pairs"][name]
        lines.append(f"| {name} | " + " | ".join(
            f"{p[m][0]:+.2f} [{p[m][1]:+.2f}, {p[m][2]:+.2f}]" for m, _, _ in METRICS) + " |")
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
