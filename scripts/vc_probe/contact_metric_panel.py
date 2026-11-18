#!/usr/bin/env python3
"""Contact-metric panel for the VC module ablation (2026-11-04): which contact metrics separate the ablated rows
from the full model beyond frame F1, on all five datasets.

Frame F1 is dominated by the long steady stretches inside and between contacts, which every variant gets right;
the components under test act on transitions (pose prior: onset / release timing and flicker; conditional
factorization: hard negatives and release).  The panel therefore adds standard frame, segment and boundary
metrics, all from the same thresholded per-frame probabilities (hand 0.15, object motion 0.5) on the online
published frames:

* frame accuracy per channel and joint-state accuracy (L, R and object-motion state all right);
* segmental F1@{10,25,50} (IoU matching of contact segments, as in temporal action segmentation, Lea et al.
  2017 / MS-TCN) and the segmental edit score (background excluded);
* boundary-band accuracy: frames within +-15 of a GT transition (0.5 s);
* transition-window error rates (+-15 frames, hands pooled): false contact before an onset, missed contact after
  an onset, missed contact before a release, lingering contact after a release;
* event F1 (+-10 f) over every inner transition of the published frames (the A1 region keeps few OMOMO events,
  test sequences have a median of 137 published frames) and spurious contact switches per hand-minute;
* reference columns from summarize_vc_ablation.py (frame F1, AP, hard-negative FP, A1-region event F1, errors).

Transitions at the first / last published frame are not events (a sequence that starts in contact has no onset).
Every metric gets the difference to the full row with a 95 % paired sequence-bootstrap CI (shared resamples),
z = difference / bootstrap SD, and the relative change of the error (1 - value for scores, the rate itself for
error rates), signed so that positive = the full model is better.

    python scripts/vc_probe/contact_metric_panel.py            # all five datasets
    python scripts/vc_probe/contact_metric_panel.py --variants full imuhoivc --out DIR   # one comparison

Besides summary.md (advantage of the full model per ablated row), pairs.md lists both values of every comparison
and the change of the error of the full model relative to the other row.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_contact_events as A1  # noqa: E402
import summarize_vc_ablation as S  # noqa: E402

OUT = S.RUNS / "vc_ablation_metric_panel_20261104"
DATASETS = ("omomo", "behave", "imhd", "pahoi", "hodome")
DS_LABEL = {"omomo": "OMOMO", "behave": "BEHAVE", "imhd": "IMHD", "pahoi": "PAHOI", "hodome": "HODome"}
VARIANTS = tuple((k, v) for k, v in S.VARIANTS if k != "no_prior")  # the supplementary row is OMOMO-only
BAND = 15  # boundary band / transition window half-width (frames)
SEG_IOU = (0.10, 0.25, 0.50)
FPS = 30

# key, label, kind: "score" (higher is better, in [0, 1]), "rate" (lower is better), "count" (lower is better,
# unbounded), "ratio" (over-segmentation, reported without a relative change)
METRICS = (
    ("f1_lhand", "Frame F1, L hand", "score"),
    ("f1_rhand", "Frame F1, R hand", "score"),
    ("f1_obj", "Frame F1, object motion", "score"),
    ("acc_lhand", "Frame accuracy, L hand", "score"),
    ("acc_rhand", "Frame accuracy, R hand", "score"),
    ("acc_obj", "Frame accuracy, object motion", "score"),
    ("acc_joint", "Joint-state accuracy (L, R, obj)", "score"),
    ("ap_lhand", "AP, L hand", "score"),
    ("ap_rhand", "AP, R hand", "score"),
    ("seg_hand_10", "Segmental F1@10, hands", "score"),
    ("seg_hand_25", "Segmental F1@25, hands", "score"),
    ("seg_hand_50", "Segmental F1@50, hands", "score"),
    ("seg_obj_50", "Segmental F1@50, object motion", "score"),
    ("edit_hand", "Edit score, hands", "score"),
    ("edit_obj", "Edit score, object motion", "score"),
    ("band_hand", "Boundary-band accuracy ±15 f, hands", "score"),
    ("band_obj", "Boundary-band accuracy ±15 f, object motion", "score"),
    ("win_pre_onset_fp", "False contact before onset (15 f)", "rate"),
    ("win_post_onset_fn", "Missed contact after onset (15 f)", "rate"),
    ("win_pre_release_fn", "Missed contact before release (15 f)", "rate"),
    ("win_post_release_fp", "Lingering contact after release (15 f)", "rate"),
    ("hard_neg_fp", "Hard-negative FP (object moving, hand free)", "rate"),
    ("evall_hand", "Event F1 ±10 f, hands, all transitions", "score"),
    ("evall_obj", "Event F1 ±10 f, object motion, all transitions", "score"),
    ("ev_hand", "Event F1 ±10 f, hands, A1 region", "score"),
    ("flicker_hand", "Spurious contact switches / hand-min", "count"),
    ("overseg_hand", "Over-segmentation, hands (A1 region)", "ratio"),
    ("obj", "Object error (cm)", "count"),
    ("hoi", "HOI error (cm)", "count"),
)


def inner_events(binary, kind):
    """Onset / release frames, without the artificial ones at the first / last frame."""
    ev = A1.events(binary, kind)
    return ev[ev > 0] if kind == "onset" else ev[ev < binary.shape[0] - 1]


def segmental_counts(g_bin, p_bin):
    """[len(SEG_IOU), 3] tp / fp / fn of contact segments, MS-TCN matching (best-IoU GT segment, used once)."""
    g, p = np.asarray(A1.segments(g_bin)).reshape(-1, 2), np.asarray(A1.segments(p_bin)).reshape(-1, 2)
    out = np.zeros((len(SEG_IOU), 3))
    if len(p) == 0 or len(g) == 0:
        out[:, 1], out[:, 2] = len(p), len(g)
        return out
    inter = np.clip(np.minimum(p[:, None, 1], g[None, :, 1]) - np.maximum(p[:, None, 0], g[None, :, 0]) + 1, 0, None)
    union = (p[:, None, 1] - p[:, None, 0] + 1) + (g[None, :, 1] - g[None, :, 0] + 1) - inter
    iou = inter / union
    best = iou.argmax(1)
    for k, tau in enumerate(SEG_IOU):
        hit = np.zeros(len(g), dtype=bool)
        tp = 0
        for j, idx in enumerate(best):
            if iou[j, idx] >= tau and not hit[idx]:
                hit[idx] = True
                tp += 1
        out[k] = (tp, len(p) - tp, len(g) - tp)
    return out


def edit_score(g_bin, p_bin):
    """Normalized segmental edit score with background excluded (binary channel: depends on segment counts)."""
    n, m = len(A1.segments(p_bin)), len(A1.segments(g_bin))
    return 1.0 if max(n, m) == 0 else 1.0 - abs(n - m) / max(n, m)


def band_mask(g_bin):
    """Frames within BAND of a GT transition (inner onsets / releases)."""
    T = g_bin.shape[0]
    mask = np.zeros(T, dtype=bool)
    for s in inner_events(g_bin, "onset"):
        mask[max(s - BAND, 0):min(s + BAND, T)] = True
    for e in inner_events(g_bin, "offset"):
        mask[max(e - BAND + 1, 0):min(e + BAND + 1, T)] = True
    return mask


def window_counts(g_bin, p_bin):
    """[4, 2] errors / frames in the windows around each GT contact segment (truncated at neighbours)."""
    T = g_bin.shape[0]
    segs = A1.segments(g_bin)
    out = np.zeros((4, 2))
    for i, (s, e) in enumerate(segs):
        prev_end = segs[i - 1][1] if i > 0 else -1
        next_start = segs[i + 1][0] if i + 1 < len(segs) else T
        if s > 0:  # inner onset
            pre = p_bin[max(s - BAND, prev_end + 1):s]
            post = p_bin[s:min(s + BAND, e + 1)]
            out[0] += (pre.sum(), pre.size)
            out[1] += ((~post).sum(), post.size)
        if e < T - 1:  # inner release
            pre = p_bin[max(e - BAND + 1, s):e + 1]
            post = p_bin[e + 1:min(e + 1 + BAND, next_start)]
            out[2] += ((~pre).sum(), pre.size)
            out[3] += (post.sum(), post.size)
    return out


def panel_counts(files, gt, probs):
    """Per-sequence ingredients of the new metrics."""
    n = len(files)
    acc = np.zeros((n, 3))
    joint = np.zeros(n)
    seg = np.zeros((n, 2, len(SEG_IOU), 3))  # hands pooled, object motion
    edit = np.zeros((n, 2))
    band = np.zeros((n, 2, 2))  # correct, frames
    win = np.zeros((n, 4, 2))
    ev = np.zeros((n, 2, 2, 3))  # group, onset/offset, tp/fp/fn
    flicker = np.zeros((n, 2))  # spurious hand switches, hand-frames
    for i, f in enumerate(files):
        g = gt[f]
        p = probs[f] > np.asarray(S.THRESHOLDS)
        right = p == g
        acc[i] = right.mean(0)
        joint[i] = right.all(1).mean()
        for c in range(3):
            grp = 0 if c < 2 else 1
            seg[i, grp] += segmental_counts(g[:, c], p[:, c])
            m = band_mask(g[:, c])
            band[i, grp] += (right[m, c].sum(), m.sum())
            for k, kind in enumerate(("onset", "offset")):
                g_ev, p_ev = inner_events(g[:, c], kind), inner_events(p[:, c], kind)
                tp, _ = A1.match(g_ev, p_ev, S.EVENT_TOL)
                ev[i, grp, k] += (tp, len(p_ev) - tp, len(g_ev) - tp)
                if grp == 0:
                    flicker[i, 0] += len(p_ev) - tp
            if grp == 0:
                win[i] += window_counts(g[:, c], p[:, c])
                flicker[i, 1] += g.shape[0]
        edit[i] = (np.mean([edit_score(g[:, c], p[:, c]) for c in (0, 1)]), edit_score(g[:, 2], p[:, 2]))
    return dict(acc=acc, joint=joint, seg=seg, edit=edit, band=band, win=win, ev=ev, flicker=flicker)


def ratio(num, den, W):
    """Pooled ratio of per-sequence sums and its bootstrap draws."""
    return float(num.sum() / max(den.sum(), 1e-12)), (W @ num) / np.maximum(W @ den, 1e-12)


def panel_metrics(files, gt, probs, rec, W):
    m, d = S.metric_table(files, gt, probs, rec, W)
    c = panel_counts(files, gt, probs)
    for k, name in enumerate(S.CHANNELS):
        m[f"acc_{name}"], d[f"acc_{name}"] = S.seq_mean(c["acc"][:, k], W)
    m["acc_joint"], d["acc_joint"] = S.seq_mean(c["joint"], W)
    for grp, gname in enumerate(("hand", "obj")):
        for k, tau in enumerate(SEG_IOU):
            key = f"seg_{gname}_{int(round(tau * 100))}"
            counts = c["seg"][:, grp, k]
            m[key] = float(S.f1_counts(counts.sum(0)))
            d[key] = S.f1_counts(np.einsum("bs,sk->bk", W, counts))
        m[f"edit_{gname}"], d[f"edit_{gname}"] = S.seq_mean(c["edit"][:, grp], W)
        m[f"band_{gname}"], d[f"band_{gname}"] = ratio(c["band"][:, grp, 0], c["band"][:, grp, 1], W)
        f1s = [S.f1_counts(c["ev"][:, grp, k].sum(0)) for k in (0, 1)]
        m[f"evall_{gname}"] = float(np.mean(f1s))
        d[f"evall_{gname}"] = np.mean([S.f1_counts(np.einsum("bs,sk->bk", W, c["ev"][:, grp, k])) for k in (0, 1)],
                                      axis=0)
    for k, key in enumerate(("win_pre_onset_fp", "win_post_onset_fn", "win_pre_release_fn", "win_post_release_fp")):
        m[key], d[key] = ratio(c["win"][:, k, 0], c["win"][:, k, 1], W)
    m["flicker_hand"], d["flicker_hand"] = ratio(c["flicker"][:, 0] * FPS * 60, c["flicker"][:, 1], W)
    return m, d


def advantage(kind, full, abl, min_base=1e-3):
    """Signed so that positive = the full model is better; relative change of the error (None when the full
    model's error is below min_base, e.g. IMHD never releases early)."""
    if kind == "score":
        diff, base = full - abl, 1.0 - full
    elif kind in ("rate", "count"):
        diff, base = abl - full, abs(full)
    else:  # over-segmentation: closer to 1 is better
        return abs(abl - 1.0) - abs(full - 1.0), None
    return diff, (diff / base if base >= min_base else None)


def evaluate(ds, W_seed=0):
    S.DS = ds
    setup = S.SETUPS[ds]
    files = sorted(p.stem for p in setup["data"].glob("*.pt"))
    gt = S.load_gt(files)
    W = A1.boot_weights(len(files), seed=W_seed)
    values, draws = {}, {}
    for name, _ in VARIANTS:
        vdir = S.variant_dir(name)
        probs = S.load_probs(vdir / "probs", files)
        m, d = panel_metrics(files, gt, probs, S.records(vdir / "records.json", files), W)
        S.check_against_eval(name, m, vdir / "eval_dump.json")
        values[name], draws[name] = m, d
        print(f"[{ds}] {name}: acc {m['acc_lhand']:.4f}/{m['acc_rhand']:.4f}  seg50 {m['seg_hand_50']:.3f}  "
              f"band {m['band_hand']:.3f}  linger {m['win_post_release_fp']:.3f}", flush=True)
    out = {"n_seq": len(files), "values": values, "deltas": {}}
    for name, _ in VARIANTS[1:]:
        rows = {}
        for key, _, kind in METRICS:
            if key not in values[name]:
                continue
            diff, rel = advantage(kind, values["full"][key], values[name][key])
            if kind == "score":
                dd = draws["full"][key] - draws[name][key]
            elif kind in ("rate", "count"):
                dd = draws[name][key] - draws["full"][key]
            else:
                dd = np.abs(draws[name][key] - 1.0) - np.abs(draws["full"][key] - 1.0)
            lo, hi = np.percentile(dd, [2.5, 97.5])
            sd = float(dd.std())
            rows[key] = {"adv": float(diff), "ci95": [float(lo), float(hi)], "z": float(diff / sd) if sd > 0 else 0.0,
                         "rel_err": None if rel is None else float(rel),
                         "sig": "+" if lo > 0 else ("-" if hi < 0 else "")}
        out["deltas"][name] = rows
    return out


def fmt_value(key, kind, v):
    if key in ("obj", "hoi"):
        return f"{v:.2f}"
    if kind in ("count", "ratio"):
        return f"{v:.2f}"
    return f"{100 * v:.1f}"


def fmt_cell(key, kind, r):
    scale = 1 if kind in ("count", "ratio") else 100
    digits = 2 if kind in ("count", "ratio") else 1
    s = f"{r['adv'] * scale:+.{digits}f}"
    if r["rel_err"] is not None:
        s += f" ({100 * r['rel_err']:+.0f}%)"
    return s + {"+": " ▲", "-": " ▼", "": ""}[r["sig"]]


def error_change(kind, base, full, min_base=1e-3):
    """Relative change of the error of the full model w.r.t. the other row (negative = fewer errors)."""
    if kind == "score":
        err_base, err_full = 1.0 - base, 1.0 - full
    elif kind in ("rate", "count"):
        err_base, err_full = base, full
    else:
        return None
    return (err_full - err_base) / err_base if err_base >= min_base else None


def write_pairs(results, path):
    labels = dict(VARIANTS)
    lines = [
        "# VC ablation: full model vs each row, all panel metrics", "",
        "Cells: value of the row → value of the full model (percent for scores and rates, cm for errors, switches per",
        "hand-minute for flicker), in parentheses the change of the error of the full model relative to the row",
        "(1 - score, or the rate itself; negative = the full model makes fewer errors); ▲ / ▼ = 95 % paired",
        "sequence-bootstrap CI of the difference excludes 0 in favour of / against the full model. Median z: difference",
        "divided by its bootstrap SD, median over the datasets. One training seed per row.",
    ]
    for name, _ in VARIANTS[1:]:
        lines += ["", f"## {labels[name]} → IMUHOI++ (full)", "",
                  "| Metric | " + " | ".join(DS_LABEL[ds] for ds in results) + " | ▲ / ▼ | median z |",
                  "|---" * (len(results) + 3) + "|"]
        for key, label, kind in METRICS:
            cells, zs, up, down = [], [], 0, 0
            for ds in results:
                base, full = results[ds]["values"][name][key], results[ds]["values"]["full"][key]
                r = results[ds]["deltas"][name][key]
                change = error_change(kind, base, full)
                cell = f"{fmt_value(key, kind, base)} → {fmt_value(key, kind, full)}"
                if change is not None:
                    cell += f" ({100 * change:+.0f}%)"
                cells.append(cell + {"+": " ▲", "-": " ▼", "": ""}[r["sig"]])
                zs.append(r["z"])
                up, down = up + (r["sig"] == "+"), down + (r["sig"] == "-")
            lines.append(f"| {label} | " + " | ".join(cells) + f" | {up} / {down} | {np.median(zs):+.1f} |")
    path.write_text("\n".join(lines) + "\n")


def write(results, path):
    labels = dict(VARIANTS)
    lines = [
        "# VC ablation: contact-metric panel (2026-11-04)", "",
        "Same runs and frames as `summarize_vc_ablation.py` (online published frames, thresholds hand 0.15 / object",
        "motion 0.5, best joint checkpoint, seed-42 test noise). Cells: advantage of the full model over the",
        "ablated row (positive = full better; percentage points for scores and rates, cm for errors, switches per",
        "hand-minute for flicker), in parentheses the relative change of the error (1 - score, or the rate) when the",
        "component is removed; ▲ / ▼ = 95 % paired sequence-bootstrap CI excludes 0 in favour of / against the full",
        "model. One training seed per row: the bootstrap covers test-set sampling only.", "",
        "## Values of the full model", "",
        "| Metric | " + " | ".join(DS_LABEL[ds] for ds in results) + " |",
        "|---" * (len(results) + 1) + "|",
    ]
    for key, label, kind in METRICS:
        lines.append(f"| {label} | " + " | ".join(fmt_value(key, kind, results[ds]["values"]["full"][key])
                                                   for ds in results) + " |")
    for name, _ in VARIANTS[1:]:
        lines += ["", f"## {labels[name]}", "",
                  "| Metric | " + " | ".join(DS_LABEL[ds] for ds in results) + " | ▲ / ▼ | median z |",
                  "|---" * (len(results) + 3) + "|"]
        for key, label, kind in METRICS:
            rs = [results[ds]["deltas"][name][key] for ds in results]
            up, down = sum(r["sig"] == "+" for r in rs), sum(r["sig"] == "-" for r in rs)
            lines.append(f"| {label} | " + " | ".join(fmt_cell(key, kind, r) for r in rs)
                         + f" | {up} / {down} | {np.median([r['z'] for r in rs]):+.1f} |")
    lines += ["", "## Sources", "",
              "- per-frame probabilities: `outputs/IMUHOI++/RNN_cano/vc_ablation_{omomo_20261030,behave_20261031,"
              "{imhd,pahoi,hodome}_20261101}/<variant>/probs/`",
              "- script: `scripts/vc_probe/contact_metric_panel.py`"]
    path.write_text("\n".join(lines) + "\n")


def main():
    global VARIANTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--variants", nargs="+", default=None, choices=[k for k, _ in VARIANTS],
                    help="rows to score (the full model is always included)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.variants:
        keep = set(args.variants) | {"full"}
        VARIANTS = tuple((k, v) for k, v in VARIANTS if k in keep)
    args.out.mkdir(parents=True, exist_ok=True)
    results = {ds: evaluate(ds) for ds in args.datasets}
    (args.out / "metrics.json").write_text(json.dumps(results, indent=1))
    write(results, args.out / "summary.md")
    write_pairs(results, args.out / "pairs.md")
    print(f"wrote {args.out / 'summary.md'}, {args.out / 'pairs.md'}")


if __name__ == "__main__":
    main()
