"""Steady-state and stratified errors from eval_batch_online --frame_errors_npz exports.

Usage:
  python experiments/18_backbone_context_length/analyze.py --ref lstm_w60=<npz> \
      --run mamba2_w60=<npz> --run mamba2_w240=<npz> [--out summary.md]

Per sequence: object error = mean over frames; HOI = mean over (frame, hand) pairs
with GT hand contact; root = mean over frames. Steady state = frames t >= 480
(every context window W <= 480 is past its GT-initialised warm-up block there).
Paired differences run - ref use the per-sequence values; 95% CI from 10k
bootstrap resamples of sequences.
"""
import argparse

import numpy as np

STEADY_START = 480
ONSET_BINS = ((0, 60), (60, 240), (240, 10 ** 9))


def load(path, dataset="behave"):
    data = np.load(path, allow_pickle=False)
    p = f"{dataset}/"
    offsets = data[p + "offsets"]
    seqs = []
    for i, name in enumerate(data[p + "seq_name"]):
        a, b = offsets[i], offsets[i + 1]
        seqs.append({
            "name": str(name),
            "obj": data[p + "obj_err_cm"][a:b].astype(np.float64),
            "root": data[p + "root_err_cm"][a:b].astype(np.float64),
            "hoi": data[p + "hoi_rel_err_cm"][a:b].astype(np.float64),     # [T, 2]
            "contact": data[p + "gt_contact"][a:b].astype(bool),           # [T, 2]
        })
    return {s["name"]: s for s in seqs}


def frames_since_onset(contact):
    """Per hand: frames since the current contact run started (-1 outside contact)."""
    out = np.full(contact.shape, -1, dtype=np.int64)
    for h in range(contact.shape[1]):
        run = -1
        for t in range(contact.shape[0]):
            run = run + 1 if contact[t, h] else -1
            out[t, h] = run
    return out


def per_sequence(seq, start=0, onset_bin=None):
    t = np.arange(len(seq["obj"]))
    keep = t >= start
    obj = seq["obj"][keep].mean() if keep.any() else np.nan
    root = seq["root"][keep].mean() if keep.any() else np.nan
    mask = seq["contact"] & keep[:, None]
    if onset_bin is not None:
        age = frames_since_onset(seq["contact"])
        mask &= (age >= onset_bin[0]) & (age < onset_bin[1])
    hoi = seq["hoi"][mask].mean() if mask.any() else np.nan
    return obj, hoi, root, int(mask.sum())


def table(runs, start, onset_bin=None):
    names = sorted(set.intersection(*(set(r) for r in runs.values())))
    values = {}
    for label, run in runs.items():
        values[label] = np.array([per_sequence(run[n], start, onset_bin)[:3] for n in names])
    return names, values


def bootstrap_ci(diff, reps=10000, seed=0):
    diff = diff[np.isfinite(diff)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(reps, len(diff)))
    means = diff[idx].mean(axis=1)
    return diff.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), len(diff)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, help="label=path")
    parser.add_argument("--run", action="append", default=[], help="label=path")
    parser.add_argument("--out", default=None)
    parser.add_argument("--dataset", default="behave", help="npz key prefix (behave, omomo)")
    parser.add_argument("--steady_start", type=int, default=STEADY_START,
                        help="first steady-state frame; OMOMO has no t >= 480, use 120 "
                             "(past the warm-up block of every W <= 120)")
    parser.add_argument("--interaction", default=None,
                        help="A,B,C,D labels: per-sequence (A - B) - (C - D), e.g. "
                             "mamba_w240,lstm_w240,mamba_w60,lstm_w60 = backbone gap at W=240 "
                             "minus backbone gap at W=60 (negative = Mamba gains more from long W)")
    args = parser.parse_args()
    specs = [args.ref] + args.run
    runs = {}
    for spec in specs:
        label, path = spec.split("=", 1)
        runs[label] = load(path, args.dataset)
    ref = specs[0].split("=", 1)[0]

    lines = []
    for title, start, onset_bin in (
        ("all published frames", 0, None),
        (f"steady state t >= {args.steady_start}", args.steady_start, None),
    ) + tuple((f"steady state, contact age [{a}, {b if b < 10**9 else 'inf'}) f (HOI only)",
               args.steady_start, (a, b)) for a, b in ONSET_BINS):
        names, values = table(runs, start, onset_bin)
        lines.append(f"\n### {title}  (sequences: {len(names)})\n")
        lines.append("| run | Obj | HOI | Root | dObj vs ref [95% CI] | dHOI vs ref [95% CI] |")
        lines.append("|---|---|---|---|---|---|")
        for label, v in values.items():
            row = f"| {label} | {np.nanmean(v[:, 0]):.2f} | {np.nanmean(v[:, 1]):.2f} | {np.nanmean(v[:, 2]):.2f} |"
            if label == ref:
                row += " — | — |"
            else:
                for k in (0, 1):
                    m, lo, hi, n = bootstrap_ci(v[:, k] - values[ref][:, k])
                    row += f" {m:+.2f} [{lo:+.2f}, {hi:+.2f}] |"
            lines.append(row)
        if args.interaction:
            a, b, c, d = args.interaction.split(",")
            row = f"\n(A-B)-(C-D) with A,B,C,D = {a}, {b}, {c}, {d}:"
            for k, metric in enumerate(("Obj", "HOI", "Root")):
                contrast = (values[a][:, k] - values[b][:, k]) - (values[c][:, k] - values[d][:, k])
                m, lo, hi, n = bootstrap_ci(contrast)
                row += f" {metric} {m:+.2f} [{lo:+.2f}, {hi:+.2f}];"
            lines.append(row)
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
