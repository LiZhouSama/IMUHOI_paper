"""Backbone x W contrasts (LSTM vs Mamba-2 over several context windows) from the
frame-error exports of eval_batch_online --frame_errors_npz.

Usage:
  python experiments/18_backbone_context_length/summarize_3w.py final          # BEHAVE 60/120/240
  python experiments/18_backbone_context_length/summarize_3w.py final --dataset omomo \
      --windows 60,120 --steady_start 120
Writes outputs/IMUHOI++/RNN_cano/backbone_ctx_20261123/summary_{3w,omomo_2w}_<ckpt>.md.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A  # noqa: E402

ROOT = "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/backbone_ctx_20261123"
NOTES = {
    "behave": "Machines: L60 server A100, L120/L240 server 3090, M60/M240 local 4080S, "
              "M120 server (HP A100, rest 3090).",
    "omomo": "All four cells on the local 4080S. No t >= 480 frames on OMOMO; steady state = t >= 120 "
             "(past the first window of every W <= 120); sequences without such frames drop out there.",
    "hodome": "All cells on the local 4080S.",
    "imhd": "All cells on the local 4080S except L120 (server A100, shared; README 8.8). Only 15 test sequences.",
    "pahoi": "All cells on the server (LSTM on RTX 3090s, Mamba on one A100, idle at launch; README 8.8). "
             "Steady state = t >= 120.",
}


def contrasts(windows):
    """Per-W backbone gaps, per-backbone W steps, and their interactions."""
    out = [(f"Δ({w}) = M{w} − L{w}", {f"M{w}": 1, f"L{w}": -1}) for w in windows]
    steps = list(zip(windows[:-1], windows[1:]))
    for core, name in (("L", "LSTM"), ("M", "Mamba")):
        out += [(f"{name} {b} − {a}", {f"{core}{b}": 1, f"{core}{a}": -1}) for a, b in steps]
    pairs = steps + ([(windows[0], windows[-1])] if len(windows) > 2 else [])
    for a, b in pairs:
        out.append((f"Δ({b}) − Δ({a})", {f"M{b}": 1, f"L{b}": -1, f"M{a}": -1, f"L{a}": 1}))
    if len(windows) == 3:
        a, b, c = windows
        out.append((f"curvature Δ{a} − 2Δ{b} + Δ{c}",
                    {f"M{a}": 1, f"L{a}": -1, f"M{b}": -2, f"L{b}": 2, f"M{c}": 1, f"L{c}": -1}))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt", choices=["final", "best"])
    parser.add_argument("--dataset", default="behave", choices=sorted(NOTES))
    parser.add_argument("--windows", default="60,120,240")
    parser.add_argument("--steady_start", type=int, default=A.STEADY_START)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    windows = [int(w) for w in args.windows.split(",")]
    cells = {f"{c}{w}": f"{ROOT}/{args.dataset}_{'lstm' if c == 'L' else 'mamba2'}_w{w}/"
                        f"eval_{args.dataset}_{args.ckpt}_frames.npz"
             for c in "LM" for w in windows}
    runs = {k: A.load(v, args.dataset) for k, v in cells.items()}
    s = args.steady_start

    out = []
    for title, start, onset in (("all published frames", 0, None), (f"steady state t >= {s}", s, None)) + tuple(
            (f"t >= {s}, contact age [{a}, {b if b < 10**9 else 'inf'}) (HOI only)", s, (a, b))
            for a, b in A.ONSET_BINS):
        names, values = A.table(runs, start, onset)
        n_obj = int(np.isfinite(next(iter(values.values()))[:, 0]).sum())
        out.append(f"\n### {title} ({n_obj} sequences, checkpoint {args.ckpt})\n")
        out.append("| cell | Obj | HOI | Root |\n|---|---|---|---|")
        for k, v in values.items():
            out.append(f"| {k} | {np.nanmean(v[:, 0]):.2f} | {np.nanmean(v[:, 1]):.2f} | {np.nanmean(v[:, 2]):.2f} |")
        out.append("\n| contrast | Obj [95% CI] | HOI [95% CI] | Root [95% CI] |\n|---|---|---|---|")
        for label, weights in contrasts(windows):
            row = f"| {label} |"
            for m in range(3):
                diff = sum(w * values[k][:, m] for k, w in weights.items())
                mean, lo, hi, n = A.bootstrap_ci(diff)
                row += f" {mean:+.2f} [{lo:+.2f}, {hi:+.2f}] |"
            out.append(row)
    text = "\n".join(out)
    print(text)
    name = "summary_3w" if args.dataset == "behave" else f"summary_{args.dataset}_{len(windows)}w"
    path = args.out or f"{ROOT}/{name}_{args.ckpt}.md"
    with open(path, "w") as fh:
        fh.write(f"# {args.dataset.upper()} backbone x W ({'/'.join(map(str, windows))}), single seed\n"
                 f"L = LSTM, M = Mamba-2. {NOTES[args.dataset]} Paired per-sequence bootstrap, 10k resamples.\n"
                 + text + "\n")


if __name__ == "__main__":
    main()
