"""Re-analysis of existing per-frame evaluation dumps (no model is run).

Answers, from outputs that already exist, four requests of the 2026-12-16 mock review:
  1. start-up block (first W = 60 published frames) vs steady state;
  2. frames before the first ground-truth contact vs after it;
  3. per-sequence error distribution (median / quantiles / share above 50 cm) and paired bootstrap intervals;
  4. object error against elapsed time, with the number of contributing sequences.

Inputs: outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals/<pipeline>/<dataset>/frames.npz
Usage:  python reanalyze_frames.py > reanalyze_frames.out.md
"""
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals")
PIPES = {
    "ours": "b2gate_full",                    # IMU-HOI++ (B2-Gate 135D)
    "3b_best": "frozen_hp/imuhoi_best",       # the manuscript's "IMU-HOI (frozen HP)" row
    "3b_final": "frozen_hp/imuhoi_final",
    "4b_best": "frozen_hp/imuhoi4h_best",     # four-branch variant, not in the manuscript
}
DATASETS = ["omomo", "imhd", "behave", "hodome", "pahoi"]
FPS, W = 30, 60
BINS = [0, 2, 5, 10, 20, 30, 45, 60, 90, 1e9]
rng = np.random.default_rng(0)


def load(pipe, ds):
    p = ROOT / PIPES[pipe] / ds / "frames.npz"
    if not p.is_file():
        return None
    z = np.load(p, allow_pickle=True)
    g = {k.split("/", 1)[1]: z[k] for k in z.files}
    return g


def per_seq(g, key, mask_fn=None):
    """Sequence-level mean of a per-frame array, optionally restricted by mask_fn(t_index, contact) -> bool mask."""
    off = g["offsets"]
    out = np.full(len(off) - 1, np.nan)
    for i in range(len(off) - 1):
        a = g[key][off[i]:off[i + 1]]
        if mask_fn is not None:
            m = mask_fn(np.arange(len(a)), g["gt_contact"][off[i]:off[i + 1]])
            a = a[m]
        if len(a):
            out[i] = float(np.mean(a))
    return out


def boot_ci(d, n=10000):
    d = d[np.isfinite(d)]
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])


def first_contact_mask(before):
    def fn(t, c):
        any_c = c.any(1)
        k = int(np.argmax(any_c)) if any_c.any() else len(t)
        return (t < k) if before else (t >= k)
    return fn


print("# Re-analysis of existing per-frame dumps (project record, not manuscript content)\n")
print("Pipelines: ours = IMU-HOI++ (B2-Gate 135D); 3b_best = manuscript row `IMU-HOI (frozen HP)`; "
      "3b_final = same model, last checkpoint; 4b_best = four-branch variant (not in the manuscript).\n")

for ds in DATASETS:
    G = {p: load(p, ds) for p in PIPES}
    G = {p: g for p, g in G.items() if g is not None}
    if "ours" not in G:
        continue
    n = len(G["ours"]["offsets"]) - 1
    lens = np.diff(G["ours"]["offsets"])
    print(f"\n## {ds}: {n} sequences, {lens.sum()} frames, median length {np.median(lens) / FPS:.1f} s\n")

    # sanity: sequence-mean Obj
    print("| pipeline | Obj seq-mean | median | P75 | P90 | max | share > 50 cm | first 60 frames | frames >= 60 | before 1st contact | from 1st contact |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    S = {}
    for p, g in G.items():
        assert np.array_equal(np.diff(g["offsets"]), lens), (ds, p)
        s = per_seq(g, "obj_err_cm")
        S[p] = s
        warm = per_seq(g, "obj_err_cm", lambda t, c: t < W)
        steady = per_seq(g, "obj_err_cm", lambda t, c: t >= W)
        pre = per_seq(g, "obj_err_cm", first_contact_mask(True))
        post = per_seq(g, "obj_err_cm", first_contact_mask(False))
        print(f"| {p} | {np.nanmean(s):.2f} | {np.nanmedian(s):.2f} | {np.nanpercentile(s, 75):.2f} | {np.nanpercentile(s, 90):.2f} | "
              f"{np.nanmax(s):.1f} | {100 * np.mean(s > 50):.1f}% | {np.nanmean(warm):.2f} | {np.nanmean(steady):.2f} | "
              f"{np.nanmean(pre):.2f} | {np.nanmean(post):.2f} |")
    g = G["ours"]
    tot = lens.sum()
    warm_frames = np.minimum(lens, W).sum()
    pre_frames = 0
    off = g["offsets"]
    for i in range(n):
        c = g["gt_contact"][off[i]:off[i + 1]].any(1)
        pre_frames += int(np.argmax(c)) if c.any() else len(c)
    print(f"\nFrame shares: first 60 frames {100 * warm_frames / tot:.1f}%, before first GT contact {100 * pre_frames / tot:.1f}%.")
    print(f"Sequences shorter than 70 frames: {(lens < 70).sum()}; shorter than or equal to 60: {(lens <= W).sum()}.\n")

    # paired differences (baseline - ours), sequence level
    print("| comparison | mean diff Obj (cm) | 95% paired bootstrap | relative | ours better in |")
    print("|---|---:|---|---:|---:|")
    for p in G:
        if p == "ours":
            continue
        d = S[p] - S["ours"]
        lo, hi = boot_ci(d)
        print(f"| {p} - ours | {np.nanmean(d):+.2f} | [{lo:+.2f}, {hi:+.2f}] | {100 * np.nanmean(d) / np.nanmean(S[p]):.1f}% | "
              f"{100 * np.mean(d > 0):.0f}% of sequences |")
    for seg, fn in (("first 60 frames", lambda t, c: t < W), ("frames >= 60", lambda t, c: t >= W),
                    ("from 1st contact", first_contact_mask(False))):
        for p in G:
            if p == "ours":
                continue
            a, b = per_seq(G[p], "obj_err_cm", fn), per_seq(G["ours"], "obj_err_cm", fn)
            ok = np.isfinite(a) & np.isfinite(b)
            d = a[ok] - b[ok]
            lo, hi = boot_ci(d)
            print(f"| {p} - ours, {seg} | {d.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | {100 * d.mean() / a[ok].mean():.1f}% | {100 * np.mean(d > 0):.0f}% of {ok.sum()} |")

    # error against elapsed time
    print("\nObj (cm) against elapsed time; each cell = mean over sequences of the within-bin mean; n = contributing sequences.\n")
    hdr = "| pipeline | " + " | ".join(f"{a}-{b if b < 1e8 else 'end'} s" for a, b in zip(BINS[:-1], BINS[1:])) + " |"
    print(hdr)
    print("|---|" + "---:|" * (len(BINS) - 1))
    for p, g in G.items():
        cells = []
        for a, b in zip(BINS[:-1], BINS[1:]):
            v = per_seq(g, "obj_err_cm", lambda t, c, a=a, b=b: (t >= a * FPS) & (t < b * FPS))
            k = int(np.isfinite(v).sum())
            cells.append(f"{np.nanmean(v):.1f} (n={k})" if k else "--")
        print(f"| {p} | " + " | ".join(cells) + " |")
    if "root_err_cm" in G["ours"]:
        cells = []
        for a, b in zip(BINS[:-1], BINS[1:]):
            v = per_seq(G["ours"], "root_err_cm", lambda t, c, a=a, b=b: (t >= a * FPS) & (t < b * FPS))
            k = int(np.isfinite(v).sum())
            cells.append(f"{np.nanmean(v):.1f}" if k else "--")
        print("| ours, Root | " + " | ".join(cells) + " |")
