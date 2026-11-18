#!/usr/bin/env python
"""Per-frame OT-internals comparison of several runs on one dataset (IMUHOI_FRAME_EXTRA dumps).

    python scripts/ot_combo/analyze_frames.py <ds> full_best v2c_2fk_s42_best ...
        names are directories under ot_combo_20261110/local_diag/<ds>/ (see eval_extra.py dump);
        a path to a frames.npz is accepted too. The first run is the reference for the deltas.

Table 1: object-error contribution of each GT contact category to the sequence-mean object error
         (contributions add up to the headline number; frames per category are identical across
         runs because they come from GT).
Table 2: contact frames. 'cand' is the own-hand FK candidate's HOI error (relative to the hand the
         OT used), 'pub' the published object's HOI error, w the mean fusion weights
         [left, right, IMU, static] (static is 0 for 3-way learned gates).
Frame-pooled means in table 2, sequence-weighted contributions in table 1.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DIAG = ROOT / "outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local_diag"
CATS = ("none_static", "none_moving", "single", "both")


def load(ds: str, name: str) -> dict:
    path = Path(name)
    if not path.is_file():
        path = DIAG / ds / name / "frames.npz"
    z = np.load(path)
    prefix = ds + "/"
    return {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}


def categories(z: dict) -> dict:
    contact = z["gt_contact"].astype(bool)
    left, right = contact[:, 0], contact[:, 1]
    moving = z["x_gt_obj_contact"][:, 0] > 0.5
    return {"none_static": ~left & ~right & ~moving, "none_moving": ~left & ~right & moving,
            "single": left ^ right, "both": left & right,
            "L_only": left & ~right, "R_only": right & ~left}


def contributions(z: dict) -> tuple[dict, dict, float]:
    off = z["offsets"]
    err = np.linalg.norm(z["x_published"] - z["x_gt_obj"], axis=-1) * 100
    cats = categories(z)
    n = len(off) - 1
    contrib = {k: 0.0 for k in CATS}
    frac = {k: 0.0 for k in CATS}
    for a, b in zip(off[:-1], off[1:]):
        for k in CATS:
            m = cats[k][a:b]
            contrib[k] += err[a:b][m].sum() / (b - a) / n
            frac[k] += m.mean() / n
    return contrib, frac, sum(contrib.values())


def contact_stats(z: dict) -> dict:
    cats = categories(z)
    gt_obj = z["x_gt_obj"]
    gt_hand = z["x_gt_hand"].reshape(-1, 2, 3)
    pred_hand = z["x_pred_hand"].reshape(-1, 2, 3)
    ot_hand = z["x_stage1_hand"].reshape(-1, 2, 3)
    rel_gt = gt_obj[:, None] - gt_hand
    hoi_pub = np.linalg.norm((z["x_published"][:, None] - pred_hand) - rel_gt, axis=-1) * 100
    cand = np.stack([z["x_cand_l"], z["x_cand_r"]], 1)
    hoi_cand = np.linalg.norm((cand - ot_hand) - rel_gt, axis=-1) * 100
    weights = z["x_gate_w"]
    out = {}
    for name, hands in (("L_only", [0]), ("R_only", [1]), ("both", [0, 1])):
        m = cats[name]
        out[name] = dict(frac=100 * m.mean(),
                         cand=np.mean([hoi_cand[m, h].mean() for h in hands]),
                         pub=np.mean([hoi_pub[m, h].mean() for h in hands]),
                         w=np.nanmean(weights[m], 0))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    data = [load(args.dataset, r) for r in args.runs]
    labels = [Path(r).parent.name if r.endswith(".npz") else r for r in args.runs]

    print(f"## {args.dataset.upper()}: object-error contribution by GT contact category (cm)\n")
    ref_c, frac, ref_total = contributions(data[0])
    print("| run | " + " | ".join(f"{k} ({100 * frac[k]:.0f}%)" for k in CATS) + " | total |")
    print("|---|" + "---:|" * (len(CATS) + 1))
    for label, z in zip(labels, data):
        c, _, total = contributions(z)
        if z is data[0]:
            cells = [f"{c[k]:.2f}" for k in CATS] + [f"{total:.2f}"]
        else:
            cells = [f"{c[k]:.2f} ({c[k] - ref_c[k]:+.2f})" for k in CATS] + [f"{total:.2f} ({total - ref_total:+.2f})"]
        print(f"| {label} | " + " | ".join(cells) + " |")

    print(f"\n## {args.dataset.upper()}: contact frames, HOI (cm) and fusion weights [L, R, IMU, static]\n")
    print("| run | frames | cand HOI | published HOI | weights |")
    print("|---|---|---:|---:|---|")
    for label, z in zip(labels, data):
        stats = contact_stats(z)
        for name, s in stats.items():
            w = " ".join(f"{x:.2f}" for x in s["w"])
            print(f"| {label} | {name} ({s['frac']:.0f}%) | {s['cand']:.2f} | {s['pub']:.2f} | [{w}] |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
