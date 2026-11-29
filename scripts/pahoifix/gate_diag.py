#!/usr/bin/env python3
"""Gate diagnostics of three-branch IMU-HOI OT runs on PAHOI (PAHOI fix campaign, 2026-11-20).

For every run, two exports of the same checkpoints are read:
  * the B3 state-injection NPZ: its unperturbed ``baseline`` rows carry, per published frame, the gate weights
    (left FK, right FK, IMU) and every branch candidate;
  * the main-eval ``frames.npz``: per-frame object error, used for the contact-onset-aligned error profile.

    python scripts/pahoifix/gate_diag.py --run NAME B3_NPZ FRAMES_NPZ [--run ...] [--common]

``--common`` restricts the gate statistics to the sequences that have a baseline row in every given B3 NPZ.
"""
import argparse

import numpy as np

ONSET_K = (0, 15, 30, 60, 90, 150)


def baseline_frames(path, keep=None):
    z = np.load(path, allow_pickle=True)
    off, kind, seq = z["rows/offsets"], z["rows/kind"], z["rows/seq"]
    rows = [i for i in np.flatnonzero(kind == "baseline") if keep is None or seq[i] in keep]
    sel = np.concatenate([np.arange(off[i], off[i + 1]) for i in rows])
    return {k[len("series/"):]: z[k][sel] for k in z.files if k.startswith("series/")}, len(rows)


def baseline_seqs(path):
    z = np.load(path, allow_pickle=True)
    return set(z["rows/seq"][z["rows/kind"] == "baseline"])


def gate_stats(series):
    contact = series["gt_contact"].any(1)
    gt = series["x_gt_obj"]
    err = lambda key: np.linalg.norm(series[key] - gt, axis=1) * 100.0  # noqa: E731
    out = {}
    for label, mask in (("contact", contact), ("free", ~contact)):
        w = series["x_gate_w"][mask]
        out[label] = dict(
            frames=int(mask.sum()), gate=w.mean(0), imu_dominant=float(np.mean(w[:, 2] > 0.5)),
            err_published=float(err("x_published")[mask].mean()), err_l=float(err("x_cand_l")[mask].mean()),
            err_r=float(err("x_cand_r")[mask].mean()), err_imu=float(err("x_cand_imu")[mask].mean()))
    out["pred_contact_in_gt_contact"] = series["x_pred_contact"][contact].mean(0)
    return out


def onset_profile(path, min_len=30):
    z = np.load(path)
    off, contact, err = z["pahoi/offsets"], z["pahoi/gt_contact"].any(1), z["pahoi/obj_err_cm"]
    prof, growth = [], []
    for a, b in zip(off[:-1], off[1:]):
        c, e = contact[a:b], err[a:b]
        edges = np.flatnonzero(np.diff(np.r_[0, c.astype(int), 0]))
        for s, t in zip(edges[::2], edges[1::2]):
            if t - s < min_len:
                continue
            prof.append([e[s + k] if s + k < t else np.nan for k in ONSET_K])
            growth.append(e[t - 1] - e[s])
    growth = np.asarray(growth)
    return dict(segments=len(prof), profile=np.nanmean(np.asarray(prof), 0), grow20=float(np.mean(growth > 20)),
                median_growth=float(np.median(growth)), obj_mean=float(err.mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=3, action="append", metavar=("NAME", "B3_NPZ", "FRAMES_NPZ"), required=True)
    ap.add_argument("--common", action="store_true")
    args = ap.parse_args()
    keep = set.intersection(*(baseline_seqs(r[1]) for r in args.run)) if args.common else None
    for name, b3, frames in args.run:
        series, nrows = baseline_frames(b3, keep)
        g = gate_stats(series)
        o = onset_profile(frames)
        print(f"== {name}: {nrows} baseline rows")
        for label in ("contact", "free"):
            s = g[label]
            print(f"   {label:7s} gate L/R/IMU {np.round(s['gate'], 3)}  IMU>0.5 {s['imu_dominant'] * 100:5.1f}%  "
                  f"err published {s['err_published']:5.1f} | candL {s['err_l']:5.1f} candR {s['err_r']:5.1f} "
                  f"candIMU {s['err_imu']:5.1f}")
        print(f"   VC contact prob (L, R, obj) in GT contact: {np.round(g['pred_contact_in_gt_contact'], 3)}")
        print(f"   main eval: frame-mean obj {o['obj_mean']:5.2f} cm; onset-aligned obj error "
              + " ".join(f"k{k}:{v:5.1f}" for k, v in zip(ONSET_K, o["profile"]))
              + f"; segments growing > 20 cm {o['grow20'] * 100:4.1f}% (n={o['segments']}), "
                f"median growth {o['median_growth']:+5.1f}")


if __name__ == "__main__":
    main()
