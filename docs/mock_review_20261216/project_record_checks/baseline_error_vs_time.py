"""Error versus elapsed time for the IMU-HOI baseline rows and IMU-HOI++ (existing dumps only).

Question: is the frozen-HP IMU-HOI number on the BEHAVE main split (86.75 cm Obj) a
stable property of the conference tracker on full-length sequences, or of one training run?

Inputs (per-frame dumps written by the 2026-12-14 evaluations, nothing is re-run):
  outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals/<pipeline>/<dataset>/frames.npz
  outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/behave_xsub_*/.../frames.npz

Output: for each pipeline, pooled-frame object error (all frames) and hand-relative error
(GT-contact frames, per hand) in bins of time since the start of the sequence, plus the
per-sequence distribution of the object error.
"""
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214")
BINS = [(0, 5), (5, 10), (10, 20), (20, 40), (40, float("inf"))]
FPS = 30.0

MAIN = {
    "IMU-HOI 3-branch, best (paper row)": "local_evals/frozen_hp/imuhoi_best/{ds}/frames.npz",
    "IMU-HOI 3-branch, final": "local_evals/frozen_hp/imuhoi_final/{ds}/frames.npz",
    "IMU-HOI 4-branch, best": "local_evals/frozen_hp/imuhoi4h_best/{ds}/frames.npz",
    "IMU-HOI++ full": "local_evals/b2gate_full/{ds}/frames.npz",
}
XSUB = {
    "IMU-HOI 3-branch, final": "colab/runs/behave_xsub_imuhoi_frozen/eval/frames.npz",
    "IMU-HOI++ full": "colab/runs/behave_xsub_imuhoipp_se2/b2gate_eval/frames.npz",
}


def profile(path, label):
    if not path.exists():
        print(f"  {label:36s} (no dump)")
        return
    z = np.load(path, allow_pickle=True)
    ds = [k.split("/")[0] for k in z.files if k.endswith("/offsets")][0]
    off = z[f"{ds}/offsets"]
    obj = z[f"{ds}/obj_err_cm"]
    hoi = z[f"{ds}/hoi_rel_err_cm"]
    contact = z[f"{ds}/gt_contact"].astype(bool)
    t = np.concatenate([np.arange(b - a) / FPS for a, b in zip(off[:-1], off[1:])])
    cells = []
    for lo, hi in BINS:
        m = (t >= lo) & (t < hi)
        h = hoi[m][contact[m]]
        cells.append(f"{obj[m].mean():6.1f}/{(h.mean() if h.size else float('nan')):5.1f}")
    seq = z[f"{ds}/obj_err_seq_cm"]
    length = np.diff(off) / FPS
    any_contact = contact.any(1)
    never = sum(1 for a, b in zip(off[:-1], off[1:]) if not any_contact[a:b].any())
    print(f"  {label:36s} " + "  ".join(cells)
          + f" | seq mean {seq.mean():6.2f} median {np.median(seq):6.2f} max {seq.max():6.1f}"
          + f" >100cm {int((seq > 100).sum())}/{len(seq)}"
          + f" | median length {np.median(length):.0f} s, contact frames {100 * any_contact.mean():.0f}%,"
          + f" sequences without contact {never}")


def main():
    head = "  ".join(f"[{int(lo)}-{'inf' if hi == float('inf') else int(hi)} s]" for lo, hi in BINS)
    print("cells: Obj on all frames / HOI on GT-contact frames, cm; bins = time since sequence start:", head)
    for ds in ("behave", "hodome", "imhd"):
        print(f"== {ds}, main split")
        for label, rel in MAIN.items():
            profile(ROOT / rel.format(ds=ds), label)
    print("== behave, unseen-subject split (Sub07 + Sub08)")
    for label, rel in XSUB.items():
        profile(ROOT / rel, label)


if __name__ == "__main__":
    main()
