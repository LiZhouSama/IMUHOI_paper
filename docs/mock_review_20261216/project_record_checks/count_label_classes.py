"""Read-only census of the object-motion / hand-contact GT labels on the five test sets.

For every test sequence: does each GT channel contain both classes?  The paper's per-channel F1 is averaged only
over sequences whose GT channel has both classes (summarize_vc_ablation.frame_stats), so this census tells how
many sequences actually enter L-F1 / R-F1 / M-F1.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
TEST_DIRS = {
    "omomo": ROOT / "process/IMUHOI++cano/processed_split_data_OMOMO_full/test",
    "imhd": ROOT / "process/IMUHOI++cano/processed_split_data_IMHD/test",
    "behave": ROOT / "process/IMUHOI++cano/processed_split_data_BEHAVE/test",
    "hodome": ROOT / "process/IMUHOI++cano/processed_split_data_HODOME/test",
    "pahoi": ROOT / "process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
}
CHANNELS = ("lhand", "rhand", "obj")
LOOKAHEAD = 10
only = sys.argv[1:] or list(TEST_DIRS)
for ds in only:
    files = sorted(TEST_DIRS[ds].glob("*.pt"))
    n = len(files)
    mixed = np.zeros(3, int)
    all_pos = np.zeros(3, int)
    all_neg = np.zeros(3, int)
    pos_frames = np.zeros(3)
    tot = 0
    seq_prev = []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        T = int(d["obj_trans"].shape[0]) - LOOKAHEAD
        g = np.stack([d[f"{c}_contact"].numpy().astype(bool)[:T] for c in CHANNELS], axis=1)
        for c in range(3):
            if g[:, c].all():
                all_pos[c] += 1
            elif not g[:, c].any():
                all_neg[c] += 1
            else:
                mixed[c] += 1
        pos_frames += g.sum(0)
        tot += T
        seq_prev.append(g.mean(0))
    seq_prev = np.array(seq_prev)
    print(f"{ds}: {n} test sequences, {tot} frames")
    for c, name in enumerate(CHANNELS):
        print(f"   {name:5s}: both classes in {mixed[c]:4d} seqs | all-positive {all_pos[c]:4d} | all-negative {all_neg[c]:4d} | "
              f"pooled prevalence {100 * pos_frames[c] / tot:5.1f}% | mean per-seq prevalence {100 * seq_prev[:, c].mean():5.1f}%")
    viol = 0
    print(flush=True)
