#!/usr/bin/env python3
"""Audit every expected checkpoint & eval artifact in gppaper_maintable_20261204."""
from __future__ import annotations

import glob
import os
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
CAMP = WS / "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
DATASETS = ("omomo", "imhd", "behave", "hodome", "pahoi")
BASELINES = ("dip18", "tip", "transpose", "globalpose")

# Required checkpoints for evaluation/deployment of every trained model
EXPECTED = []
for ds in DATASETS:
    # 1. Stage 1 HP
    EXPECTED.append((f"{ds}/hp/best.pt", f"train/{ds}/hp/human_pose_*_{ds}_hp_gppaper/best.pt"))
    EXPECTED.append((f"{ds}/hp/final.pt", f"train/{ds}/hp/human_pose_*_{ds}_hp_gppaper/final.pt"))
    # 2. IMU-HOI++ Stage 2 VC (v5)
    EXPECTED.append((f"{ds}/vc_ours/best.pt", f"train/{ds}/vc_ours/velocity_contact_v5_*_{ds}_vc_v5_gppaper/best.pt"))
    EXPECTED.append((f"{ds}/vc_ours/final.pt", f"train/{ds}/vc_ours/velocity_contact_v5_*_{ds}_vc_v5_gppaper/final.pt"))
    # 3. IMU-HOI++ Stage 3 + Joint OT (v2)
    EXPECTED.append((f"{ds}/ot_full/best.pt", f"train/{ds}/ot_full/object_trans_v2_*_{ds}_ot_full_gppaper/best.pt"))
    EXPECTED.append((f"{ds}/ot_full/final_joint.pt", f"train/{ds}/ot_full/object_trans_v2_*_{ds}_ot_full_gppaper/final_joint.pt"))
    EXPECTED.append((f"{ds}/ot_full/final_velocity_contact.pt", f"train/{ds}/ot_full/object_trans_v2_*_{ds}_ot_full_gppaper/final_velocity_contact.pt"))
    EXPECTED.append((f"{ds}/ot_full/final_object_trans.pt", f"train/{ds}/ot_full/object_trans_v2_*_{ds}_ot_full_gppaper/final_object_trans.pt"))
    # 4. IMU-HOI Stage 2 VC (imuhoi)
    EXPECTED.append((f"{ds}/vc_imuhoi/best.pt", f"train/{ds}/vc_imuhoi/velocity_contact_IMUHOI_*_{ds}_vc_imuhoi_gppaper/best.pt"))
    EXPECTED.append((f"{ds}/vc_imuhoi/final.pt", f"train/{ds}/vc_imuhoi/velocity_contact_IMUHOI_*_{ds}_vc_imuhoi_gppaper/final.pt"))
    # 5. IMU-HOI Stage 3B + Joint OT (imuhoi)
    EXPECTED.append((f"{ds}/ot_imuhoi3b/best_human_pose.pt", f"train/{ds}/ot_imuhoi3b/object_trans_IMUHOI_vc_IMUHOI_*_{ds}_ot_imuhoi3b_gppaper/best_human_pose.pt"))
    EXPECTED.append((f"{ds}/ot_imuhoi3b/best_object_trans.pt", f"train/{ds}/ot_imuhoi3b/object_trans_IMUHOI_vc_IMUHOI_*_{ds}_ot_imuhoi3b_gppaper/best_object_trans.pt"))
    EXPECTED.append((f"{ds}/ot_imuhoi3b/final_joint.pt", f"train/{ds}/ot_imuhoi3b/object_trans_IMUHOI_vc_IMUHOI_*_{ds}_ot_imuhoi3b_gppaper/final_joint.pt"))
    # 6. Baselines (4 x 5 = 20)
    for m in BASELINES:
        EXPECTED.append((f"{ds}/{m}/selected.pt", f"comparisons/{ds}/{m}/selected.pt"))

ok = 0
missing = []
total_bytes = 0
for label, rel_pat in EXPECTED:
    hits = sorted(glob.glob(str(CAMP / rel_pat)))
    valid = [h for h in hits if os.path.isfile(h) and os.path.getsize(h) > 1024]
    if valid:
        ok += 1
        sz = sum(os.path.getsize(h) for h in valid)
        total_bytes += sz
    else:
        missing.append((label, rel_pat))

print(f"CHECKPOINT AUDIT: {ok}/{len(EXPECTED)} verified ({total_bytes / (1024**3):.2f} GiB across matched files)")
if missing:
    print("MISSING:")
    for lbl, pat in missing:
        print(f"  - {lbl}: {pat}")
else:
    print("ALL EXPECTED CHECKPOINTS PRESENT AND NON-EMPTY!")

# Also list total .pt count and disk usage under CAMP
all_pts = list(CAMP.rglob("*.pt"))
all_pt_bytes = sum(p.stat().st_size for p in all_pts)
print(f"Total .pt files under {CAMP.name}: {len(all_pts)} files, {all_pt_bytes / (1024**3):.2f} GiB")
