#!/usr/bin/env python3
"""Read-only audit of all source configs, data splits, and Campaign 21 checkpoints."""
import glob
import json
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
SPECS = WS / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs"
C21 = WS / "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"

print("=== 1. Module A Exact Configs & Checkpoint Rules ===")
for pat in ("main__ourvc_imuhoiot__*", "main__imuhoivc__*", "abl__wo_fusion__*", "abl__wo_state__*"):
    for p in sorted(SPECS.glob(pat)):
        d = json.loads(p.read_text())
        argv = d["argv"]
        cfg = argv[argv.index("--config") + 1].replace(str(WS) + "/", "")
        hp = Path(argv[argv.index("--hp_ckpt") + 1]).name
        vc = Path(argv[argv.index("--vc_ckpt") + 1]).name
        ot = Path(argv[argv.index("--ot_ckpt") + 1]).name
        exists = Path(argv[argv.index("--config") + 1]).is_file()
        print(f"  {d['id']:28s} | exists={exists} | ckpts=({hp}, {vc}, {ot}) | cfg={cfg}")

print("\n=== 2. Unsegmented & Segmented Data Counts ===")
paths = {
    "omomo_split_train": WS / "process/IMUHOI++cano/processed_split_data_OMOMO_full/train",
    "omomo_split_test": WS / "process/IMUHOI++cano/processed_split_data_OMOMO_full/test",
    "imhd_seg_train": IMHDFIX / "process/IMUHOI++cano/processed_seg_data_IMHD_full/train",
    "imhd_split_train": IMHDFIX / "process/IMUHOI++cano/processed_split_data_IMHD/train",
    "imhd_split_test": IMHDFIX / "process/IMUHOI++cano/processed_split_data_IMHD/test",
    "behave_seg_train": WS / "process/IMUHOI++cano/processed_seg_data_BEHAVE_full/train",
    "behave_split_train": WS / "process/IMUHOI++cano/processed_split_data_BEHAVE/train",
    "behave_split_test": WS / "process/IMUHOI++cano/processed_split_data_BEHAVE/test",
    "hodome_seg_train": WS / "process/IMUHOI++cano/processed_seg_data_HODOME_full/train",
    "hodome_split_train": WS / "process/IMUHOI++cano/processed_split_data_HODOME/train",
    "hodome_split_test": WS / "process/IMUHOI++cano/processed_split_data_HODOME/test",
    "pahoi_split_train": WS / "process/IMUHOI++cano/processed_split_data_PAHOI_full/train",
    "pahoi_split_test": WS / "process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
}
for k, p in paths.items():
    pts = list(p.glob("*.pt")) if p.is_dir() else []
    print(f"  {k:22s}: {len(pts):5d} .pt files  ({p})")

print("\n=== 3. Campaign 21 Prerequisite Checkpoints ===")
for ds in ("omomo", "imhd", "behave", "hodome", "pahoi"):
    hp = sorted((C21 / "train" / ds / "hp").glob("human_pose_*/best.pt"))
    vco = sorted((C21 / "train" / ds / "vc_ours").glob("velocity_contact_v5_*/best.pt"))
    vci = sorted((C21 / "train" / ds / "vc_imuhoi").glob("velocity_contact_IMUHOI_*/best.pt"))
    comps = [m for m in ("dip18", "tip", "transpose", "globalpose") if (C21 / "comparisons" / ds / m / "selected.pt").is_file()]
    print(f"  {ds:8s}: hp={len(hp)} vc_ours={len(vco)} vc_imuhoi={len(vci)} comparisons={comps}")
