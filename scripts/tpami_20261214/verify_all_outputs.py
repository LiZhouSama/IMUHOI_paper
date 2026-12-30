#!/usr/bin/env python3
"""Verify 100% completeness and numerical integrity (zero missing / zero NaN) across all TPAMI 2026-12-14 experiments."""
from __future__ import annotations

import json
import math
from pathlib import Path

BASE = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214")
DS5 = ("omomo", "imhd", "behave", "hodome", "pahoi")

checks = [
    *[BASE / f"local_evals/frozen_hp/imuhoi_{t}/{ds}/eval.json" for t in ("best", "final") for ds in DS5],
    *[BASE / f"local_evals/frozen_hp/imuhoi4h_{t}/{ds}/eval.json" for t in ("best", "final") for ds in ("omomo", "behave", "hodome")],
    *[BASE / f"colab/runs/imuhoi4h_frozen_{ds}/eval_{t}/eval.json" for t in ("best", "final") for ds in ("imhd", "pahoi")],
    *[BASE / f"local_evals/frozen_hp/ourvc_imuhoiot_{t}/{ds}/eval.json" for t in ("best", "final") for ds in ("imhd", "behave", "hodome")],
    *[BASE / f"local_evals/b2gate_full/{ds}/eval.json" for ds in DS5],
    *[BASE / f"local_evals/b2gate_t5/{v}/{ds}/eval.json" for v in ("wo_fusion", "wo_state") for ds in DS5],
    *[BASE / f"colab/runs/omomo_iso_imuhoi_frozen/eval_{s}/eval.json" for s in ("unseen_sub", "unseen_obj", "unseen_both", "all")],
    *[BASE / f"colab/runs/omomo_iso_imuhoipp_se2/b2gate_eval_{s}/eval.json" for s in ("unseen_sub", "unseen_obj", "unseen_both", "all")],
    BASE / "colab/runs/behave_xsub_imuhoi_frozen/eval/eval.json",
    BASE / "colab/runs/behave_xsub_imuhoipp_se2/b2gate_eval/eval.json",
    *[BASE / f"colab/runs/vc_{v}_{ds}/b2gate_eval/eval.json" for ds in DS5 for v in ("direct", "npnc")],
    BASE / "colab/runs/vc_nopose_behave/b2gate_eval/eval.json",
    *[BASE / f"colab/runs/vc_{v}_{ds}/eval/eval.json" for ds in DS5 for v in ("direct", "npnc")],
    BASE / "colab/runs/vc_nopose_behave/eval/eval.json",
]

missing = [str(p) for p in checks if not p.is_file()]
nan_hits = []
for p in checks:
    if not p.is_file():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    for ds, r in d.get("results", {}).items():
        for k in ("obj_trans_err_fusion_refine", "obj_trans_err_fusion", "hoi_err_fusion", "root_trans_err", "mpjpe"):
            v = r.get(k)
            if v is not None and (not isinstance(v, (int, float)) or not math.isfinite(v)):
                nan_hits.append((str(p), ds, k, v))

print(f"VERIFIED {len(checks)} eval.json files: missing={len(missing)}, nan_hits={len(nan_hits)}")
if missing:
    print("MISSING:", missing)
if nan_hits:
    print("NANS:", nan_hits)
assert not missing and not nan_hits, "Integrity check failed!"
print("ALL CHECKS PASSED 100%!")
