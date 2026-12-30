#!/usr/bin/env python3
"""Verify the 4 synced tp3 VC checkpoints and split remaining tp3 jobs into tp3a (HODome+IMHD) & tp3b (PAHOI)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import torch

# NumPy 2.x (Colab) -> NumPy 1.x (SAGE) checkpoint compatibility
sys.modules.setdefault("numpy._core", np.core)
if hasattr(np.core, "multiarray"):
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
if hasattr(np.core, "numeric"):
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
CAMP = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/colab"

EXPECTED_DONE_VC = [
    "vc_direct_hodome",
    "vc_npnc_hodome",
    "vc_direct_imhd",
    "vc_npnc_imhd",
]


def main() -> int:
    print("=== Verifying 4 synced VC checkpoints ===")
    for exp in EXPECTED_DONE_VC:
        ckpt = CAMP / "runs" / exp / "vc" / "final.pt"
        stage_done = CAMP / "runs" / exp / "vc" / "stage.done"
        state_done = CAMP / "state" / f"{exp}__vc.done"
        assert ckpt.is_file(), f"Missing {ckpt}"
        assert stage_done.is_file(), f"Missing {stage_done}"
        assert state_done.is_file(), f"Missing {state_done}"
        stage_info = json.loads(stage_done.read_text(encoding="utf-8"))
        expected_last_ep = int(stage_info["epochs"]) - 1
        d = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        ep = int(d.get("epoch", -1))
        nkeys = len(d.get("model_state_dict", {}))
        assert ep == expected_last_ep, f"{exp}: epoch {ep} != {expected_last_ep}"
        assert nkeys > 20, f"{exp}: unexpectedly few keys ({nkeys})"
        print(f"  OK {exp}/vc/final.pt: size={ckpt.stat().st_size / 1e6:.2f}MB epoch={ep}/{stage_info['epochs']} keys={nkeys}")

    jobs_all = json.loads((CAMP / "jobs_tp3.json").read_text(encoding="utf-8"))
    tp3a_prefixes = ("vc_direct_hodome__", "vc_npnc_hodome__", "vc_direct_imhd__", "vc_npnc_imhd__")
    tp3b_prefixes = ("vc_direct_pahoi__", "vc_npnc_pahoi__")

    jobs_tp3a = [
        j for j in jobs_all
        if j["id"].startswith(tp3a_prefixes) and not j["id"].endswith("__vc")
    ]
    jobs_tp3b = [
        j for j in jobs_all
        if j["id"].startswith(tp3b_prefixes)
    ]

    assert len(jobs_tp3a) == 12, f"Expected 12 tp3a jobs, got {len(jobs_tp3a)}"
    assert len(jobs_tp3b) == 8, f"Expected 8 tp3b jobs, got {len(jobs_tp3b)}"

    (CAMP / "jobs_tp3a.json").write_text(json.dumps(jobs_tp3a, indent=2), encoding="utf-8")
    (CAMP / "jobs_tp3b.json").write_text(json.dumps(jobs_tp3b, indent=2), encoding="utf-8")

    print(f"Wrote jobs_tp3a.json ({len(jobs_tp3a)} jobs): {[j['id'] for j in jobs_tp3a]}")
    print(f"Wrote jobs_tp3b.json ({len(jobs_tp3b)} jobs): {[j['id'] for j in jobs_tp3b]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
