#!/usr/bin/env python3
"""Run the paper's final online evaluation with or without the HP v_init remap.

Usage (from the repository root, SAGE env python):
    HPINIT_FIX=0|1 python run_eval_hpinit.py ARGV_JSON OUT_JSON OUT_RECORDS

ARGV_JSON holds the exact argv of the published final evaluation (orchestrator.log line 5).
Only --output_json / --sequence_records_json are redirected; the repository is not modified.

HPINIT_FIX=1 wraps the copy of update_data_inits_from_history that IMUHOIModel's online loop
calls.  The published HP history stores v_pred with 8 vectors in poser order
[Root, LeftFoot, RightFoot, Head | Root, Head | LeftHand, RightHand], whereas
HumanPoseModule.forward indexes v_init with the 6-name table
[Root, LeftFoot, RightFoot, Head, LeftHand, RightHand] (the training layout).  The fix keeps
positions [0, 1, 2, 3, 6, 7], so only the upper-limb SubPoser's initializer changes
(trunk pelvis/head velocity -> wrist velocities).
"""
import json
import os
import runpy
import sys

import torch

REPO = os.getcwd()
sys.path.insert(0, REPO)

FIX = os.environ.get("HPINIT_FIX", "0") == "1"
KEEP = [0, 1, 2, 3, 6, 7]
stats = {"calls": 0, "remapped": 0, "shape_counts": {}, "abs_diff_sum": 0.0, "abs_diff_n": 0}

import model.rnn.imuhoi_model as imuhoi_model  # noqa: E402

_orig = imuhoi_model.update_data_inits_from_history


def _patched(*args, **kwargs):
    out = _orig(*args, **kwargs)
    stats["calls"] += 1
    v = out.get("v_init") if isinstance(out, dict) else None
    if isinstance(v, torch.Tensor):
        key = str(tuple(v.shape[1:]))
        stats["shape_counts"][key] = stats["shape_counts"].get(key, 0) + 1
        if v.dim() == 3 and v.shape[1] == 8:
            # How different are the vectors the upper-limb SubPoser receives (4,5) vs. should receive (6,7)?
            d = (v[:, 4:6] - v[:, 6:8]).norm(dim=-1).mean().item()
            stats["abs_diff_sum"] += d
            stats["abs_diff_n"] += 1
            if FIX:
                out = dict(out)
                out["v_init"] = v[:, KEEP, :]
                stats["remapped"] += 1
    return out


imuhoi_model.update_data_inits_from_history = _patched

argv_json, out_json, out_records = sys.argv[1:4]
argv = json.load(open(argv_json))
script = argv[1]
args = argv[2:]
for flag, value in (("--output_json", out_json), ("--sequence_records_json", out_records)):
    idx = args.index(flag)
    args[idx + 1] = value

sys.argv = [script] + args
print(f"[hpinit] FIX={FIX} script={script}", flush=True)
try:
    runpy.run_path(script, run_name="__main__")
finally:
    mean_diff = stats["abs_diff_sum"] / max(1, stats["abs_diff_n"])
    stats["mean_norm_diff_upper_init_vs_wrists"] = mean_diff
    print("[hpinit] stats " + json.dumps(stats), flush=True)
    with open(out_json + ".hpinit_stats.json", "w") as fh:
        json.dump(stats, fh, indent=1)
