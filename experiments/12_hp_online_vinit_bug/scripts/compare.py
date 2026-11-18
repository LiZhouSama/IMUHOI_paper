#!/usr/bin/env python3
"""Compare base vs. fixed HP v_init evaluations (aggregate + paired per-sequence bootstrap).

Usage: python compare.py DIR DATASET PUBLISHED_JSON
"""
import json
import math
import random
import sys
from pathlib import Path

d, ds, published = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
base = json.load(open(d / f"{ds}_base.json"))["results"][ds]
fix = json.load(open(d / f"{ds}_fix.json"))["results"][ds]
pub = json.load(open(published))["results"][ds]

keys = ["obj_trans_err_fusion", "obj_trans_err_fusion_raw", "hoi_err_fusion", "obj_jitter", "mpjpe", "mpjre_angle",
        "jitter", "root_trans_err", "stage1_root_trans_err", "contact_f1_lhand", "contact_f1_rhand",
        "obj_trans_err_bimanual", "hoi_err_bimanual", "obj_trans_err_single_hand", "hoi_err_single_hand"]
print(f"== {ds}: aggregate (published | rerun base | rerun fix | fix - base)")
for k in keys:
    p, b, f = pub.get(k), base.get(k), fix.get(k)
    if b is None:
        continue
    print(f"{k:28s} {p:10.4f} {b:10.4f} {f:10.4f} {f - b:+9.4f}")

# Per-joint rotation error (local joints 1..21), upper SubPoser outputs: collars 13/14, shoulders 16/17.
pj_b, pj_f = base.get("per_joint_rot"), fix.get("per_joint_rot")
if isinstance(pj_b, dict) and isinstance(pj_f, dict):
    for metric in ("geodesic_deg", "mpjre_axis"):
        vb, vf = pj_b.get(metric), pj_f.get(metric)
        if isinstance(vb, dict):
            vb, vf = list(vb.values()), list(vf.values())
        if not vb:
            continue
        names = {13: "L_collar", 14: "R_collar", 16: "L_shoulder", 17: "R_shoulder", 18: "L_elbow", 19: "R_elbow",
                 20: "L_wrist", 21: "R_wrist"}
        print(f"per-joint {metric} (base -> fix):",
              ", ".join(f"{names[j]} {vb[j - 1]:.3f}->{vf[j - 1]:.3f}" for j in (13, 14, 16, 17, 18, 19)
                        if j - 1 < len(vb)))

# Paired per-sequence differences.
rb = json.load(open(d / f"{ds}_base_records.json"))["datasets"][ds]
rf = json.load(open(d / f"{ds}_fix_records.json"))["datasets"][ds]
fb = {r["seq_path"]: r for r in rb}
pairs = [(fb[r["seq_path"]], r) for r in rf if r["seq_path"] in fb]
print(f"paired sequences: {len(pairs)}")


def get(r, path):
    v = r
    for p in path:
        v = v.get(p) if isinstance(v, dict) else None
    return v


rng = random.Random(0)
for name, path in (("obj_err_published", ("obj_trans_err_fusion_published_cm",)),
                   ("obj_err_raw", ("obj_trans_err_fusion_raw_cm",)),
                   ("hoi_err", ("hoi_err_fusion_cm",)),
                   ("mpjpe", ("human_error_cm", "mpjpe")),
                   ("hand_err_refined", ("human_error_cm", "refined_hand")),
                   ("hand_err_stage1", ("human_error_cm", "stage1_hand")),
                   ("root_err", ("human_error_cm", "root_trans")),
                   ("obj_jitter", ("obj_jitter",))):
    diffs = []
    for a, b in pairs:
        x, y = get(a, path), get(b, path)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not (math.isnan(x) or math.isnan(y)):
            diffs.append(y - x)
    if not diffs:
        continue
    n = len(diffs)
    mean = sum(diffs) / n
    boots = []
    for _ in range(2000):
        s = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(s) / n)
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
    nz = sum(1 for x in diffs if abs(x) > 1e-6)
    worst = max(diffs, key=abs)
    print(f"{name:18s} mean diff {mean:+.4f} cm  95% CI [{lo:+.4f}, {hi:+.4f}]  "
          f"changed {nz}/{n}  max |diff| {worst:+.3f}")
