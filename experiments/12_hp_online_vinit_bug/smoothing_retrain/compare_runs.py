#!/usr/bin/env python3
"""Compare two evaluations of the same dataset: aggregate metrics and paired per-sequence bootstrap.

Usage: python compare_runs.py DATASET A_JSON B_JSON [LABEL_A LABEL_B]
Each *_JSON needs its sibling *_records.json (same stem + '_records').  Differences are B - A.
"""
import json
import math
import random
import sys
from pathlib import Path


def records_of(path):
    p = Path(path)
    return json.load(open(p.with_name(p.stem + "_records.json")))["datasets"]


ds, a_path, b_path = sys.argv[1:4]
la, lb = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else ("A", "B")
a = json.load(open(a_path))["results"][ds]
b = json.load(open(b_path))["results"][ds]
keys = ["obj_trans_err_fusion", "hoi_err_fusion", "obj_jitter", "mpjpe", "mpjre_angle", "jitter", "root_trans_err",
        "contact_f1_lhand", "contact_f1_rhand", "contact_f1_obj", "obj_trans_err_bimanual", "hoi_err_bimanual"]
print(f"== {ds}: {la} | {lb} | {lb} - {la}")
for k in keys:
    if k in a and k in b:
        print(f"{k:24s} {a[k]:9.4f} {b[k]:9.4f} {b[k] - a[k]:+9.4f}")

ra, rb = records_of(a_path)[ds], records_of(b_path)[ds]
ia = {r["seq_path"].split("/")[-1]: r for r in ra}
pairs = [(ia[k], r) for r in rb if (k := r["seq_path"].split("/")[-1]) in ia]
print(f"paired sequences: {len(pairs)}")
rng = random.Random(0)
for name, path in (("obj_err", ("obj_trans_err_fusion_published_cm",)), ("hoi_err", ("hoi_err_fusion_cm",)),
                   ("mpjpe", ("human_error_cm", "mpjpe")), ("obj_jitter", ("obj_jitter",))):
    diffs = []
    for x, y in pairs:
        u, v = x, y
        for p in path:
            u = u.get(p) if isinstance(u, dict) else None
            v = v.get(p) if isinstance(v, dict) else None
        if isinstance(u, (int, float)) and isinstance(v, (int, float)) and not (math.isnan(u) or math.isnan(v)):
            diffs.append(v - u)
    n = len(diffs)
    if not n:
        continue
    mean = sum(diffs) / n
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
    print(f"{name:12s} paired mean {mean:+.4f}  95% CI [{boots[50]:+.4f}, {boots[1949]:+.4f}]  n={n}")
