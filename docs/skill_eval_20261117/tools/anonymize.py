#!/usr/bin/env python3
"""Copy eval/out/*.tex to eval/judge/drafts/D<k>.tex under a random permutation.

The mapping is written to eval/mapping/mapping.json, outside the judges' folder.
Also writes two reading orders (one per judge) to eval/judge/orders.json.
"""
import json
import random
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])  # .../scratchpad/eval
src = sorted((root / "out").glob("*.tex"))
rng = random.Random(20261117)
names = [p.stem for p in src]
perm = list(range(len(names)))
rng.shuffle(perm)
dst_dir = root / "judge" / "drafts"
dst_dir.mkdir(parents=True, exist_ok=True)
mapping = {}
for k, i in enumerate(perm, start=1):
    shutil.copy(src[i], dst_dir / f"D{k}.tex")
    mapping[f"D{k}"] = names[i]
(root / "mapping").mkdir(exist_ok=True)
(root / "mapping" / "mapping.json").write_text(json.dumps(mapping, indent=1))
ids = sorted(mapping, key=lambda s: int(s[1:]))
order_a = ids[:]
order_b = ids[:]
rng.shuffle(order_b)
(root / "judge" / "orders.json").write_text(json.dumps({"judge_A": order_a, "judge_B": order_b}))
print("drafts:", len(ids), "order_A:", order_a, "order_B:", order_b)
