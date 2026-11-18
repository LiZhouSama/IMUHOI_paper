#!/usr/bin/env python3
"""Unblind the judges' JSON and aggregate scores and ranks per condition."""
import json
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])  # .../scratchpad/eval
mapping = json.loads((root / "mapping" / "mapping.json").read_text())
judges = {}
for name in ("A", "B"):
    p = root / "judge" / f"judge_{name}.json"
    if p.exists():
        judges[name] = json.loads(p.read_text())

dims = ["fidelity", "completeness", "voice", "organization", "notation", "calibration", "prose"]
per_draft = defaultdict(dict)
for jn, j in judges.items():
    ranking = j["ranking"]
    for did, d in j["drafts"].items():
        name = mapping[did]
        per_draft[name][jn] = {
            "overall": d["overall"],
            "rank": ranking.index(did) + 1,
            "n_fid_err": len(d.get("fidelity_errors", [])),
            "n_omit": len(d.get("omissions", [])),
            **{k: d["scores"][k] for k in dims},
        }

print("draft     " + "  ".join(f"{jn}:ovr rank fid# om#" for jn in judges))
for name in sorted(per_draft):
    cells = []
    for jn in judges:
        r = per_draft[name][jn]
        cells.append(f"{r['overall']:>5} {r['rank']:>4} {r['n_fid_err']:>4} {r['n_omit']:>3}")
    print(f"{name:<9} " + "   ".join(cells))

print("\nper condition (mean over 2 drafts x judges):")
cond = defaultdict(list)
for name, js in per_draft.items():
    for jn, r in js.items():
        cond[name.split("_")[0]].append(r)
header = ["cond", "overall", "rank"] + dims + ["fid_err", "omit"]
print("\t".join(header))
for c in ["none", "aw", "mw", "both"]:
    rs = cond[c]
    if not rs:
        continue
    mean = lambda k: sum(r[k] for r in rs) / len(rs)
    vals = [mean("overall"), mean("rank")] + [mean(k) for k in dims] + [mean("n_fid_err"), mean("n_omit")]
    print(c + "\t" + "\t".join(f"{v:.2f}" for v in vals))

for jn, j in judges.items():
    print(f"\njudge {jn} ranking:", [f"{d}={mapping[d]}" for d in j["ranking"]])
