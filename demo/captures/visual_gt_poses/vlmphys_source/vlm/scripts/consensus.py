"""Merge GPT / Claude labels, measure agreement and build a consensus per keyframe (full-image pixel coordinates)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

D = Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/vlm')
AGREE_PX = 60.0     # in 1000-px crop coordinates


def load(model, short):
    out = {}
    for p in sorted((D / "labels").glob(f"{model}__{short}__b*.json")):
        out.update(json.loads(p.read_text(encoding="utf-8")))
    return out


def held_hands(state):
    return {"held_right": {"R"}, "held_left": {"L"}, "held_both": {"L", "R"}}.get(state, set())


for take_dir in sorted(p for p in D.iterdir() if p.is_dir() and (p / "meta.json").is_file()):
    meta = json.loads((take_dir / "meta.json").read_text())
    short = meta["seq_name"]
    g, c = load("gpt", short), load("claude", short)
    rows, n_state, n_held, dh, db = [], 0, 0, [], []
    for f, info in sorted(meta["frames"].items(), key=lambda kv: int(kv[0])):
        name = info["file"]
        a, b = g.get(name), c.get(name)
        if a is None or b is None:
            print("missing", short, name, a is None, b is None)
            continue
        same_state = a["state"] == b["state"]
        held_a, held_b = a["state"].startswith("held"), b["state"].startswith("held")
        n_state += same_state
        n_held += held_a == held_b
        cons = dict(frame=int(f), gpt_state=a["state"], claude_state=b["state"],
                    held=None if held_a != held_b else held_a,
                    hands=sorted(held_hands(a["state"]) & held_hands(b["state"])) if held_a and held_b else [],
                    head_on_floor=bool(a.get("head_on_floor")) and bool(b.get("head_on_floor")),
                    rest_place=a.get("rest_place") or b.get("rest_place"))
        s, x0, y0 = info["side"] / 1000.0, info["x0"], info["y0"]
        for key, acc in (("head_xy", dh), ("butt_xy", db)):
            pa, pb = a.get(key), b.get(key)
            if pa and pb:
                d = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
                acc.append(d)
                if d <= AGREE_PX:
                    m = 0.5 * (np.array(pa, float) + np.array(pb, float))
                    cons[key] = [x0 + m[0] * s, y0 + m[1] * s]       # full-resolution undistorted pixels
                    cons[key + "_spread_px"] = d * s
            cons.setdefault(key, None)
        rows.append(cons)
    (take_dir / "consensus.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    dh, db = np.array(dh), np.array(db)
    print(f"{short}: frames {len(rows)} | state agree {n_state}/{len(rows)} | held-vs-rest agree {n_held}/{len(rows)} | "
          f"head dist med {np.median(dh):.0f} px (crop) agree<= {AGREE_PX:.0f}: {(dh <= AGREE_PX).sum()}/{len(dh)} | "
          f"butt dist med {np.median(db):.0f} agree: {(db <= AGREE_PX).sum()}/{len(db)}")
    for r in rows:
        if r["gpt_state"] != r["claude_state"]:
            print(f"   F{r['frame']:05d} gpt={r['gpt_state']:11s} claude={r['claude_state']}")
