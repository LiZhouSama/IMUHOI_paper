import json, os
here = os.path.dirname(os.path.abspath(__file__)); names = sorted(os.listdir(os.path.join(here, "images")))
lab = json.load(open(os.path.join(here, "labels.json"))); bad = []
states = {"held_right", "held_left", "held_both", "resting", "not_visible"}
for n in names:
    e = lab.get(n)
    if e is None: bad.append(n + ": missing"); continue
    if e.get("state") not in states: bad.append(n + ": bad state")
    if not isinstance(e.get("head_on_floor"), bool): bad.append(n + ": head_on_floor must be true/false")
    for k in ("head_xy", "butt_xy"):
        v = e.get(k)
        if v is not None and not (isinstance(v, list) and len(v) == 2 and all(isinstance(c, (int, float)) and -200 <= c <= 1200 for c in v)): bad.append(n + ": bad " + k)
bad += [n + ": unknown file" for n in lab if n not in names]
print("OK, %d images" % len(names) if not bad else "\n".join(bad))
