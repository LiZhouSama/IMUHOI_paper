#!/usr/bin/env python3
"""Injection events for the B3 state-recovery probe (one spec per dataset).

Each event = (sequence, injection frame t0, random unit direction), stratified
by GT hand contact at t0 (either hand) so both strata get enough events.  The
same events are used for every model (paired design).  Frames come from the
published per-frame GT contact of the paper's full-model run
(paper_newfull_20261113/hoiwin/full/<ds>/frames.npz), so the published length
P and the contact labels are exactly those of the evaluation protocol.

t0 is drawn from [window + margin, P - 1 - min_horizon]: the first `window`
frames are published by the warmup forward, and every event keeps at least
`min_horizon` frames of recovery.

    python scripts/state_recovery_b3/make_events.py --out_dir outputs/IMUHOI++/RNN_cano/state_recovery_b3_20261116/specs
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FRAMES = ROOT / "outputs/IMUHOI++/RNN_cano/paper_newfull_20261113/hoiwin/full/{ds}/frames.npz"
# Events per sequence (contact, free) and cap per stratum: long datasets have
# few sequences, so they host several events each.
PER_SEQ = {"omomo": (1, 1), "pahoi": (2, 2), "behave": (4, 4), "hodome": (4, 4), "imhd": (8, 8)}
VARIANTS = [
    {"name": "d10", "magnitude_m": 0.10, "keys": "state"},
    {"name": "d20", "magnitude_m": 0.20, "keys": "state"},
    {"name": "d40", "magnitude_m": 0.40, "keys": "state"},
    # Mechanism check (v2 FK filter models only): fused position displaced,
    # filtered per-hand FK state left as published.
    {"name": "d20f", "magnitude_m": 0.20, "keys": "fused"},
]


def sample_frames(rng, candidates, count, min_gap):
    chosen = []
    for frame in rng.permutation(candidates):
        if len(chosen) == count:
            break
        if all(abs(int(frame) - c) >= min_gap for c in chosen):
            chosen.append(int(frame))
    return sorted(chosen)


def make_spec(ds, args):
    data = np.load(str(FRAMES).format(ds=ds))
    names, offsets = data[f"{ds}/seq_name"], data[f"{ds}/offsets"]
    contact = data[f"{ds}/gt_contact"].any(axis=-1)
    rng = np.random.default_rng(args.seed + sum(map(ord, ds)))
    k_contact, k_free = PER_SEQ[ds]
    events = {"contact": [], "free": []}
    for name, a, b in zip(names, offsets[:-1], offsets[1:]):
        published = int(b - a)
        lo, hi = args.window + args.margin, published - 1 - args.min_horizon
        if hi < lo:
            continue
        frames = np.arange(lo, hi + 1)
        in_contact = contact[a:b][frames]
        for stratum, mask, count in (("contact", in_contact, k_contact), ("free", ~in_contact, k_free)):
            for t0 in sample_frames(rng, frames[mask], count, args.min_gap):
                events[stratum].append({"seq": str(name), "t0": t0, "stratum": stratum, "published_len": published})
    out = []
    for stratum, items in events.items():
        if len(items) > args.cap:
            keep = np.sort(rng.choice(len(items), size=args.cap, replace=False))
            items = [items[i] for i in keep]
        out.extend(items)
    for index, event in enumerate(out):
        direction = rng.normal(size=3)
        event["id"] = index
        event["dir"] = (direction / np.linalg.norm(direction)).round(6).tolist()
    return {
        "dataset": ds,
        "horizon": args.horizon,
        "pre": args.pre,
        "span": 1,
        "window": args.window,
        "margin": args.margin,
        "min_horizon": args.min_horizon,
        "seed": args.seed,
        "source_frames": str(FRAMES).format(ds=ds),
        "variants": VARIANTS,
        "events": out,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(PER_SEQ))
    ap.add_argument("--horizon", type=int, default=300, help="published frames kept after t0 (10 s)")
    ap.add_argument("--pre", type=int, default=10, help="frames kept before t0 (sanity: must equal baseline)")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--margin", type=int, default=10)
    ap.add_argument("--min_horizon", type=int, default=30)
    ap.add_argument("--min_gap", type=int, default=30, help="min frames between events of one sequence")
    ap.add_argument("--cap", type=int, default=300, help="max events per stratum per dataset")
    ap.add_argument("--seed", type=int, default=20261116)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        spec = make_spec(ds, args)
        counts = {s: sum(e["stratum"] == s for e in spec["events"]) for s in ("contact", "free")}
        seqs = len({e["seq"] for e in spec["events"]})
        (out_dir / f"{ds}.json").write_text(json.dumps(spec, indent=1) + "\n")
        print(f"{ds}: {counts} over {seqs} sequences")


if __name__ == "__main__":
    main()
