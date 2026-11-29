#!/usr/bin/env python3
"""Load the B4 interaction partition and join it with per-frame evaluation errors.

The partition (``make_interaction_partition.py``) labels every frame of the .pt test files. An online
evaluation run with ``--frame_errors_npz`` stores per-frame errors for frames [0, T - 10) of the same
files; its ``seq_name`` field is the .pt file stem. ``join`` aligns the two by stem and truncates the
partition to the scored frames, so frame i of both refers to frame i of the .pt file.

Aggregation (``stratum_errors``) follows the paper metrics restricted to a frame mask:
  obj  = |published object position - GT| on the selected frames
  HOI  = palm-relative object error on the selected frames, one observation per GT-contacting hand
         (``compute_hoi_error_at_gt_contact``); undefined on frames without GT hand contact
  pooled: every frame / observation weighs the same; per_sequence: mean of per-sequence means (the
  paper's aggregation for whole sequences), over sequences that have >= min_frames selected frames.

    python scripts/b4_modes/partition_io.py --check   # alignment + paper-number reproduction
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PARTITION_DIR = ROOT / "experiments/13_interaction_mode_strata/partition"
PER_FRAME_KEYS = ("ftype", "mode", "submode", "support", "phase", "fast_rot", "walking", "seg", "palm_dist_m",
                  "published")
HAND_FTYPES = ("left", "right", "both")

# Post HP-fix main-table runs with per-frame errors (paper_hpfix_20261118); OMOMO "full" came from the drift job.
HPFIX_RUNS = ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs"
FRAME_NPZ = {
    "full": {ds: HPFIX_RUNS / ("drift/full/omomo" if ds == "omomo" else f"main/full/{ds}") / "frames.npz"
             for ds in ("omomo", "imhd", "behave", "hodome", "pahoi")},
    "imuhoi": {ds: HPFIX_RUNS / f"main/imuhoi/{ds}/frames.npz" for ds in ("omomo", "imhd", "behave", "hodome", "pahoi")},
    "imuhoivc": {ds: HPFIX_RUNS / f"main/imuhoivc/{ds}/frames.npz" for ds in ("omomo", "imhd", "behave", "hodome", "pahoi")},
    "ourvc_imuhoiot": {ds: HPFIX_RUNS / f"main/ourvc_imuhoiot/{ds}/frames.npz"
                       for ds in ("omomo", "imhd", "behave", "hodome", "pahoi")},
}


def load_partition(ds: str, partition_dir: Path = PARTITION_DIR) -> dict:
    """{stem: {key: per-frame array over all T frames, plus metadata}} and the code tables."""
    with np.load(partition_dir / f"{ds}.npz", allow_pickle=False) as npz:
        z = {k: npz[k] for k in npz.files}  # decompress every array once
    codes = json.loads(str(z["codes"]))
    off = z["offsets"]
    out = {}
    for i, stem in enumerate(z["stem"]):
        a, b = int(off[i]), int(off[i + 1])
        rec = {k: z[k][a:b] for k in PER_FRAME_KEYS}
        for k in ("seq_name", "obj_name", "action", "weight", "num_frames", "num_published"):
            rec[k] = z[k][i].item()
        out[str(stem)] = rec
    return {"sequences": out, "codes": codes}


def load_frame_errors(path: Path) -> dict:
    """{stem: {obj_err_cm [T'], hoi_rel_err_cm [T',2], gt_contact [T',2], ...}} from an eval frames.npz."""
    with np.load(path, allow_pickle=False) as npz:
        z = {k: npz[k] for k in npz.files}  # decompress every array once
    prefixes = sorted({k.split("/")[0] for k in z if not k.startswith("meta")})
    if len(prefixes) != 1:
        raise ValueError(f"{path}: expected one dataset prefix, got {prefixes}")
    p = prefixes[0] + "/"
    off = z[p + "offsets"]
    keys = [k[len(p):] for k in z if k.startswith(p) and z[k].ndim >= 1 and z[k].shape[0] == off[-1]]
    out = {}
    for i, stem in enumerate(z[p + "seq_name"]):
        a, b = int(off[i]), int(off[i + 1])
        rec = {k: z[p + k][a:b] for k in keys}
        rec["obj_err_seq_cm"] = float(z[p + "obj_err_seq_cm"][i])
        rec["hoi_err_seq_cm"] = float(z[p + "hoi_err_seq_cm"][i])
        out[str(stem)] = rec
    return out


def join(ds: str, frames_npz: Path, partition_dir: Path = PARTITION_DIR) -> dict:
    """Per-sequence errors with the partition truncated to the scored frames; checks the alignment."""
    part = load_partition(ds, partition_dir)
    errs = load_frame_errors(frames_npz)
    codes = part["codes"]
    hand_codes = [codes["ftype"].index(n) for n in HAND_FTYPES]
    left, right, both = hand_codes
    missing = set(part["sequences"]) ^ set(errs)
    if missing:
        raise ValueError(f"{ds}: partition and {frames_npz} cover different sequences ({len(missing)} differ)")
    joined = {}
    for stem, e in errs.items():
        p = part["sequences"][stem]
        n = len(e["obj_err_cm"])
        if n > len(p["ftype"]):
            raise ValueError(f"{ds}/{stem}: {n} scored frames > {len(p['ftype'])} partition frames")
        lab = {k: v[:n] for k, v in p.items() if isinstance(v, np.ndarray) and v.shape[:1] == p["ftype"].shape}
        ft = lab["ftype"]
        gt = e["gt_contact"].astype(bool)
        expect = np.stack([np.isin(ft, (left, both)), np.isin(ft, (right, both))], axis=-1)
        if not np.array_equal(gt, expect):
            raise ValueError(f"{ds}/{stem}: GT contact of the eval run differs from the partition frame types")
        joined[stem] = {**e, **lab, "meta": {k: p[k] for k in ("seq_name", "obj_name", "action", "weight")}}
    return {"sequences": joined, "codes": codes}


def stratum_errors(joined: dict, mask_fn, min_frames: int = 1) -> dict:
    """Obj / HOI on the frames selected by ``mask_fn(rec) -> bool[T']``, pooled and per sequence."""
    obj_all, hoi_all, obj_seq, hoi_seq = [], [], [], []
    n_frames = n_seq = n_hoi_obs = 0
    for rec in joined["sequences"].values():
        m = mask_fn(rec)
        if m.sum() < min_frames:
            continue
        n_seq += 1
        n_frames += int(m.sum())
        o = rec["obj_err_cm"][m]
        obj_all.append(o)
        obj_seq.append(o.mean())
        gt = rec["gt_contact"].astype(bool)
        h = np.concatenate([rec["hoi_rel_err_cm"][m & gt[:, k], k] for k in (0, 1)])
        if h.size:
            hoi_all.append(h)
            hoi_seq.append(h.mean())
            n_hoi_obs += h.size
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0)
    obj_pooled, hoi_pooled = cat(obj_all), cat(hoi_all)
    return dict(n_sequences=n_seq, n_frames=n_frames, n_hoi_obs=n_hoi_obs,
                obj_pooled=float(obj_pooled.mean()) if obj_pooled.size else float("nan"),
                obj_per_sequence=float(np.mean(obj_seq)) if obj_seq else float("nan"),
                hoi_pooled=float(hoi_pooled.mean()) if hoi_pooled.size else float("nan"),
                hoi_per_sequence=float(np.mean(hoi_seq)) if hoi_seq else float("nan"))


def code_mask(joined: dict, kind: str, *labels: str):
    """mask_fn selecting frames whose ``kind`` code is one of ``labels``."""
    table = joined["codes"][kind]
    ids = [table.index(lbl) for lbl in labels]
    return lambda rec: np.isin(rec[kind], ids)


def check(rows=("full", "imuhoi")):
    """Alignment check against every listed run + reproduction of the whole-sequence paper aggregation."""
    for row in rows:
        for ds, path in FRAME_NPZ[row].items():
            if not path.exists():
                print(f"[check] {row}/{ds}: missing {path}")
                continue
            j = join(ds, path)
            everything = stratum_errors(j, lambda rec: np.ones(len(rec["obj_err_cm"]), bool))
            # The evaluator's sequence metric is the mean of per-sequence values stored in the npz.
            seqs = j["sequences"].values()
            obj_paper = float(np.mean([r["obj_err_seq_cm"] for r in seqs]))
            hoi_paper = float(np.nanmean([r["hoi_err_seq_cm"] for r in seqs]))
            eval_json = path.parent / "eval.json"
            ref = ""
            if eval_json.exists():
                res = json.loads(eval_json.read_text()).get("results", {}).get(ds, {})
                ref = "obj %.4f HOI %.4f" % (res.get("obj_trans_err_fusion_refine", float("nan")),
                                             res.get("hoi_err_fusion", float("nan")))
            counts = {}
            for name in j["codes"]["ftype"]:
                counts[name] = sum(int(np.sum(r["ftype"] == j["codes"]["ftype"].index(name))) for r in seqs)
            print(f"[check] {row}/{ds}: {len(j['sequences'])} seqs aligned; obj per-seq {everything['obj_per_sequence']:.4f} "
                  f"(npz seq mean {obj_paper:.4f}) HOI per-seq {everything['hoi_per_sequence']:.4f} "
                  f"(npz {hoi_paper:.4f}) eval.json {ref}; frames {counts}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--rows", nargs="+", default=["full", "imuhoi"])
    args = ap.parse_args()
    if args.check:
        check(args.rows)


if __name__ == "__main__":
    main()
