#!/usr/bin/env python3
"""Join the feature dump with the GT interaction partition: one npz of sliding-window frames per dataset.

    python scripts/pose_encoding/build_cache.py            # all five datasets
    python scripts/pose_encoding/build_cache.py omomo
    python scripts/pose_encoding/build_cache.py --labels_only     # refresh the label columns of existing caches

Needs ``dump_features.py`` (features) and ``scripts/b4_modes/make_interaction_partition.py`` (labels).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pe_common as C  # noqa: E402
import partition_io as PIO  # noqa: E402

LABEL_KEYS = ("ftype", "mode", "submode", "phase", "walking")


def heading_pose(joints: np.ndarray) -> np.ndarray:
    """Root-relative joint positions in the pelvis heading frame (x left, y up, z forward; heading from the hips)."""
    j = joints.astype(np.float64)
    rel = j - j[:, :1]
    left = j[:, 1] - j[:, 2]                      # right hip -> left hip
    left[:, 1] = 0.0
    left /= np.linalg.norm(left, axis=1, keepdims=True).clip(1e-8)
    forward = np.cross(left, np.array([0.0, 1.0, 0.0]))
    x = (rel * left[:, None]).sum(-1)
    z = (rel * forward[:, None]).sum(-1)
    return np.stack([x, rel[..., 1], z], axis=-1).astype(np.float32)


def cut_transitions(phase: np.ndarray, codes: list) -> np.ndarray:
    """Onset / release frames of a hand contact that is cut by the first / last frame of the recording.

    The partition marks the first and the last 15 frames of every hand-contact span as onset and release.  When the
    recording starts or ends during the contact, no transition is observed there, so these frames are not used as one.
    """
    span = np.isin(phase, [codes.index(k) for k in ("onset", "hold", "release")])
    cut = np.zeros(len(phase), dtype=bool)
    gaps = np.flatnonzero(~span)
    if span[-1]:
        a = int(gaps[-1]) + 1 if len(gaps) else 0
        cut[a:] = phase[a:] == codes.index("release")
    if span[0]:
        b = int(gaps[0]) if len(gaps) else len(span)
        cut[:b] |= phase[:b] == codes.index("onset")
    return cut


def refresh_labels(ds: str) -> None:
    """Rewrite the label columns of an existing cache from the partition (the features are kept)."""
    part = PIO.load_partition(ds)
    with np.load(C.CACHE / f"{ds}.npz", allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    cols = {k: np.empty(len(out["t"]), dtype=np.int8) for k in LABEL_KEYS}
    cut = np.zeros(len(out["t"]), dtype=bool)
    for i, stem in enumerate(out["stems"]):
        rec = part["sequences"][str(stem)]
        rows = np.flatnonzero(out["seq"] == i)
        frames = out["t"][rows]
        for k in LABEL_KEYS:
            cols[k][rows] = rec[k][frames]
        cut[rows] = cut_transitions(rec["phase"], part["codes"]["phase"])[frames]
    for k in LABEL_KEYS:
        if k in out and not np.array_equal(out[k], cols[k]):
            print(f"[{ds}] label column {k} changed in {int((out[k] != cols[k]).sum())} frames", flush=True)
    out.update(cols, phase_cut=cut, codes=np.array(json.dumps(part["codes"])))
    np.savez(C.CACHE / f"{ds}.npz", **out)
    print(f"[{ds}] labels refreshed, {int(cut.sum())} transition frames of contacts cut by the recording", flush=True)


def build(ds: str) -> None:
    part = PIO.load_partition(ds)
    cols = {k: [] for k in ("seq", "t", *LABEL_KEYS, "phase_cut", "p")}
    feats = {k: [] for k in (*C.FEATURES, "pose")}
    names, subjects, objects, stems = [], [], [], []
    for i, (stem, rec) in enumerate(sorted(part["sequences"].items())):
        r = torch.load(C.DUMP / ds / "features" / f"{stem}.pt", map_location="cpu", weights_only=False)
        T_pub = r["feat_b"].shape[0]
        if T_pub != rec["num_published"]:
            raise ValueError(f"{ds}/{stem}: dump has {T_pub} published frames, the partition {rec['num_published']}")
        stems.append(stem)
        names.append(str(rec["seq_name"]))
        subjects.append(C.subject_of(str(rec["seq_name"]), ds))
        objects.append(str(rec["obj_name"]))
        frames = np.arange(C.WARMUP, T_pub)
        if len(frames) == 0:
            continue
        cols["seq"].append(np.full(len(frames), i, dtype=np.int32))
        cols["t"].append(frames.astype(np.int32))
        for k in LABEL_KEYS:
            cols[k].append(rec[k][frames].astype(np.int8))
        cols["phase_cut"].append(cut_transitions(rec["phase"], part["codes"]["phase"])[frames])
        cols["p"].append(r["pred_hand_contact_prob"].numpy()[frames].astype(np.float32))
        for k, key in C.FEATURES.items():
            feats[k].append(r[key].numpy()[frames])
        feats["pose"].append(heading_pose(r["pred_joints_global"].numpy()[frames]).reshape(len(frames), -1))
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out.update({f"feat_{k}": np.concatenate(v) for k, v in feats.items()})
    out.update(stems=np.array(stems), seq_names=np.array(names), subjects=np.array(subjects), objects=np.array(objects),
               codes=np.array(json.dumps(part["codes"])))
    C.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(C.CACHE / f"{ds}.npz", **out)
    print(f"[{ds}] {len(names)} sequences, {len(set(subjects))} subjects, {len(out['t'])} sliding-window frames", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", default=list(C.DATASETS))
    ap.add_argument("--labels_only", action="store_true", help="keep the cached features, re-read the labels")
    args = ap.parse_args()
    for ds in args.datasets:
        (refresh_labels if args.labels_only else build)(ds)


if __name__ == "__main__":
    main()
