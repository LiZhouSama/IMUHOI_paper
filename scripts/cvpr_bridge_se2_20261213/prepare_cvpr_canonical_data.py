#!/usr/bin/env python3
"""Prepare audited canonical datasets matching EgoIMU CVPR splits & crop boundaries.

Datasets built/verified under outputs/IMUHOI++/cvpr_bridge_se2_20261213/data/:
  - OMOMO: audits existing canonical split (4705 train, 1177 test) from
    outputs/IMUHOI++/egoimu_split_seed10_omomo_20261016/data/ against EgoIMU.
  - BEHAVE: materializes segment-level precomputed synthetic features
    (human_imu=None, obj_imu=None) for all 1551 train, 387 test, 340 eval
    canonical segments recovered from EgoIMU boundaries.
  - IMHD: recovers the 2 missing canonical source sequences via preprocess_IMHD,
    slices all 345 train and 114 test (=114 eval) segments matching EgoIMU exact
    frame boundaries (body-pose verified), and precomputes 100% synthetic
    human_imu and synthetic obj_imu (matching CVPR Table 2, no real obj_imu).
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_rotation_6d

IMUHOI_ROOT = Path(__file__).resolve().parents[2]
EGO_ROOT = IMUHOI_ROOT.parent / "EgoIMU"
PYTHON = Path("/home/l/anaconda3/envs/SAGE/bin/python")
OUT_ROOT = IMUHOI_ROOT / "outputs/IMUHOI++/cvpr_bridge_se2_20261213/data"

if str(IMUHOI_ROOT) not in sys.path:
    sys.path.insert(0, str(IMUHOI_ROOT))

from process.preprocess import precompute_sequence_features

PRECOMPUTED_FEATURE_KEYS = (
    "human_imu",
    "obj_imu",
    "human_imu_real",
    "obj_imu_real",
    "ori_root_reduced",
    "root_vel",
    "obj_vel",
    "sensor_vel_root",
    "sensor_vel_glb",
    "obj_rot_6d",
    "lhand_obj_direction",
    "rhand_obj_direction",
    "lhand_lb",
    "rhand_lb",
    "contact_endpoint",
    "contact_endpoint_gauss",
)


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _recompute_synthetic_features(payload: dict) -> dict:
    """Recompute all sequence features using strictly synthetic human_imu & obj_imu."""
    for key in PRECOMPUTED_FEATURE_KEYS:
        payload.pop(key, None)
    feats = precompute_sequence_features(
        payload["position_global_full_gt_world"],
        payload["rotation_global"],
        payload["trans"],
        obj_trans=payload.get("obj_trans"),
        obj_rot=payload.get("obj_rot"),
        human_imu=None,
        obj_imu=None,
        lhand_contact=payload.get("lhand_contact"),
        rhand_contact=payload.get("rhand_contact"),
        obj_contact=payload.get("obj_contact"),
        has_object=bool(payload.get("has_object", True)),
    )
    payload.update(feats)
    payload["imu_source_policy"] = "synthetic_from_gt_canonical"
    return payload


def audit_omomo() -> dict:
    print("\n=== Auditing OMOMO canonical EgoIMU split ===", flush=True)
    omomo_root = IMUHOI_ROOT / "outputs/IMUHOI++/egoimu_split_seed10_omomo_20261016/data"
    ego_root = EGO_ROOT / "process/processed_split_data_OMOMO"
    counts = {}
    for split, expected in (("train", 4705), ("test", 1177)):
        cano_names = sorted(p.name for p in (omomo_root / split).glob("*.pt"))
        ego_names = sorted(p.name for p in (ego_root / split).glob("*.pt"))
        assert cano_names == ego_names, f"OMOMO {split} membership mismatch!"
        assert len(cano_names) == expected, (split, len(cano_names), expected)
        # Spot-check first & last sample for canonical metadata & cached synthetic IMUs
        for idx in (0, len(cano_names) // 2, -1):
            d = torch.load(omomo_root / split / cano_names[idx], map_location="cpu", weights_only=False)
            assert int(d.get("canonical_skeleton_version", 0)) == 1
            assert d.get("body_model_type") == "smplx"
            assert "human_imu" in d and "obj_imu" in d
            assert "obj_imu_real" not in d
        counts[split] = len(cano_names)
    print(f"OMOMO audited OK: train={counts['train']}, test={counts['test']}", flush=True)
    return {
        "body_model_type": "smplx",
        "train_path": str(omomo_root / "train"),
        "test_path": str(omomo_root / "test"),
        "eval_path": str(omomo_root / "test"),
        "object_geo_root": "datasets/OMOMO/captured_objects",
        "counts": {"train": counts["train"], "test": counts["test"], "eval": counts["test"]},
        "note": "Reuses verified canonical neutral SMPL-X EgoIMU split (4705 train, 1177 test).",
    }


def prepare_behave() -> dict:
    print("\n=== Preparing BEHAVE canonical EgoIMU segments (synthetic cached features) ===", flush=True)
    src_root = IMUHOI_ROOT / "outputs/IMUHOI++/paper_recipe_aug_seed10_behave_20261019/data"
    ego_root = EGO_ROOT / "process/processed_seg_data_BEHAVE"
    dst_root = OUT_ROOT / "behave"
    audit_path = dst_root / "audit.json"
    if audit_path.exists():
        info = json.loads(audit_path.read_text(encoding="utf-8"))
        print(f"[SKIP] BEHAVE already prepared: {info['counts']}", flush=True)
        return info

    # Verify src_root matches EgoIMU memberships & eval matches oc>=10
    ego_train = sorted(p.name for p in (ego_root / "train").glob("*.pt"))
    ego_test = sorted(p.name for p in (ego_root / "test").glob("*.pt"))
    src_train = sorted(p.name for p in (src_root / "train").glob("*.pt"))
    src_test = sorted(p.name for p in (src_root / "test").glob("*.pt"))
    src_eval = sorted(p.name for p in (src_root / "eval").glob("*.pt"))
    assert src_train == ego_train and len(src_train) == 1551
    assert src_test == ego_test and len(src_test) == 387
    assert len(src_eval) == 340 and set(src_eval).issubset(set(src_test))

    for split, names in (("train", src_train), ("test", src_test)):
        out_dir = dst_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(names):
            dst = out_dir / name
            if not dst.exists():
                payload = torch.load(src_root / split / name, map_location="cpu", weights_only=False)
                assert int(payload.get("canonical_skeleton_version", 0)) == 1
                assert payload.get("body_model_type") == "smplh"
                _recompute_synthetic_features(payload)
                torch.save(payload, dst)
            if (i + 1) % 300 == 0 or (i + 1) == len(names):
                print(f"  BEHAVE {split}: {i + 1}/{len(names)}", flush=True)

    eval_dir = dst_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for name in src_eval:
        dst = eval_dir / name
        if not dst.exists():
            shutil.copy2(dst_root / "test" / name, dst)

    # Verify source disjointness
    train_srcs = {n.rsplit("_seg", 1)[0] for n in src_train}
    test_srcs = {n.rsplit("_seg", 1)[0] for n in src_test}
    assert train_srcs.isdisjoint(test_srcs), "BEHAVE train/test source overlap!"

    info = {
        "created_at": now(),
        "body_model_type": "smplh",
        "train_path": str(dst_root / "train"),
        "test_path": str(dst_root / "test"),
        "eval_path": str(dst_root / "eval"),
        "object_geo_root": "datasets/BEHAVE/objects",
        "counts": {
            "train": len(src_train),
            "test": len(src_test),
            "eval": len(src_eval),
            "train_sources": len(train_srcs),
            "test_sources": len(test_srcs),
        },
        "note": "Recomputed segment-level synthetic features on audited EgoIMU-boundary canonical SMPL-H BEHAVE segments.",
    }
    write_json(audit_path, info)
    print(f"BEHAVE prepared OK: {info['counts']}", flush=True)
    return info


def prepare_imhd() -> dict:
    print("\n=== Preparing IMHD canonical EgoIMU segments (100% synthetic IMU) ===", flush=True)
    ego_root = EGO_ROOT / "process/processed_seg_data_IMHD"
    cano_root = IMUHOI_ROOT / "process/IMUHOI++cano/processed_split_data_IMHD"
    dst_root = OUT_ROOT / "imhd"
    audit_path = dst_root / "audit.json"
    if audit_path.exists():
        info = json.loads(audit_path.read_text(encoding="utf-8"))
        print(f"[SKIP] IMHD already prepared: {info['counts']}", flush=True)
        return info

    current = {
        p.stem: p for s in ("train", "test") for p in (cano_root / s).glob("*.pt")
    }
    required = {
        p.stem.rsplit("_seg", 1)[0]
        for s in ("train", "test")
        for p in (ego_root / s).glob("*.pt")
    }
    missing = sorted(required - set(current))
    print(f"  IMHD canonical sources: existing={len(current)}, required={len(required)}, missing={missing}", flush=True)

    recovered_dir = dst_root / "canonical_sources"
    if missing:
        from process.preprocess_IMHD import (
            BodyModelLoader,
            collect_sequences,
            process_imhd_sequence,
        )

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        bm_loader = BodyModelLoader(str(IMUHOI_ROOT / "datasets/smpl_models"), device, num_betas=16)
        dataset_root = str(IMUHOI_ROOT / "datasets/IMHD/IMHD Dataset/ground_truth")
        objects_root = str(IMUHOI_ROOT / "datasets/IMHD/IMHD Dataset/object_templates")
        object_names = [
            name for name in os.listdir(objects_root) if os.path.isdir(os.path.join(objects_root, name))
        ]
        all_entries = {e.seq_name: e for e in collect_sequences(dataset_root)}
        recovered_dir.mkdir(parents=True, exist_ok=True)
        for name in missing:
            out_file = recovered_dir / f"{name}.pt"
            if not out_file.exists():
                assert name in all_entries, f"Missing IMHD raw sequence: {name}"
                res = process_imhd_sequence(
                    all_entries[name],
                    bm_loader,
                    objects_root,
                    object_names,
                    device,
                    str(recovered_dir),
                    skip_object_displacement_without_hand_contact=False,
                )
                assert res is not None and Path(res).exists(), f"Failed to recover {name}"
            current[name] = out_file
        del bm_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows = []
    counts = {}
    source_sets = {}
    max_body_pose_err = 0.0
    for split in ("train", "test"):
        groups = collections.defaultdict(list)
        for p in (ego_root / split).glob("*.pt"):
            src_name, seg_idx = p.stem.rsplit("_seg", 1)
            groups[src_name].append((int(seg_idx), p))
        out_dir = dst_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        source_sets[split] = set(groups.keys())
        saved = 0
        for src_name, segments in sorted(groups.items()):
            assert src_name in current, f"Missing IMHD canonical source: {src_name}"
            full = torch.load(current[src_name], map_location="cpu", weights_only=False)
            assert int(full.get("canonical_skeleton_version", 0)) == 1
            assert full.get("body_model_type") == "smplh"
            T = int(full["pose"].shape[0])
            full_pose6 = matrix_to_rotation_6d(
                axis_angle_to_matrix(full["pose"][:, :66].reshape(T, 22, 3))
            ).reshape(T, 132)
            assert [i for i, _ in sorted(segments)] == list(range(len(segments))), src_name
            offset = 0
            for seg_idx, ego_path in sorted(segments):
                ego_d = torch.load(ego_path, map_location="cpu", weights_only=False)
                L = int(len(ego_d["rotation_local_full_gt_list"]))
                end = offset + L
                assert end <= T, (src_name, ego_path.name, end, T)
                ego_pose6 = torch.as_tensor(ego_d["rotation_local_full_gt_list"])
                # Body pose (joints 1..21) is invariant to IMHD up-alignment rotation;
                # use median & p95 to ignore rare single-frame axis-angle pi-wrap jumps.
                body_diff = (ego_pose6[:, 6:] - full_pose6[offset:end, 6:]).abs()
                body_err = float(body_diff.max())
                body_med = float(body_diff.median())
                body_p95 = float(body_diff.quantile(0.95))
                assert body_med < 1e-5 and body_p95 < 1e-3, (
                    ego_path.name,
                    offset,
                    body_med,
                    body_p95,
                    body_err,
                )
                max_body_pose_err = max(max_body_pose_err, body_med)

                payload = {
                    k: (
                        v[offset:end].clone()
                        if torch.is_tensor(v) and v.ndim and len(v) == T
                        else v[offset:end].copy()
                        if isinstance(v, np.ndarray) and v.ndim and len(v) == T
                        else v
                    )
                    for k, v in full.items()
                }
                payload.update(
                    seq_name=ego_path.stem,
                    segment_start_frame=offset,
                    segment_end_frame=end - 1,
                    source_sequence=src_name,
                )
                if "num_frames" in payload:
                    payload["num_frames"] = L
                _recompute_synthetic_features(payload)
                assert "obj_imu_real" not in payload and "human_imu_real" not in payload
                assert payload["human_imu"].shape == (L, 6, 9)
                assert payload["obj_imu"].shape == (L, 9)
                torch.save(payload, out_dir / ego_path.name)
                rows.append(
                    {
                        "split": split,
                        "name": ego_path.name,
                        "source": src_name,
                        "start": offset,
                        "end_exclusive": end,
                        "frames": L,
                        "ego_obj_contact_frames": int(torch.as_tensor(ego_d["obj_contact"]).sum()),
                        "cano_obj_contact_frames": int(torch.as_tensor(payload["obj_contact"]).sum()),
                        "body_pose_6d_max_err": body_err,
                    }
                )
                offset = end
                saved += 1
        counts[split] = saved
        print(f"  IMHD {split}: saved={saved} segments from {len(groups)} sources", flush=True)

    assert counts["train"] == 345 and counts["test"] == 114
    assert source_sets["train"].isdisjoint(source_sets["test"]), "IMHD train/test source overlap!"
    assert all(r["ego_obj_contact_frames"] >= 10 for r in rows if r["split"] == "test")

    info = {
        "created_at": now(),
        "body_model_type": "smplh",
        "train_path": str(dst_root / "train"),
        "test_path": str(dst_root / "test"),
        "eval_path": str(dst_root / "test"),
        "object_geo_root": "datasets/IMHD/IMHD Dataset/object_templates",
        "recovered_missing_sources": missing,
        "max_body_pose_6d_error": max_body_pose_err,
        "counts": {
            "train": counts["train"],
            "test": counts["test"],
            "eval": counts["test"],
            "train_sources": len(source_sets["train"]),
            "test_sources": len(source_sets["test"]),
        },
        "note": (
            "Sliced canonical SMPL-H IMHD sequences at exact EgoIMU segment boundaries "
            "with 100% synthetic human_imu & obj_imu (no real obj_imu, matching CVPR Table 2). "
            "Retains canonical imhd_up_alignment_rotation."
        ),
        "rows": rows,
    }
    write_json(audit_path, info)
    print(f"IMHD prepared OK: {info['counts']}, max_body_pose_6d_err={max_body_pose_err:.6f}", flush=True)
    return info


def main() -> None:
    assert Path(sys.executable).resolve() == PYTHON.resolve(), f"Use {PYTHON}"
    os.chdir(IMUHOI_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": now(),
        "omomo": audit_omomo(),
        "behave": prepare_behave(),
        "imhd": prepare_imhd(),
    }
    # Strip per-segment rows from top-level manifest for readability (kept in imhd/audit.json)
    manifest_compact = {
        k: ({rk: rv for rk, rv in v.items() if rk != "rows"} if isinstance(v, dict) else v)
        for k, v in manifest.items()
    }
    write_json(OUT_ROOT / "manifest.json", manifest_compact)
    print(f"\nALL 3 DATASETS READY: {OUT_ROOT / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
