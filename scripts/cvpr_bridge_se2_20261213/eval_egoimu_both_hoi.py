#!/usr/bin/env python3
"""Evaluate original EgoIMU CVPR checkpoints on OMOMO, IMHD, and BEHAVE.

Runs both Offline (CVPR Table 2 exact) and Online (W=60, D=10, chunk=16, batch=24)
without touching any EgoIMU source file, and reports BOTH HOI Err definitions:
  - hoi_err_fusion_egoimu: wrists 20/21 on GT contact + root 0 on non-contact (CVPR Table 2)
  - hoi_err_fusion_contact_palm: SMPL-H middle1 palms 25/40 on GT contact frames only (IMUHOI++)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

IMUHOI_ROOT = Path(__file__).resolve().parents[2]
EGO_ROOT = IMUHOI_ROOT.parent / "EgoIMU"
PYTHON = Path("/home/l/anaconda3/envs/SAGE/bin/python")
OUT_ROOT = IMUHOI_ROOT / "outputs/IMUHOI++/cvpr_bridge_se2_20261213/egoimu_baseline"

DATASETS = {
    "omomo": {
        "dir": "processed_split_data_OMOMO",
        "expected": 1177,
        "paper": {
            "obj_trans_err_fusion": 11.31,
            "hoi_err_fusion": 17.44,
            "mpjpe": 2.35,
            "root_trans_err": 11.07,
            "jitter": 2.77,
        },
    },
    "imhd": {
        "dir": "processed_seg_data_IMHD",
        "expected": 114,
        "paper": {
            "obj_trans_err_fusion": 43.97,
            "hoi_err_fusion": 43.39,
            "mpjpe": 3.69,
            "root_trans_err": 18.37,
            "jitter": 10.38,
        },
    },
    "behave": {
        "dir": "processed_seg_data_BEHAVE",
        "expected": 340,
        "paper": {
            "obj_trans_err_fusion": 20.90,
            "hoi_err_fusion": 25.74,
            "mpjpe": 2.77,
            "root_trans_err": 11.14,
            "jitter": 8.19,
        },
    },
}

SMPLH_PALM_INDICES = (25, 40)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def compute_contact_only_hoi_cm(
    pred_obj: torch.Tensor,
    gt_obj: torch.Tensor,
    pred_hand: torch.Tensor,
    gt_hand: torch.Tensor,
    gt_lhand: torch.Tensor,
    gt_rhand: torch.Tensor,
) -> float:
    rel_errors = []
    for h_idx, mask in enumerate((gt_lhand.bool(), gt_rhand.bool())):
        if mask.any():
            pred_rel = pred_obj - pred_hand[:, h_idx, :]
            gt_rel = gt_obj - gt_hand[:, h_idx, :]
            rel_errors.append(torch.linalg.norm(pred_rel - gt_rel, dim=-1)[mask])
    if not rel_errors:
        return float("nan")
    return float(torch.cat(rel_errors, dim=0).mean().item() * 100.0)


def evaluate_single_with_both_hoi(
    native,
    t3d,
    model,
    smpl_model,
    truncated: dict,
    prediction: dict,
    config,
    device: torch.device,
) -> dict:
    """Run EgoIMU's exact native metric computation plus contact-only palm HOI and obj jitter."""
    batch = default_collate([truncated])
    batch_device = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
    }
    data_dict = native.build_model_input_dict(
        batch_device, {"use_object_data": True}, config, device, add_noise=False
    )
    human_imu_seq = data_dict["human_imu"][0]
    T = human_imu_seq.shape[0]

    gt_pose_seq = batch_device["pose"][0]
    gt_trans_seq = batch_device["trans"][0]
    gt_root_axis = gt_pose_seq[:, :3]
    gt_body_axis = gt_pose_seq[:, 3 : 3 + 63]
    if gt_body_axis.shape[-1] < 63:
        pad = torch.zeros(T, 63 - gt_body_axis.shape[-1], device=device, dtype=gt_body_axis.dtype)
        gt_body_axis = torch.cat([gt_body_axis, pad], dim=-1)
    gt_body_axis = gt_body_axis[:, :63].view(T, 21, 3)

    gt_smpl_out = smpl_model(
        root_orient=gt_root_axis,
        pose_body=gt_body_axis.reshape(T, -1),
        trans=gt_trans_seq,
    )
    gt_joints_all = gt_smpl_out.Jtr
    assert gt_joints_all.shape[1] == 52, f"Expected SMPL-H 52 joints, got {gt_joints_all.shape}"

    pred_root_trans_seq = prediction["root_trans_pred"][0]
    p_pred_seq = prediction["p_pred"][0]
    reduced_pose = p_pred_seq.view(T, len(native._REDUCED_POSE_NAMES), 6)

    orientation_6d = human_imu_seq[:, :, -6:]
    orientation_mat = t3d.rotation_6d_to_matrix(orientation_6d.reshape(-1, 6)).reshape(
        T, human_imu_seq.shape[1], 3, 3
    )
    orientation_subset = orientation_mat[:, : len(native._SENSOR_ROT_INDICES), :, :]

    human_module = model.human_pose_module
    full_glb = human_module._reduced_glb_6d_to_full_glb_mat(
        reduced_pose,
        orientation_subset.reshape(T, len(native._SENSOR_ROT_INDICES), 3, 3),
    )
    parents = human_module.smpl_parents.tolist()
    local_rot = human_module._global2local(full_glb, parents)
    pose_axis_full = t3d.matrix_to_axis_angle(local_rot.reshape(-1, 3, 3)).reshape(
        T, full_glb.shape[1], 3
    )
    pred_root_axis = pose_axis_full[:, 0, :]
    pred_body_axis = pose_axis_full[:, 1:22, :]

    pred_smpl_out = smpl_model(
        root_orient=pred_root_axis,
        pose_body=pred_body_axis.reshape(T, -1),
        trans=pred_root_trans_seq,
    )
    pred_joints_all = pred_smpl_out.Jtr

    pred_joints_eval = pred_joints_all[:, :22, :]
    gt_joints_eval = gt_joints_all[:, :22, :]
    pred_rel = pred_joints_eval - pred_joints_eval[:, 0:1, :]
    gt_rel = gt_joints_eval - gt_joints_eval[:, 0:1, :]
    mpjpe = float(torch.linalg.norm(pred_rel - gt_rel, dim=-1).mean().item() * 100.0)
    mpjre_angle = float(torch.mean(torch.abs(gt_body_axis - pred_body_axis)).item() * 57.2958)
    root_trans_err = float(torch.linalg.norm(pred_root_trans_seq - gt_trans_seq, dim=-1).mean().item() * 100.0)

    if T >= 3:
        accel = pred_joints_eval[2:] - 2 * pred_joints_eval[1:-1] + pred_joints_eval[:-2]
        jitter = float(torch.linalg.norm(accel, dim=-1).mean().item() * 1000.0)
    else:
        jitter = float("nan")

    gt_obj_trans_seq = batch_device["obj_trans"][0]
    pred_obj_trans_seq = prediction["pred_obj_trans"][0]
    gt_lhand = batch_device["lhand_contact"][0].bool()
    gt_rhand = batch_device["rhand_contact"][0].bool()
    gt_objc = batch_device["obj_contact"][0].bool()

    obj_trans_err = float(torch.linalg.norm(pred_obj_trans_seq - gt_obj_trans_seq, dim=-1).mean().item() * 100.0)
    if T >= 3:
        obj_acc = pred_obj_trans_seq[2:] - 2 * pred_obj_trans_seq[1:-1] + pred_obj_trans_seq[:-2]
        obj_jitter = float(torch.linalg.norm(obj_acc, dim=-1).mean().item() * 1000.0)
    else:
        obj_jitter = float("nan")

    # Old CVPR / EgoIMU HOI Err: wrists 20/21 on GT contact + root 0 on non-contact
    rel_errors = []
    if gt_lhand.any():
        rel_errors.append(
            torch.linalg.norm(
                (pred_obj_trans_seq - pred_joints_all[:, 20, :])[gt_lhand]
                - (gt_obj_trans_seq - gt_joints_all[:, 20, :])[gt_lhand],
                dim=-1,
            )
        )
    if gt_rhand.any():
        rel_errors.append(
            torch.linalg.norm(
                (pred_obj_trans_seq - pred_joints_all[:, 21, :])[gt_rhand]
                - (gt_obj_trans_seq - gt_joints_all[:, 21, :])[gt_rhand],
                dim=-1,
            )
        )
    non_inter = (~gt_lhand) & (~gt_rhand)
    if non_inter.any():
        rel_errors.append(
            torch.linalg.norm(
                (pred_obj_trans_seq - pred_joints_all[:, 0, :])[non_inter]
                - (gt_obj_trans_seq - gt_joints_all[:, 0, :])[non_inter],
                dim=-1,
            )
        )
    hoi_egoimu = float(torch.cat(rel_errors, dim=0).mean().item() * 100.0) if rel_errors else float("nan")

    # New IMUHOI++ HOI Err: SMPL-H middle1 palms (25, 40) on GT contact frames only
    pred_palms = pred_joints_all[:, list(SMPLH_PALM_INDICES), :]
    gt_palms = gt_joints_all[:, list(SMPLH_PALM_INDICES), :]
    hoi_contact_palm = compute_contact_only_hoi_cm(
        pred_obj_trans_seq, gt_obj_trans_seq, pred_palms, gt_palms, gt_lhand, gt_rhand
    )
    # Also record contact-only wrist HOI for transparent decomposition
    pred_wrists = pred_joints_all[:, [20, 21], :]
    gt_wrists = gt_joints_all[:, [20, 21], :]
    hoi_contact_wrist = compute_contact_only_hoi_cm(
        pred_obj_trans_seq, gt_obj_trans_seq, pred_wrists, gt_wrists, gt_lhand, gt_rhand
    )

    from sklearn.metrics import f1_score

    pred_prob = prediction["pred_hand_contact_prob"][0]
    pred_l = (pred_prob[:, 0] > 0.5).long().cpu().numpy()
    pred_r = (pred_prob[:, 1] > 0.5).long().cpu().numpy()
    pred_o = (pred_prob[:, 2] > 0.5).long().cpu().numpy()
    gt_l_np = gt_lhand.cpu().numpy().astype(int)
    gt_r_np = gt_rhand.cpu().numpy().astype(int)
    gt_o_np = gt_objc.cpu().numpy().astype(int)

    return {
        "mpjpe": mpjpe,
        "mpjre_angle": mpjre_angle,
        "root_trans_err": root_trans_err,
        "jitter": jitter,
        "obj_jitter": obj_jitter,
        "obj_trans_err_fusion": obj_trans_err,
        "hoi_err_fusion": hoi_egoimu,
        "hoi_err_fusion_egoimu": hoi_egoimu,
        "hoi_err_fusion_contact_palm": hoi_contact_palm,
        "hoi_err_fusion_contact_wrist": hoi_contact_wrist,
        "contact_f1_lhand": float(f1_score(gt_l_np, pred_l)) if np.unique(gt_l_np).size > 1 else float("nan"),
        "contact_f1_rhand": float(f1_score(gt_r_np, pred_r)) if np.unique(gt_r_np).size > 1 else float("nan"),
        "contact_f1_obj": float(f1_score(gt_o_np, pred_o)) if np.unique(gt_o_np).size > 1 else float("nan"),
    }


def run_one(dataset_name: str, mode: str, args) -> dict:
    out_path = OUT_ROOT / f"{dataset_name}_{mode}.json"
    if out_path.exists() and not args.overwrite:
        print(f"[SKIP] Already exists: {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    os.chdir(EGO_ROOT)
    if str(EGO_ROOT) not in sys.path:
        sys.path.insert(0, str(EGO_ROOT))
    import pytorch3d.transforms as t3d
    import eval_IMUHOI as native
    import eval_online_IMUHOI as online_mod

    random.seed(10)
    np.random.seed(10)
    torch.manual_seed(10)
    torch.cuda.manual_seed_all(10)
    device = torch.device("cuda:0")

    spec = DATASETS[dataset_name]
    data_dir = EGO_ROOT / "process" / spec["dir"] / "test"
    module_paths = {
        name: EGO_ROOT / "outputs/IMUHOI" / dataset_name / "modules" / f"{name}_best.pt"
        for name in ("velocity_contact", "human_pose", "object_trans")
    }
    config = native.load_config("configs/IMUHOI_train.yaml")
    native._apply_module_overrides(config, module_paths)
    model = native.load_model(config, device)

    # Strict check: modules match stage_best_joint_training.pt
    joint_path = EGO_ROOT / "outputs/IMUHOI" / dataset_name / "stage_best_joint_training.pt"
    joint_sd = torch.load(joint_path, map_location="cpu", weights_only=False)["model_state_dict"]
    actual_sd = model.state_dict()
    assert set(actual_sd) == set(joint_sd) and all(
        torch.equal(actual_sd[k].cpu(), joint_sd[k]) for k in joint_sd
    ), f"Weight mismatch for {dataset_name}"

    smpl = native.load_smpl_model(config.body_model_path, device)
    dataset = native.IMUDataset(
        data_dir=str(data_dir), window_size=120, debug=False, full_sequence=True
    )
    assert len(dataset) == spec["expected"], (dataset_name, len(dataset), spec["expected"])

    online = online_mod.NativeOnline(model)
    started = time.monotonic()
    order = sorted(range(len(dataset)), key=lambda i: dataset.sequence_info[i]["seq_len"])
    groups = []
    for i in order:
        length = dataset.sequence_info[i]["seq_len"]
        if (
            not groups
            or len(groups[-1]) >= args.online_batch_size
            or (
                length <= args.online_window + args.online_lookahead
                or dataset.sequence_info[groups[-1][0]]["seq_len"]
                <= args.online_window + args.online_lookahead
            )
            and length != dataset.sequence_info[groups[-1][0]]["seq_len"]
        ):
            groups.append([])
        groups[-1].append(i)

    records = []
    with torch.inference_mode():
        for group in groups:
            samples = [dataset[i] for i in group]
            inp, lengths = online_mod.build_input(samples, config, device)
            outputs = (
                online.predict(inp, args.online_window, args.online_lookahead, args.online_chunk)
                if mode == "online"
                else None
            )
            for row, (i, sample, length) in enumerate(zip(group, samples, lengths)):
                published = length - args.online_lookahead if mode == "online" else length
                if mode == "online":
                    prediction = {
                        k: v[row : row + 1, :published] if k != "has_object" else v[row : row + 1]
                        for k, v in outputs.items()
                    }
                else:
                    single, _ = online_mod.build_input([sample], config, device)
                    prediction = model(single, compute_fk=False)
                truncated = {
                    k: v[:published]
                    if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == length
                    else v
                    for k, v in sample.items()
                }
                m = evaluate_single_with_both_hoi(
                    native, t3d, model, smpl, truncated, prediction, config, device
                )
                records.append(
                    {
                        "sequence": dataset.sequence_info[i]["file_path"],
                        "frames": int(length),
                        "published_frames": int(published),
                        "metrics": m,
                    }
                )

    assert len(records) == spec["expected"]
    keys = list(records[0]["metrics"].keys())
    results = {}
    counts = {}
    for k in keys:
        vals = [r["metrics"][k] for r in records if math.isfinite(r["metrics"][k])]
        results[k] = float(np.mean(vals)) if vals else None
        counts[k] = len(vals)

    paper_match = None
    if mode == "offline":
        paper_match = {
            k: {
                "paper": v,
                "measured": round(results[k], 4),
                "matches_2dp": round(results[k], 2) == v,
            }
            for k, v in spec["paper"].items()
        }
        assert all(row["matches_2dp"] for row in paper_match.values()), (
            f"CVPR Table 2 mismatch on {dataset_name}: {paper_match}"
        )

    payload = {
        "status": "complete",
        "dataset": dataset_name,
        "mode": mode,
        "seed": 10,
        "sequence_count": len(records),
        "metric_valid_counts": counts,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "online_params": (
            {
                "window": args.online_window,
                "lookahead": args.online_lookahead,
                "chunk": args.online_chunk,
                "batch_size": args.online_batch_size,
            }
            if mode == "online"
            else None
        ),
        "data_directory": str(data_dir),
        "joint_checkpoint": {"path": str(joint_path), "sha256": sha256(joint_path)},
        "paper_table2_verification": paper_match,
        "results": results,
        "sequences": records,
    }
    write_json(out_path, payload)
    print(
        f"[DONE] EgoIMU {dataset_name}/{mode} ({len(records)} seqs, {payload['elapsed_seconds']}s): "
        f"Obj={results['obj_trans_err_fusion']:.4f}, "
        f"HOI_old={results['hoi_err_fusion_egoimu']:.4f}, "
        f"HOI_new={results['hoi_err_fusion_contact_palm']:.4f}, "
        f"MPJPE={results['mpjpe']:.4f}, Root={results['root_trans_err']:.4f}, "
        f"Jit={results['jitter']:.4f}, ObjJit={results['obj_jitter']:.4f}",
        flush=True,
    )
    torch.cuda.empty_cache()
    return payload


def main() -> None:
    assert Path(sys.executable).resolve() == PYTHON.resolve(), f"Use {PYTHON}"
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(65536, hard)), hard))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["imhd", "behave", "omomo"], choices=list(DATASETS))
    parser.add_argument("--modes", nargs="+", default=["offline", "online"], choices=["offline", "online"])
    parser.add_argument("--online_window", type=int, default=60)
    parser.add_argument("--online_lookahead", type=int, default=10)
    parser.add_argument("--online_chunk", type=int, default=16)
    parser.add_argument("--online_batch_size", type=int, default=24)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    summary = {}
    for ds in args.datasets:
        summary[ds] = {}
        for mode in args.modes:
            payload = run_one(ds, mode, args)
            summary[ds][mode] = {
                "sequence_count": payload["sequence_count"],
                "metric_valid_counts": payload["metric_valid_counts"],
                "results": payload["results"],
                "paper_table2_verification": payload["paper_table2_verification"],
            }
    write_json(OUT_ROOT / "summary.json", summary)
    print(f"Saved EgoIMU summary to {OUT_ROOT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
