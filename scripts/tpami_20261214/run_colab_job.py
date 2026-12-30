#!/usr/bin/env python3
"""Unified training & evaluation job executor for TPAMI 2026-12-14 Colab campaign.

Guarantees:
  - Latest SE(2) refine (refine_coord_frame='se2', frame_code=2) + OT v2c_lg_static_biclose (ablation_code=210)
  - Noitom physical sensor noise (simulate_imu_noise=True, seed=42)
  - Zero test-split leakage: early stopping disabled, fixed step-scaled epochs, strict `final.pt` stage handoffs,
    ZeroLeakVCTrainer never restores Stage-V/Joint test-best weights.
  - Supports:
      * method=imuhoi_frozen : HP (shared) -> IMU-HOI VC (final.pt) -> IMU-HOI 3-branch OT Stage III only (HP & VC frozen, final.pt)
      * method=imuhoipp_se2  : HP (shared/frozen) -> VC-v5ar (full|direct|npnc|nopose, final.pt) -> OT SE(2) (final.pt) -> Joint VC+OT (HP frozen, final.pt)
  - Compatible with both local WSL SAGE (numpy 1.23) and Colab (numpy 2.4 / torch 2.14).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

# NumPy 1.x <-> 2.x checkpoint compatibility
sys.modules.setdefault("numpy._core", np.core)
if hasattr(np.core, "multiarray"):
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
if hasattr(np.core, "numeric"):
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REF_STEPS_PER_EPOCH = 23  # OMOMO canonical W=60, batch=800, K=4 -> 300 epochs = 6900 updates
SCALED_SCALARS = (
    "epochs",
    "joint_train_epochs",
    "input_mix_end_epoch",
    "eval_interval",
    "joint_train_eval_interval",
    "vc_velocity_stage_epochs",
    "vc_joint_stage_epochs",
)
SCALED_LISTS = (
    "milestones",
    "joint_train_milestones",
    "vc_velocity_lr_milestones",
    "vc_contact_lr_milestones",
    "vc_endpoint_joint_lr_milestones",
    "vc_endpoint_finetune_lr_milestones",
)

# Exact published epoch budgets on the 5 standard canonical datasets (matches ot_combo_20261110)
CANONICAL_SCALES = {
    "omomo": 1.0,            # 300 / 100
    "behave": 986.0 / 300.0, # 986 / 329
    "hodome": 1380.0 / 300.0,# 1380 / 460
    "imhd": 6900.0 / 300.0,  # 6900 / 2300
    "pahoi": 3450.0 / 300.0, # 3450 / 1150
}

DATASET_META = {
    "omomo": ("smplx", "datasets/OMOMO/captured_objects"),
    "omomo_iso": ("smplx", "datasets/OMOMO/captured_objects"),
    "behave": ("smplh", "datasets/BEHAVE/objects"),
    "behave_xsub": ("smplh", "datasets/BEHAVE/objects"),
    "hodome": ("smplh", "datasets/HODome/scaned_object"),
    "imhd": ("smplh", "datasets/IMHD/IMHD Dataset/object_templates"),
    "pahoi": ("smplx", "datasets/PAHOI/Object_mesh"),
}


def now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def scale_schedule(cfg: dict, scale: float) -> dict:
    out = copy.deepcopy(cfg)
    for k in SCALED_SCALARS:
        if k in out and isinstance(out[k], (int, float)):
            out[k] = max(1, int(round(float(out[k]) * scale)))
    for k in SCALED_LISTS:
        if isinstance(out.get(k), (list, tuple)):
            out[k] = [max(1, int(round(float(v) * scale))) for v in out[k]]
    return out


def count_eligible_w60(train_dir: Path) -> int:
    import torch

    files = sorted(train_dir.glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"No .pt files found in {train_dir}")
    # Fast path: BEHAVE/HODOME/IMHD segments are all >= 61 frames; OMOMO >99.9% >= 61
    # Check accurately via lightweight check only if needed
    count = 0
    for p in files:
        d = torch.load(str(p), map_location="cpu", weights_only=False)
        T = int(d["position_global_full_gt_world"].shape[0])
        if T >= 61:
            count += 1
    return count


def compute_scale(dataset_key: str, train_dir: Path, batch_size: int, k_win: int, scale_override: float | None = None) -> tuple[float, int]:
    if scale_override is not None and scale_override > 0:
        return float(scale_override), -1
    if dataset_key in CANONICAL_SCALES:
        return CANONICAL_SCALES[dataset_key], -1
    n_train = count_eligible_w60(train_dir)
    steps = max(1, (n_train * k_win) // batch_size)
    return float(REF_STEPS_PER_EPOCH) / float(steps), n_train


def build_stage_config(
    *,
    dataset_key: str,
    ds_name: str,
    method: str,
    vc_variant: str,
    phase: str,
    save_dir: Path,
    train_path: Path,
    test_path: Path,
    eval_path: Path,
    seed: int = 42,
    num_workers: int = 2,
    scale_override: float | None = None,
) -> dict:
    base = yaml.safe_load((ROOT / "configs/IMUHOI_train_rnn.yaml").read_text(encoding="utf-8"))
    body_model_type, obj_geo = DATASET_META[dataset_key]
    scale, n_train = compute_scale(
        dataset_key,
        train_path,
        int(base.get("batch_size", 800)),
        int(base.get("windows_per_sequence", 4)),
        scale_override=scale_override,
    )
    cfg = scale_schedule(base, scale)

    cfg.update(
        {
            "save_dir": str(save_dir),
            "train_datasets": [ds_name],
            "body_model_path": (
                "datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz"
                if body_model_type == "smplx"
                else "datasets/smpl_models/smplh/neutral/model.npz"
            ),
            "canonical_body_model_gender": "neutral",
            "canonical_betas": "zero",
            "canonical_skeleton_version": 1,
            "require_canonical_skeleton": True,
            "dataloader_pin_memory": False,
            "num_workers": num_workers,
            "test_num_workers": 0,
            "use_tensorboard": False,
            "use_multi_gpu": False,
            "device": "cuda:0",
            "gpus": [0],
            "seed": seed,
            "debug": False,
            "no_trans": False,
            "model_arch": "rnn",
            "pretrained_ckpt": None,
            "resume_config_missing": False,
            "run_suffix": None,
            "amp_enabled": True,
            "amp_dtype": "bfloat16",
            "gradient_clip": 1.0,
            "deterministic_test_windows": True,
            # Noitom physical sensor noise protocol (exact TPAMI main protocol)
            "simulate_imu_noise": True,
            "simulate_imu_noise_seed": seed,
            "imu_acc_noise_std": 0.2,
            "imu_rot_noise_std": 0.005,
            "obj_imu_acc_noise_std": 0.2,
            "obj_imu_rot_noise_std": 0.005,
            # Unified online protocol
            "online_obj_vel_init_diff_frames": 3,
            "human_pose_smoothing_half_width": 0 if phase == "hp" else 7,
            "human_pose_smoothing_polyorder": 2,
            # Zero test-split leakage: disable early stopping
            "early_stopping_patience_epochs": 0,
            "early_stopping_min_epochs": 0,
            "joint_train_early_stopping_patience_epochs": 0,
            "joint_train_early_stopping_min_epochs": 0,
            "pretrained_modules": {
                "human_pose": None,
                "velocity_contact": None,
                "object_trans": None,
            },
        }
    )

    if method in ("imuhoi_frozen", "imuhoi4h_frozen"):
        ot_arch_name = "imuhoi_4heads" if method == "imuhoi4h_frozen" else "imuhoi"
        cfg.update(
            {
                "velocity_contact_arch": "imuhoi",
                "vc_staged_training": False,
                "vc_grouped_lr": True,
                "object_trans_arch": ot_arch_name,
                "enable_ot_refine": True,
                "imuhoi_loss_weights": {
                    "obj_vel": 1.0,
                    "hand_vel": 1.0,
                    "hand_contact": 1.0,
                    "obj_trans": 0.1,
                    "lhand_obj_direction": 0.1,
                    "rhand_obj_direction": 0.1,
                    "lhand_lb": 0.1,
                    "rhand_lb": 0.1,
                    "hoi_error_l": 0.2,
                    "hoi_error_r": 0.2,
                    "obj_vel_cons": 0.1,
                    "obj_acc_cons": 0.01,
                    "gate_weak": 0.1,
                    "gate_weak_target_smoothing": 0.1,
                },
            }
        )
    elif method == "imuhoipp_se2":
        cfg.update(
            {
                # Latest VC-v5ar
                "velocity_contact_arch": "v5",
                "v3_lookahead": 10,
                "v4_boundary_bidirectional": True,
                "v4_boundary_use_joint_acc": True,
                "v4_boundary_smooth_window": 5,
                "v4_heading_normalize": True,
                "v4_anticipation_horizon": 15,
                "v5_heading_normalize_imu": False,
                "v5_init_noise_prob": 0.5,
                "v5_obj_vel_init_noise_std": 0.2,
                "v5_hand_vel_init_noise_std": 0.2,
                "v5_contact_init_flip_prob": 0.0,
                "vc_staged_training": True,
                "vc_grouped_lr": True,
                # VC ablation flags
                "vc_ablation_direct_contact": vc_variant == "direct",
                "vc_ablation_no_pose_prior": vc_variant in ("npnc", "nopose"),
                "vc_ablation_no_coupling": vc_variant == "npnc",
                "vc_ablation_causal_obj_move": False,
                # Latest OT v2c_lg_static_biclose + SE(2) human refine
                "object_trans_arch": "v2",
                "v2_fk_filter_alpha": 0.35,
                "v2_fk_filter_beta": 0.05,
                "object_trans_forearm_obj_rotation": True,
                "object_trans_bimanual_closure": True,
                "object_trans_biclose_fk_context": True,
                "object_trans_v2_fusion": "learned",
                "object_trans_three_heads": True,
                "object_trans_gate_hidden_dim": 64,
                "object_trans_gate_num_layers": 1,
                "object_trans_state_feedback": True,
                "object_trans_static_candidate": True,
                "object_trans_static_gate": "imu",
                "object_trans_lb_stats": True,
                "gating_prior_beta": 5.0,
                "gating_temperature": 5.0,
                "enable_ot_refine": True,
                "refine_coord_frame": "se2",
            }
        )
        cfg["loss_weights"].update(
            {
                "obj_vel": 1.0,
                "hand_vel": 1.0,
                "bimanual_hoi": 5.0,
                "bimanual_prior": 1.0,
                "hoi_fused_l": 10.0,
                "hoi_fused_r": 10.0,
                "gate_weak": 0.0,
            }
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    ds_entry = {
        "body_model_type": body_model_type,
        "train_path": str(train_path),
        "test_path": str(test_path),
        "debug_path": str(train_path),
        "full_sequence_test_path": str(eval_path),
        "object_geo_root": obj_geo,
    }
    cfg.setdefault("datasets", {})
    cfg["datasets"][ds_name] = ds_entry
    cfg["datasets"][f"{ds_name}_full"] = copy.deepcopy(ds_entry)

    cfg["joint_train"] = phase == "joint"
    if phase == "joint":
        cfg["epochs"] = int(cfg["joint_train_epochs"])
        cfg["milestones"] = list(cfg["joint_train_milestones"])
        cfg["eval_interval"] = int(cfg["joint_train_eval_interval"])
        cfg["lr"] = float(cfg["lr"]) * 0.1

    cfg["_meta"] = {"dataset_key": dataset_key, "scale": scale, "n_train_eligible": n_train}
    return cfg


def run_train_stage(args: argparse.Namespace) -> int:
    import torch
    from easydict import EasyDict
    from model import HumanPoseModule
    from model.rnn.object_trans_IMUHOI import IMUHOIObjectTransModule
    from model.rnn.object_trans_IMUHOI_4heads import IMUHOI4HeadsObjectTransModule
    from model.rnn.object_trans_v2 import V2ObjectTransModule
    from model.rnn.velocity_contact import build_velocity_contact_module
    from train.rnn.loss import HumanPoseLoss, IMUHOIVelocityContactLoss, VelocityContactLoss
    from train.rnn.train_human_pose import HumanPoseTrainer
    from train.rnn.train_object_trans import Stage3JointTrainer
    from train.rnn import train_utils as _train_utils_mod
    from train.rnn import train_velocity_contact as _train_vc_mod
    from train.rnn.train_utils import (
        create_dataloaders,
        load_model_state_from_checkpoint,
        prime_dataloader_workers,
    )
    from train.rnn.train_velocity_contact import VelocityContactTrainer
    from utils.utils import setup_seed

    save_dir = Path(args.save_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    final_expected = save_dir / ("final_joint.pt" if args.phase == "joint" else "final.pt")
    if final_expected.is_file() and (save_dir / "stage.done").is_file() and not args.force:
        print(f"[{now()}] SKIP {args.exp_name}/{args.phase}: already done ({final_expected})", flush=True)
        return 0

    cfg_dict = build_stage_config(
        dataset_key=args.dataset_key,
        ds_name=args.ds_name,
        method=args.method,
        vc_variant=args.vc_variant,
        phase=args.phase,
        save_dir=save_dir,
        train_path=Path(args.train_path).resolve(),
        test_path=Path(args.test_path).resolve(),
        eval_path=Path(args.eval_path).resolve(),
        seed=args.seed,
        num_workers=args.num_workers,
        scale_override=args.scale,
    )
    cfg_path = save_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    cfg = EasyDict(cfg_dict)
    cfg.cfg_file = str(cfg_path)
    setup_seed(int(cfg.seed))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    train_loader, test_loader = create_dataloaders(cfg)
    prime_dataloader_workers(train_loader, test_loader)

    def _load(mod, path: str, name: str):
        payload = torch.load(path, map_location=device, weights_only=False)
        load_model_state_from_checkpoint(mod, payload, strict=True, name=name)

    hp = HumanPoseModule(cfg, device, no_trans=False).to(device)
    vc = None
    ot = None

    if args.phase in ("vc", "ot", "joint"):
        if args.hp_ckpt:
            _load(hp, args.hp_ckpt, "HumanPose")
        elif args.method not in ("imuhoi_frozen", "imuhoi4h_frozen") or args.phase != "vc":
            raise ValueError(f"--hp_ckpt required for {args.method}/{args.phase}")
        vc = build_velocity_contact_module(cfg).to(device)
        if args.method == "imuhoipp_se2":
            expected_vc_code = {"full": 0, "direct": 2, "nopose": 1, "npnc": 1 | 128}[args.vc_variant]
            actual_vc_code = int(vc.ablation_code)
            assert actual_vc_code == expected_vc_code, f"VC ablation code mismatch: {actual_vc_code} != {expected_vc_code}"

    if args.phase in ("ot", "joint"):
        if not args.vc_ckpt:
            raise ValueError(f"--vc_ckpt required for phase={args.phase}")
        _load(vc, args.vc_ckpt, "VelocityContact")
        if args.method == "imuhoi_frozen":
            ot = IMUHOIObjectTransModule(cfg).to(device)
        elif args.method == "imuhoi4h_frozen":
            ot = IMUHOI4HeadsObjectTransModule(cfg).to(device)
        else:
            ot = V2ObjectTransModule(cfg).to(device)
            assert int(ot._ot_ablation_code.item()) == 210, f"Bad OT ablation code: {ot._ot_ablation_code}"
            assert ot.refine_coord_frame == "se2", f"Bad refine_coord_frame: {ot.refine_coord_frame}"
            assert int(ot._refine_coord_frame_code.item()) == 2, f"Bad frame code: {ot._refine_coord_frame_code}"

    if args.phase == "joint":
        if not args.ot_ckpt:
            raise ValueError("--ot_ckpt required for phase=joint")
        _load(ot, args.ot_ckpt, "ObjectTrans")

    eval_interval = max(1, int(getattr(cfg, "eval_interval", 10)))
    max_epoch = int(cfg.epochs)
    vel_stage_end = int(getattr(cfg, "vc_velocity_stage_epochs", 0)) - 1

    def _should_write_last(epoch: int) -> bool:
        return (
            epoch % eval_interval == 0
            or epoch == max_epoch - 1
            or (args.phase == "vc" and epoch == vel_stage_end)
        )

    _orig_save_ckpt = _train_utils_mod.save_checkpoint

    def _throttled_save_checkpoint(model, optimizer, epoch, save_path, *a, **kw):
        if os.path.basename(str(save_path)) == "last.pt" and not _should_write_last(int(epoch)):
            return
        return _orig_save_ckpt(model, optimizer, epoch, save_path, *a, **kw)

    _train_utils_mod.save_checkpoint = _throttled_save_checkpoint
    _train_vc_mod.save_checkpoint = _throttled_save_checkpoint

    class ZeroLeakHPTrainer(HumanPoseTrainer):
        pass

    class ZeroLeakVCTrainer(VelocityContactTrainer):
        def _capture_parameter_group(self, group_name):
            return None

        def _restore_joint_best_for_endpoint_finetune(self):
            return

    class ZeroLeakOTTrainer(Stage3JointTrainer):
        def _save_models(self, epoch, loss, prefix, extra=None):
            if prefix == "last" and not _should_write_last(int(epoch)):
                return
            return super()._save_models(epoch, loss, prefix, extra=extra)

    print(
        f"[{now()}] START {args.exp_name}/{args.phase} method={args.method} vc_variant={args.vc_variant} "
        f"epochs={max_epoch} steps/ep={len(train_loader)} lr={cfg.lr}",
        flush=True,
    )
    t0 = time.monotonic()

    if args.phase == "hp":
        loss_fn = HumanPoseLoss(weights=getattr(cfg, "loss_weights", {}))
        trainer = ZeroLeakHPTrainer(cfg, hp, loss_fn, train_loader, test_loader)
        trainer.train()
    elif args.phase == "vc":
        if args.method in ("imuhoi_frozen", "imuhoi4h_frozen"):
            loss_fn = IMUHOIVelocityContactLoss(weights=getattr(cfg, "imuhoi_loss_weights", None))
            hp_for_vc = None
        else:
            loss_fn = VelocityContactLoss(
                weights=getattr(cfg, "loss_weights", {}),
                anticipation_horizon=getattr(cfg, "v4_anticipation_horizon", None),
            )
            hp_for_vc = hp
        trainer = ZeroLeakVCTrainer(cfg, vc, loss_fn, train_loader, test_loader, hp_model=hp_for_vc)
        trainer.train()
    elif args.phase in ("ot", "joint"):
        trainer = ZeroLeakOTTrainer(
            cfg,
            vc_model=vc,
            hp_model=hp,
            ot_model=ot,
            train_loader=train_loader,
            test_loader=test_loader,
            joint_train=(args.phase == "joint"),
        )
        trainer.train()
    else:
        raise ValueError(f"Unknown phase: {args.phase}")

    elapsed = round(time.monotonic() - t0, 1)
    assert final_expected.is_file(), f"Expected final checkpoint missing: {final_expected}"
    payload = torch.load(str(final_expected), map_location="cpu", weights_only=False)
    assert int(payload["epoch"]) == max_epoch - 1, (payload["epoch"], max_epoch)

    done_info = {
        "exp_name": args.exp_name,
        "phase": args.phase,
        "method": args.method,
        "vc_variant": args.vc_variant,
        "epochs": max_epoch,
        "steps_per_epoch": len(train_loader),
        "elapsed_s": elapsed,
        "final_ckpt": str(final_expected),
        "finished_at": now(),
    }
    (save_dir / "stage.done").write_text(json.dumps(done_info, indent=2), encoding="utf-8")
    print(f"[{now()}] DONE {args.exp_name}/{args.phase} in {elapsed}s -> {final_expected}", flush=True)
    return 0


def run_eval_online(args: argparse.Namespace) -> int:
    out_dir = Path(args.save_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "eval.done").is_file() and (out_dir / "eval.json").is_file() and not args.force:
        print(f"[{now()}] SKIP eval {args.exp_name}: already done", flush=True)
        return 0

    eval_p = Path(args.eval_path).resolve()
    cfg_dict = build_stage_config(
        dataset_key=args.dataset_key,
        ds_name=args.ds_name,
        method=args.method,
        vc_variant=args.vc_variant,
        phase="ot",
        save_dir=out_dir,
        train_path=Path(args.train_path).resolve(),
        test_path=eval_p,
        eval_path=eval_p,
        seed=args.seed,
        num_workers=args.num_workers,
        scale_override=args.scale,
    )
    cfg_path = out_dir / "eval_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    vc_arch = "imuhoi" if args.method in ("imuhoi_frozen", "imuhoi4h_frozen") else "v5"
    ot_arch = "imuhoi_4heads" if args.method == "imuhoi4h_frozen" else ("imuhoi" if args.method == "imuhoi_frozen" else "v2")
    eval_args = [
        "--config", str(cfg_path),
        "--dataset", args.ds_name,
        "--hp_ckpt", str(Path(args.hp_ckpt).resolve()),
        "--vc_ckpt", str(Path(args.vc_ckpt).resolve()),
        "--ot_ckpt", str(Path(args.ot_ckpt).resolve()),
        "--velocity_contact_arch", vc_arch,
        "--object_trans_arch", ot_arch,
        "--simulate_imu_noise",
        "--simulate_imu_noise_seed", str(args.seed),
        "--seed", str(args.seed),
        "--num_workers", str(args.num_workers),
        "--online_batch_size", "48",
        "--per_joint_rot_error",
        "--output_json", str(out_dir / "eval.json"),
        "--sequence_records_json", str(out_dir / "records.json"),
        "--frame_errors_npz", str(out_dir / "frames.npz"),
    ]
    if args.save_probs:
        cmd = [
            sys.executable,
            str(ROOT / "scripts/vc_probe/dump_vc_features.py"),
            "--feature_dir", str(out_dir / "probs"),
            "--probs_only",
            "--",
            *eval_args,
        ]
    else:
        cmd = [sys.executable, str(ROOT / "eval_batch_online.py"), *eval_args]

    print(f"[{now()}] EVAL START {args.exp_name} ({args.ds_name}, probs={args.save_probs})", flush=True)
    t0 = time.monotonic()
    res = subprocess.run(cmd, cwd=str(ROOT))
    dt = round(time.monotonic() - t0, 1)
    if res.returncode != 0 or not (out_dir / "eval.json").is_file():
        raise RuntimeError(f"Eval failed for {args.exp_name} rc={res.returncode}")

    (out_dir / "eval.done").write_text(
        json.dumps({"exp_name": args.exp_name, "elapsed_s": dt, "finished_at": now()}, indent=2),
        encoding="utf-8",
    )
    print(f"[{now()}] EVAL DONE {args.exp_name} in {dt}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job_type", choices=("train_stage", "eval_online"), required=True)
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--dataset_key", required=True, choices=tuple(DATASET_META.keys()))
    ap.add_argument("--ds_name", required=True)
    ap.add_argument("--method", required=True, choices=("imuhoi_frozen", "imuhoi4h_frozen", "imuhoipp_se2"))
    ap.add_argument("--vc_variant", default="full", choices=("full", "direct", "npnc", "nopose"))
    ap.add_argument("--phase", default="ot", choices=("hp", "vc", "ot", "joint"))
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--train_path", required=True)
    ap.add_argument("--test_path", required=True)
    ap.add_argument("--eval_path", required=True)
    ap.add_argument("--hp_ckpt", default=None)
    ap.add_argument("--vc_ckpt", default=None)
    ap.add_argument("--ot_ckpt", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--save_probs", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.job_type == "train_stage":
        return run_train_stage(args)
    return run_eval_online(args)


if __name__ == "__main__":
    raise SystemExit(main())
