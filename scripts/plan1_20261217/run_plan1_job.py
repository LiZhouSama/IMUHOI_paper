#!/usr/bin/env python3
"""Unified training & evaluation job executor for Plan 1 (2026-12-17) Colab campaign.

Supports three experiment families with strict P1 zero-test-leakage (`final.pt` only, no early stopping):
  1. method='cvpr_imuhoipp_b2gate' (Module A):
       - CVPR EgoIMU splits & Gaussian std=0.1 train/val noise, clean eval
       - Window W=120, batch_size=400, windows_per_sequence=2 (48,000 frames/step; 6900/2300 step-scaled updates)
       - Latest IMU-HOI++ (VC-v5ar + OT v2c_lg_static_biclose [code=210] + native Route B2-Gate 135D [frame_code=3, tau=5s])
       - Evaluates Offline (primary CVPR Table 2) + Online (W=60 & W=120, D=10) x both HOI definitions
  2. method='main_imuhoi' (Modules B1 & B3):
       - TPAMI Noitom physical sensor noise (simulate_imu_noise=True, seed=42)
       - Window W=60, batch_size=800, windows_per_sequence=4 (step-scaled 6900/2300 updates)
       - Original CVPR IMU-HOI loss weights (obj_vel=10, hand_vel=10, obj_trans=1.0, obj_vel_cons=1.0, gate_weak=0.0)
       - Wrist-anchored OT input (SMPL joints 20/21, fixed in train/rnn/train_object_trans.py)
       - Stages: vc -> ot (frozen HP endpoint) -> joint (HP+OT co-finetune, VC frozen, lr=2e-4)
  3. method='swap_ourvc_imuhoiot' (Module B2):
       - TPAMI Noitom physical sensor noise, W=60, batch_size=800, K=4
       - Frozen shared HP + frozen Our VC-v5ar + Stage III IMU-HOI 3-branch OT (wrist input, obj_trans=1.0, obj_vel_cons=1.0)
"""
from __future__ import annotations

import argparse
import copy
import importlib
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
if hasattr(np.core, "umath"):
    sys.modules.setdefault("numpy._core.umath", np.core.umath)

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
    "vc_endpoint_lr_milestones",
    "vc_endpoint_joint_lr_milestones",
    "vc_endpoint_finetune_lr_milestones",
)

# Published step-scaled epoch budgets on standard TPAMI W=60 splits
CANONICAL_SCALES = {
    "omomo": 1.0,             # 300 / 100
    "behave": 986.0 / 300.0,  # 986 / 329
    "hodome": 1380.0 / 300.0, # 1380 / 460
    "imhd": 6900.0 / 300.0,   # 6900 / 2300
    "pahoi": 3450.0 / 300.0,  # 3450 / 1150
    "omomo_iso": 23.0 / 21.0, # 329 / 110
    "behave_xsub": 986.0 / 300.0,  # 986 / 329
}

DATASET_META = {
    "omomo": ("smplx", "datasets/OMOMO/captured_objects"),
    "omomo_iso": ("smplx", "datasets/OMOMO/captured_objects"),
    "cvpr_omomo": ("smplx", "datasets/OMOMO/captured_objects"),
    "behave": ("smplh", "datasets/BEHAVE/objects"),
    "behave_xsub": ("smplh", "datasets/BEHAVE/objects"),
    "cvpr_behave": ("smplh", "datasets/BEHAVE/objects"),
    "hodome": ("smplh", "datasets/HODome/scaned_object"),
    "imhd": ("smplh", "datasets/IMHD/IMHD Dataset/object_templates"),
    "cvpr_imhd": ("smplh", "datasets/IMHD/IMHD Dataset/object_templates"),
    "pahoi": ("smplx", "datasets/PAHOI/Object_mesh"),
}

CVPR_EXPECTED_EVAL_COUNTS = {
    "omomo": 1177,
    "behave": 340,
    "imhd": 114,
}

# Exact original CVPR EgoIMU loss weights (verified against EgoIMU/outputs/IMUHOI/omomo/training_config.yaml)
CVPR_IMUHOI_LOSS_WEIGHTS = {
    "obj_vel": 10.0,
    "hand_vel": 10.0,
    "hand_contact": 1.0,
    "obj_trans": 1.0,
    "lhand_obj_direction": 0.1,
    "rhand_obj_direction": 0.1,
    "lhand_lb": 0.1,
    "rhand_lb": 0.1,
    "hoi_error_l": 0.2,
    "hoi_error_r": 0.2,
    "obj_vel_cons": 1.0,
    "obj_acc_cons": 0.01,
    "gate_weak": 0.0,
    "gate_weak_target_smoothing": 0.1,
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


def count_eligible_window(train_dir: Path, window: int) -> int:
    import torch

    files = sorted(train_dir.glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"No .pt files found in {train_dir}")
    min_len = int(window) + 1
    count = 0
    for p in files:
        d = torch.load(str(p), map_location="cpu", weights_only=False)
        T = int(d["position_global_full_gt_world"].shape[0])
        if T >= min_len:
            count += 1
    return count


def compute_scale(
    dataset_key: str,
    train_dir: Path,
    window: int,
    batch_size: int,
    k_win: int,
    scale_override: float | None = None,
) -> tuple[float, int]:
    if scale_override is not None and scale_override > 0:
        return float(scale_override), -1
    if dataset_key in CANONICAL_SCALES:
        return CANONICAL_SCALES[dataset_key], -1
    n_train = count_eligible_window(train_dir, window)
    steps = max(1, (n_train * k_win) // batch_size)
    return float(REF_STEPS_PER_EPOCH) / float(steps), n_train


def build_stage_config(
    *,
    dataset_key: str,
    ds_name: str,
    method: str,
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

    if method == "cvpr_imuhoipp_b2gate":
        window = 120
        batch_size = 400
        k_win = 2
    else:
        window = 60
        batch_size = 800
        k_win = 4

    scale, n_train = compute_scale(
        dataset_key,
        train_path,
        window=window,
        batch_size=batch_size,
        k_win=k_win,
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
            "batch_size": batch_size,
            "windows_per_sequence": k_win,
            "train": {"window": window},
            "test": {"window": window, "online_lookahead": 10},
            "online_obj_vel_init_diff_frames": 3,
            "human_pose_smoothing_half_width": 0 if phase == "hp" else 7,
            "human_pose_smoothing_polyorder": 2,
            # Pure P1 zero test-split leakage: disable early stopping everywhere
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

    if method == "cvpr_imuhoipp_b2gate":
        cfg.update(
            {
                # CVPR Gaussian std=0.1 noise in train & val; clean eval
                "simulate_imu_noise": False,
                "imu_acc_noise_std": 0.1,
                "imu_rot_noise_std": 0.1,
                "obj_imu_acc_noise_std": 0.1,
                "obj_imu_rot_noise_std": 0.1,
                "validation_add_imu_noise": True,
                "eval_hoi_protocol": "egoimu",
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
                # Latest OT v2c_lg_static_biclose + native Route B2-Gate (135D, tau=5s)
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
                "refine_coord_frame": "b2_gate",
                "refine_leaky_tau_sec": 5.0,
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
                "refine_pose": 100.0,
                "refine_root_trans": 10.0,
            }
        )
    elif method == "main_imuhoi":
        cfg.update(
            {
                # TPAMI Noitom physical sensor noise
                "simulate_imu_noise": True,
                "simulate_imu_noise_seed": seed,
                "imu_acc_noise_std": 0.2,
                "imu_rot_noise_std": 0.005,
                "obj_imu_acc_noise_std": 0.2,
                "obj_imu_rot_noise_std": 0.005,
                "velocity_contact_arch": "imuhoi",
                "vc_staged_training": False,
                "vc_grouped_lr": True,
                "object_trans_arch": "imuhoi",
                "enable_ot_refine": False,
                "imuhoi_loss_weights": copy.deepcopy(CVPR_IMUHOI_LOSS_WEIGHTS),
            }
        )
    elif method == "swap_ourvc_imuhoiot":
        cfg.update(
            {
                # TPAMI Noitom physical sensor noise
                "simulate_imu_noise": True,
                "simulate_imu_noise_seed": seed,
                "imu_acc_noise_std": 0.2,
                "imu_rot_noise_std": 0.005,
                "obj_imu_acc_noise_std": 0.2,
                "obj_imu_rot_noise_std": 0.005,
                # Frozen Our VC-v5ar
                "velocity_contact_arch": "v5",
                "v3_lookahead": 10,
                "v4_boundary_bidirectional": True,
                "v4_boundary_use_joint_acc": True,
                "v4_boundary_smooth_window": 5,
                "v4_heading_normalize": True,
                "v4_anticipation_horizon": 15,
                "v5_heading_normalize_imu": False,
                "vc_staged_training": True,
                "vc_grouped_lr": True,
                # IMU-HOI 3-branch OT with wrist input & original CVPR OT weights
                "object_trans_arch": "imuhoi",
                "enable_ot_refine": False,
                "imuhoi_loss_weights": copy.deepcopy(CVPR_IMUHOI_LOSS_WEIGHTS),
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

    cfg["_meta"] = {
        "dataset_key": dataset_key,
        "method": method,
        "window": window,
        "batch_size": batch_size,
        "windows_per_sequence": k_win,
        "scale": scale,
        "n_train_eligible": n_train,
    }
    return cfg


def run_train_stage(args: argparse.Namespace) -> int:
    import torch
    from easydict import EasyDict
    from model import HumanPoseModule
    from model.rnn.object_trans_IMUHOI import IMUHOIObjectTransModule
    from model.rnn.object_trans_v2 import V2ObjectTransModule
    from model.rnn.velocity_contact import build_velocity_contact_module
    from train.rnn import train_utils as _train_utils_mod
    from train.rnn import train_velocity_contact as _train_vc_mod
    from train.rnn.loss import HumanPoseLoss, IMUHOIVelocityContactLoss, VelocityContactLoss
    from train.rnn.train_human_pose import HumanPoseTrainer
    from train.rnn.train_object_trans import Stage3JointTrainer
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
    last_ckpt = save_dir / ("last_joint.pt" if args.phase == "joint" else "last.pt")
    cfg.resume_dir = str(save_dir) if (last_ckpt.is_file() and not args.force) else None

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
        elif args.method != "main_imuhoi" or args.phase != "vc":
            raise ValueError(f"--hp_ckpt required for {args.method}/{args.phase}")
        vc = build_velocity_contact_module(cfg).to(device)

    if args.phase in ("ot", "joint"):
        if not args.vc_ckpt:
            raise ValueError(f"--vc_ckpt required for phase={args.phase}")
        _load(vc, args.vc_ckpt, "VelocityContact")
        if args.method in ("main_imuhoi", "swap_ourvc_imuhoiot"):
            ot = IMUHOIObjectTransModule(cfg).to(device)
        else:
            ot = V2ObjectTransModule(cfg).to(device)
            assert int(ot._ot_ablation_code.item()) == 210, f"Bad OT ablation code: {ot._ot_ablation_code}"
            assert ot.refine_coord_frame == "b2_gate", f"Expected b2_gate, got {ot.refine_coord_frame}"
            assert int(ot._refine_coord_frame_code.item()) == 3, f"Expected frame_code=3, got {ot._refine_coord_frame_code}"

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
        f"[{now()}] START {args.exp_name}/{args.phase} method={args.method} "
        f"window={cfg.train.window} bs={cfg.batch_size} K={cfg.windows_per_sequence} "
        f"epochs={max_epoch} steps/ep={len(train_loader)} lr={cfg.lr} resume={cfg.resume_dir}",
        flush=True,
    )
    t0 = time.monotonic()

    if args.phase == "hp":
        loss_fn = HumanPoseLoss(weights=getattr(cfg, "loss_weights", {}))
        trainer = ZeroLeakHPTrainer(cfg, hp, loss_fn, train_loader, test_loader)
        trainer.train()
    elif args.phase == "vc":
        if args.method == "main_imuhoi":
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
        # Verify architecture-specific invariants before training begins
        if args.method in ("main_imuhoi", "swap_ourvc_imuhoiot"):
            assert trainer.imuhoi_arch is True
            assert float(trainer.ot_loss_fn.weights["obj_trans"]) == 1.0
            assert float(trainer.ot_loss_fn.weights["obj_vel_cons"]) == 1.0
            if args.phase == "joint":
                assert trainer.hp_trainable is True and trainer.vc_trainable is False
        else:
            assert trainer.imuhoi_arch is False
            if args.phase == "joint":
                assert trainer.hp_trainable is False and trainer.vc_trainable is True
        trainer.train()
    else:
        raise ValueError(f"Unknown phase: {args.phase}")

    elapsed = round(time.monotonic() - t0, 1)
    assert final_expected.is_file(), f"Expected final checkpoint missing: {final_expected}"
    payload = torch.load(str(final_expected), map_location="cpu", weights_only=False)
    assert int(payload["epoch"]) == max_epoch - 1, (payload["epoch"], max_epoch)
    assert payload.get("stopped_early_at") is None, f"Unexpected early stop: {payload.get('stopped_early_at')}"

    if args.phase == "joint":
        if args.method == "cvpr_imuhoipp_b2gate":
            for fn in ("final_object_trans.pt", "final_velocity_contact.pt"):
                assert (save_dir / fn).is_file(), f"Missing {fn}"
            ot_sd = torch.load(str(save_dir / "final_object_trans.pt"), map_location="cpu", weights_only=False)["module_state_dict"]
            assert int(ot_sd["_ot_ablation_code"].item()) == 210
            assert int(ot_sd["_refine_coord_frame_code"].item()) == 3
        elif args.method == "main_imuhoi":
            for fn in ("final_object_trans.pt", "final_human_pose.pt"):
                assert (save_dir / fn).is_file(), f"Missing {fn}"

    done_info = {
        "exp_name": args.exp_name,
        "phase": args.phase,
        "method": args.method,
        "window": int(cfg.train.window),
        "batch_size": int(cfg.batch_size),
        "windows_per_sequence": int(cfg.windows_per_sequence),
        "epochs": max_epoch,
        "steps_per_epoch": len(train_loader),
        "total_updates": int(payload.get("n_iter", max_epoch * len(train_loader))),
        "elapsed_s": elapsed,
        "final_ckpt": str(final_expected),
        "finished_at": now(),
    }
    (save_dir / "stage.done").write_text(json.dumps(done_info, indent=2), encoding="utf-8")
    print(f"[{now()}] DONE {args.exp_name}/{args.phase} in {elapsed}s (updates={done_info['total_updates']})", flush=True)
    return 0


def run_eval_online(args: argparse.Namespace) -> int:
    out_dir = Path(args.save_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "eval.done").is_file() and (out_dir / "eval.json").is_file() and not args.force:
        print(f"[{now()}] SKIP eval_online {args.exp_name}: already done", flush=True)
        return 0

    eval_p = Path(args.eval_path).resolve()
    cfg_dict = build_stage_config(
        dataset_key=args.dataset_key,
        ds_name=args.ds_name,
        method=args.method,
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

    vc_arch = "imuhoi" if args.method == "main_imuhoi" else "v5"
    ot_arch = "imuhoi" if args.method in ("main_imuhoi", "swap_ourvc_imuhoiot") else "v2"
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

    print(f"[{now()}] EVAL ONLINE START {args.exp_name} ({args.ds_name}, probs={args.save_probs})", flush=True)
    t0 = time.monotonic()
    res = subprocess.run(cmd, cwd=str(ROOT))
    dt = round(time.monotonic() - t0, 1)
    if res.returncode != 0 or not (out_dir / "eval.json").is_file():
        raise RuntimeError(f"Eval failed for {args.exp_name} rc={res.returncode}")

    (out_dir / "eval.done").write_text(
        json.dumps({"exp_name": args.exp_name, "elapsed_s": dt, "finished_at": now()}, indent=2),
        encoding="utf-8",
    )
    print(f"[{now()}] EVAL ONLINE DONE {args.exp_name} in {dt}s", flush=True)
    return 0


def run_eval_cvpr(args: argparse.Namespace) -> int:
    """Strict CVPR bridge evaluation: Offline OR Online (W=60 or W=120), clean eval, dual HOI metrics, B2-Gate check."""
    import torch

    out_dir = Path(args.save_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "eval.json"
    cov_json = out_dir / "eval.coverage.json"
    if (out_dir / "eval.done").is_file() and out_json.is_file() and cov_json.is_file() and not args.force:
        print(f"[{now()}] SKIP eval_cvpr {args.exp_name}: already done", flush=True)
        return 0

    eval_p = Path(args.eval_path).resolve()
    cfg_dict = build_stage_config(
        dataset_key=args.dataset_key,
        ds_name=args.ds_name,
        method="cvpr_imuhoipp_b2gate",
        phase="joint",
        save_dir=out_dir,
        train_path=Path(args.train_path).resolve(),
        test_path=eval_p,
        eval_path=eval_p,
        seed=args.seed,
        num_workers=0,
        scale_override=args.scale,
    )
    cfg_path = out_dir / "eval_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    # Verify B2-Gate frame_code == 3 inside OT checkpoint
    ot_sd = torch.load(str(Path(args.ot_ckpt).resolve()), map_location="cpu", weights_only=False)["module_state_dict"]
    assert int(ot_sd["_ot_ablation_code"].item()) == 210, f"Bad OT code: {ot_sd.get('_ot_ablation_code')}"
    assert int(ot_sd["_refine_coord_frame_code"].item()) == 3, f"Bad frame code: {ot_sd.get('_refine_coord_frame_code')}"

    expected_count = CVPR_EXPECTED_EVAL_COUNTS[args.ds_name]
    mode = args.cvpr_eval_mode
    entry = importlib.import_module("eval_IMUHOI" if mode == "offline" else "eval_batch_online")
    orig_eval = entry.evaluate_model

    def checked_eval(model, loader, *a, **kw):
        assert len(loader.dataset) == expected_count, (args.ds_name, len(loader.dataset), expected_count)
        assert model.object_trans_module.refine_coord_frame == "b2_gate", (
            f"Expected b2_gate at eval, got {model.object_trans_module.refine_coord_frame}"
        )
        records = []
        kw["sequence_records"] = records
        res = orig_eval(model, loader, *a, **kw)
        assert len(records) == expected_count, (args.ds_name, len(records), expected_count)
        rows = [
            {
                "seq_path": r["seq_path"],
                "obj_cm": r["obj_trans_err_fusion_published_cm"],
                "hoi_egoimu_cm": r["hoi_err_fusion_cm"],
            }
            for r in records
        ]
        assert all(math.isfinite(r["obj_cm"]) and math.isfinite(r["hoi_egoimu_cm"]) for r in rows)
        assert len({r["seq_path"] for r in rows}) == expected_count
        cov_json.write_text(
            json.dumps(
                {
                    "status": "passed",
                    "dataset": args.ds_name,
                    "mode": mode,
                    "online_window": int(args.online_window) if mode == "online" else None,
                    "refine_coord_frame": model.object_trans_module.refine_coord_frame,
                    "successful_unique_sequences": expected_count,
                    "sequences": rows,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        return res

    entry.evaluate_model = checked_eval
    argv = [
        "eval_cvpr_checked",
        "--config", str(cfg_path),
        "--dataset", args.ds_name,
        "--hp_ckpt", str(Path(args.hp_ckpt).resolve()),
        "--vc_ckpt", str(Path(args.vc_ckpt).resolve()),
        "--ot_ckpt", str(Path(args.ot_ckpt).resolve()),
        "--velocity_contact_arch", "v5",
        "--object_trans_arch", "v2",
        "--seed", str(args.seed),
        "--num_workers", "0",
        "--output_json", str(out_json),
    ]
    if mode == "offline":
        argv += ["--inference_mode", "offline"]
    else:
        obs = "32" if int(args.online_window) >= 120 else "48"
        argv += [
            "--online_batch_size", obs,
            "--online_window", str(int(args.online_window)),
            "--online_lookahead", "10",
            "--online_chunk", "16",
            "--per_joint_rot_error",
            "--sequence_records_json", str(out_dir / "records.json"),
            "--frame_errors_npz", str(out_dir / "frames.npz"),
        ]

    print(f"[{now()}] EVAL CVPR START {args.exp_name} mode={mode} win={args.online_window}", flush=True)
    t0 = time.monotonic()
    sys.argv = argv
    entry.main()
    dt = round(time.monotonic() - t0, 1)

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    m = payload["results"][args.ds_name]
    assert payload.get("hoi_metric_protocol") == "egoimu"
    for key in (
        "obj_trans_err_fusion",
        "hoi_err_fusion_egoimu",
        "hoi_err_fusion_contact_palm",
        "mpjpe",
        "root_trans_err",
    ):
        assert math.isfinite(m[key]), f"Non-finite {key} in {out_json}"

    (out_dir / "eval.done").write_text(
        json.dumps(
            {
                "exp_name": args.exp_name,
                "mode": mode,
                "online_window": int(args.online_window) if mode == "online" else None,
                "elapsed_s": dt,
                "finished_at": now(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[{now()}] EVAL CVPR DONE {args.exp_name} in {dt}s: "
        f"Obj={m['obj_trans_err_fusion']:.2f}, HOI_ego={m['hoi_err_fusion_egoimu']:.2f}, "
        f"HOI_palm={m['hoi_err_fusion_contact_palm']:.2f}, MPJPE={m['mpjpe']:.2f}, Root={m['root_trans_err']:.2f}",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job_type", choices=("train_stage", "eval_online", "eval_cvpr"), required=True)
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--dataset_key", required=True, choices=tuple(DATASET_META.keys()))
    ap.add_argument("--ds_name", required=True)
    ap.add_argument("--method", required=True, choices=("cvpr_imuhoipp_b2gate", "main_imuhoi", "swap_ourvc_imuhoiot"))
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
    ap.add_argument("--cvpr_eval_mode", choices=("offline", "online"), default="offline")
    ap.add_argument("--online_window", type=int, default=60)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.job_type == "train_stage":
        return run_train_stage(args)
    if args.job_type == "eval_cvpr":
        return run_eval_cvpr(args)
    return run_eval_online(args)


if __name__ == "__main__":
    raise SystemExit(main())
