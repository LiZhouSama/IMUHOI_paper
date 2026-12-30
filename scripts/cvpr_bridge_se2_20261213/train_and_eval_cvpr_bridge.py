#!/usr/bin/env python3
"""Train and evaluate latest IMU-HOI++ (v5ar + v2c_lg_static_biclose + SE(2) refine)
under CVPR EgoIMU dataset splits/crops and CVPR Gaussian sigma=0.1 noise protocol.

Key protocol guarantees (user-confirmed A1/A2/A3):
  - Data splits & crop boundaries: exact EgoIMU CVPR splits (OMOMO 4705/1177,
    BEHAVE 1551/387->340 eval, IMHD 345/114), canonical neutral skeleton + 100%
    synthetic IMUs (no real IMHD obj_imu).
  - Noise distribution: simulate_imu_noise=False; training & window validation
    add i.i.d. Gaussian std=0.1 on all 9 channels of human & object IMU; full
    evaluation (Offline & Online) uses clean inputs (add_noise=False).
  - Model & native training recipe: latest IMU-HOI++ (W=60, vel_w=1, v5ar VC,
    v2c_lg_static_biclose OT with ablation_code=210, refine_coord_frame=se2 with
    frame_code=2, BF16, grad clip 1.0, HP smoothing 7, scheduled sampling,
    vc_grouped_lr, step-space schedule scaling across datasets).
  - Zero test-split leakage for primary `final` chain: fixed epochs with early
    stopping disabled; stage handoffs strictly use `final.pt` (HP/final ->
    VC/final without Stage-V test-best restore -> OT/final -> Joint/final).
    Window-val `best` is also evaluated as a supplementary reference.
  - Evaluation: Offline + Online (W=60, D=10, chunk=16, batch=48) x BOTH HOI
    definitions (old CVPR `egoimu` wrist+root and current `contact_palm` palm
    on GT contact frames only).
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

IMUHOI_ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("/home/l/anaconda3/envs/SAGE/bin/python")
OUT_ROOT = IMUHOI_ROOT / "outputs/IMUHOI++/cvpr_bridge_se2_20261213"
DATA_MANIFEST = OUT_ROOT / "data/manifest.json"
BASE_CFG = IMUHOI_ROOT / "configs/IMUHOI_train_rnn.yaml"

if str(IMUHOI_ROOT) not in sys.path:
    sys.path.insert(0, str(IMUHOI_ROOT))

DATASETS_ORDER = ("imhd", "behave", "omomo")
PHASES = ("hp", "vc", "ot", "joint")
EXPECTED_EVAL_COUNTS = {"omomo": 1177, "behave": 340, "imhd": 114}
REF_STEPS_PER_EPOCH = 23  # OMOMO canonical W=60, batch=800, K=4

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


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def check_gpu_free_mib(min_free_mib: int = 4000) -> dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpus = []
    for line in out.strip().splitlines():
        idx, name, total, used, free = [x.strip() for x in line.split(",")]
        gpus.append(
            {
                "index": int(idx),
                "name": name,
                "total_mib": int(total),
                "used_mib": int(used),
                "free_mib": int(free),
            }
        )
    best = max(gpus, key=lambda g: g["free_mib"])
    if best["free_mib"] < min_free_mib:
        raise RuntimeError(
            f"Insufficient GPU free memory: {best['free_mib']} MiB < {min_free_mib} MiB"
        )
    return best


def count_eligible_w60(train_dir: Path) -> int:
    """Count sequences with T >= 61 (W=60 eligible)."""
    import torch

    # Fast check: BEHAVE/IMHD segments are all 150..300 frames; OMOMO has 4705 files (4701 >= 61)
    files = sorted(train_dir.glob("*.pt"))
    if len(files) == 4705:
        return 4701
    if len(files) in (1551, 345):
        return len(files)
    count = 0
    for p in files:
        d = torch.load(p, map_location="cpu", weights_only=False)
        T = int(d["position_global_full_gt_world"].shape[0])
        if T >= 61:
            count += 1
    return count


def scale_schedule(cfg: dict, scale: float) -> dict:
    out = copy.deepcopy(cfg)
    for key in SCALED_SCALARS:
        if key in out and isinstance(out[key], (int, float)):
            out[key] = max(1, int(round(float(out[key]) * scale)))
    for key in SCALED_LISTS:
        if isinstance(out.get(key), (list, tuple)):
            out[key] = [max(1, int(round(float(v) * scale))) for v in out[key]]
    return out


def build_configs(dataset: str, manifest: dict) -> tuple[dict, dict]:
    base = yaml.safe_load(BASE_CFG.read_text(encoding="utf-8"))
    ds_info = manifest[dataset]
    n_train = count_eligible_w60(Path(ds_info["train_path"]))
    batch_size = int(base["batch_size"])  # 800
    k_win = int(base["windows_per_sequence"])  # 4
    steps = max(1, (n_train * k_win) // batch_size)
    scale = float(REF_STEPS_PER_EPOCH) / float(steps)

    # Latest IMU-HOI++ architecture + CVPR noise + zero early stopping
    common = scale_schedule(base, scale)
    common.update(
        {
            "train_datasets": [dataset],
            "body_model_path": (
                "datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz"
                if ds_info["body_model_type"] == "smplx"
                else "datasets/smpl_models/smplh/neutral/model.npz"
            ),
            "dataloader_pin_memory": False,
            "num_workers": 2,
            "test_num_workers": 0,
            "use_tensorboard": True,
            "use_multi_gpu": False,
            "device": "cuda:0",
            "gpus": [0],
            "seed": 42,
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
            # Latest VC-v5ar
            "velocity_contact_arch": "v5",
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
            "enable_ot_refine": True,
            "refine_coord_frame": "se2",
            # Unified online protocol
            "online_obj_vel_init_diff_frames": 3,
            "human_pose_smoothing_half_width": 7,
            "human_pose_smoothing_polyorder": 2,
            # CVPR noise protocol: i.i.d. Gaussian std=0.1 in train & val, clean eval
            "simulate_imu_noise": False,
            "imu_acc_noise_std": 0.1,
            "imu_rot_noise_std": 0.1,
            "obj_imu_acc_noise_std": 0.1,
            "obj_imu_rot_noise_std": 0.1,
            "validation_add_imu_noise": True,
            # Dual HOI evaluation (records both egoimu and contact_palm!)
            "eval_hoi_protocol": "egoimu",
            # Fixed epochs: disable early stopping (zero test leakage for final)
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
    common["loss_weights"].update(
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
    ds_entry = {
        "body_model_type": ds_info["body_model_type"],
        "train_path": ds_info["train_path"],
        "test_path": ds_info["test_path"],
        "debug_path": ds_info["train_path"],
        "full_sequence_test_path": ds_info["eval_path"],
        "object_geo_root": ds_info["object_geo_root"],
    }
    common["datasets"][dataset] = ds_entry
    common["datasets"][f"{dataset}_full"] = copy.deepcopy(ds_entry)

    run_dir = OUT_ROOT / "runs" / dataset
    configs = {}
    budget = {}
    for phase in PHASES:
        cfg = copy.deepcopy(common)
        phase_dir = run_dir / phase
        cfg["save_dir"] = str(phase_dir)
        cfg["joint_train"] = phase == "joint"
        if phase == "hp":
            cfg["human_pose_smoothing_half_width"] = 0
        elif phase == "joint":
            cfg["epochs"] = int(common["joint_train_epochs"])
            cfg["milestones"] = list(common["joint_train_milestones"])
            cfg["eval_interval"] = int(common["joint_train_eval_interval"])
            cfg["lr"] = float(common["lr"]) * 0.1
        cfg_path = phase_dir / "config.yaml"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        configs[phase] = str(cfg_path)
        budget[phase] = {
            "n_train_eligible": n_train,
            "batch_size": batch_size,
            "windows_per_sequence": k_win,
            "steps_per_epoch": steps,
            "scale": round(scale, 6),
            "epochs": int(cfg["epochs"]),
            "total_updates": int(cfg["epochs"]) * steps,
            "lr": float(cfg["lr"]),
            "milestones": list(cfg["milestones"]),
            "eval_interval": int(cfg["eval_interval"]),
            "input_mix_end_epoch": int(cfg["input_mix_end_epoch"]),
        }
    return configs, budget


def run_worker(dataset: str, phase: str, smoke: bool = False) -> None:
    import torch
    from easydict import EasyDict
    from model import HumanPoseModule
    from model.rnn.object_trans_v2 import V2ObjectTransModule
    from model.rnn.velocity_contact import build_velocity_contact_module
    from train.rnn.loss import HumanPoseLoss, VelocityContactLoss
    from train.rnn.train_human_pose import HumanPoseTrainer
    from train.rnn.train_object_trans import Stage3JointTrainer
    from train.rnn import train_utils as _train_utils_mod
    from train.rnn import train_velocity_contact as _train_vc_mod
    from train.rnn.train_utils import (
        create_dataloaders,
        load_model_state_from_checkpoint,
        prime_dataloader_workers,
        save_config_snapshot,
    )
    from train.rnn.train_velocity_contact import VelocityContactTrainer
    from utils.utils import setup_seed

    protocol = read_json(OUT_ROOT / "protocol.json")
    cfg_path = Path(protocol["datasets"][dataset]["configs"][phase])
    cfg = EasyDict(yaml.safe_load(cfg_path.read_text()))
    cfg.cfg_file = str(cfg_path)
    cfg.debug = False
    cfg.no_trans = False
    cfg.resume_config_missing = False
    cfg.pretrained_ckpt = None
    run_dir = OUT_ROOT / "runs" / dataset
    phase_dir = (OUT_ROOT / "preflight" / dataset / phase) if smoke else (run_dir / phase)
    phase_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_dir = str(phase_dir)

    lock_f = (phase_dir / "worker.lock").open("w")
    fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)

    last_ckpt = phase_dir / ("last_joint.pt" if phase == "joint" else "last.pt")
    cfg.resume_dir = str(phase_dir) if (not smoke and last_ckpt.exists()) else None
    if smoke:
        cfg.use_tensorboard = False

    setup_seed(int(cfg.seed))
    device = torch.device(cfg.device)
    train_loader, test_loader = create_dataloaders(cfg)
    expected_budget = protocol["datasets"][dataset]["budget"][phase]
    assert len(train_loader) == expected_budget["steps_per_epoch"], (
        len(train_loader),
        expected_budget["steps_per_epoch"],
    )
    # Prime persistent fork workers BEFORE any CUDA / TensorBoard threads start (prevents WSL deadlock)
    prime_dataloader_workers(train_loader, test_loader)

    def _load(mod, ckpt_path: Path, name: str):
        payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        load_model_state_from_checkpoint(mod, payload, strict=True, name=name)

    hp = HumanPoseModule(cfg, device, no_trans=False).to(device)
    vc = None
    ot = None
    if phase in ("vc", "ot", "joint"):
        if not smoke:
            _load(hp, run_dir / "hp/final.pt", "HumanPose")
        vc = build_velocity_contact_module(cfg).to(device)
    if phase in ("ot", "joint"):
        if not smoke:
            _load(vc, run_dir / "vc/final.pt", "VelocityContact")
        ot = V2ObjectTransModule(cfg).to(device)
        assert int(ot._ot_ablation_code.item()) == 210, f"Bad OT ablation code: {ot._ot_ablation_code}"
        assert ot.refine_coord_frame == "se2", f"Bad refine_coord_frame: {ot.refine_coord_frame}"
        assert int(ot._refine_coord_frame_code.item()) == 2, f"Bad frame code: {ot._refine_coord_frame_code}"
    if phase == "joint" and not smoke:
        _load(ot, run_dir / "ot/final.pt", "ObjectTrans")

    progress = {
        "dataset": dataset,
        "phase": phase,
        "pid": os.getpid(),
        "status": "training",
        "epoch_budget": int(cfg.epochs),
        "started_at": now(),
    }

    def record(trainer, epoch, loss, components, is_val=False):
        if loss is not None and not math.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in {dataset}/{phase} epoch {epoch}: {loss}")
        progress.update(
            updated_at=now(),
            optimizer_steps=int(trainer.n_iter),
            learning_rates=[float(g["lr"]) for g in trainer.optimizer.param_groups],
            peak_reserved_mib=round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
        )
        if is_val:
            progress.update(validation_epoch=int(epoch), validation_loss=float(loss))
        else:
            progress.update(epoch=int(epoch), epochs_completed=int(epoch) + 1, train_loss=float(loss))
        write_json(phase_dir / "progress.json", progress)

    eval_interval = max(1, int(getattr(cfg, "eval_interval", 10)))
    max_epoch = int(cfg.epochs)
    vel_stage_end = int(getattr(cfg, "vc_velocity_stage_epochs", 0)) - 1

    def _should_write_last(epoch: int) -> bool:
        return (
            epoch % eval_interval == 0
            or epoch == max_epoch - 1
            or (phase == "vc" and epoch == vel_stage_end)
        )

    # Throttle `last.pt` saves over WSL 9p (IMHD has 6900 epochs; best.pt/final.pt always save).
    _orig_save_ckpt = _train_utils_mod.save_checkpoint

    def _throttled_save_checkpoint(model, optimizer, epoch, save_path, *args, **kwargs):
        if os.path.basename(str(save_path)) == "last.pt" and not _should_write_last(int(epoch)):
            return
        return _orig_save_ckpt(model, optimizer, epoch, save_path, *args, **kwargs)

    _train_utils_mod.save_checkpoint = _throttled_save_checkpoint
    _train_vc_mod.save_checkpoint = _throttled_save_checkpoint

    class ZeroLeakHPTrainer(HumanPoseTrainer):
        def train_epoch(self, epoch):
            val = super().train_epoch(epoch)
            if epoch % eval_interval == 0 or epoch == max_epoch - 1:
                record(self, epoch, *val)
            return val

        def evaluate(self, epoch):
            val = super().evaluate(epoch)
            record(self, epoch, *val, is_val=True)
            return val

    class ZeroLeakVCTrainer(VelocityContactTrainer):
        """Zero test-leakage VC trainer: never restores Stage-V/Joint weights from test loss."""

        def _capture_parameter_group(self, group_name):
            # Returning None keeps Stage-V final epoch weights when entering Stage-C.
            return None

        def _restore_joint_best_for_endpoint_finetune(self):
            # Defense in depth: never restore test-best checkpoint during training.
            return

        def train_epoch(self, epoch):
            val = super().train_epoch(epoch)
            if epoch % eval_interval == 0 or epoch == max_epoch - 1:
                record(self, epoch, *val)
            return val

        def evaluate_all_losses(self, epoch):
            val = super().evaluate_all_losses(epoch)
            if val[0] is not None:
                record(self, epoch, val[0], val[2], is_val=True)
            return val

    class ZeroLeakOTTrainer(Stage3JointTrainer):
        def _save_models(self, epoch, loss, prefix, extra=None):
            if prefix == "last" and not _should_write_last(int(epoch)):
                return
            return super()._save_models(epoch, loss, prefix, extra=extra)

        def train_epoch(self, epoch):
            val = super().train_epoch(epoch)
            if epoch % eval_interval == 0 or epoch == max_epoch - 1:
                record(self, epoch, *val)
            return val

        def evaluate(self, epoch):
            val = super().evaluate(epoch)
            record(self, epoch, *val, is_val=True)
            return val

    if phase == "hp":
        trainer = ZeroLeakHPTrainer(
            cfg, hp, HumanPoseLoss(weights=cfg.loss_weights, no_trans=False), train_loader, test_loader
        )
    elif phase == "vc":
        trainer = ZeroLeakVCTrainer(
            cfg,
            vc,
            VelocityContactLoss(weights=cfg.loss_weights, anticipation_horizon=cfg.v4_anticipation_horizon),
            train_loader,
            test_loader,
            hp_model=hp,
        )
    else:
        trainer = ZeroLeakOTTrainer(
            cfg, vc, hp, ot, train_loader, test_loader, joint_train=(phase == "joint")
        )

    save_config_snapshot(cfg)

    if smoke:
        class OneBatch:
            def __init__(self, loader):
                self.batch = next(iter(loader))

            def __len__(self):
                return 1

            def __iter__(self):
                yield self.batch

        trainer.train_loader = OneBatch(train_loader)
        trainer.test_loader = OneBatch(test_loader)
        t0 = time.monotonic()
        train_loss, _ = trainer.train_epoch(0)
        assert math.isfinite(train_loss)
        val_out = trainer.evaluate_all_losses(0) if phase == "vc" else trainer.evaluate(0)
        contact_loss = None
        if phase == "vc":
            c_ep = int(cfg.vc_velocity_stage_epochs)
            contact_loss, _ = trainer.train_epoch(c_ep)
            assert math.isfinite(contact_loss)
        smoke_res = {
            "status": "passed",
            "dataset": dataset,
            "phase": phase,
            "step_seconds": round(time.monotonic() - t0, 3),
            "train_loss": float(train_loss),
            "val_loss": float(val_out[0]) if val_out[0] is not None else float(val_out[1]),
            "contact_stage_smoke_loss": float(contact_loss) if contact_loss is not None else None,
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
            "ot_ablation_code": int(ot._ot_ablation_code.item()) if ot is not None else None,
            "refine_coord_frame": ot.refine_coord_frame if ot is not None else None,
            "refine_coord_frame_code": int(ot._refine_coord_frame_code.item()) if ot is not None else None,
        }
        write_json(phase_dir / "smoke.json", smoke_res)
        print(f"[SMOKE PASS] {dataset}/{phase}: {json.dumps(smoke_res)}", flush=True)
        return

    t0 = time.monotonic()
    trainer.train()
    elapsed = round(time.monotonic() - t0, 1)

    final_ckpt = phase_dir / ("final_joint.pt" if phase == "joint" else "final.pt")
    payload = torch.load(str(final_ckpt), map_location="cpu", weights_only=False)
    assert int(payload["epoch"]) == int(cfg.epochs) - 1, (payload["epoch"], cfg.epochs)
    assert int(payload["n_iter"]) == expected_budget["total_updates"], (
        payload["n_iter"],
        expected_budget["total_updates"],
    )
    if phase == "joint":
        for fn in ("final_object_trans.pt", "final_velocity_contact.pt", "best_object_trans.pt", "best_velocity_contact.pt"):
            assert (phase_dir / fn).is_file(), f"Missing {fn}"
        ot_sd = torch.load(str(phase_dir / "final_object_trans.pt"), map_location="cpu", weights_only=False)["module_state_dict"]
        assert int(ot_sd["_ot_ablation_code"].item()) == 210
        assert int(ot_sd["_refine_coord_frame_code"].item()) == 2

    progress.update(status="complete", completed_at=now(), elapsed_seconds=elapsed)
    write_json(phase_dir / "progress.json", progress)
    write_json(
        phase_dir / "completed.json",
        {
            "dataset": dataset,
            "phase": phase,
            "epoch": int(payload["epoch"]),
            "updates": int(payload["n_iter"]),
            "elapsed_seconds": elapsed,
            "final_sha256": sha256(final_ckpt),
            "completed_at": now(),
        },
    )
    print(f"[STAGE DONE] {dataset}/{phase} in {elapsed}s (updates={payload['n_iter']})", flush=True)


def run_eval_checked(dataset: str, mode: str, tag: str) -> None:
    """Run production eval_IMUHOI (offline) or eval_batch_online (online) with strict checks."""
    protocol = read_json(OUT_ROOT / "protocol.json")
    run_dir = OUT_ROOT / "runs" / dataset
    eval_dir = OUT_ROOT / "evals" / dataset
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_json = eval_dir / f"eval_{mode}_{tag}.json"
    if out_json.exists() and out_json.with_suffix(".coverage.json").exists():
        print(f"[SKIP EVAL] {dataset}/{mode}/{tag}", flush=True)
        return

    cfg_path = protocol["datasets"][dataset]["configs"]["joint"]
    hp_ckpt = run_dir / "hp/final.pt"
    vc_ckpt = run_dir / "joint" / f"{tag}_velocity_contact.pt"
    ot_ckpt = run_dir / "joint" / f"{tag}_object_trans.pt"
    expected_count = EXPECTED_EVAL_COUNTS[dataset]

    # Assert SE(2) marker inside OT checkpoint
    import torch

    ot_sd = torch.load(str(ot_ckpt), map_location="cpu", weights_only=False)["module_state_dict"]
    assert int(ot_sd["_ot_ablation_code"].item()) == 210
    assert int(ot_sd["_refine_coord_frame_code"].item()) == 2

    entry = importlib.import_module("eval_IMUHOI" if mode == "offline" else "eval_batch_online")
    orig_eval = entry.evaluate_model

    def checked_eval(model, loader, *args, **kwargs):
        assert len(loader.dataset) == expected_count, (dataset, len(loader.dataset), expected_count)
        assert model.object_trans_module.refine_coord_frame == "se2", (
            f"Expected se2 refine at eval, got {model.object_trans_module.refine_coord_frame}"
        )
        records = []
        kwargs["sequence_records"] = records
        res = orig_eval(model, loader, *args, **kwargs)
        assert len(records) == expected_count, (dataset, len(records), expected_count)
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
        write_json(
            out_json.with_suffix(".coverage.json"),
            {
                "status": "passed",
                "dataset": dataset,
                "mode": mode,
                "tag": tag,
                "refine_coord_frame": model.object_trans_module.refine_coord_frame,
                "successful_unique_sequences": expected_count,
                "sequences": rows,
            },
        )
        return res

    entry.evaluate_model = checked_eval
    argv = [
        "eval_checked",
        "--config",
        cfg_path,
        "--dataset",
        dataset,
        "--hp_ckpt",
        str(hp_ckpt),
        "--vc_ckpt",
        str(vc_ckpt),
        "--ot_ckpt",
        str(ot_ckpt),
        "--velocity_contact_arch",
        "v5",
        "--object_trans_arch",
        "v2",
        "--seed",
        "42",
        "--num_workers",
        "0",
        "--output_json",
        str(out_json),
    ]
    if mode == "offline":
        argv += ["--inference_mode", "offline"]
    else:
        argv += [
            "--online_batch_size",
            "48",
            "--online_window",
            "60",
            "--online_lookahead",
            "10",
            "--online_chunk",
            "16",
        ]
    sys.argv = argv
    entry.main()

    # Post-verify BOTH HOI metrics are finite in output JSON
    payload = read_json(out_json)
    m = payload["results"][dataset]
    assert payload.get("hoi_metric_protocol") == "egoimu"
    for key in (
        "obj_trans_err_fusion",
        "hoi_err_fusion_egoimu",
        "hoi_err_fusion_contact_palm",
        "mpjpe",
        "root_trans_err",
    ):
        assert math.isfinite(m[key]), f"Non-finite {key} in {out_json}"
    print(
        f"[EVAL DONE] {dataset}/{mode}/{tag}: "
        f"Obj={m['obj_trans_err_fusion']:.4f}, "
        f"HOI_old={m['hoi_err_fusion_egoimu']:.4f}, "
        f"HOI_new={m['hoi_err_fusion_contact_palm']:.4f}, "
        f"MPJPE={m['mpjpe']:.4f}, Root={m['root_trans_err']:.4f}, "
        f"Jit={m['jitter']:.4f}, ObjJit={m['obj_jitter']:.4f}",
        flush=True,
    )


def prepare_protocol() -> dict:
    assert DATA_MANIFEST.is_file(), f"Run prepare_cvpr_canonical_data.py first: missing {DATA_MANIFEST}"
    manifest = read_json(DATA_MANIFEST)
    datasets_cfg = {}
    for ds in DATASETS_ORDER:
        configs, budget = build_configs(ds, manifest)
        datasets_cfg[ds] = {"configs": configs, "budget": budget, "data": manifest[ds]}
    protocol = {
        "created_at": now(),
        "method": "IMU-HOI++ latest (v5ar + v2c_lg_static_biclose + SE(2) refine, W=60, vel_w=1, BF16)",
        "noise": "CVPR EgoIMU Gaussian std=0.1 on all 9 channels (train & val), clean eval, synthetic IMHD obj_imu",
        "checkpoint_policy": "Fixed epochs, no early stopping; primary `final` has zero test-split leakage (HP/final->VC/final->OT/final->Joint/final); `best` supplementary",
        "eval_policy": "Offline + Online (W=60, D=10, chunk=16, batch=48) x both HOI metrics (egoimu & contact_palm)",
        "datasets": datasets_cfg,
    }
    write_json(OUT_ROOT / "protocol.json", protocol)
    if not (OUT_ROOT / "status.json").exists():
        write_json(OUT_ROOT / "status.json", {"status": "prepared", "updated_at": now(), "jobs": {}})
    print(f"Protocol written: {OUT_ROOT / 'protocol.json'}", flush=True)
    for ds in DATASETS_ORDER:
        print(f"  {ds}: {json.dumps(datasets_cfg[ds]['budget'])}", flush=True)
    return protocol


def run_preflight(datasets: list[str]) -> None:
    prepare_protocol()
    results = {}
    for ds in datasets:
        results[ds] = {}
        for phase in PHASES:
            check_gpu_free_mib(4000)
            log_path = OUT_ROOT / "preflight" / ds / phase / "smoke.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(
                    [str(PYTHON), "-u", __file__, "smoke", "--dataset", ds, "--phase", phase],
                    cwd=IMUHOI_ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            res = read_json(OUT_ROOT / "preflight" / ds / phase / "smoke.json")
            assert res["status"] == "passed"
            results[ds][phase] = res
            print(f"[PREFLIGHT OK] {ds}/{phase}: step={res['step_seconds']}s, peak={res['peak_reserved_mib']} MiB", flush=True)
    write_json(OUT_ROOT / "preflight.json", {"status": "passed", "finished_at": now(), "results": results})
    print("ALL PREFLIGHT CHECKS PASSED!", flush=True)


def run_campaign(datasets: list[str]) -> None:
    if not (OUT_ROOT / "protocol.json").exists():
        prepare_protocol()
    lock_f = (OUT_ROOT / "queue.lock").open("w")
    fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = read_json(OUT_ROOT / "status.json")
    state.update(status="running", pid=os.getpid(), error=None, updated_at=now())
    write_json(OUT_ROOT / "status.json", state)

    jobs = []
    for ds in datasets:
        for phase in PHASES:
            jobs.append(
                (
                    f"{ds}_{phase}",
                    [str(PYTHON), "-u", __file__, "worker", "--dataset", ds, "--phase", phase],
                    OUT_ROOT / "runs" / ds / phase / "completed.json",
                )
            )
        for tag in ("final", "best"):
            for mode in ("offline", "online"):
                jobs.append(
                    (
                        f"{ds}_eval_{mode}_{tag}",
                        [
                            str(PYTHON),
                            "-u",
                            __file__,
                            "eval",
                            "--dataset",
                            ds,
                            "--mode",
                            mode,
                            "--tag",
                            tag,
                        ],
                        OUT_ROOT / "evals" / ds / f"eval_{mode}_{tag}.json",
                    )
                )

    logs_dir = OUT_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    try:
        for name, cmd, done_marker in jobs:
            if done_marker.exists():
                state["jobs"].setdefault(name, {"status": "complete"})
                continue
            gpu = check_gpu_free_mib(4000)
            state.update(status="running", active_job=name, gpu=gpu, updated_at=now())
            state["jobs"][name] = {"status": "running", "started_at": now(), "cmd": cmd}
            write_json(OUT_ROOT / "status.json", state)
            print(f"\n>>> Starting {name} (GPU free={gpu['free_mib']} MiB)", flush=True)
            t0 = time.monotonic()
            with (logs_dir / f"{name}.log").open("a", encoding="utf-8") as log:
                proc = subprocess.Popen(
                    cmd,
                    cwd=IMUHOI_ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={
                        **os.environ,
                        "PYTHONUNBUFFERED": "1",
                        "OMP_NUM_THREADS": "4",
                        "MKL_NUM_THREADS": "4",
                        "PYTHONHASHSEED": "42",
                    },
                )
                state["child_pid"] = proc.pid
                write_json(OUT_ROOT / "status.json", state)
                rc = proc.wait()
            elapsed = round(time.monotonic() - t0, 1)
            if rc != 0 or not done_marker.exists():
                raise RuntimeError(f"Job {name} failed (rc={rc}); check {logs_dir / f'{name}.log'}")
            state["jobs"][name].update(status="complete", finished_at=now(), elapsed_seconds=elapsed)
            state.update(updated_at=now(), child_pid=None)
            write_json(OUT_ROOT / "status.json", state)
            print(f"<<< Finished {name} in {elapsed}s", flush=True)
        state.update(status="complete", active_job=None, child_pid=None, updated_at=now())
        write_json(OUT_ROOT / "status.json", state)
    except Exception as exc:
        state.update(status="failed", error=str(exc), updated_at=now())
        if state.get("active_job") in state.get("jobs", {}):
            state["jobs"][state["active_job"]].update(status="failed", error=str(exc))
        write_json(OUT_ROOT / "status.json", state)
        raise


def main() -> None:
    assert Path(sys.executable).resolve() == PYTHON.resolve(), f"Use {PYTHON}"
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(hard, 65536)), hard))
    os.chdir(IMUHOI_ROOT)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "worker", "smoke", "eval", "run"))
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS_ORDER), choices=list(DATASETS_ORDER))
    parser.add_argument("--dataset", choices=list(DATASETS_ORDER))
    parser.add_argument("--phase", choices=list(PHASES))
    parser.add_argument("--mode", choices=("offline", "online"))
    parser.add_argument("--tag", choices=("final", "best"))
    args = parser.parse_args()

    if args.action == "prepare":
        prepare_protocol()
    elif args.action == "preflight":
        run_preflight(args.datasets)
    elif args.action in ("worker", "smoke"):
        assert args.dataset and args.phase
        check_gpu_free_mib(4000)
        run_worker(args.dataset, args.phase, smoke=(args.action == "smoke"))
    elif args.action == "eval":
        assert args.dataset and args.mode and args.tag
        check_gpu_free_mib(4000)
        run_eval_checked(args.dataset, args.mode, args.tag)
    elif args.action == "run":
        run_campaign(args.datasets)


if __name__ == "__main__":
    main()
