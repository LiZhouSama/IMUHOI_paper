#!/usr/bin/env python3
"""Run latest IMU-HOI++ (Unified 5-DS Joint + Route B2-Gate 135D) on real-captured
badminton sequences (7 IMUs + t=0 initial state only) and render 3-panel simultaneous
GT vs Prediction MP4 videos and keyframe comparison PNGs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.pop("IMUHOI_NOISE_MODEL", None)
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
if int(str(np.__version__).split(".")[0]) < 2:
    import numpy.core
    import numpy.core.multiarray
    import numpy.core.numeric
    import numpy.core.umath
    for _mod_name, _mod_obj in list(sys.modules.items()):
        if _mod_name == "numpy.core" or _mod_name.startswith("numpy.core."):
            sys.modules.setdefault("numpy._core" + _mod_name[len("numpy.core"):], _mod_obj)
import pyrender
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont
from pytorch3d.transforms import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import (  # noqa: E402
    FRAME_RATE,
    _REDUCED_INDICES,
    _REDUCED_POSE_NAMES,
    _SENSOR_POS_INDICES,
    _SENSOR_ROT_INDICES,
    _VEL_SELECTION_INDICES,
    load_config,
)
from dataset.dataset_IMUHOI import _compute_joint_velocity_root  # noqa: E402
from eval_IMUHOI import (  # noqa: E402
    _build_published_object_trans,
    _to_smpl24_joint_positions,
)
from human_body_prior.body_model.body_model import BodyModel  # noqa: E402
from model.rnn.imuhoi_model import load_model  # noqa: E402
from utils.human_pose import (  # noqa: E402
    clamp_num_betas,
    select_hand_anchor_positions,
)
from utils.rotation_conversions import (  # noqa: E402
    matrix_to_axis_angle as canonical_matrix_to_axis_angle,
)
from utils.utils import _central_diff  # noqa: E402


# --- Official Unified 5-DS Joint IMU-HOI++ + Route B2-Gate (135D, tau=5s) ---
UNIFIED_ROOT = PROJECT_ROOT / "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204"
UNIFIED_CFG = UNIFIED_ROOT / "configs/colab/u_noitom_ot_full.yaml"
UNIFIED_HP_CKPT = UNIFIED_ROOT / "unified/noitom/hp/human_pose_12041850_unified_noitom_hp/best.pt"
UNIFIED_VC_CKPT = (
    UNIFIED_ROOT
    / "unified/noitom/ot_full/object_trans_v2_12042032_unified_noitom_ot_full/final_velocity_contact.pt"
)
UNIFIED_OT_CKPT = (
    UNIFIED_ROOT
    / "unified/noitom/ot_full/object_trans_v2_12042032_unified_noitom_ot_full/final_object_trans.pt"
)
UNIFIED_B2_CKPT = Path(
    "/mnt/c/Users/Lizhou/.gemini/antigravity/brain/b2e797e5-4012-464a-bf88-8c899b443f6e/"
    "scratch/b2_gate_t1_ckpts/unified_joint_5ds_b2_leaky.pt"
)
B2_SCRATCH_DIR = Path(
    "/mnt/c/Users/Lizhou/.gemini/antigravity/brain/b2e797e5-4012-464a-bf88-8c899b443f6e/scratch"
)
SMPLH_NEUTRAL_PATH = PROJECT_ROOT / "datasets/smpl_models/smplh/neutral/model.npz"

DEFAULT_DATA_DIR = PROJECT_ROOT / "outputs/badminton_eval_20261217/data"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "outputs/badminton_eval_20261217/results"
DEFAULT_RENDERS_DIR = PROJECT_ROOT / "outputs/badminton_eval_20261217/renders"

ORIGIN_Z_OFFSETS = {
    "palm": 0.0,
    "butt": 0.07,
}
RACKET_TIP_Z_FROM_HANDLE = -0.6644  # meters along local -Z in R_sensor frame

# Palette (RGBA float32)
COLOR_GT_HUMAN = (0.34, 0.52, 0.78, 1.0)       # slate blue
COLOR_GT_RACKET = (0.06, 0.76, 0.80, 1.0)      # bright cyan/teal
COLOR_PRED_HUMAN = (0.93, 0.65, 0.28, 1.0)     # warm gold/amber
COLOR_PRED_RACKET = (0.95, 0.28, 0.14, 1.0)    # vivid orange-red
GT_GHOST_ALPHA = 0.44


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _strip_net_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        (k[4:] if k.startswith("net.") else k): v
        for k, v in state_dict.items()
    }


def _extract_state_dict(raw: Any) -> Dict[str, torch.Tensor]:
    if not isinstance(raw, dict):
        raise ValueError("Checkpoint does not contain a dictionary.")
    for key in ("ema_state_dict", "module_state_dict", "object_trans_state_dict", "model_state_dict", "state_dict"):
        val = raw.get(key)
        if isinstance(val, dict):
            return val
    return raw


def load_unified_b2_model(device: torch.device) -> Tuple[Any, Any]:
    """Path A: Native in-model Unified 5-DS Joint IMU-HOI++ + Route B2-Gate (135D, tau=5s)."""
    for path in (UNIFIED_CFG, UNIFIED_HP_CKPT, UNIFIED_VC_CKPT, UNIFIED_OT_CKPT, UNIFIED_B2_CKPT):
        if not path.is_file():
            raise FileNotFoundError(f"Required checkpoint/config missing: {path}")

    cfg = load_config(str(UNIFIED_CFG))
    cfg.device = str(device)
    cfg.gpus = [device.index if device.index is not None else 0] if device.type == "cuda" else []
    cfg.body_model_path = str(SMPLH_NEUTRAL_PATH)
    if isinstance(cfg.get("body_model_paths"), dict):
        cfg.body_model_paths["smplh"] = str(SMPLH_NEUTRAL_PATH)
    cfg.enable_ot_refine = True
    cfg.refine_coord_frame = "b2_gate"
    cfg.refine_leaky_tau_sec = 5.0

    # Do NOT pass object_trans to load_model so _align_config_refine_coord_frame does not
    # downgrade refine_coord_frame from 'b2_gate' back to 'world'.
    model = load_model(
        cfg,
        device,
        no_trans=False,
        module_paths={
            "human_pose": str(UNIFIED_HP_CKPT),
            "velocity_contact": str(UNIFIED_VC_CKPT),
        },
        object_trans_arch="v2",
        velocity_contact_arch="v5",
    )

    ot_mod = model.object_trans_module
    raw_ot = torch.load(str(UNIFIED_OT_CKPT), map_location=device, weights_only=False)
    ot_sd = _extract_state_dict(raw_ot)
    ot_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ot_sd.items()}
    # Merge base OT weights (dropping legacy monolithic refine_head) with B2-Gate heads
    b2_ck = torch.load(str(UNIFIED_B2_CKPT), map_location=device, weights_only=False)
    pos_sd = _strip_net_prefix(b2_ck["pos_head"])
    vel_raw = b2_ck["vel_head"] if "vel_head" in b2_ck else b2_ck["vel_heads"]["b2_full135"]
    vel_sd = _strip_net_prefix(vel_raw)
    gamma = float(b2_ck["gamma"])

    ot_sd_merged = {
        k: v for k, v in ot_sd.items()
        if not k.startswith("refine_head.")
        and k not in ("_refine_coord_frame_code", "_refine_leaky_gamma")
    }
    for k, v in pos_sd.items():
        ot_sd_merged[f"refine_pos_head.{k}"] = v
    for k, v in vel_sd.items():
        ot_sd_merged[f"refine_vel_head.{k}"] = v
    ot_sd_merged["_refine_coord_frame_code"] = torch.tensor(3, dtype=torch.int64, device=device)
    ot_sd_merged["_refine_leaky_gamma"] = torch.tensor(gamma, dtype=torch.float32, device=device)
    ot_mod.load_state_dict(ot_sd_merged, strict=True)
    ot_mod.refine_leaky_gamma = gamma
    ot_mod._b2_toeplitz_cache.clear()

    assert int(ot_mod._ot_ablation_code.item()) == 210, f"Expected ablation code 210, got {ot_mod._ot_ablation_code}"
    assert ot_mod.refine_coord_frame == "b2_gate"
    assert int(ot_mod._refine_coord_frame_code.item()) == 3
    model.eval()
    return model, cfg


def build_inference_data_dict(
    seq: Dict[str, Any],
    origin: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Build strict 7-IMU + t=0 initial state input dictionary (zero GT used for t > 0)."""
    if origin not in ORIGIN_Z_OFFSETS:
        raise ValueError(f"Unknown origin {origin!r}; expected one of {list(ORIGIN_Z_OFFSETS)}")

    human_imu = torch.as_tensor(seq["human_imu"], dtype=torch.float32)  # [T, 6, 9]
    obj_imu = torch.as_tensor(seq["obj_imu"], dtype=torch.float32)      # [T, 9]
    T = int(human_imu.shape[0])
    assert human_imu.shape == (T, 6, 9), f"Unexpected human_imu shape: {tuple(human_imu.shape)}"
    assert obj_imu.shape == (T, 9), f"Unexpected obj_imu shape: {tuple(obj_imu.shape)}"

    trans = torch.as_tensor(seq["trans"], dtype=torch.float32)  # [T, 3]
    pos_22 = torch.as_tensor(seq["position_global_full_gt_world"], dtype=torch.float32)[:, :22, :]
    rot_22 = torch.as_tensor(seq["rotation_global"], dtype=torch.float32)[:, :22, :, :]
    obj_trans_key = "obj_trans_gt_palm" if origin == "palm" else "obj_trans_gt_butt"
    obj_trans_gt = torch.as_tensor(seq[obj_trans_key], dtype=torch.float32)  # [T, 3]

    # Initial t=0 reduced pose (root-relative 6D for the 10 reduced joints)
    rot_0 = rot_22[0:1]  # [1, 22, 3, 3]
    ori_glb_reduced_0 = rot_0[:, _REDUCED_INDICES]  # [1, 10, 3, 3]
    ori_root_reduced_0 = rot_0[:, :1].transpose(-1, -2).matmul(ori_glb_reduced_0)
    p_init = matrix_to_rotation_6d(ori_root_reduced_0.reshape(-1, 3, 3)).reshape(
        1, len(_REDUCED_POSE_NAMES), 6
    )

    # Initial t=0 velocities: use finite difference at t=0 (matches IMUDataset._central_diff at t=0;
    # automatically ~0 when stationary at t=0, and physically accurate if starting mid-rally).
    rhand_contact_0 = bool(torch.as_tensor(seq["rhand_contact"])[0].item())
    obj_move_0 = bool(torch.as_tensor(seq["obj_move_gt"])[0].item())
    if T >= 2:
        vel_root_0 = _compute_joint_velocity_root(rot_22[:2], pos_22[:2], FRAME_RATE)[0]  # [22, 3]
        vel_sel = (
            _VEL_SELECTION_INDICES.tolist()
            if isinstance(_VEL_SELECTION_INDICES, torch.Tensor)
            else list(_VEL_SELECTION_INDICES)
        )
        v_init = vel_root_0[vel_sel].unsqueeze(0)  # [1, 6, 3]
        sensor_vel_glb_0 = _central_diff(pos_22[:2, _SENSOR_POS_INDICES, :], 1.0 / FRAME_RATE)[0]  # [6, 3]
        hand_vel_glb_init = sensor_vel_glb_0[-2:].unsqueeze(0)  # [1, 2, 3] (wrists 20, 21)
        obj_vel_init = _central_diff(obj_trans_gt[:2], 1.0 / FRAME_RATE)[0].unsqueeze(0)  # [1, 3]
    else:
        v_init = torch.zeros(1, 6, 3, dtype=torch.float32)
        hand_vel_glb_init = torch.zeros(1, 2, 3, dtype=torch.float32)
        obj_vel_init = torch.zeros(1, 3, dtype=torch.float32)

    contact_init = torch.tensor([[0.0, float(rhand_contact_0), float(obj_move_0)]], dtype=torch.float32)

    return {
        "human_imu": human_imu.unsqueeze(0).to(device),
        "obj_imu": obj_imu.unsqueeze(0).to(device),
        "v_init": v_init.to(device),
        "p_init": p_init.to(device),
        "trans_init": trans[0:1].to(device),
        "obj_trans_init": obj_trans_gt[0:1].to(device),
        "obj_vel_init": obj_vel_init.to(device),
        "hand_vel_glb_init": hand_vel_glb_init.to(device),
        "contact_init": contact_init.to(device),
        "has_object": torch.ones(1, dtype=torch.bool, device=device),
        "body_model_type": "smplh",
    }


@torch.inference_mode()
def run_native_inference(
    model,
    data_dict: Dict[str, Any],
    origin: str,
    online_window: int = 60,
    online_lookahead: int = 10,
    online_chunk: int = 16,
) -> Dict[str, Any]:
    """Run online IMU-HOI++ inference and derive published object & SMPL-H human predictions."""
    t0 = time.monotonic()
    outputs = model.inference(
        data_dict,
        gt_targets=None,
        use_object_data=True,
        compute_fk=False,
        refine_human=True,
        inference_mode="online",
        online_window=online_window,
        online_lookahead=online_lookahead,
        online_chunk=online_chunk,
    )
    elapsed_s = time.monotonic() - t0

    p_pred = outputs["p_pred"][0]                  # [T_pub, 60]
    root_trans = outputs["root_trans_pred"][0]     # [T_pub, 3]
    T_pub = int(p_pred.shape[0])

    s1_root = outputs["stage1_root_trans_pred"][0, :T_pub]
    s1_palms = outputs["stage1_pred_palm_glb_pos"][0, :T_pub]
    pred_joints24 = outputs["pred_joints_global"][0, :T_pub]
    pred_palms = outputs["pred_palm_glb_pos"][0, :T_pub]

    # Reconstruct local axis-angle pose from refined p_pred + smoothed FK sensor orientations
    hm = model.human_pose_module
    ori_6d = hm.fk_orientation_6d(data_dict["human_imu"])[0, :T_pub]
    ori_mat = rotation_6d_to_matrix(ori_6d.reshape(-1, 6)).reshape(T_pub, 6, 3, 3)
    full_glb = hm._reduced_glb_6d_to_full_glb_mat(
        p_pred.reshape(T_pub, len(_REDUCED_POSE_NAMES), 6),
        ori_mat[:, : len(_SENSOR_ROT_INDICES)],
    )
    local_rot = hm._global2local(full_glb, hm._chain_parents())
    pose_aa = canonical_matrix_to_axis_angle(
        local_rot.reshape(-1, 3, 3).double()
    ).float().reshape(T_pub, 24, 3)
    pred_root_orient = pose_aa[:, 0, :]
    pred_pose_body = pose_aa[:, 1:22, :].reshape(T_pub, 63)

    # Published object translation via _build_published_object_trans (exact eval_IMUHOI protocol)
    raw_obj = outputs["pred_obj_trans"][0, :T_pub]

    def _opt(key: str) -> Optional[torch.Tensor]:
        val = outputs.get(key)
        return val[0, :T_pub] if isinstance(val, torch.Tensor) and val.dim() >= 2 else None

    pub_obj = _build_published_object_trans(
        raw_obj,
        s1_palms,
        pred_palms,
        _opt("pred_lhand_obj_trans"),
        _opt("pred_rhand_obj_trans"),
        _opt("pred_imu_obj_trans"),
        _opt("pred_static_obj_trans"),
        _opt("gating_weights"),
    )

    # Map predicted tracked origin back to physical handle center
    obj_imu_pub = data_dict["obj_imu"][0, :T_pub]
    obj_rot = rotation_6d_to_matrix(obj_imu_pub[:, 3:9].reshape(-1, 6)).reshape(T_pub, 3, 3)
    z_off = ORIGIN_Z_OFFSETS[origin]
    z_vec = torch.tensor([0.0, 0.0, z_off], device=pub_obj.device, dtype=pub_obj.dtype)
    pred_handle = pub_obj - torch.einsum("tij,j->ti", obj_rot, z_vec)

    return {
        "T_pub": T_pub,
        "origin": origin,
        "z_off": z_off,
        "elapsed_s": elapsed_s,
        "p_pred": p_pred.detach().cpu().float(),
        "stage1_p_pred": outputs["stage1_p_pred"][0, :T_pub].detach().cpu().float(),
        "root_trans": root_trans.detach().cpu().float(),
        "stage1_root_trans": s1_root.detach().cpu().float(),
        "root_orient": pred_root_orient.detach().cpu().float(),
        "pose_body": pred_pose_body.detach().cpu().float(),
        "full_glb_rotmat": full_glb.detach().cpu().float(),
        "joints24": pred_joints24.detach().cpu().float(),
        "joints_local": outputs["pred_joints_local"][0, :T_pub].detach().cpu().float(),
        "palms": pred_palms.detach().cpu().float(),
        "stage1_palms": s1_palms.detach().cpu().float(),
        "obj_trans_pub": pub_obj.detach().cpu().float(),
        "obj_trans_raw": raw_obj.detach().cpu().float(),
        "pred_handle": pred_handle.detach().cpu().float(),
        "obj_rot": obj_rot.detach().cpu().float(),
        "contact_prob": outputs["pred_hand_contact_prob"][0, :T_pub].detach().cpu().float(),
        "gating_weights": _opt("gating_weights").detach().cpu().float() if _opt("gating_weights") is not None else None,
        "obj_vel": _opt("pred_obj_vel").detach().cpu().float() if _opt("pred_obj_vel") is not None else None,
        "pred_rhand_lb": _opt("pred_rhand_lb").detach().cpu().float() if _opt("pred_rhand_lb") is not None else None,
        "raw_outputs_for_parity": {
            k: outputs[k][0, :T_pub].detach().cpu().float()
            for k in (
                "pred_obj_trans",
                "pred_obj_vel",
                "gating_weights",
                "pred_hand_contact_prob",
                "stage1_pred_palm_glb_pos",
                "stage1_root_trans_pred",
                "stage1_p_pred",
            )
            if k in outputs and isinstance(outputs[k], torch.Tensor)
        },
    }


@torch.inference_mode()
def verify_path_a_vs_path_b(
    pred_payload: Dict[str, Any],
    data_dict: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    """Verify Path A (native in-model b2_gate) matches Path B (run_t1_remaining_b2.run_online_b2_135)."""
    if str(B2_SCRATCH_DIR) not in sys.path:
        sys.path.insert(0, str(B2_SCRATCH_DIR))
    import run_b2_gate_all25 as b2  # type: ignore
    import run_t1_remaining_b2 as t1  # type: ignore

    ck = torch.load(str(UNIFIED_B2_CKPT), map_location=device, weights_only=False)
    pos_head = b2.DecoupledPoseYHead().to(device).eval()
    pos_head.load_state_dict(ck["pos_head"])
    vel_head = b2.LeakyGatedVelHead(135, gamma=float(ck["gamma"])).to(device).eval()
    vel_head.load_state_dict(ck["vel_head"])

    T_pub = int(pred_payload["T_pub"])
    sample_stub = {
        "human_imu": data_dict["human_imu"][0, :T_pub].detach().cpu(),
        "obj_imu": data_dict["obj_imu"][0, :T_pub].detach().cpu(),
        "has_object": True,
    }
    b2_pose, b2_root = t1.run_online_b2_135(
        pos_head, vel_head, pred_payload["raw_outputs_for_parity"], sample_stub, device, T_pub, stress_se2=False
    )

    a_pose = pred_payload["p_pred"].to(device)
    a_root = pred_payload["root_trans"].to(device)
    # Frames [0, T_pub - 10): identical 60-frame causal sliding windows in both Path A and Path B.
    # (For the final 10 frames [T_pub-10, T_pub), Path B's helper extends window -1 past index 59
    # whereas Path A advances the 60-frame sliding window cleanly over all T_pub frames.)
    n_exact = max(1, T_pub - 10)
    pose_diff_exact = float((a_pose[:n_exact] - b2_pose[:n_exact]).abs().max().item())
    root_diff_exact_cm = float((a_root[:n_exact] - b2_root[:n_exact]).abs().max().item() * 100.0)
    pose_diff_full = float((a_pose - b2_pose).abs().max().item())
    root_diff_full_cm = float((a_root - b2_root).abs().max().item() * 100.0)
    return {
        "n_exact_frames": n_exact,
        "T_pub": T_pub,
        "max_pose_diff_exact": pose_diff_exact,
        "max_root_diff_exact_cm": root_diff_exact_cm,
        "max_pose_diff_full": pose_diff_full,
        "max_root_diff_full_cm": root_diff_full_cm,
    }


def _binary_metrics(pred_bool: np.ndarray, gt_bool: np.ndarray) -> Dict[str, float]:
    pred_b = pred_bool.astype(bool)
    gt_b = gt_bool.astype(bool)
    tp = int(np.sum(pred_b & gt_b))
    fp = int(np.sum(pred_b & ~gt_b))
    fn = int(np.sum(~pred_b & gt_b))
    tn = int(np.sum(~pred_b & ~gt_b))
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    return {
        "f1": float(f1 * 100.0),
        "precision": float(prec * 100.0),
        "recall": float(rec * 100.0),
        "acc": float(acc * 100.0),
    }


def _jitter_mm(pos_m: np.ndarray) -> float:
    if pos_m.shape[0] < 3:
        return 0.0
    acc = pos_m[2:] - 2.0 * pos_m[1:-1] + pos_m[:-2]
    return float(np.linalg.norm(acc, axis=-1).mean() * 1000.0)


def compute_sequence_metrics(
    seq: Dict[str, Any],
    pred: Dict[str, Any],
    human_module,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute full-sequence and held-only metrics on common handle-center physical geometry."""
    T = int(pred["T_pub"])
    gt_joints22 = torch.as_tensor(seq["position_global_full_gt_world"], dtype=torch.float32)[:T, :22, :]
    gt_joints24 = torch.as_tensor(seq["position_global_24_gt_world"], dtype=torch.float32)[:T, :24, :]
    gt_trans = torch.as_tensor(seq["trans"], dtype=torch.float32)[:T]
    gt_pose = torch.as_tensor(seq["pose"], dtype=torch.float32)[:T]  # [T, 66]
    gt_handle = torch.as_tensor(seq["obj_trans_gt_palm"], dtype=torch.float32)[:T]
    gt_rpalm_5j = torch.as_tensor(seq["rhand_palm_5j"], dtype=torch.float32)[:T]
    gt_rpalm_24 = gt_joints24[:, 23, :]
    gt_rhand_c = torch.as_tensor(seq["rhand_contact"]).bool()[:T].numpy()
    gt_obj_move = torch.as_tensor(seq["obj_move_gt"]).bool()[:T].numpy()

    pred_joints24 = pred["joints24"][:T]
    pred_jloc = pred["joints_local"][:T]
    pred_root = pred["root_trans"][:T]
    pred_handle = pred["pred_handle"][:T]
    pred_rpalm_24 = pred["palms"][:T, 1, :]  # right palm anchor (SMPL-24 joint 23)
    obj_rot = pred["obj_rot"][:T]

    # Racket tip positions in world coordinates (handle + R_obj @ [0, 0, -0.6644])
    tip_local = torch.tensor([0.0, 0.0, RACKET_TIP_Z_FROM_HANDLE], dtype=torch.float32)
    tip_off_w = torch.einsum("tij,j->ti", obj_rot, tip_local)
    pred_tip = pred_handle + tip_off_w
    gt_tip = gt_handle + tip_off_w

    # Per-frame error arrays (cm / deg)
    pred_jloc_rel22 = pred_jloc[:, :22] - pred_jloc[:, 0:1]
    gt_jloc_rel22 = gt_joints22[:, :22] - gt_joints22[:, 0:1]
    j22_per_joint_err = (pred_jloc_rel22 - gt_jloc_rel22).norm(dim=-1).numpy() * 100.0  # [T, 22]
    mpjpe22_f = j22_per_joint_err.mean(axis=-1)
    l_elbow_err_f = j22_per_joint_err[:, 18]
    r_elbow_err_f = j22_per_joint_err[:, 19]
    mpjpe24_f = (
        (pred_jloc[:, :24] - pred_jloc[:, 0:1]) - (gt_joints24[:, :24] - gt_joints24[:, 0:1])
    ).norm(dim=-1).mean(dim=-1).numpy() * 100.0

    # MPJRE (matching eval_IMUHOI / run_b2_gate_all25 compute_mpjre: mean abs axis-angle diff over 21 body joints)
    pred_body_aa = pred["pose_body"][:T].reshape(T, 21, 3)
    gt_body_aa = gt_pose[:, 3:66].reshape(T, 21, 3)
    mpjre_f = (gt_body_aa - pred_body_aa).abs().mean(dim=(1, 2)).numpy() * (180.0 / math.pi)
    # Also geodesic MPJRE (deg) for completeness
    R_pred_loc = axis_angle_to_matrix(pred_body_aa.reshape(-1, 3)).reshape(T, 21, 3, 3)
    R_gt_loc = axis_angle_to_matrix(gt_body_aa.reshape(-1, 3)).reshape(T, 21, 3, 3)
    R_rel = torch.matmul(R_gt_loc.transpose(-1, -2), R_pred_loc)
    cos_ang = ((R_rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    mpjre_geo_f = torch.rad2deg(torch.acos(cos_ang)).mean(dim=-1).numpy()

    root_diff = pred_root - gt_trans
    root_err_f = root_diff.norm(dim=-1).numpy() * 100.0
    root_xz_f = root_diff[:, [0, 2]].norm(dim=-1).numpy() * 100.0
    root_y_f = root_diff[:, 1].abs().numpy() * 100.0

    rpalm_err_24_f = (pred_rpalm_24 - gt_rpalm_24).norm(dim=-1).numpy() * 100.0
    rpalm_err_5j_f = (pred_rpalm_24 - gt_rpalm_5j).norm(dim=-1).numpy() * 100.0

    handle_err_f = (pred_handle - gt_handle).norm(dim=-1).numpy() * 100.0
    tip_err_f = (pred_tip - gt_tip).norm(dim=-1).numpy() * 100.0

    # HOI relative error: ||(pred_handle - pred_rpalm) - (gt_handle - gt_rpalm)||
    hoi_err_24_f = ((pred_handle - pred_rpalm_24) - (gt_handle - gt_rpalm_24)).norm(dim=-1).numpy() * 100.0
    hoi_err_5j_f = ((pred_handle - pred_rpalm_24) - (gt_handle - gt_rpalm_5j)).norm(dim=-1).numpy() * 100.0

    cprob = pred["contact_prob"][:T].numpy()
    pred_l_05 = cprob[:, 0] > 0.5
    pred_r_05 = cprob[:, 1] > 0.5
    pred_r_15 = cprob[:, 1] > 0.15
    pred_m_05 = cprob[:, 2] > 0.5

    def _agg(mask: Optional[np.ndarray]) -> Dict[str, float]:
        if mask is not None and not np.any(mask):
            return {}
        sl = slice(None) if mask is None else mask
        return {
            "frames": int(T if mask is None else np.sum(mask)),
            "mpjpe_22_cm": float(np.mean(mpjpe22_f[sl])),
            "mpjpe_24_cm": float(np.mean(mpjpe24_f[sl])),
            "l_elbow_err_cm": float(np.mean(l_elbow_err_f[sl])),
            "r_elbow_err_cm": float(np.mean(r_elbow_err_f[sl])),
            "mpjre_deg": float(np.mean(mpjre_f[sl])),
            "mpjre_geo_deg": float(np.mean(mpjre_geo_f[sl])),
            "root_err_cm": float(np.mean(root_err_f[sl])),
            "root_xz_cm": float(np.mean(root_xz_f[sl])),
            "root_y_cm": float(np.mean(root_y_f[sl])),
            "rpalm_err_cm": float(np.mean(rpalm_err_24_f[sl])),
            "rpalm_err_5j_cm": float(np.mean(rpalm_err_5j_f[sl])),
            "handle_obj_err_cm": float(np.mean(handle_err_f[sl])),
            "racket_tip_err_cm": float(np.mean(tip_err_f[sl])),
            "hoi_err_cm": float(np.mean(hoi_err_24_f[sl])),
            "hoi_err_5j_cm": float(np.mean(hoi_err_5j_f[sl])),
            "pred_rhand_obj_dist_cm": float(
                np.mean((pred_handle - pred_rpalm_24).norm(dim=-1).numpy()[sl] * 100.0)
            ),
            "pred_rhand_lb_cm": (
                float(np.mean(pred["pred_rhand_lb"][:T].numpy()[sl] * 100.0))
                if pred.get("pred_rhand_lb") is not None
                else float("nan")
            ),
        }

    metrics = {
        "seq_name": str(seq.get("seq_name", "")),
        "origin": pred["origin"],
        "z_off_m": float(pred["z_off"]),
        "T_raw": int(seq["human_imu"].shape[0]),
        "T_pub": T,
        "elapsed_s": round(float(pred["elapsed_s"]), 3),
        "held_ratio_pct": float(gt_rhand_c.mean() * 100.0),
        "pred_lhand_contact_pct_05": float(pred_l_05.mean() * 100.0),
        "pred_rhand_contact_pct_05": float(pred_r_05.mean() * 100.0),
        "pred_rhand_contact_pct_15": float(pred_r_15.mean() * 100.0),
        "pred_obj_move_pct_05": float(pred_m_05.mean() * 100.0),
        "rhand_contact_th05": _binary_metrics(pred_r_05, gt_rhand_c),
        "rhand_contact_th15": _binary_metrics(pred_r_15, gt_rhand_c),
        "obj_move_th05": _binary_metrics(pred_m_05, gt_obj_move),
        "hum_jitter_mm": _jitter_mm(pred_joints24[:, :22].numpy()),
        "obj_jitter_mm": _jitter_mm(pred_handle.numpy()),
        "full": _agg(None),
        "held": _agg(gt_rhand_c),
        "unheld": _agg(~gt_rhand_c),
    }

    per_frame = {
        "mpjpe22_cm": mpjpe22_f,
        "mpjpe24_cm": mpjpe24_f,
        "l_elbow_err_cm": l_elbow_err_f,
        "r_elbow_err_cm": r_elbow_err_f,
        "root_err_cm": root_err_f,
        "rpalm_err_cm": rpalm_err_24_f,
        "handle_err_cm": handle_err_f,
        "tip_err_cm": tip_err_f,
        "hoi_err_cm": hoi_err_24_f,
        "gt_rhand_contact": gt_rhand_c,
        "pred_rhand_prob": cprob[:, 1],
        "pred_lhand_prob": cprob[:, 0],
        "pred_obj_move_prob": cprob[:, 2],
    }
    return metrics, per_frame


# ======================== 3-Panel Offscreen Rendering ========================

def load_display_racket_mesh(mesh_path: Path, max_faces: int = 12000) -> Tuple[np.ndarray, np.ndarray]:
    m = trimesh.load(str(mesh_path), force="mesh")
    if isinstance(m, trimesh.Scene):
        m = m.dump(concatenate=True)
    if max_faces > 0 and len(m.faces) > max_faces:
        try:
            m_dec = m.simplify_quadric_decimation(max_faces)
            if m_dec is not None and len(m_dec.faces) > 100:
                m = m_dec
        except Exception:
            pass
    return np.asarray(m.vertices, dtype=np.float32), np.asarray(m.faces, dtype=np.int32)


def make_checker_floor(cx: float, cz: float, y: float = 0.0, half_extent: float = 5.0, tile: float = 0.5) -> pyrender.Mesh:
    """Create a crisp light studio checkerboard floor mesh at height y."""
    nx = max(2, int(round((2.0 * half_extent) / tile)))
    x0 = math.floor((cx - half_extent) / tile) * tile
    z0 = math.floor((cz - half_extent) / tile) * tile
    verts, faces, colors = [], [], []
    c_light = np.array([210, 216, 226, 255], dtype=np.uint8)
    c_dark = np.array([176, 186, 202, 255], dtype=np.uint8)
    idx = 0
    for ix in range(nx):
        xa = x0 + ix * tile
        xb = xa + tile
        for iz in range(nx):
            za = z0 + iz * tile
            zb = za + tile
            verts.extend([[xa, y, za], [xb, y, za], [xb, y, zb], [xa, y, zb]])
            faces.extend([[idx, idx + 2, idx + 1], [idx, idx + 3, idx + 2]])
            col = c_light if ((ix + iz) % 2 == 0) else c_dark
            colors.extend([col, col, col, col])
            idx += 4
    tm = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        vertex_colors=np.asarray(colors, dtype=np.uint8),
        process=False,
    )
    mat = pyrender.MetallicRoughnessMaterial(metallicFactor=0.0, roughnessFactor=0.95)
    return pyrender.Mesh.from_trimesh(tm, material=mat, smooth=False)


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    z = eye - target
    z = z / (np.linalg.norm(z) + 1e-8)
    x = np.cross(up, z)
    x = x / (np.linalg.norm(x) + 1e-8)
    y = np.cross(z, x)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 0] = x
    pose[:3, 1] = y
    pose[:3, 2] = z
    pose[:3, 3] = eye
    return pose


def _smplh_verts_chunked(
    bm: BodyModel,
    root_orient: torch.Tensor,
    pose_body: torch.Tensor,
    trans: torch.Tensor,
    pose_hand: Optional[torch.Tensor],
    device: torch.device,
    chunk: int = 128,
) -> np.ndarray:
    T = int(root_orient.shape[0])
    out = []
    with torch.inference_mode():
        for s in range(0, T, chunk):
            e = min(s + chunk, T)
            kw = {
                "root_orient": root_orient[s:e].to(device=device, dtype=torch.float32),
                "pose_body": pose_body[s:e].to(device=device, dtype=torch.float32),
                "trans": trans[s:e].to(device=device, dtype=torch.float32),
            }
            if pose_hand is not None:
                kw["pose_hand"] = pose_hand[s:e].to(device=device, dtype=torch.float32)
            out.append(bm(**kw).v.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def _smooth_camera_centers(centers: np.ndarray, sigma_frames: float = 12.0) -> np.ndarray:
    """Zero-phase Gaussian smoothing of 3D camera target trajectory for stable video tracking."""
    T = centers.shape[0]
    if T <= 3:
        return centers.copy()
    radius = int(min(T - 1, max(3, round(3.0 * sigma_frames))))
    k = np.arange(-radius, radius + 1, dtype=np.float64)
    w = np.exp(-0.5 * (k / sigma_frames) ** 2)
    w = w / w.sum()
    padded = np.pad(centers.astype(np.float64), ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(centers, dtype=np.float64)
    for ax in range(3):
        out[:, ax] = np.convolve(padded[:, ax], w, mode="valid")
    return out.astype(np.float32)


def compute_sequence_camera_params(
    gt_root_orient: torch.Tensor,
    gt_verts: np.ndarray,
    pred_verts: np.ndarray,
    gt_obj_verts_sample: np.ndarray,
    pred_obj_verts_sample: np.ndarray,
    gt_trans: np.ndarray,
    pred_trans: np.ndarray,
    floor_y: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth tracking centers [T, 3] and fixed front-3/4 viewing offset vector [3]."""
    # Dominant horizontal facing vector from GT root orientation (+Z axis of pelvis in SMPL)
    R_root = axis_angle_to_matrix(gt_root_orient.float()).numpy()  # [T, 3, 3]
    fwd = R_root[:, :, 2].mean(axis=0)
    fwd[1] = 0.0
    nrm = float(np.linalg.norm(fwd))
    if nrm < 1e-4:
        fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        fwd = fwd / nrm
    # Rotate +28 deg around +Y for crisp 3/4 view showing both right-arm swings and depth
    yaw = math.radians(28.0)
    c, s = math.cos(yaw), math.sin(yaw)
    front = np.array([c * fwd[0] + s * fwd[2], 0.0, -s * fwd[0] + c * fwd[2]], dtype=np.float64)
    front /= max(float(np.linalg.norm(front)), 1e-6)
    elev = math.radians(14.5)
    view_dir = front * math.cos(elev) + np.array([0.0, math.sin(elev), 0.0], dtype=np.float64)
    view_dir /= np.linalg.norm(view_dir)

    # Vertical span across sampled frames (keep overhead smash racket tip well inside view!)
    y_max = float(
        max(
            gt_verts[..., 1].max(),
            pred_verts[..., 1].max(),
            gt_obj_verts_sample[..., 1].max(),
            pred_obj_verts_sample[..., 1].max(),
            2.15,
        )
    )
    y_min = min(floor_y - 0.05, float(gt_verts[..., 1].min()))
    target_y = 0.5 * (y_min + y_max) + 0.03

    # Also account for horizontal spread between GT and Pred so Overlay never clips
    spread_xz = np.linalg.norm((pred_trans - gt_trans)[:, [0, 2]], axis=-1)
    p95_spread = float(np.quantile(spread_xz, 0.95))

    half_v = max(0.55 * (y_max - y_min), 1.25)
    half_h = max(0.95 + 0.65 * p95_spread, 1.25)
    yfov = math.radians(38.0)
    dist_v = half_v / math.tan(0.5 * yfov)
    dist_h = half_h / math.tan(0.5 * yfov)  # square panels (aspect ~ 1.0)
    dist = float(np.clip(max(dist_v, dist_h) * 1.12, 3.6, 6.2))

    raw_centers = 0.5 * (gt_trans + pred_trans)
    raw_centers[:, 1] = target_y
    centers = _smooth_camera_centers(raw_centers, sigma_frames=14.0)
    cam_offset = (view_dir * dist).astype(np.float32)
    return centers, cam_offset, front.astype(np.float32)


def make_rigid_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = R.astype(np.float32)
    pose[:3, 3] = t.astype(np.float32)
    return pose


def detect_floor_y(gt_verts: np.ndarray) -> float:
    """Detect floor height from the 5th percentile of lowest foot vertex Y, snapping near zero."""
    min_y = float(np.percentile(gt_verts[:, :, 1].min(axis=1), 5))
    return 0.0 if abs(min_y) <= 0.03 else min_y


class ThreePanelRenderer:
    """Fast EGL pyrender renderer for Ground Truth | IMU-HOI++ Pred | 3D Overlay panels."""

    def __init__(self, panel_size: int = 540):
        self.panel_size = int(panel_size)
        self.renderer = pyrender.OffscreenRenderer(self.panel_size, self.panel_size)
        self.mat_gt_h = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=COLOR_GT_HUMAN, metallicFactor=0.05, roughnessFactor=0.62
        )
        self.mat_gt_o = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=COLOR_GT_RACKET, metallicFactor=0.12, roughnessFactor=0.42
        )
        self.mat_pred_h = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=COLOR_PRED_HUMAN, metallicFactor=0.05, roughnessFactor=0.60
        )
        self.mat_pred_o = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=COLOR_PRED_RACKET, metallicFactor=0.12, roughnessFactor=0.42
        )
        self.bg_rgb = np.array([0.925, 0.935, 0.950], dtype=np.float32)

    def close(self) -> None:
        self.renderer.delete()

    def make_static_object_meshes(
        self, racket_v: np.ndarray, racket_f: np.ndarray
    ) -> Tuple[pyrender.Mesh, pyrender.Mesh]:
        """Pre-build static GT and Pred racket meshes once; animate via 4x4 pose matrix."""
        tm = trimesh.Trimesh(vertices=racket_v, faces=racket_f, process=False)
        return (
            pyrender.Mesh.from_trimesh(tm, material=self.mat_gt_o, smooth=True),
            pyrender.Mesh.from_trimesh(tm, material=self.mat_pred_o, smooth=True),
        )

    def _build_base_scene(
        self,
        center: np.ndarray,
        cam_offset: np.ndarray,
        floor_mesh: Optional[pyrender.Mesh],
        transparent_bg: bool = False,
    ) -> pyrender.Scene:
        bg = [0.0, 0.0, 0.0, 0.0] if transparent_bg else [float(self.bg_rgb[0]), float(self.bg_rgb[1]), float(self.bg_rgb[2]), 1.0]
        scene = pyrender.Scene(bg_color=bg, ambient_light=[0.35, 0.35, 0.38])
        if floor_mesh is not None:
            scene.add(floor_mesh)
        cam = pyrender.PerspectiveCamera(yfov=math.radians(38.0), aspectRatio=1.0, znear=0.05, zfar=50.0)
        eye = center + cam_offset
        scene.add(cam, pose=look_at(eye, center))
        # Key + fill + rim directional lights (balanced to keep floor checkerboard crisp)
        key = pyrender.DirectionalLight(color=[1.0, 0.99, 0.97], intensity=1.95)
        fill = pyrender.DirectionalLight(color=[0.86, 0.91, 1.0], intensity=0.90)
        rim = pyrender.DirectionalLight(color=[0.95, 0.97, 1.0], intensity=0.60)
        scene.add(key, pose=look_at(center + cam_offset + np.array([1.8, 3.4, 1.2], dtype=np.float32), center))
        scene.add(fill, pose=look_at(center + np.array([-cam_offset[2], 2.5, cam_offset[0]], dtype=np.float32), center))
        scene.add(rim, pose=look_at(center - cam_offset + np.array([0.0, 2.2, 0.0], dtype=np.float32), center))
        return scene

    def _make_mesh(self, verts: np.ndarray, faces: np.ndarray, mat: pyrender.Material) -> pyrender.Mesh:
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        return pyrender.Mesh.from_trimesh(tm, material=mat, smooth=True)

    def render_triptych_frame(
        self,
        gt_hv: np.ndarray,
        pred_hv: np.ndarray,
        h_faces: np.ndarray,
        m_gt_o: pyrender.Mesh,
        pose_gt_o: np.ndarray,
        m_pr_o: pyrender.Mesh,
        pose_pr_o: np.ndarray,
        center: np.ndarray,
        cam_offset: np.ndarray,
        floor_mesh: pyrender.Mesh,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render (gt_rgb, pred_rgb, overlay_rgb) with depth-aware GT-ghost + Pred-opaque compositing."""
        m_gt_h = self._make_mesh(gt_hv, h_faces, self.mat_gt_h)
        m_pr_h = self._make_mesh(pred_hv, h_faces, self.mat_pred_h)

        # 1. Left panel: Ground Truth
        sc_gt = self._build_base_scene(center, cam_offset, floor_mesh, transparent_bg=False)
        sc_gt.add(m_gt_h)
        sc_gt.add(m_gt_o, pose=pose_gt_o)
        gt_rgb, _ = self.renderer.render(sc_gt)

        # 2. Middle panel: IMU-HOI++ Pred (also captures depth for overlay!)
        sc_pr = self._build_base_scene(center, cam_offset, floor_mesh, transparent_bg=False)
        sc_pr.add(m_pr_h)
        sc_pr.add(m_pr_o, pose=pose_pr_o)
        pr_rgb, pr_depth = self.renderer.render(sc_pr)

        # 3. Right panel: Overlay (depth-aware GT semi-transparent ghost + Pred opaque)
        sc_gt_only = self._build_base_scene(center, cam_offset, floor_mesh=None, transparent_bg=True)
        sc_gt_only.add(m_gt_h)
        sc_gt_only.add(m_gt_o, pose=pose_gt_o)
        gt_rgba, gt_depth = self.renderer.render(sc_gt_only, flags=pyrender.RenderFlags.RGBA)

        gt_mask = (gt_rgba[..., 3:4].astype(np.float32) / 255.0)
        # Stronger ghost visibility when GT is in front of Pred/floor; softer hint when behind Pred
        gt_in_front = (gt_depth > 0.0) & ((pr_depth <= 0.0) | (gt_depth < pr_depth + 0.015))
        alpha_map = np.where(gt_in_front[..., None], GT_GHOST_ALPHA, GT_GHOST_ALPHA * 0.45) * gt_mask
        ov_f = (
            gt_rgba[..., :3].astype(np.float32) * alpha_map
            + pr_rgb.astype(np.float32) * (1.0 - alpha_map)
        )
        overlay_rgb = np.clip(ov_f + 0.5, 0.0, 255.0).astype(np.uint8)
        return gt_rgb, pr_rgb, overlay_rgb


def compose_video_frame(
    gt_rgb: np.ndarray,
    pr_rgb: np.ndarray,
    ov_rgb: np.ndarray,
    seq_name: str,
    origin: str,
    frame_idx: int,
    total_frames: int,
    gt_contact: bool,
    pred_rprob: float,
    mpjpe_cm: float,
    root_cm: float,
    handle_cm: float,
    hoi_cm: float,
    fonts: Tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont],
) -> np.ndarray:
    """Compose 3-panel widescreen frame with crisp top legend + sub-headers + bottom metrics HUD."""
    f_title, f_sub, f_hud = fonts
    P = gt_rgb.shape[0]
    W = P * 3
    top_h = 46
    sub_h = 28
    bot_h = 34
    H = top_h + sub_h + P + bot_h

    canvas = Image.new("RGB", (W, H), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)

    # Top title + color legend bar
    draw.text((14, 12), f"{seq_name}  |  Unified 5-DS IMU-HOI++ (B2-Gate, origin={origin})", fill=(245, 247, 252), font=f_title)
    legend_items = [
        ((87, 133, 199), "GT Human"),
        ((15, 194, 204), "GT Racket"),
        ((237, 166, 71), "Pred Human"),
        ((242, 71, 36), "Pred Racket"),
    ]
    lx = W - 520
    for rgb, lbl in legend_items:
        draw.rectangle([lx, 15, lx + 14, 29], fill=rgb, outline=(230, 230, 230))
        draw.text((lx + 20, 13), lbl, fill=(235, 238, 245), font=f_sub)
        lx += 128

    # Panel sub-headers
    sub_titles = [
        "Ground Truth (Xsens SMPL-H + Tactile/IMU)",
        "IMU-HOI++ Prediction (7 IMUs + t=0 Init)",
        "3D World Overlay (GT Ghost + Pred Opaque)",
    ]
    draw.rectangle([0, top_h, W, top_h + sub_h], fill=(38, 44, 56))
    for i, st in enumerate(sub_titles):
        draw.text((i * P + 14, top_h + 6), st, fill=(230, 235, 244), font=f_sub)
        if i > 0:
            draw.line([(i * P, top_h), (i * P, top_h + sub_h + P)], fill=(65, 72, 86), width=2)

    # Paste 3 panels
    y_pan = top_h + sub_h
    canvas.paste(Image.fromarray(gt_rgb), (0, y_pan))
    canvas.paste(Image.fromarray(pr_rgb), (P, y_pan))
    canvas.paste(Image.fromarray(ov_rgb), (2 * P, y_pan))
    # Subtle divider lines between panels
    draw.line([(P, y_pan), (P, y_pan + P)], fill=(65, 72, 86), width=2)
    draw.line([(2 * P, y_pan), (2 * P, y_pan + P)], fill=(65, 72, 86), width=2)

    # Bottom HUD bar
    y_bot = y_pan + P
    draw.rectangle([0, y_bot, W, H], fill=(24, 28, 36))
    gt_c_str = "HELD" if gt_contact else "UNHELD"
    pr_c_str = f"p_R={pred_rprob:.2f}"
    hud_left = (
        f"t = {frame_idx:4d}/{total_frames - 1:4d} ({frame_idx / FRAME_RATE:5.2f}s)   |   "
        f"Contact: GT={gt_c_str}  Pred={pr_c_str}"
    )
    hoi_txt = f"{hoi_cm:4.1f} cm" if gt_contact else " -- (unheld)"
    hud_right = (
        f"MPJPE: {mpjpe_cm:4.1f} cm   |   Root: {root_cm:4.1f} cm   |   "
        f"Handle Obj: {handle_cm:4.1f} cm   |   HOI: {hoi_txt}"
    )
    draw.text((14, y_bot + 8), hud_left, fill=(225, 235, 248), font=f_hud)
    try:
        r_bbox = draw.textbbox((0, 0), hud_right, font=f_hud)
        rw = r_bbox[2] - r_bbox[0]
    except Exception:
        rw = len(hud_right) * 9
    draw.text((max(14, W - rw - 16), y_bot + 8), hud_right, fill=(255, 224, 150), font=f_hud)
    return np.asarray(canvas, dtype=np.uint8)


def select_keyframes(
    seq: Dict[str, Any],
    per_frame: Dict[str, np.ndarray],
    n_frames: int = 6,
) -> List[Tuple[int, str]]:
    """Select 6 representative frames covering stationary/pickup/rally/peak-swing/tail moments."""
    T = len(per_frame["gt_rhand_contact"])
    gt_c = per_frame["gt_rhand_contact"]
    obj_acc_mag = np.linalg.norm(torch.as_tensor(seq["obj_imu"][:T, :3]).float().numpy(), axis=-1)

    chosen: List[Tuple[int, str]] = []
    used = set()

    def _add(idx: int, label: str):
        idx = int(np.clip(idx, 0, T - 1))
        if idx not in used:
            used.add(idx)
            chosen.append((idx, label))

    held_idx = np.where(gt_c)[0]
    if len(held_idx) == 0:
        for i, f in enumerate(np.linspace(int(0.05 * T), int(0.95 * T), n_frames)):
            _add(int(round(f)), f"frame {i + 1}")
        return sorted(chosen, key=lambda x: x[0])

    first_h, last_h = int(held_idx[0]), int(held_idx[-1])
    has_leadin = first_h >= 20
    has_tail = (T - 1 - last_h) >= 25

    if has_leadin:
        _add(int(first_h * 0.45), "stationary")
        _add(first_h + 2, "pickup")
    if has_tail:
        _add(min(T - 1, last_h + max(15, (T - 1 - last_h) // 2)), "putdown")

    # Fill remaining slots across the held rally, prioritizing distinct peak-acceleration swings
    rem = n_frames - len(chosen)
    if rem > 0:
        span_lo = first_h + (20 if has_leadin else int(0.05 * T))
        span_hi = last_h - (10 if has_tail else int(0.05 * T))
        span_lo = min(span_lo, max(0, span_hi - 1))
        bins = np.linspace(span_lo, max(span_lo + 1, span_hi), rem + 1)
        rally_candidates = []
        for bi in range(rem):
            lo, hi = int(round(bins[bi])), max(int(round(bins[bi])) + 1, int(round(bins[bi + 1])))
            hi = min(hi, T)
            sub_acc = obj_acc_mag[lo:hi]
            best_local = int(np.argmax(sub_acc)) if len(sub_acc) > 0 else 0
            f_idx = lo + best_local
            rally_candidates.append((f_idx, float(obj_acc_mag[f_idx])))
        # Mark only the top 1-2 highest-acceleration rally frames as peak swing
        n_peaks = 2 if len(rally_candidates) >= 4 else 1
        top_peak_frames = {
            f for f, _ in sorted(rally_candidates, key=lambda x: x[1], reverse=True)[:n_peaks]
        }
        for f_idx, _ in rally_candidates:
            tag = "peak swing" if f_idx in top_peak_frames else "rally"
            _add(f_idx, tag)

    return sorted(chosen, key=lambda x: x[0])[:n_frames]


def render_sequence_deliverables(
    seq: Dict[str, Any],
    pred: Dict[str, Any],
    metrics: Dict[str, Any],
    per_frame: Dict[str, np.ndarray],
    bm: BodyModel,
    racket_v: np.ndarray,
    racket_f: np.ndarray,
    renders_dir: Path,
    device: torch.device,
    panel_size: int = 540,
    keyframe_tile: int = 380,
) -> Dict[str, str]:
    """Render 3-panel 30fps MP4 video and 3x6 keyframe comparison PNG for one sequence."""
    seq_name = str(seq["seq_name"])
    origin = str(pred["origin"])
    T = int(pred["T_pub"])
    renders_dir.mkdir(parents=True, exist_ok=True)

    h_faces = bm.f.detach().cpu().numpy().astype(np.int32) if torch.is_tensor(bm.f) else np.asarray(bm.f, dtype=np.int32)

    gt_pose = torch.as_tensor(seq["pose"], dtype=torch.float32)[:T]
    gt_pose_hand = torch.as_tensor(seq["pose_hand"], dtype=torch.float32)[:T] if "pose_hand" in seq else None
    gt_trans = torch.as_tensor(seq["trans"], dtype=torch.float32)[:T]

    gt_verts = _smplh_verts_chunked(bm, gt_pose[:, :3], gt_pose[:, 3:66], gt_trans, gt_pose_hand, device)
    pr_verts = _smplh_verts_chunked(bm, pred["root_orient"][:T], pred["pose_body"][:T], pred["root_trans"][:T], None, device)

    obj_rot_np = pred["obj_rot"][:T].numpy()
    gt_handle_np = torch.as_tensor(seq["obj_trans_gt_palm"], dtype=torch.float32)[:T].numpy()
    pr_handle_np = pred["pred_handle"][:T].numpy()

    # Sampled object vertices for vertical framing calculation
    sample_idx = np.linspace(0, T - 1, min(60, T)).round().astype(np.int64)
    gt_ov_samp = np.einsum("tij,vj->tvi", obj_rot_np[sample_idx], racket_v) + gt_handle_np[sample_idx, None, :]
    pr_ov_samp = np.einsum("tij,vj->tvi", obj_rot_np[sample_idx], racket_v) + pr_handle_np[sample_idx, None, :]

    floor_y = detect_floor_y(gt_verts)
    centers, cam_offset, _ = compute_sequence_camera_params(
        gt_pose[:, :3],
        gt_verts[sample_idx],
        pr_verts[sample_idx],
        gt_ov_samp,
        pr_ov_samp,
        gt_trans.numpy(),
        pred["root_trans"][:T].numpy(),
        floor_y=floor_y,
    )

    mean_cx = float(centers[:, 0].mean())
    mean_cz = float(centers[:, 2].mean())
    max_rad = float(np.linalg.norm(centers[:, [0, 2]] - np.array([mean_cx, mean_cz]), axis=-1).max()) + 4.5
    floor_mesh = make_checker_floor(mean_cx, mean_cz, y=floor_y, half_extent=max(5.0, max_rad), tile=0.5)

    fonts = (_load_font(18), _load_font(14), _load_font(15))
    mp4_path = renders_dir / f"{seq_name}_gt_vs_pred_{origin}.mp4"
    sample_frame_png = renders_dir / f"{seq_name}_video_midframe_{origin}.png"

    P = int(panel_size)
    W_tot, H_tot = P * 3, 46 + 28 + P + 34
    t0 = time.monotonic()
    r_vid = ThreePanelRenderer(panel_size=P)
    m_gt_o, m_pr_o = r_vid.make_static_object_meshes(racket_v, racket_f)
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{W_tot}x{H_tot}",
            "-pix_fmt", "rgb24",
            "-r", str(int(FRAME_RATE)),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "fast",
            "-crf", "20",
            "-movflags", "+faststart",
            "-loglevel", "error",
            str(mp4_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    mid_idx = T // 2
    try:
        for t in range(T):
            R_o = obj_rot_np[t]
            pose_gt_o = make_rigid_pose(R_o, gt_handle_np[t])
            pose_pr_o = make_rigid_pose(R_o, pr_handle_np[t])
            gt_rgb, pr_rgb, ov_rgb = r_vid.render_triptych_frame(
                gt_verts[t], pr_verts[t], h_faces, m_gt_o, pose_gt_o, m_pr_o, pose_pr_o, centers[t], cam_offset, floor_mesh
            )
            frame = compose_video_frame(
                gt_rgb,
                pr_rgb,
                ov_rgb,
                seq_name=seq_name,
                origin=origin,
                frame_idx=t,
                total_frames=T,
                gt_contact=bool(per_frame["gt_rhand_contact"][t]),
                pred_rprob=float(per_frame["pred_rhand_prob"][t]),
                mpjpe_cm=float(per_frame["mpjpe22_cm"][t]),
                root_cm=float(per_frame["root_err_cm"][t]),
                handle_cm=float(per_frame["handle_err_cm"][t]),
                hoi_cm=float(per_frame["hoi_err_cm"][t]),
                fonts=fonts,
            )
            proc.stdin.write(frame.tobytes())
            if t == mid_idx:
                Image.fromarray(frame).save(sample_frame_png)
    finally:
        proc.stdin.close()
        rc = proc.wait()
        r_vid.close()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc} for {mp4_path}")
    print(f"[Render MP4] {mp4_path.name}: {T} frames @ 30fps in {time.monotonic() - t0:.1f}s", flush=True)

    # Keyframe comparison PNG (3 rows: GT / Pred / Overlay x 6 columns)
    keyframes = select_keyframes(seq, per_frame, n_frames=6)
    K = int(keyframe_tile)
    r_kf = ThreePanelRenderer(panel_size=K)
    m_gt_o_kf, m_pr_o_kf = r_kf.make_static_object_meshes(racket_v, racket_f)
    try:
        gt_tiles, pr_tiles, ov_tiles = [], [], []
        f_lbl = _load_font(13)
        for f_idx, phase_lbl in keyframes:
            R_o = obj_rot_np[f_idx]
            pose_gt_o = make_rigid_pose(R_o, gt_handle_np[f_idx])
            pose_pr_o = make_rigid_pose(R_o, pr_handle_np[f_idx])
            gt_rgb, pr_rgb, ov_rgb = r_kf.render_triptych_frame(
                gt_verts[f_idx], pr_verts[f_idx], h_faces, m_gt_o_kf, pose_gt_o, m_pr_o_kf, pose_pr_o, centers[f_idx], cam_offset, floor_mesh
            )
            hoi_str = f"HOI={per_frame['hoi_err_cm'][f_idx]:.1f}cm" if bool(per_frame["gt_rhand_contact"][f_idx]) else "unheld"
            # Annotate top pill on each column
            for arr, tag_txt in (
                (gt_rgb, f"t={f_idx} ({f_idx/FRAME_RATE:.1f}s) [{phase_lbl}]"),
                (pr_rgb, f"p_R={per_frame['pred_rhand_prob'][f_idx]:.2f} | Obj={per_frame['handle_err_cm'][f_idx]:.1f}cm"),
                (ov_rgb, f"MPJPE={per_frame['mpjpe22_cm'][f_idx]:.1f} | {hoi_str}"),
            ):
                im = Image.fromarray(arr)
                d = ImageDraw.Draw(im)
                d.rectangle([4, 4, K - 4, 24], fill=(24, 28, 36))
                d.text((8, 6), tag_txt, fill=(242, 245, 250), font=f_lbl)
                if arr is gt_rgb:
                    gt_tiles.append(np.asarray(im))
                elif arr is pr_rgb:
                    pr_tiles.append(np.asarray(im))
                else:
                    ov_tiles.append(np.asarray(im))
    finally:
        r_kf.close()

    n_col = len(keyframes)
    hdr_h = 46
    row_lbl_w = 132
    kf_w = row_lbl_w + n_col * K
    kf_h = hdr_h + 3 * K
    sheet = Image.new("RGB", (kf_w, kf_h), (24, 28, 36))
    sdraw = ImageDraw.Draw(sheet)

    full_m = metrics["full"]
    held_m = metrics["held"]
    banner_txt = (
        f"{seq_name} ({origin})  |  Full: MPJPE {full_m['mpjpe_22_cm']:.1f}cm, Root {full_m['root_err_cm']:.1f}cm, "
        f"Handle {full_m['handle_obj_err_cm']:.1f}cm, HOI {full_m['hoi_err_cm']:.1f}cm  |  "
        f"Held: Handle {held_m.get('handle_obj_err_cm', float('nan')):.1f}cm, HOI {held_m.get('hoi_err_cm', float('nan')):.1f}cm, "
        f"R-F1 {metrics['rhand_contact_th05']['f1']:.1f}%"
    )
    sdraw.text((14, 13), banner_txt, fill=(246, 248, 252), font=_load_font(16))

    row_specs = [
        ("Ground\nTruth", (87, 133, 199), gt_tiles),
        ("IMU-HOI++\nPred", (237, 166, 71), pr_tiles),
        ("3D\nOverlay", (200, 212, 230), ov_tiles),
    ]
    f_row = _load_font(15)
    for r_i, (rlbl, rcol, tiles) in enumerate(row_specs):
        y0 = hdr_h + r_i * K
        sdraw.rectangle([0, y0, row_lbl_w, y0 + K], fill=(34, 40, 52))
        sdraw.rectangle([8, y0 + K // 2 - 32, 16, y0 + K // 2 + 28], fill=rcol)
        sdraw.text((24, y0 + K // 2 - 24), rlbl, fill=(240, 244, 250), font=f_row)
        for c_i, tile_arr in enumerate(tiles):
            sheet.paste(Image.fromarray(tile_arr), (row_lbl_w + c_i * K, y0))
        sdraw.line([(0, y0), (kf_w, y0)], fill=(70, 78, 92), width=2)

    kf_path = renders_dir / f"{seq_name}_keyframes_{origin}.png"
    sheet.save(kf_path)
    print(f"[Render PNG] {kf_path.name} ({kf_w}x{kf_h})", flush=True)
    return {
        "mp4": str(mp4_path),
        "keyframes_png": str(kf_path),
        "video_midframe_png": str(sample_frame_png),
        "keyframes": [{"frame": f, "label": lbl} for f, lbl in keyframes],
    }


def render_palm_vs_butt_strip(
    seq: Dict[str, Any],
    pred_palm: Dict[str, Any],
    pred_butt: Dict[str, Any],
    per_frame_palm: Dict[str, np.ndarray],
    per_frame_butt: Dict[str, np.ndarray],
    bm: BodyModel,
    racket_v: np.ndarray,
    racket_f: np.ndarray,
    out_png: Path,
    device: torch.device,
    tile: int = 340,
) -> str:
    """Compact 2-row overlay comparison strip: palm (z=0.00m) vs butt (z=+0.07m) tracked origin."""
    T = min(int(pred_palm["T_pub"]), int(pred_butt["T_pub"]))
    kfs = select_keyframes(seq, per_frame_palm, n_frames=5)
    idxs = [f for f, _ in kfs]
    h_faces = bm.f.detach().cpu().numpy().astype(np.int32) if torch.is_tensor(bm.f) else np.asarray(bm.f, dtype=np.int32)

    gt_pose = torch.as_tensor(seq["pose"], dtype=torch.float32)[idxs]
    gt_ph = torch.as_tensor(seq["pose_hand"], dtype=torch.float32)[idxs] if "pose_hand" in seq else None
    gt_tr = torch.as_tensor(seq["trans"], dtype=torch.float32)[idxs]
    gt_hv = _smplh_verts_chunked(bm, gt_pose[:, :3], gt_pose[:, 3:66], gt_tr, gt_ph, device)
    p_hv = _smplh_verts_chunked(bm, pred_palm["root_orient"][idxs], pred_palm["pose_body"][idxs], pred_palm["root_trans"][idxs], None, device)
    b_hv = _smplh_verts_chunked(bm, pred_butt["root_orient"][idxs], pred_butt["pose_body"][idxs], pred_butt["root_trans"][idxs], None, device)

    obj_rot = pred_palm["obj_rot"][idxs].numpy()
    gt_h = torch.as_tensor(seq["obj_trans_gt_palm"], dtype=torch.float32)[idxs].numpy()
    p_h = pred_palm["pred_handle"][idxs].numpy()
    b_h = pred_butt["pred_handle"][idxs].numpy()

    gt_ov = np.einsum("tij,vj->tvi", obj_rot, racket_v) + gt_h[:, None, :]
    p_ov = np.einsum("tij,vj->tvi", obj_rot, racket_v) + p_h[:, None, :]
    b_ov = np.einsum("tij,vj->tvi", obj_rot, racket_v) + b_h[:, None, :]

    floor_y = detect_floor_y(gt_hv)
    centers, cam_offset, _ = compute_sequence_camera_params(
        gt_pose[:, :3], gt_hv, p_hv, gt_ov, p_ov, gt_tr.numpy(), pred_palm["root_trans"][idxs].numpy(), floor_y=floor_y
    )
    floor_mesh = make_checker_floor(float(centers[:, 0].mean()), float(centers[:, 2].mean()), y=floor_y, half_extent=6.0, tile=0.5)

    r = ThreePanelRenderer(panel_size=tile)
    m_gt_o, m_pr_o = r.make_static_object_meshes(racket_v, racket_f)
    f_lbl = _load_font(12)
    rows = [[], []]
    try:
        for i, (f_idx, plbl) in enumerate(kfs):
            pose_gt_o = make_rigid_pose(obj_rot[i], gt_h[i])
            pose_p_o = make_rigid_pose(obj_rot[i], p_h[i])
            pose_b_o = make_rigid_pose(obj_rot[i], b_h[i])
            _, _, ov_p = r.render_triptych_frame(gt_hv[i], p_hv[i], h_faces, m_gt_o, pose_gt_o, m_pr_o, pose_p_o, centers[i], cam_offset, floor_mesh)
            _, _, ov_b = r.render_triptych_frame(gt_hv[i], b_hv[i], h_faces, m_gt_o, pose_gt_o, m_pr_o, pose_b_o, centers[i], cam_offset, floor_mesh)
            for row_i, arr, pf in (
                (0, ov_p, per_frame_palm),
                (1, ov_b, per_frame_butt),
            ):
                im = Image.fromarray(arr)
                d = ImageDraw.Draw(im)
                d.rectangle([4, 4, tile - 4, 22], fill=(24, 28, 36))
                hoi_s = f"HOI={pf['hoi_err_cm'][f_idx]:.1f}cm" if bool(pf["gt_rhand_contact"][f_idx]) else "unheld"
                d.text(
                    (7, 5),
                    f"t={f_idx} [{plbl}] Obj={pf['handle_err_cm'][f_idx]:.1f} {hoi_s}",
                    fill=(242, 245, 250),
                    font=f_lbl,
                )
                rows[row_i].append(np.asarray(im))
    finally:
        r.close()

    lbl_w, hdr_h = 120, 38
    sheet = Image.new("RGB", (lbl_w + len(kfs) * tile, hdr_h + 2 * tile), (24, 28, 36))
    d = ImageDraw.Draw(sheet)
    d.text((12, 10), f"{seq['seq_name']} | Origin Comparison: palm (z=0.00m) vs butt (z=+0.07m) [3D Overlay]", fill=(245, 247, 252), font=_load_font(15))
    for r_i, tag in enumerate(["palm\n(z=0.00m)", "butt\n(z=+0.07m)"]):
        y0 = hdr_h + r_i * tile
        d.rectangle([0, y0, lbl_w, y0 + tile], fill=(34, 40, 52))
        d.text((14, y0 + tile // 2 - 20), tag, fill=(240, 244, 250), font=_load_font(15))
        for c_i, arr in enumerate(rows[r_i]):
            sheet.paste(Image.fromarray(arr), (lbl_w + c_i * tile, y0))
    sheet.save(out_png)
    print(f"[Render Strip] Saved palm-vs-butt strip: {out_png.name}", flush=True)
    return str(out_png)


def run_smoke_test(device: torch.device) -> int:
    """Verify Path A Unified 5-DS + B2-Gate loading, online inference, Path A==Path B parity, and EGL render."""
    print("[SmokeTest] Loading Unified 5-DS Joint IMU-HOI++ + Route B2-Gate (135D)...", flush=True)
    model, _ = load_unified_b2_model(device)

    torch.manual_seed(0)
    T = 100
    eye6 = matrix_to_rotation_6d(torch.eye(3).unsqueeze(0)).squeeze(0)
    himu = torch.zeros(1, T, 6, 9, device=device)
    himu[..., 3:9] = eye6.to(device)
    himu[..., :3] = 0.05 * torch.randn(1, T, 6, 3, device=device)
    oimu = torch.zeros(1, T, 9, device=device)
    oimu[..., 3:9] = eye6.to(device)
    oimu[..., :3] = 0.1 * torch.randn(1, T, 3, device=device)
    p_init = eye6.view(1, 1, 6).repeat(1, len(_REDUCED_POSE_NAMES), 1).to(device)
    data_dict = {
        "human_imu": himu,
        "obj_imu": oimu,
        "v_init": torch.zeros(1, 6, 3, device=device),
        "p_init": p_init,
        "trans_init": torch.tensor([[0.0, 0.92, 0.0]], device=device),
        "obj_trans_init": torch.tensor([[0.25, 0.90, 0.25]], device=device),
        "obj_vel_init": torch.zeros(1, 3, device=device),
        "hand_vel_glb_init": torch.zeros(1, 2, 3, device=device),
        "contact_init": torch.tensor([[0.0, 1.0, 1.0]], device=device),
        "has_object": torch.ones(1, dtype=torch.bool, device=device),
        "body_model_type": "smplh",
    }

    pred = run_native_inference(model, data_dict, origin="palm", online_window=60, online_lookahead=10, online_chunk=16)
    parity = verify_path_a_vs_path_b(pred, data_dict, device)
    print(f"[SmokeTest] T_pub={pred['T_pub']} ({pred['elapsed_s']:.2f}s) | Parity: {parity}", flush=True)
    assert parity["max_pose_diff_exact"] < 1e-4, f"Pose parity failed: {parity}"
    assert parity["max_root_diff_exact_cm"] < 1e-2, f"Root parity failed: {parity}"

    # Verify EGL ThreePanelRenderer
    r = ThreePanelRenderer(panel_size=128)
    box = trimesh.creation.box(extents=[0.2, 0.5, 0.2])
    v = np.asarray(box.vertices, dtype=np.float32) + np.array([0.0, 0.9, 0.0], dtype=np.float32)
    f = np.asarray(box.faces, dtype=np.int32)
    m_gt_o, m_pr_o = r.make_static_object_meshes(np.asarray(box.vertices, dtype=np.float32), f)
    fl = make_checker_floor(0.0, 0.0, y=0.0, half_extent=2.0, tile=0.5)
    g, p, o = r.render_triptych_frame(
        v, v + 0.05, f,
        m_gt_o, make_rigid_pose(np.eye(3, dtype=np.float32), np.array([0.1, 0.9, 0.0], dtype=np.float32)),
        m_pr_o, make_rigid_pose(np.eye(3, dtype=np.float32), np.array([0.15, 0.9, 0.0], dtype=np.float32)),
        np.array([0.0, 0.9, 0.0], dtype=np.float32),
        np.array([1.2, 0.6, 2.2], dtype=np.float32),
        fl,
    )
    r.close()
    assert g.shape == (128, 128, 3) and p.shape == (128, 128, 3) and o.shape == (128, 128, 3)
    print("[SmokeTest] ALL PASSED! Native Path A == Path B (<1e-4) and EGL 3-panel render OK.", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", "--data_dir", dest="data_dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument(
        "--out-dir", "--out_dir", dest="out_dir", type=Path, default=None,
        help="Optional root output dir; sets results_dir=<out_dir>/results and renders_dir=<out_dir>/renders.",
    )
    ap.add_argument("--results-dir", "--results_dir", dest="results_dir", type=Path, default=None)
    ap.add_argument("--renders-dir", "--renders_dir", dest="renders_dir", type=Path, default=None)
    ap.add_argument("--sequences", nargs="*", default=None, help="Optional list of .pt stems to run.")
    ap.add_argument("--origins", nargs="+", choices=["palm", "butt"], default=["palm", "butt"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--online-window", type=int, default=60)
    ap.add_argument("--online-lookahead", type=int, default=10)
    ap.add_argument("--online-chunk", type=int, default=16)
    ap.add_argument("--panel-size", type=int, default=540)
    ap.add_argument("--keyframe-tile", type=int, default=380)
    ap.add_argument("--racket-max-faces", type=int, default=12000)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--render-origin", choices=["auto", "palm", "butt"], default="auto")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.results_dir is None:
        args.results_dir = (args.out_dir / "results") if args.out_dir is not None else DEFAULT_RESULTS_DIR
    if args.renders_dir is None:
        args.renders_dir = (args.out_dir / "renders") if args.out_dir is not None else DEFAULT_RENDERS_DIR
    return args


def main() -> int:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Config] device={device} | window={args.online_window} lookahead={args.online_lookahead} chunk={args.online_chunk}", flush=True)

    if args.smoke_test:
        return run_smoke_test(device)

    data_dir = args.data_dir
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data dir not found: {data_dir}")
    pt_files = sorted(data_dir.glob("*.pt"))
    if args.sequences:
        wanted = set(args.sequences)
        pt_files = [p for p in pt_files if p.stem in wanted]
    if not pt_files:
        raise FileNotFoundError(f"No sequence .pt files found under {data_dir}")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.renders_dir.mkdir(parents=True, exist_ok=True)

    model = None
    if not args.render_only:
        model, _ = load_unified_b2_model(device)

    all_metrics: List[Dict[str, Any]] = []
    parity_report: Optional[Dict[str, Any]] = None
    preds_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    per_frame_cache: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    seqs_cache: Dict[str, Dict[str, Any]] = {}

    for seq_idx, pt_path in enumerate(pt_files):
        seq = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        seq_name = str(seq.get("seq_name") or pt_path.stem)
        seq["seq_name"] = seq_name
        seqs_cache[seq_name] = seq

        for origin in args.origins:
            pred_pt = args.results_dir / f"{seq_name}__{origin}__pred.pt"
            met_json = args.results_dir / f"{seq_name}__{origin}__metrics.json"
            if args.render_only or (pred_pt.is_file() and met_json.is_file() and not args.force):
                saved = torch.load(str(pred_pt), map_location="cpu", weights_only=False)
                pred = saved["pred"]
                per_frame = saved["per_frame"]
                metrics = json.loads(met_json.read_text(encoding="utf-8"))
                print(f"[Cache] Loaded {seq_name} ({origin})", flush=True)
            else:
                assert model is not None
                data_dict = build_inference_data_dict(seq, origin=origin, device=device)
                pred = run_native_inference(
                    model,
                    data_dict,
                    origin=origin,
                    online_window=args.online_window,
                    online_lookahead=args.online_lookahead,
                    online_chunk=args.online_chunk,
                )
                if parity_report is None and seq_idx == 0:
                    parity_report = {"seq_name": seq_name, "origin": origin, **verify_path_a_vs_path_b(pred, data_dict, device)}
                    print(f"[Parity Path A vs B] {parity_report}", flush=True)
                    assert parity_report["max_pose_diff_exact"] < 1e-4, f"Path A/B pose mismatch: {parity_report}"
                    assert parity_report["max_root_diff_exact_cm"] < 1e-2, f"Path A/B root mismatch: {parity_report}"
                metrics, per_frame = compute_sequence_metrics(seq, pred, model.human_pose_module)
                # Strip parity helper dict before saving cleanly
                pred_to_save = {k: v for k, v in pred.items() if k != "raw_outputs_for_parity"}
                torch.save({"pred": pred_to_save, "per_frame": per_frame}, str(pred_pt))
                met_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                pred = pred_to_save

            preds_cache[(seq_name, origin)] = pred
            per_frame_cache[(seq_name, origin)] = per_frame
            all_metrics.append(metrics)

            fm, hm = metrics["full"], metrics["held"]
            print(
                f"[Eval] {seq_name:28s} | {origin:4s} | T_pub={metrics['T_pub']:4d} | "
                f"MPJPE22={fm['mpjpe_22_cm']:4.1f} MPJRE={fm['mpjre_deg']:4.1f} Root={fm['root_err_cm']:4.1f} "
                f"RPalm={fm['rpalm_err_cm']:4.1f} | "
                f"Full(Obj={fm['handle_obj_err_cm']:5.1f} HOI={fm['hoi_err_cm']:4.1f}) | "
                f"Held(Obj={hm.get('handle_obj_err_cm', float('nan')):5.1f} HOI={hm.get('hoi_err_cm', float('nan')):4.1f}) | "
                f"R-F1={metrics['rhand_contact_th05']['f1']:5.1f}% M-F1={metrics['obj_move_th05']['f1']:5.1f}%",
                flush=True,
            )

    # Decide winning origin objectively across sequences (mean held Handle Obj + HOI error)
    by_origin: Dict[str, List[Dict[str, Any]]] = {}
    for m in all_metrics:
        by_origin.setdefault(m["origin"], []).append(m)

    origin_summary: Dict[str, Dict[str, float]] = {}
    for orig, mlist in by_origin.items():
        origin_summary[orig] = {
            "mean_full_mpjpe22_cm": float(np.mean([x["full"]["mpjpe_22_cm"] for x in mlist])),
            "mean_full_mpjpe24_cm": float(np.mean([x["full"]["mpjpe_24_cm"] for x in mlist])),
            "mean_full_lelbow_cm": float(np.mean([x["full"].get("l_elbow_err_cm", float("nan")) for x in mlist])),
            "mean_held_lelbow_cm": float(np.mean([x["held"].get("l_elbow_err_cm", float("nan")) for x in mlist])),
            "mean_held_relbow_cm": float(np.mean([x["held"].get("r_elbow_err_cm", float("nan")) for x in mlist])),
            "mean_full_mpjre_deg": float(np.mean([x["full"]["mpjre_deg"] for x in mlist])),
            "mean_full_root_cm": float(np.mean([x["full"]["root_err_cm"] for x in mlist])),
            "mean_full_rpalm_cm": float(np.mean([x["full"]["rpalm_err_cm"] for x in mlist])),
            "mean_full_handle_obj_cm": float(np.mean([x["full"]["handle_obj_err_cm"] for x in mlist])),
            "mean_full_hoi_cm": float(np.mean([x["full"]["hoi_err_cm"] for x in mlist])),
            "mean_held_handle_obj_cm": float(np.mean([x["held"]["handle_obj_err_cm"] for x in mlist])),
            "mean_held_hoi_cm": float(np.mean([x["held"]["hoi_err_cm"] for x in mlist])),
            "mean_rhand_f1_th05": float(np.mean([x["rhand_contact_th05"]["f1"] for x in mlist])),
            "mean_obj_move_f1_th05": float(np.mean([x["obj_move_th05"]["f1"] for x in mlist])),
        }

    if args.render_origin != "auto":
        winning_origin = args.render_origin
    else:
        winning_origin = min(
            origin_summary.keys(),
            key=lambda o: (
                origin_summary[o]["mean_held_handle_obj_cm"] + origin_summary[o]["mean_held_hoi_cm"],
                origin_summary[o]["mean_full_handle_obj_cm"],
            ),
        )
    print(f"\n[Origin Selection] Summary={json.dumps(origin_summary, indent=2)}\n  -> Winning origin: {winning_origin}", flush=True)

    # Save summary JSON + CSV
    csv_path = args.results_dir / "metrics_summary.csv"
    csv_fields = [
        "seq_name", "origin", "T_pub", "held_ratio_pct",
        "full_mpjpe22_cm", "full_mpjpe24_cm", "full_lelbow_cm", "full_mpjre_deg", "full_root_cm", "full_rpalm_cm",
        "full_handle_obj_cm", "full_tip_err_cm", "full_hoi_cm",
        "held_mpjpe22_cm", "held_lelbow_cm", "held_relbow_cm", "held_root_cm", "held_handle_obj_cm", "held_hoi_cm",
        "rhand_f1_05", "rhand_acc_05", "rhand_f1_15", "obj_move_f1_05", "obj_move_acc_05",
        "hum_jitter_mm", "obj_jitter_mm", "pred_rhand_lb_cm",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for m in all_metrics:
            fm, hm = m["full"], m["held"]
            w.writerow({
                "seq_name": m["seq_name"],
                "origin": m["origin"],
                "T_pub": m["T_pub"],
                "held_ratio_pct": round(m["held_ratio_pct"], 2),
                "full_mpjpe22_cm": round(fm["mpjpe_22_cm"], 2),
                "full_mpjpe24_cm": round(fm["mpjpe_24_cm"], 2),
                "full_lelbow_cm": round(fm.get("l_elbow_err_cm", float("nan")), 2),
                "full_mpjre_deg": round(fm["mpjre_deg"], 2),
                "full_root_cm": round(fm["root_err_cm"], 2),
                "full_rpalm_cm": round(fm["rpalm_err_cm"], 2),
                "full_handle_obj_cm": round(fm["handle_obj_err_cm"], 2),
                "full_tip_err_cm": round(fm["racket_tip_err_cm"], 2),
                "full_hoi_cm": round(fm["hoi_err_cm"], 2),
                "held_mpjpe22_cm": round(hm.get("mpjpe_22_cm", float("nan")), 2),
                "held_lelbow_cm": round(hm.get("l_elbow_err_cm", float("nan")), 2),
                "held_relbow_cm": round(hm.get("r_elbow_err_cm", float("nan")), 2),
                "held_root_cm": round(hm.get("root_err_cm", float("nan")), 2),
                "held_handle_obj_cm": round(hm.get("handle_obj_err_cm", float("nan")), 2),
                "held_hoi_cm": round(hm.get("hoi_err_cm", float("nan")), 2),
                "rhand_f1_05": round(m["rhand_contact_th05"]["f1"], 2),
                "rhand_acc_05": round(m["rhand_contact_th05"]["acc"], 2),
                "rhand_f1_15": round(m["rhand_contact_th15"]["f1"], 2),
                "obj_move_f1_05": round(m["obj_move_th05"]["f1"], 2),
                "obj_move_acc_05": round(m["obj_move_th05"]["acc"], 2),
                "hum_jitter_mm": round(m["hum_jitter_mm"], 2),
                "obj_jitter_mm": round(m["obj_jitter_mm"], 2),
                "pred_rhand_lb_cm": round(fm["pred_rhand_lb_cm"], 2),
            })

    render_manifest: Dict[str, Any] = {}
    if not args.skip_render:
        # Free model GPU memory before SMPL-H mesh rendering
        if model is not None:
            del model
            torch.cuda.empty_cache()

        bm = BodyModel(
            bm_fname=str(SMPLH_NEUTRAL_PATH),
            num_betas=clamp_num_betas(str(SMPLH_NEUTRAL_PATH), 16),
        ).to(device).eval()

        first_seq = next(iter(seqs_cache.values()))
        mesh_path = Path(str(first_seq.get("racket_mesh_path") or (args.data_dir / "racket_handle_centered.obj")))
        if not mesh_path.is_file():
            mesh_path = args.data_dir / "racket_handle_centered.obj"
        racket_v, racket_f = load_display_racket_mesh(mesh_path, max_faces=args.racket_max_faces)
        print(f"[Racket Mesh] {mesh_path} -> display verts={len(racket_v)}, faces={len(racket_f)}", flush=True)

        for seq_name, seq in seqs_cache.items():
            pred = preds_cache[(seq_name, winning_origin)]
            pf = per_frame_cache[(seq_name, winning_origin)]
            met = next(m for m in all_metrics if m["seq_name"] == seq_name and m["origin"] == winning_origin)
            render_manifest[seq_name] = render_sequence_deliverables(
                seq=seq,
                pred=pred,
                metrics=met,
                per_frame=pf,
                bm=bm,
                racket_v=racket_v,
                racket_f=racket_f,
                renders_dir=args.renders_dir,
                device=device,
                panel_size=args.panel_size,
                keyframe_tile=args.keyframe_tile,
            )
            if "palm" in by_origin and "butt" in by_origin:
                m_p = next(m for m in all_metrics if m["seq_name"] == seq_name and m["origin"] == "palm")
                m_b = next(m for m in all_metrics if m["seq_name"] == seq_name and m["origin"] == "butt")
                diff_obj = abs(m_p["held"]["handle_obj_err_cm"] - m_b["held"]["handle_obj_err_cm"])
                diff_hoi = abs(m_p["held"]["hoi_err_cm"] - m_b["held"]["hoi_err_cm"])
                if diff_obj >= 1.5 or diff_hoi >= 1.5 or seq_name == next(iter(seqs_cache.keys())):
                    strip_path = args.renders_dir / f"{seq_name}_palm_vs_butt_strip.png"
                    render_manifest[seq_name]["palm_vs_butt_strip"] = render_palm_vs_butt_strip(
                        seq,
                        preds_cache[(seq_name, "palm")],
                        preds_cache[(seq_name, "butt")],
                        per_frame_cache[(seq_name, "palm")],
                        per_frame_cache[(seq_name, "butt")],
                        bm,
                        racket_v,
                        racket_f,
                        strip_path,
                        device,
                    )

    summary_json = args.results_dir / "summary.json"
    if parity_report is None and summary_json.is_file():
        try:
            prev_summary = json.loads(summary_json.read_text(encoding="utf-8"))
            if isinstance(prev_summary.get("parity_path_a_vs_b"), dict):
                parity_report = prev_summary["parity_path_a_vs_b"]
        except Exception:
            pass

    summary_payload = {
        "model": "Unified 5-DS Joint IMU-HOI++ (Noitom) + Route B2-Gate (135D, tau=5s)",
        "checkpoints": {
            "config": str(UNIFIED_CFG),
            "human_pose": str(UNIFIED_HP_CKPT),
            "velocity_contact": str(UNIFIED_VC_CKPT),
            "object_trans": str(UNIFIED_OT_CKPT),
            "b2_gate": str(UNIFIED_B2_CKPT),
        },
        "protocol": {
            "inference_mode": "online",
            "online_window": args.online_window,
            "online_lookahead": args.online_lookahead,
            "online_chunk": args.online_chunk,
        },
        "parity_path_a_vs_b": parity_report,
        "winning_origin": winning_origin,
        "origin_summary": origin_summary,
        "sequences": all_metrics,
        "renders": render_manifest,
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"[Done] Saved summary to {summary_json} and {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
