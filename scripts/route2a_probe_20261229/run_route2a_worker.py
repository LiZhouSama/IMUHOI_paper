#!/usr/bin/env python3
"""
Route 2A Stage-0 Feasibility Probe Worker (Equal-Capacity 566,079 params, ungated g == 1).

Tests 3 Route-2A velocity heads + 1 shared modality-dropout pos_head in ONE pass, directly
benchmarked on the exact same online rollout against Stage-1, HO-Ungated (already trained),
and original Table-3 B2-Gate 135D:
  - r2a_full135_ug : Original 135D vel features, UNGATED (g == 1) + object modality dropout (p=0.25).
  - r2a_clean17    : 106D human + 17D ZERO-EXPOSURE-SHIFT object sensor/regime features
                     (obj_acc_loc, obj_acc_norm, obj_ori_loc, weights, contact_prob;
                      12D exposed offline-OT vel/step channels ZEROED), g == 1 + obj dropout (p=0.25).
  - r2a_phys_md    : 106D human + 17D clean obj/regime + 12D exact SE(2)-invariant rigid-body
                     sensor physics (obj_ang_vel_loc, obj_ang_speed, obj_jerk_loc,
                     inter_hand_in_obj, ||diff(inter_hand_in_obj)||, 1-p_m), g == 1 + obj dropout (p=0.35).

All 3 variants share 1 pos_head (94D with 19D object modality dropout p=0.25 during training)
and have EXACTLY 566,079 parameters (1.000x equal capacity to HO-Ungated and B2-Gate 135D).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import threading
import time
import traceback
from pathlib import Path

os.environ.pop("IMUHOI_NOISE_MODEL", None)
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64,garbage_collection_threshold:0.7")
os.environ.setdefault("TORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
B2_SCRATCH = Path("/mnt/c/Users/Lizhou/.gemini/antigravity/brain/b2e797e5-4012-464a-bf88-8c899b443f6e/scratch")
HO_ROOT = WS / "outputs/IMUHOI++/tab3_human_only_refine_20261229"
OUT_ROOT = WS / "outputs/IMUHOI++/route2a_probe_20261229"
CKPT_OUT = OUT_ROOT / "ckpts"
RES_OUT = OUT_ROOT / "results"
HB_OUT = OUT_ROOT / "heartbeats"

sys.path = [p for p in sys.path if "pyhook" not in p and "21_gppaper_maintable" not in p]
for _p in (str(WS), str(B2_SCRATCH), str(WS / "scripts/tab3_human_only_refine_20261229")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
if int(str(np.__version__).split(".")[0]) < 2:
    import numpy.core
    import numpy.core.multiarray
    import numpy.core.umath
    import numpy.core.numeric
    for _n, _m in list(sys.modules.items()):
        if _n == "numpy.core" or _n.startswith("numpy.core."):
            sys.modules.setdefault("numpy._core" + _n[len("numpy.core"):], _m)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix

import run_b2_gate_all25 as b2
import run_human_only_worker as ho_w
from configs import FRAME_RATE, load_config
from dataset.dataset_IMUHOI import IMUDataset
from model.rnn.imuhoi_model import load_model
from model.rnn.online import resolve_online_lookahead, resolve_online_window
from model.rnn.velocity_contact_v4 import heading_rotation_matrix
from train.rnn.scheduled_inputs import sample_gt_lb_prior_stats
from train.rnn.train_utils import build_model_input_dict, call_model_inference
from eval_IMUHOI import (
    _build_published_object_trans,
    _to_smpl24_joint_positions,
    compute_hoi_error_at_gt_contact,
    get_full_sequence_test_path,
    resolve_dataset_path,
    resolve_evaluation_body_model_path,
)
from eval_batch_online import _batched_online_predict_dataset
from utils.human_pose import select_hand_anchor_positions

IMHD_CAMP = IMHDFIX / "outputs/imhdfix_20261202"
IMHD_S2R_ROOT = IMHD_CAMP / "s2r"
IMHD_REAL_TEST_DIR = WS / "process/IMUHOI++cano/processed_split_data_IMHD/test"

R2A_VARIANTS = ("r2a_full135_ug", "r2a_clean17", "r2a_phys_md")

# Exact channel masks (True = object/interaction channel eligible for modality dropout)
POS_OBJ_MASK_IDX = list(range(0, 13)) + list(range(19, 25))  # 19D
VEL_OBJ_MASK_IDX = list(range(3, 9)) + list(range(21, 37)) + list(range(55, 62))  # 29D


def _write_hb(hb_path: Path | None, tag: str, phase: str, progress: float):
    if hb_path is None:
        return
    try:
        alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        resv_mb = torch.cuda.memory_reserved() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        max_resv_mb = torch.cuda.max_memory_reserved() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    except Exception:
        alloc_mb = resv_mb = max_resv_mb = 0.0
    payload = {
        "pid": os.getpid(),
        "tag": tag,
        "phase": phase,
        "progress": round(float(progress), 4),
        "alloc_mb": round(alloc_mb, 1),
        "reserved_mb": round(resv_mb, 1),
        "max_reserved_mb": round(max_resv_mb, 1),
        "updated_at": time.time(),
    }
    tmp = hb_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, hb_path)


def build_route2a_features(
    base_pose, base_root, fused_pos, obj_vel, weights, contact_prob,
    lhand, rhand, human_imu, obj_imu, fps: float = FRAME_RATE,
):
    """Build exact SE(2)-invariant features for all 3 Route-2A variants (all exact 94D / 135D)."""
    bs, seq = base_root.shape[:2]
    device = base_root.device
    dtype = base_root.dtype

    with torch.autocast(device_type=device.type, enabled=False):
        b2f = b2.build_se2_shared_features(
            base_pose, base_root, fused_pos, obj_vel, weights, contact_prob,
            lhand, rhand, human_imu, obj_imu, fps=fps,
        )
        pos_in = b2f["pos_in"].float()
        vel_full135 = b2f["b2_full135"].float()
        yaw_rot = b2f["yaw_rot"]
        yaw_t = yaw_rot.transpose(-1, -2)

        # Clean17: zero ONLY the 12D exposed offline-OT velocity/step channels:
        # [3:9] = (obj_step_loc, obj_vel_local), [21:27] = (lh_obj_vdiff, rh_obj_vdiff)
        vel_clean17 = vel_full135.clone()
        vel_clean17[..., 3:9] = 0.0
        vel_clean17[..., 21:27] = 0.0

        # PhysMD: fill those exact 12D slots with ZERO-EXPOSURE-SHIFT, exact SE(2)-invariant
        # rigid-body object IMU + hand-object sensor physics!
        oimu_f = obj_imu.float().reshape(bs, seq, 9)
        obj_acc_loc = torch.einsum("btij,btj->bti", yaw_t, oimu_f[..., :3])
        obj_jerk_loc = b2._backward_diff_vel(obj_acc_loc, fps)  # 3D
        obj_rot = rotation_6d_to_matrix(oimu_f[..., 3:9].reshape(-1, 6)).reshape(bs, seq, 3, 3)

        # Object angular velocity in object body frame: R_{t-1}^T R_t -> skew vector * fps (3D) + norm (1D)
        obj_ang_vel = torch.zeros((bs, seq, 3), device=device, dtype=torch.float32)
        if seq > 1:
            r_rel = torch.matmul(obj_rot[:, :-1].transpose(-1, -2), obj_rot[:, 1:])
            wx = 0.5 * (r_rel[..., 2, 1] - r_rel[..., 1, 2]) * fps
            wy = 0.5 * (r_rel[..., 0, 2] - r_rel[..., 2, 0]) * fps
            wz = 0.5 * (r_rel[..., 1, 0] - r_rel[..., 0, 1]) * fps
            obj_ang_vel[:, 1:] = torch.stack((wx, wy, wz), dim=-1)
        obj_ang_speed = obj_ang_vel.norm(dim=-1, keepdim=True)  # 1D

        # Inter-hand vector in object IMU frame: R_O^T (lhand - rhand) (3D, exact SE(3)-invariant!)
        lh_f = lhand.float()
        rh_f = rhand.float()
        inter_hand_in_obj = torch.einsum("btji,btj->bti", obj_rot, lh_f - rh_f)  # 3D
        inter_hand_in_obj_vel_norm = b2._backward_diff_vel(inter_hand_in_obj, fps).norm(dim=-1, keepdim=True)  # 1D
        static_prob = (1.0 - contact_prob.float()[..., 2:3]).clamp(0.0, 1.0)  # 1D

        # Pack exact 12D into slots [3:9] (6D) and [21:27] (6D)
        phys_slot_a = torch.cat((obj_ang_vel, obj_jerk_loc), dim=-1)  # 6D -> [3:9]
        phys_slot_b = torch.cat((inter_hand_in_obj, obj_ang_speed, inter_hand_in_obj_vel_norm, static_prob), dim=-1)  # 6D -> [21:27]

        vel_phys_md = vel_clean17.clone()
        vel_phys_md[..., 3:9] = phys_slot_a
        vel_phys_md[..., 21:27] = phys_slot_b

        gate_ones = torch.ones_like(b2f["gate"])

    return {
        "pos_in": pos_in.to(dtype),
        "r2a_full135_ug": vel_full135.to(dtype),
        "r2a_clean17": vel_clean17.to(dtype),
        "r2a_phys_md": vel_phys_md.to(dtype),
        "yaw_rot": yaw_rot,
        "gate_ones": gate_ones,
        "gate_contact": b2f["gate"],
        "b2_full135": b2f["b2_full135"],
    }


def apply_obj_modality_dropout(x: torch.Tensor, obj_idx: list[int], drop_prob: float) -> torch.Tensor:
    """Zero all object/interaction channels per sequence in batch with probability drop_prob."""
    if drop_prob <= 0.0:
        return x
    bs = x.shape[0]
    keep = (torch.rand((bs, 1, 1), device=x.device) >= drop_prob).to(x.dtype)
    out = x.clone()
    out[..., obj_idx] = out[..., obj_idx] * keep
    return out


def verify_route2a_unit_tests(device: torch.device):
    torch.manual_seed(999)
    B, T = 2, 60
    ang = 2.216568
    c, s = math.cos(ang), math.sin(ang)
    q = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=device)
    t_xz = torch.tensor([42.5, 0.0, -73.8], device=device).view(1, 1, 3)
    tr_p = lambda p: torch.einsum("ij,btj->bti", q, p) + t_xz
    tr_v = lambda v: torch.einsum("ij,btj->bti", q, v)

    base_pose = torch.randn(B, T, 60, device=device)
    base_root = torch.cumsum(torch.randn(B, T, 3, device=device) * 0.02, dim=1)
    base_root[..., 1] = 0.95 + 0.05 * torch.randn(B, T, device=device)
    fused_pos = base_root + torch.randn(B, T, 3, device=device) * 0.3
    obj_vel = torch.randn(B, T, 3, device=device) * 0.2
    weights = F.softmax(torch.randn(B, T, 4, device=device), dim=-1)
    cprob = torch.sigmoid(torch.randn(B, T, 3, device=device))
    lhand = base_root + torch.randn(B, T, 3, device=device) * 0.25
    rhand = base_root + torch.randn(B, T, 3, device=device) * 0.25
    ones_ho = torch.ones(B, device=device)

    rand_m = torch.linalg.qr(torch.randn(B, T, 3, 3, device=device))[0]
    root_rot = rand_m * torch.det(rand_m).sign().unsqueeze(-1).unsqueeze(-1)
    himu = torch.randn(B, T, 6, 9, device=device)
    himu[:, :, 0, 3:9] = matrix_to_rotation_6d(root_rot.reshape(-1, 3, 3)).reshape(B, T, 6)

    rand_om = torch.linalg.qr(torch.randn(B, T, 3, 3, device=device))[0]
    obj_rot = rand_om * torch.det(rand_om).sign().unsqueeze(-1).unsqueeze(-1)
    oimu = torch.cat(
        (torch.randn(B, T, 3, device=device), matrix_to_rotation_6d(obj_rot.reshape(-1, 3, 3)).reshape(B, T, 6)),
        dim=-1,
    )

    himu2 = himu.clone()
    himu2[:, :, 0, 3:9] = matrix_to_rotation_6d(torch.einsum("ij,btjk->btik", q, root_rot).reshape(-1, 3, 3)).reshape(B, T, 6)
    oimu2 = torch.cat(
        (tr_v(oimu[..., :3]), matrix_to_rotation_6d(torch.einsum("ij,btjk->btik", q, obj_rot).reshape(-1, 3, 3)).reshape(B, T, 6)),
        dim=-1,
    )

    with torch.inference_mode():
        f1 = build_route2a_features(base_pose, base_root, fused_pos, obj_vel, weights, cprob, lhand, rhand, himu, oimu)
        f2 = build_route2a_features(base_pose, tr_p(base_root), tr_p(fused_pos), tr_v(obj_vel), weights, cprob, tr_p(lhand), tr_p(rhand), himu2, oimu2)
        # Verify zero-exposure-shift on clean17 & phys_md wrt fused_pos / obj_vel!
        f_pert = build_route2a_features(base_pose, base_root, fused_pos + 100.0, obj_vel * -50.0, weights, cprob, lhand, rhand, himu, oimu)
        assert (f1["r2a_clean17"] - f_pert["r2a_clean17"]).abs().max().item() == 0.0, "Exposure leak in r2a_clean17!"
        assert (f1["r2a_phys_md"] - f_pert["r2a_phys_md"]).abs().max().item() == 0.0, "Exposure leak in r2a_phys_md!"

        pos_h = b2.DecoupledPoseYHead().to(device).eval()
        nn.init.normal_(pos_h.net.linear2.weight, std=0.05)
        po1 = pos_h(f1["pos_in"], base_pose, base_root, ones_ho)
        po2 = pos_h(f2["pos_in"], base_pose, tr_p(base_root), ones_ho)
        assert (po1["refined_pose"] - po2["refined_pose"]).abs().max().item() < 1e-4
        assert (po1["refined_y"] - po2["refined_y"]).abs().max().item() < 1e-4

        for vn in R2A_VARIANTS:
            assert f1[vn].shape[-1] == 135
            vh = b2.LeakyGatedVelHead(135, gamma=b2.LEAKY_GAMMA).to(device).eval()
            nn.init.normal_(vh.net.linear2.weight, std=0.05)
            assert sum(p.numel() for p in pos_h.parameters()) + sum(p.numel() for p in vh.parameters()) == 566079
            v1 = vh(f1[vn], base_root, f1["yaw_rot"], f1["gate_ones"], ones_ho)
            v2 = vh(f2[vn], tr_p(base_root), f2["yaw_rot"], f2["gate_ones"], ones_ho)
            r1 = torch.stack((v1["refined_xz"][..., 0], po1["refined_y"], v1["refined_xz"][..., 1]), dim=-1)
            r2 = torch.stack((v2["refined_xz"][..., 0], po2["refined_y"], v2["refined_xz"][..., 1]), dim=-1)
            assert (tr_p(r1) - r2).abs().max().item() < 1e-4, f"SE(2) failed for {vn}"

    print("[SelfTest] PASSED! Exact 566,079 params, 0.0 offline-OT exposure leak in clean17/phys_md, SE(2) < 1e-4.", flush=True)


def extract_train_windows_cpu(
    model, cfg, ds: str, device: torch.device, target_train_wins: int,
    train_cache_dir: Path | None, test_cache_dir: Path | None,
    extract_bs: int = 192, hb_path: Path | None = None, tag: str = "",
):
    t0 = time.time()
    hp_model = model.human_pose_module
    vc_model = model.velocity_contact_module
    ot_model = model.object_trans_module
    hp_model.eval(); vc_model.eval(); ot_model.eval()
    hp_latency = max(0, int(getattr(hp_model, "latency", 0)))
    win_out = 60
    win_extract = win_out + hp_latency

    ds_cfg = cfg.datasets[ds]
    train_dir = Path(resolve_dataset_path(ds_cfg.train_path, str(WS)))
    train_ds = IMUDataset(
        data_dir=str(train_dir), window_size=win_extract, random_window=True, debug=False,
        simulate_imu_noise=True, simulate_imu_noise_seed=42, min_obj_contact_frames=0,
        full_sequence=False, resolve_bimanual_contact_conflicts=False, require_canonical_skeleton=True,
    )
    train_loader = DataLoader(train_ds, batch_size=extract_bs, shuffle=True, num_workers=0, drop_last=False)

    if train_cache_dir is not None:
        cfg.external_hp_cache_dir = str(train_cache_dir)
        hp_model.cache_dir = train_cache_dir

    lb_stats_enabled = bool(getattr(cfg, "object_trans_lb_stats", True))
    lb_min_frames = int(getattr(cfg, "lb_stats_min_frames", 10))
    lb_noise_std = float(getattr(cfg, "lb_stats_noise_std", 0.02))
    lb_drop_prob = float(getattr(cfg, "lb_stats_drop_prob", 0.3))

    buf = {k: [] for k in (
        "fused_pos", "obj_vel", "weights", "contact_prob", "lhand", "rhand",
        "base_root", "base_pose", "human_imu", "obj_imu", "has_object", "pose_gt_6d", "trans_gt",
    )}
    torch.manual_seed(42)
    np.random.seed(42)
    count = 0
    seed_ep = 0
    last_hb = time.time()
    with torch.inference_mode():
        while count < target_train_wins:
            if hasattr(train_ds, "set_epoch"):
                train_ds.set_epoch(seed_ep)
            seed_ep += 1
            for batch in train_loader:
                data_dict = build_model_input_dict(batch, cfg, device, add_noise=True)
                with autocast(enabled=True, dtype=torch.bfloat16):
                    hp_out = call_model_inference(hp_model, data_dict, inference_mode="offline")
                    vc_out = call_model_inference(vc_model, data_dict, hp_out=hp_out, inference_mode="offline")
                    lb_q = None
                    if lb_stats_enabled:
                        lb_q = sample_gt_lb_prior_stats(
                            batch, device, hp_out["pred_hand_glb_pos"].dtype,
                            min_contact_frames=lb_min_frames, noise_std=lb_noise_std, drop_prob=lb_drop_prob,
                        )
                    ot_out = call_model_inference(
                        ot_model, hp_out["pred_palm_glb_pos"], vc_out["pred_hand_contact_prob"],
                        data_dict["obj_trans_init"], inference_mode="offline",
                        obj_imu=data_dict["obj_imu"], human_imu=data_dict["human_imu"],
                        obj_vel_input=vc_out["pred_obj_vel"], contact_init=data_dict["contact_init"],
                        has_object_mask=data_dict["has_object"], human_pose_input=hp_out["p_pred"],
                        root_trans_input=hp_out["root_trans_pred"], lb_prior_quantiles=lb_q,
                        enable_refine=False,
                    )
                bs = data_dict["human_imu"].shape[0]
                ori_gt = batch["ori_root_reduced"][:, :win_out].to(device=device, dtype=torch.float32)
                pose_gt_6d = matrix_to_rotation_6d(ori_gt.reshape(-1, 3, 3)).reshape(bs, win_out, 60)
                trans_gt = batch["trans"][:, :win_out].to(device=device, dtype=torch.float32)
                palms = hp_out["pred_palm_glb_pos"][:, :win_out].float()
                himu = data_dict["human_imu"][:, :win_out].float().reshape(bs, win_out, 6, 9)
                oimu = data_dict["obj_imu"][:, :win_out].float().reshape(bs, win_out, 9)

                buf["fused_pos"].append(ot_out["pred_obj_trans"][:, :win_out].float().cpu())
                buf["obj_vel"].append(vc_out["pred_obj_vel"][:, :win_out].to(torch.float16).cpu())
                buf["weights"].append(ot_out["gating_weights"][:, :win_out].to(torch.float16).cpu())
                buf["contact_prob"].append(vc_out["pred_hand_contact_prob"][:, :win_out, :3].to(torch.float16).cpu())
                buf["lhand"].append(palms[:, :, 0].cpu())
                buf["rhand"].append(palms[:, :, 1].cpu())
                buf["base_root"].append(hp_out["root_trans_pred"][:, :win_out].float().cpu())
                buf["base_pose"].append(hp_out["p_pred"][:, :win_out].to(torch.float16).cpu())
                buf["human_imu"].append(himu.to(torch.float16).cpu())
                buf["obj_imu"].append(oimu.to(torch.float16).cpu())
                buf["has_object"].append(data_dict["has_object"].float().view(bs).cpu())
                buf["pose_gt_6d"].append(pose_gt_6d.to(torch.float16).cpu())
                buf["trans_gt"].append(trans_gt.cpu())
                count += bs
                if time.time() - last_hb > 4.0:
                    _write_hb(hb_path, tag, "extract", min(1.0, count / target_train_wins))
                    last_hb = time.time()
                if count >= target_train_wins:
                    break

    if test_cache_dir is not None:
        cfg.external_hp_cache_dir = str(test_cache_dir)
        hp_model.cache_dir = test_cache_dir
    del train_ds, train_loader
    tr_buf = {k: torch.cat(v, dim=0)[:target_train_wins].contiguous() for k, v in buf.items()}
    print(f"  [Extract bs={extract_bs}] train={tr_buf['base_root'].shape[0]} wins ({time.time()-t0:.1f}s)", flush=True)
    return tr_buf


def train_route2a_heads(
    tr_buf: dict, device: torch.device, steps: int, batch_size: int = 512,
    micro_batch_size: int = 256, hb_path: Path | None = None, tag: str = "",
):
    t0 = time.time()
    torch.manual_seed(42)
    pos_head = b2.DecoupledPoseYHead().to(device)
    vel_heads = {vk: b2.LeakyGatedVelHead(135, gamma=b2.LEAKY_GAMMA).to(device) for vk in R2A_VARIANTS}
    obj_drop_map = {"r2a_full135_ug": 0.25, "r2a_clean17": 0.25, "r2a_phys_md": 0.35}

    opt_pos = torch.optim.AdamW(pos_head.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch_pos = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pos, T_max=steps, eta_min=1e-5)
    opts_vel = {k: torch.optim.AdamW(vel_heads[k].parameters(), lr=1.5e-3, weight_decay=1e-4) for k in R2A_VARIANTS}
    schs_vel = {k: torch.optim.lr_scheduler.CosineAnnealingLR(opts_vel[k], T_max=steps, eta_min=1e-5) for k in R2A_VARIANTS}

    n_tr = tr_buf["base_root"].shape[0]
    gen_cpu = torch.Generator(device="cpu").manual_seed(42)
    accum = max(1, batch_size // micro_batch_size)
    perm = torch.randperm(n_tr, generator=gen_cpu)
    shuf_buf = {k: v[perm].contiguous() for k, v in tr_buf.items()}
    cursor = 0

    pos_head.train()
    for vh in vel_heads.values():
        vh.train()

    last_losses = {}
    last_hb = time.time()
    for step in range(1, steps + 1):
        opt_pos.zero_grad(set_to_none=True)
        for vk in R2A_VARIANTS:
            opts_vel[vk].zero_grad(set_to_none=True)

        step_lp = 0.0
        step_lv = {k: 0.0 for k in R2A_VARIANTS}

        for _ in range(accum):
            if cursor + micro_batch_size > n_tr:
                perm = torch.randperm(n_tr, generator=gen_cpu)
                shuf_buf = {k: v[perm].contiguous() for k, v in tr_buf.items()}
                cursor = 0
            s_i, e_i = cursor, cursor + micro_batch_size
            cursor = e_i

            b_pose = shuf_buf["base_pose"][s_i:e_i].to(device=device, dtype=torch.float32, non_blocking=True)
            b_root = shuf_buf["base_root"][s_i:e_i].to(device=device, non_blocking=True)
            b_fpos = shuf_buf["fused_pos"][s_i:e_i].to(device=device, non_blocking=True)
            b_ovel = shuf_buf["obj_vel"][s_i:e_i].to(device=device, dtype=torch.float32, non_blocking=True)
            b_w = shuf_buf["weights"][s_i:e_i].to(device=device, dtype=torch.float32, non_blocking=True)
            b_cp = shuf_buf["contact_prob"][s_i:e_i].to(device=device, dtype=torch.float32, non_blocking=True)
            b_lh = shuf_buf["lhand"][s_i:e_i].to(device=device, non_blocking=True)
            b_rh = shuf_buf["rhand"][s_i:e_i].to(device=device, non_blocking=True)
            b_himu = shuf_buf["human_imu"][s_i:e_i].to(device=device, dtype=torch.float32, non_blocking=True)
            b_oimu = shuf_buf["obj_imu"][s_i:e_i].to(device=device, dtype=torch.float32, non_blocking=True)
            b_ho = shuf_buf["has_object"][s_i:e_i].to(device=device, non_blocking=True)
            b_pgt = shuf_buf["pose_gt_6d"][s_i:e_i].to(device=device, dtype=torch.float32, non_blocking=True)
            b_tgt = shuf_buf["trans_gt"][s_i:e_i].to(device=device, non_blocking=True)

            mask = b_ho.bool().view(-1, 1)
            if not bool(mask.any()):
                continue
            bs, seq = b_pgt.shape[:2]
            m_exp = mask.expand(bs, seq)
            valid_b = mask.squeeze(-1)
            gt_xz_v = b_tgt[..., [0, 2]][valid_b]
            gt_rel_xz = gt_xz_v - gt_xz_v[:, :1]
            v_gt = (gt_xz_v[:, 1:] - gt_xz_v[:, :-1]) * FRAME_RATE
            d_gt_h = {h: gt_xz_v[:, h:] - gt_xz_v[:, :-h] for h in (5, 15, 30)}
            ones_ho = torch.ones((bs,), device=device, dtype=torch.float32)

            with torch.no_grad():
                feats = build_route2a_features(
                    b_pose, b_root, b_fpos, b_ovel, b_w, b_cp, b_lh, b_rh, b_himu, b_oimu,
                )
            del b_fpos, b_ovel, b_w, b_cp, b_lh, b_rh, b_himu, b_oimu

            # 1. Shared Pose+Y head with 25% object modality dropout
            pos_in_drop = apply_obj_modality_dropout(feats["pos_in"], POS_OBJ_MASK_IDX, 0.25)
            with autocast(enabled=True, dtype=torch.bfloat16):
                pout = pos_head(pos_in_drop, b_pose, b_root, ones_ho)
                l_pose = F.mse_loss(pout["refined_pose"].float()[m_exp], b_pgt[m_exp])
                l_y = F.mse_loss(pout["refined_y"].float()[m_exp], b_tgt[..., 1][m_exp])
                loss_p = (100.0 * l_pose + 10.0 * l_y) / accum
            loss_p.backward()
            step_lp += float(loss_p.item())
            del pos_in_drop, pout, l_pose, l_y, loss_p

            # 2. All 3 ungated Route-2A velocity heads with object modality dropout
            for vk in R2A_VARIANTS:
                vin_drop = apply_obj_modality_dropout(feats[vk], VEL_OBJ_MASK_IDX, obj_drop_map[vk])
                with autocast(enabled=True, dtype=torch.bfloat16):
                    vout = vel_heads[vk](vin_drop, b_root, feats["yaw_rot"], feats["gate_ones"], ones_ho)
                    ref_xz_v = vout["refined_xz"][valid_b]
                    l_rel_xz = F.mse_loss(ref_xz_v - ref_xz_v[:, :1], gt_rel_xz)
                    v_pred = (ref_xz_v[:, 1:] - ref_xz_v[:, :-1]) * FRAME_RATE
                    l_vel1 = F.mse_loss(v_pred, v_gt)
                    l_h = 0.0
                    for h in (5, 15, 30):
                        l_h = l_h + F.mse_loss(ref_xz_v[:, h:] - ref_xz_v[:, :-h], d_gt_h[h])
                    l_reg = (vout["vel_corr_local_xz"][valid_b] ** 2).mean()
                    loss_v = (10.0 * l_rel_xz + 1.0 * l_vel1 + 10.0 * l_h + 0.05 * l_reg) / accum
                loss_v.backward()
                step_lv[vk] += float(loss_v.item())
                del vin_drop, vout, ref_xz_v, l_rel_xz, v_pred, l_vel1, l_h, l_reg, loss_v

            del feats, b_pose, b_root, b_ho, b_pgt, b_tgt, gt_xz_v, gt_rel_xz, v_gt, d_gt_h

        clip_grad_norm_(pos_head.parameters(), max_norm=1.0)
        opt_pos.step()
        sch_pos.step()
        for vk in R2A_VARIANTS:
            clip_grad_norm_(vel_heads[vk].parameters(), max_norm=1.0)
            opts_vel[vk].step()
            schs_vel[vk].step()
            if step == steps:
                last_losses[vk] = step_lv[vk]
        if step == steps:
            last_losses["pos_y"] = step_lp
        if time.time() - last_hb > 4.0:
            _write_hb(hb_path, tag, "train", step / steps)
            last_hb = time.time()

    pos_head.eval()
    for vh in vel_heads.values():
        vh.eval()
    del shuf_buf, opt_pos, sch_pos, opts_vel, schs_vel
    torch.cuda.empty_cache()
    print(
        f"  [Train {steps} steps in {time.time()-t0:.1f}s] posY={last_losses.get('pos_y',0):.4f} | "
        + " | ".join(f"{k}={last_losses.get(k,0):.4f}" for k in R2A_VARIANTS),
        flush=True,
    )
    return pos_head, vel_heads


def run_online_probe_streams(
    r2a_pos, r2a_vels: dict, ho_pos, ho_vel_un, b2_pos, b2_vel,
    pred: dict, sample: dict, device: torch.device, T: int,
    stress_se2: bool = False, win_chunk: int = 64,
):
    W, L = 60, 10
    W_tot = W + L
    fused_pos = pred["pred_obj_trans"][:T].float().to(device)
    obj_vel = pred["pred_obj_vel"][:T].float().to(device)
    weights = pred["gating_weights"][:T].float().to(device)
    cprob = pred["pred_hand_contact_prob"][:T, :3].float().to(device)
    s1_palms = pred["stage1_pred_palm_glb_pos"][:T].float().to(device)
    lhand, rhand = s1_palms[:, 0], s1_palms[:, 1]
    base_root = pred["stage1_root_trans_pred"][:T].float().to(device)
    base_pose = pred["stage1_p_pred"][:T].float().to(device)
    himu = sample["human_imu"][:T].float().to(device).reshape(T, 6, 9)
    oimu = sample["obj_imu"][:T].float().to(device).reshape(T, 9)
    has_obj = torch.tensor([1.0 if bool(sample.get("has_object", True)) else 0.0], device=device)
    ones_ho = torch.ones((1,), device=device)

    q_yaw = None
    t_xz = None
    if stress_se2:
        ang = 2.216568
        c, s = math.cos(ang), math.sin(ang)
        q_yaw = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=device, dtype=torch.float32)
        t_xz = torch.tensor([10.0, 0.0, -10.0], device=device, dtype=torch.float32).view(1, 3)
        tr_pos = lambda p: torch.einsum("ij,tj->ti", q_yaw, p) + t_xz
        tr_vec = lambda v: torch.einsum("ij,tj->ti", q_yaw, v)
        fused_pos = tr_pos(fused_pos)
        lhand = tr_pos(lhand)
        rhand = tr_pos(rhand)
        base_root = tr_pos(base_root)
        obj_vel = tr_vec(obj_vel)
        himu = himu.clone()
        r_rot = rotation_6d_to_matrix(himu[:, 0, 3:9])
        himu[:, 0, 3:9] = matrix_to_rotation_6d(torch.einsum("ij,tjk->tik", q_yaw, r_rot))
        oimu = oimu.clone()
        oimu[:, :3] = tr_vec(oimu[:, :3])
        o_rot = rotation_6d_to_matrix(oimu[:, 3:9])
        oimu[:, 3:9] = matrix_to_rotation_6d(torch.einsum("ij,tjk->tik", q_yaw, o_rot))

    def _run_chunk(bp, br, fp, ov, wt, cp, lh, rh, hi, oi, ho_m, ones_m):
        f = build_route2a_features(bp, br, fp, ov, wt, cp, lh, rh, hi, oi)
        po = r2a_pos(f["pos_in"], bp, br, ones_m)
        out = {"r2a_pose": po["refined_pose"], "r2a_y": po["refined_y"]}
        for vk in R2A_VARIANTS:
            vo = r2a_vels[vk](f[vk], br, f["yaw_rot"], f["gate_ones"], ones_m)
            out[f"{vk}_step"] = vo["step_corr_world_xz"]
        if not stress_se2:
            # HO-Ungated reference (exact same rollout)
            hof = ho_w.build_human_only_and_b2_features(bp, br, fp, ov, wt, cp, lh, rh, hi, oi)
            hpo = ho_pos(hof["pos_in_ho"], bp, br, ones_m)
            hvo = ho_vel_un(hof["vel_in_ho"], br, hof["yaw_rot"], hof["gate_ones"], ones_m)
            out["ho_pose"] = hpo["refined_pose"]
            out["ho_y"] = hpo["refined_y"]
            out["ho_step"] = hvo["step_corr_world_xz"]
            # B2-135 reference
            bpo = b2_pos(f["pos_in"], bp, br, ho_m)
            bvo = b2_vel(f["b2_full135"], br, f["yaw_rot"], f["gate_contact"], ho_m)
            out["b2_pose"] = bpo["refined_pose"]
            out["b2_y"] = bpo["refined_y"]
            out["b2_step"] = bvo["step_corr_world_xz"]
        return out

    if T <= W_tot:
        res = _run_chunk(
            base_pose.unsqueeze(0), base_root.unsqueeze(0), fused_pos.unsqueeze(0), obj_vel.unsqueeze(0),
            weights.unsqueeze(0), cprob.unsqueeze(0), lhand.unsqueeze(0), rhand.unsqueeze(0),
            himu.unsqueeze(0), oimu.unsqueeze(0), has_obj, ones_ho,
        )
        seq_out = {k: v[0] for k, v in res.items()}
    else:
        num_win = T - W_tot + 1
        idx = torch.arange(W_tot, device=device).unsqueeze(0) + torch.arange(num_win, device=device).unsqueeze(1)
        chunks = {}
        for s in range(0, num_win, win_chunk):
            sub = idx[s:s + win_chunk]
            bs_w = sub.shape[0]
            c_out = _run_chunk(
                base_pose[sub], base_root[sub], fused_pos[sub], obj_vel[sub],
                weights[sub], cprob[sub], lhand[sub], rhand[sub], himu[sub], oimu[sub],
                has_obj.expand(bs_w), ones_ho.expand(bs_w),
            )
            for k, v in c_out.items():
                chunks.setdefault(k, []).append(v)
        seq_out = {}
        for k, vlist in chunks.items():
            full = torch.cat(vlist, dim=0)
            seq_out[k] = torch.cat([full[0, :W], full[1:, W - 1], full[-1, W:]], dim=0)

    roots = {}
    for vk in R2A_VARIANTS:
        b_xz = b2.leaky_integrate_seq_xz(seq_out[f"{vk}_step"], b2.LEAKY_GAMMA)
        rr = torch.stack((base_root[:, 0] + b_xz[:, 0], seq_out["r2a_y"], base_root[:, 2] + b_xz[:, 1]), dim=-1)
        if stress_se2:
            rr = torch.einsum("ji,tj->ti", q_yaw, rr - t_xz)
        roots[vk] = rr

    poses = {"r2a": seq_out["r2a_pose"]}
    if not stress_se2:
        for name, skey, ykey, pkey in (
            ("ho_ungated", "ho_step", "ho_y", "ho_pose"),
            ("b2_full135", "b2_step", "b2_y", "b2_pose"),
        ):
            b_xz = b2.leaky_integrate_seq_xz(seq_out[skey], b2.LEAKY_GAMMA)
            roots[name] = torch.stack((base_root[:, 0] + b_xz[:, 0], seq_out[ykey], base_root[:, 2] + b_xz[:, 1]), dim=-1)
            poses[name] = seq_out[pkey]

    return poses, roots


def evaluate_probe(
    model, r2a_pos, r2a_vels: dict, ho_pos, ho_vel_un, b2_pos, b2_vel,
    pred_cache: dict, sample_cache: list, device: torch.device,
    hb_path: Path | None = None, tag: str = "",
):
    hp_mod = model.human_pose_module
    variants = ("stage1", "ho_ungated", "b2_full135") + R2A_VARIANTS
    agg = {v: {k: [] for k in ("mpjpe", "mpjre", "root", "root_xz", "root_y", "obj", "hoi", "obj_jit_mm", "hum_jit_mm")} for v in variants}
    max_se2 = {vk: 0.0 for vk in R2A_VARIANTS}
    last_hb = time.time()

    def _fk(pose_seq, root_ref, s1_full, sample, T):
        if hasattr(hp_mod, "fk_orientation_6d"):
            orient_6d = hp_mod.fk_orientation_6d(sample["human_imu"][:T].float().to(device).unsqueeze(0))
            orient_mat = rotation_6d_to_matrix(orient_6d.reshape(-1, 6)).reshape(1, T, -1, 3, 3)
            jloc = hp_mod._compute_fk_joints_batched(pose_seq.unsqueeze(0), orient_mat.clone(), sample.get("body_model_type"))[0]
            full = hp_mod._reduced_glb_6d_to_full_glb_mat(pose_seq.reshape(T, -1, 6), orient_mat[0, :, :6]).reshape(T, 24, 3, 3)
        else:
            tmp = {"p_pred": pose_seq.unsqueeze(0), "root_trans_pred": root_ref.unsqueeze(0), "stage1_pred_full_pose_rotmat": s1_full.unsqueeze(0)}
            hp_mod.derive_refined_human_outputs(tmp, {"body_model_type": sample.get("body_model_type")})
            jloc = tmp["pred_joints_local"][0]
            full = tmp["pred_full_pose_rotmat"][0]
        return jloc, full

    def _jit(pos_m):
        if pos_m.shape[0] < 3:
            return 0.0
        return float((pos_m[2:] - 2.0 * pos_m[1:-1] + pos_m[:-2]).norm(dim=-1).mean().item() * 1000.0)

    n_seq = len(sample_cache)
    with torch.inference_mode():
        for seq_idx, sample in enumerate(sample_cache):
            raw_pred = pred_cache[sample["_cache_key"]]
            pred = {k: (v[0] if isinstance(v, torch.Tensor) and v.dim() >= 2 and v.shape[0] == 1 else v) for k, v in raw_pred.items()}
            T = min(int(pred["p_pred"].shape[0]), int(sample["trans"].shape[0]))
            if T < 5:
                continue

            gt_trans = sample["trans"][:T].float().to(device)
            gt_obj = sample["obj_trans"][:T].float().to(device)
            gt_joints = _to_smpl24_joint_positions(sample["position_global"][:T].float().to(device))
            gt_palms = select_hand_anchor_positions(gt_joints)
            gt_pose = sample["pose"][:T].float().to(device)
            l_gt = sample["lhand_contact"][:T].bool().to(device)
            r_gt = sample["rhand_contact"][:T].bool().to(device)

            s1_root = pred["stage1_root_trans_pred"][:T].float().to(device)
            s1_jloc = pred["stage1_pred_joints_local"][:T].float().to(device)
            s1_full = pred["stage1_pred_full_pose_rotmat"][:T].float().to(device)
            s1_palms = pred["stage1_pred_palm_glb_pos"][:T].float().to(device)
            raw_obj = pred["pred_obj_trans"][:T].float().to(device)
            l_fk = pred["pred_lhand_obj_trans"][:T].float().to(device)
            r_fk = pred["pred_rhand_obj_trans"][:T].float().to(device)
            imu_p = pred["pred_imu_obj_trans"][:T].float().to(device)
            sta_p = pred["pred_static_obj_trans"][:T].float().to(device)
            gw = pred["gating_weights"][:T].float().to(device)

            poses, roots = run_online_probe_streams(
                r2a_pos, r2a_vels, ho_pos, ho_vel_un, b2_pos, b2_vel, pred, sample, device, T, stress_se2=False
            )
            if seq_idx < 6:
                _, roots_s = run_online_probe_streams(
                    r2a_pos, r2a_vels, ho_pos, ho_vel_un, b2_pos, b2_vel, pred, sample, device, T, stress_se2=True
                )
                for vk in R2A_VARIANTS:
                    max_se2[vk] = max(max_se2[vk], float((roots_s[vk] - roots[vk]).abs().max().item() * 100.0))

            fk_cache = {}
            for pk, rkey in (("r2a", "r2a_clean17"), ("ho_ungated", "ho_ungated"), ("b2_full135", "b2_full135")):
                jloc, full = _fk(poses[pk], roots[rkey], s1_full, sample, T)
                mpjpe_v = float(((jloc[:, :22] - jloc[:, 0:1]) - (gt_joints[:, :22] - gt_joints[:, 0:1])).norm(dim=-1).mean().item() * 100.0)
                mpjre_v = b2.compute_mpjre(full, gt_pose, hp_mod)
                fk_cache[pk] = (jloc, select_hand_anchor_positions(jloc), mpjpe_v, mpjre_v)

            for vname in variants:
                if vname == "stage1":
                    cur_root, cur_jloc, cur_palms, cur_obj = s1_root, s1_jloc, s1_palms, raw_obj
                    mpjpe_v = float(((s1_jloc[:, :22] - s1_jloc[:, 0:1]) - (gt_joints[:, :22] - gt_joints[:, 0:1])).norm(dim=-1).mean().item() * 100.0)
                    mpjre_v = b2.compute_mpjre(s1_full, gt_pose, hp_mod)
                else:
                    fk_k = "r2a" if vname in R2A_VARIANTS else vname
                    cur_jloc, ploc, mpjpe_v, mpjre_v = fk_cache[fk_k]
                    cur_root = roots[vname]
                    cur_palms = ploc + cur_root.unsqueeze(1)
                    cur_obj = _build_published_object_trans(raw_obj, s1_palms, cur_palms, l_fk, r_fk, imu_p, sta_p, gw)

                rdiff = cur_root - gt_trans
                agg[vname]["mpjpe"].append(mpjpe_v)
                agg[vname]["mpjre"].append(mpjre_v)
                agg[vname]["root"].append(float((rdiff.norm(dim=-1) * 100.0).mean().item()))
                agg[vname]["root_xz"].append(float((rdiff[:, [0, 2]].norm(dim=-1) * 100.0).mean().item()))
                agg[vname]["root_y"].append(float((rdiff[:, 1].abs() * 100.0).mean().item()))
                agg[vname]["obj"].append(float(((cur_obj - gt_obj).norm(dim=-1) * 100.0).mean().item()))
                agg[vname]["obj_jit_mm"].append(_jit(cur_obj))
                agg[vname]["hum_jit_mm"].append(_jit(cur_jloc[:, :22] + cur_root.unsqueeze(1)))
                hv = compute_hoi_error_at_gt_contact(cur_obj, gt_obj, cur_palms, gt_palms, l_gt, r_gt)
                if hv is not None and not np.isnan(float(hv)):
                    agg[vname]["hoi"].append(float(hv))

            if time.time() - last_hb > 4.0:
                _write_hb(hb_path, tag, "eval_metrics", (seq_idx + 1) / max(1, n_seq))
                last_hb = time.time()

    res = {vn: {mk: float(np.mean(mv)) if mv else None for mk, mv in md.items()} for vn, md in agg.items()}
    return res, max_se2


def run_single_tag(tag: str, device: torch.device, extract_bs: int = 192, eval_online_bs: int = 12, online_chunk: int = 8, force: bool = False):
    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    RES_OUT.mkdir(parents=True, exist_ok=True)
    HB_OUT.mkdir(parents=True, exist_ok=True)
    hb_path = HB_OUT / f"{tag}.json"
    res_path = RES_OUT / f"{tag}.json"
    ckpt_path = CKPT_OUT / f"{tag}_r2a.pt"

    if res_path.is_file() and ckpt_path.is_file() and not force:
        print(f"[SkipDone] {tag}", flush=True)
        return

    sp = next(s for s in b2.resolve_all_25_specs() if s["tag"] == tag)
    ds, ext_m = sp["ds"], sp["ext_method"]
    t_start = time.time()
    print(f"\n=== [Route 2A Probe] {sp['label']} ({tag}) ===", flush=True)
    _write_hb(hb_path, tag, "init", 0.0)

    tr_cdir, te_cdir = (None, None)
    hp_ckpt, vc_ckpt, ot_ckpt = sp["hp_ckpt"], sp["vc_ckpt"], sp["orig_ot_ckpt"]
    if ext_m is not None:
        tr_cdir, te_cdir = b2.ensure_full_noitom_ext_caches(ds, ext_m)
        hp_ckpt = str(te_cdir / "manifest.json")

    train_cfg, _ = b2.load_base_eval_cfg(ds)
    train_cfg.enable_ot_refine = True
    train_cfg.refine_coord_frame = "world"
    if te_cdir is not None:
        train_cfg.external_hp_cache_dir = str(te_cdir)
        train_cfg.external_hp_method = ext_m

    if ds == "imhd":
        if ext_m is None:
            eval_cfg = load_config(str(IMHD_CAMP / "configs/diag_recorded_main__full__imhd.yaml"))
            eval_te_cdir, eval_hp_ckpt = None, str(IMHD_CAMP / "inputs/hp_imhd/best.pt")
            eval_vc_ckpt, eval_ot_ckpt = vc_ckpt, ot_ckpt
        else:
            eval_cfg = load_config(str(IMHD_S2R_ROOT / f"configs/plug_ot_{ext_m}.yaml"))
            eval_te_cdir = (IMHD_S2R_ROOT / "cache/imhd/tip") if ext_m == "tip" else (IMHD_CAMP / f"cache/imhd/{ext_m}")
            eval_hp_ckpt = str(eval_te_cdir / "manifest.json")
            ot_dir = Path(ot_ckpt).parent
            eval_vc_ckpt = str(ot_dir / "final_velocity_contact.np1.pt") if (ot_dir / "final_velocity_contact.np1.pt").is_file() else vc_ckpt
            eval_ot_ckpt = str(ot_dir / "final_object_trans.np1.pt") if (ot_dir / "final_object_trans.np1.pt").is_file() else ot_ckpt
        eval_cfg.enable_ot_refine = True
        eval_cfg.refine_coord_frame = "world"
        if eval_te_cdir is not None:
            eval_cfg.external_hp_cache_dir = str(eval_te_cdir)
            eval_cfg.external_hp_method = ext_m
        test_data_path = str(IMHD_REAL_TEST_DIR)
    else:
        eval_cfg = train_cfg
        eval_hp_ckpt, eval_vc_ckpt, eval_ot_ckpt = hp_ckpt, vc_ckpt, ot_ckpt
        test_data_path = resolve_dataset_path(get_full_sequence_test_path(train_cfg.datasets[ds]), str(WS))

    b2.u_mod.setup_seed(42)
    test_ds = IMUDataset(
        data_dir=str(test_data_path), window_size=60, debug=False,
        simulate_imu_noise=True, simulate_imu_noise_seed=42, min_obj_contact_frames=0,
        full_sequence=True, resolve_bimanual_contact_conflicts=False, require_canonical_skeleton=True,
    )
    body_path, _, _ = resolve_evaluation_body_model_path(eval_cfg, eval_cfg.datasets[ds], test_ds.sequence_info)
    train_cfg.body_model_path = body_path
    eval_cfg.body_model_path = body_path

    target_wins = 48000 if ds == "omomo" else (32000 if ds in ("behave", "hodome") else 24000)
    train_steps = 3000 if ds == "omomo" else 2000

    if ckpt_path.is_file() and not force:
        ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        r2a_pos = b2.DecoupledPoseYHead().to(device).eval()
        r2a_pos.load_state_dict(ck["pos_head"])
        r2a_vels = {}
        for vk in R2A_VARIANTS:
            vh = b2.LeakyGatedVelHead(135, gamma=float(ck["gamma"])).to(device).eval()
            vh.load_state_dict(ck["vel_heads"][vk])
            r2a_vels[vk] = vh
        t_extract = t_train = 0.0
    else:
        t0 = time.time()
        train_model = load_model(
            train_cfg, device, no_trans=False,
            module_paths={"human_pose": hp_ckpt, "velocity_contact": vc_ckpt, "object_trans": ot_ckpt},
            object_trans_arch="v2", velocity_contact_arch="v5",
        )
        train_model.eval()
        _write_hb(hb_path, tag, "extract", 0.0)
        tr_buf = extract_train_windows_cpu(
            train_model, train_cfg, ds, device, target_wins, tr_cdir, te_cdir,
            extract_bs=extract_bs, hb_path=hb_path, tag=tag,
        )
        t_extract = time.time() - t0
        del train_model; gc.collect(); torch.cuda.empty_cache()

        t1 = time.time()
        _write_hb(hb_path, tag, "train", 0.0)
        r2a_pos, r2a_vels = train_route2a_heads(tr_buf, device, steps=train_steps, batch_size=512, hb_path=hb_path, tag=tag)
        t_train = time.time() - t1
        del tr_buf; gc.collect(); torch.cuda.empty_cache()

        tmp_ck = ckpt_path.with_suffix(".tmp.pt")
        torch.save(
            {
                "protocol": "route2a_probe_ungated_moddrop",
                "tag": tag, "ds": ds, "ext_method": ext_m,
                "target_wins": target_wins, "train_steps": train_steps,
                "gamma": b2.LEAKY_GAMMA, "params_per_variant": 566079,
                "pos_head": r2a_pos.state_dict(),
                "vel_heads": {k: v.state_dict() for k, v in r2a_vels.items()},
            },
            str(tmp_ck),
        )
        os.replace(tmp_ck, ckpt_path)

    # Online Eval alongside existing HO-Ungated and Table-3 B2-135
    t2 = time.time()
    _write_hb(hb_path, tag, "eval_online", 0.0)
    eval_model = load_model(
        eval_cfg, device, no_trans=False,
        module_paths={"human_pose": eval_hp_ckpt, "velocity_contact": eval_vc_ckpt, "object_trans": eval_ot_ckpt},
        object_trans_arch="v2", velocity_contact_arch="v5",
    )
    eval_model.eval()

    ho_ck = torch.load(str(HO_ROOT / f"ckpts/{tag}_ho_b2_leaky.pt"), map_location=device, weights_only=False)
    ho_pos = b2.DecoupledPoseYHead().to(device).eval(); ho_pos.load_state_dict(ho_ck["pos_head"])
    ho_vel_un = b2.LeakyGatedVelHead(135, gamma=float(ho_ck["gamma"])).to(device).eval(); ho_vel_un.load_state_dict(ho_ck["vel_heads"]["ho_ungated"])

    b2_ck = torch.load(str(b2.CKPT_DIR / f"{tag}_b2_leaky.pt"), map_location=device, weights_only=False)
    b2_pos = b2.DecoupledPoseYHead().to(device).eval(); b2_pos.load_state_dict(b2_ck["pos_head"])
    b2_vel = b2.LeakyGatedVelHead(135, gamma=float(b2_ck["gamma"])).to(device).eval(); b2_vel.load_state_dict(b2_ck["vel_heads"]["b2_full135"])

    b2.u_mod.setup_seed(42)
    hb_stop = threading.Event()
    def _hb_loop():
        while not hb_stop.wait(15.0):
            _write_hb(hb_path, tag, "eval_online", 0.5)
    thr = threading.Thread(target=_hb_loop, daemon=True)
    thr.start()
    try:
        with torch.inference_mode():
            pred_cache, sample_cache = _batched_online_predict_dataset(
                eval_model, test_ds, eval_cfg, device,
                online_batch_size=eval_online_bs,
                online_window=resolve_online_window(eval_cfg, 60),
                online_lookahead=resolve_online_lookahead(eval_cfg, 10),
                use_object_data=True, compute_fk=False, refine_human=True,
                sort_desc=True, eval_imu_noise=False, eval_imu_noise_seed=None,
                online_chunk=online_chunk,
            )
    finally:
        hb_stop.set(); thr.join(timeout=2.0)
    torch.cuda.empty_cache()

    _write_hb(hb_path, tag, "eval_metrics", 0.0)
    metrics, max_se2 = evaluate_probe(
        eval_model, r2a_pos, r2a_vels, ho_pos, ho_vel_un, b2_pos, b2_vel,
        pred_cache, sample_cache, device, hb_path=hb_path, tag=tag,
    )
    t_eval = time.time() - t2
    t_total = time.time() - t_start
    peak_resv = torch.cuda.max_memory_reserved() / (1024 ** 2)

    print(f"  [DONE {tag}] extract={t_extract:.1f}s train={t_train:.1f}s eval={t_eval:.1f}s total={t_total:.1f}s | peakResv={peak_resv:.0f}M | maxSE2={max(max_se2.values()):.5f}cm", flush=True)
    for vn in ("stage1", "ho_ungated", "b2_full135") + R2A_VARIANTS:
        m = metrics[vn]
        print(f"    {vn:<15} | Obj {m['obj']:6.2f} | HOI {m['hoi']:6.2f} | Pos {m['mpjpe']:5.2f} | Root {m['root']:6.2f} (XZ {m['root_xz']:6.2f}, Y {m['root_y']:5.2f}) | JitO {m['obj_jit_mm']:5.2f}", flush=True)

    payload = {
        "tag": tag, "label": sp["label"], "ds": ds, "ext_method": ext_m,
        "n_test": len(sample_cache), "params_per_variant": 566079,
        "timing_sec": {"extract": round(t_extract, 1), "train": round(t_train, 1), "eval": round(t_eval, 1), "total": round(t_total, 1)},
        "vram_mb": {"peak_reserved": round(peak_resv, 1)},
        "max_se2_diff_cm": max_se2,
        "metrics": metrics,
    }
    tmp_r = res_path.with_suffix(".tmp.json")
    tmp_r.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_r, res_path)
    _write_hb(hb_path, tag, "done", 1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--mem_frac", type=float, default=None)
    ap.add_argument("--extract_bs", type=int, default=192)
    ap.add_argument("--eval_online_bs", type=int, default=12)
    ap.add_argument("--online_chunk", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    if args.mem_frac is not None and 0.0 < args.mem_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, device=0)
    if args.self_test:
        verify_route2a_unit_tests(device)
        return 0
    if not args.tag:
        ap.error("--tag required")
    try:
        run_single_tag(args.tag, device, args.extract_bs, args.eval_online_bs, args.online_chunk, args.force)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
