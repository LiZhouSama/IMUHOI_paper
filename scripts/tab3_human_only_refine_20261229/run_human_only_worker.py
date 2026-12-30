#!/usr/bin/env python3
"""
Single-pipeline worker for Table 3 equal-capacity Human-Only Refine control (Plan B):
  - ho_ungated : Zero-masked 94D pos_head + 135D vel_head (exact 566,079 params = 1.000x),
                 ALL object/interaction features zeroed, contact gate disabled (g == 1).
  - ho_gated   : Shares pos_head + independent zero-masked 135D vel_head with the same
                 contact gate g = max(p_L, p_R, w_L + w_R) as B2-Gate.
  - b2_full135 : Loaded from existing Table 3 checkpoint for automatic paper-parity check.
  - stage1     : Unrefined frozen host (w/o Ref.).

Matches Table 3's exact protocol:
  - Official NOITOM 7-IMU noise (canonicalized sequence_noise_key, seed=42).
  - Training budget: OMOMO 48k wins / 3000 steps; BEHAVE & HODome 32k wins / 2000 steps;
    IMHD^2 & PAHOI 24k wins / 2000 steps; batch_size=512; AdamW lr=1.5e-3; CosineAnnealingLR.
  - IMHD^2 trains on synthetic object IMU and evaluates zero-shot S2R on REAL object IMU
    (matching eval_imhd_s2r_b2.py and Table 3 exactly).
  - Memory-lean design: keeps tr_buf on CPU RAM, moves frozen model to CPU during head
    training, supports hard per-process VRAM cap via --mem_frac, and writes live heartbeats.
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
OUT_ROOT = WS / "outputs/IMUHOI++/tab3_human_only_refine_20261229"
CKPT_OUT = OUT_ROOT / "ckpts"
RES_OUT = OUT_ROOT / "results"
HB_OUT = OUT_ROOT / "heartbeats"

sys.path = [p for p in sys.path if "pyhook" not in p and "21_gppaper_maintable" not in p]
for _p in (str(WS), str(B2_SCRATCH)):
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

HO_VARIANTS = ("ho_ungated", "ho_gated")


def _write_hb(hb_path: Path | None, tag: str, phase: str, progress: float, extra: dict | None = None):
    if hb_path is None:
        return
    try:
        alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        resv_mb = torch.cuda.memory_reserved() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        max_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        max_resv_mb = torch.cuda.max_memory_reserved() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    except Exception:
        alloc_mb = resv_mb = max_alloc_mb = max_resv_mb = 0.0
    payload = {
        "pid": os.getpid(),
        "tag": tag,
        "phase": phase,
        "progress": round(float(progress), 4),
        "alloc_mb": round(alloc_mb, 1),
        "reserved_mb": round(resv_mb, 1),
        "max_alloc_mb": round(max_alloc_mb, 1),
        "max_reserved_mb": round(max_resv_mb, 1),
        "updated_at": time.time(),
    }
    if extra:
        payload.update(extra)
    tmp = hb_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, hb_path)


def build_human_only_and_b2_features(
    base_pose, base_root, fused_pos, obj_vel, weights, contact_prob,
    lhand, rhand, human_imu, obj_imu, fps: float = FRAME_RATE,
):
    """Build SE(2)-invariant features with explicit zero-masking for equal-capacity Human-Only control.

    pos_in_ho (94D): identical layout to B2-Gate pos_in (94D), with ALL 19 object/interaction dims zeroed:
      zeroed: obj_rel_root(3), obj_vel_local(3), weights(4), contact_prob(3), obj_rel_lhand(3), obj_rel_rhand(3)
      kept  : lhand_rel_root(3), rhand_rel_root(3), root_traj_win(3), root_tilt_6d(6), base_pose(60)  [75D]

    vel_in_ho (135D): identical layout to B2-Gate vel_full135 (135D), with ALL 29 object/interaction dims zeroed:
      zeroed: obj_step_loc(3), obj_vel_local(3), lh_obj_vdiff(3), rh_obj_vdiff(3),
              obj_acc_loc(3), obj_acc_norm(1), obj_ori_loc(6), weights(4), contact_prob(3)
      kept  : s1_root_vel_loc(3), lh_step_loc(3), rh_step_loc(3), lh_rel_step_loc(3), rh_rel_step_loc(3),
              hum_acc_all(18), lhand_rel_root(3), rhand_rel_root(3), root_tilt_6d(6), root_y(1), base_pose(60) [106D]
    """
    bs, seq = base_root.shape[:2]
    device = base_root.device
    dtype = base_root.dtype

    with torch.autocast(device_type=device.type, enabled=False):
        himu_f = human_imu.float().reshape(bs, seq, 6, 9)
        root_rot = rotation_6d_to_matrix(himu_f[:, :, 0, 3:9].reshape(-1, 6)).reshape(bs, seq, 3, 3)
        yaw_rot = heading_rotation_matrix(root_rot)  # [B, T, 3, 3]
        yaw_t = yaw_rot.transpose(-1, -2)
        yaw0_t = yaw_rot[:, :1].transpose(-1, -2).expand_as(yaw_t)

        lh_f = lhand.float()
        rh_f = rhand.float()
        br_f = base_root.float()
        bp_f = base_pose.float()
        wt_f = weights.float()
        cp_f = contact_prob.float()

        # Pure human SE(2)-invariant features
        lhand_rel_root = torch.einsum("btij,btj->bti", yaw_t, lh_f - br_f)
        rhand_rel_root = torch.einsum("btij,btj->bti", yaw_t, rh_f - br_f)
        win_disp = torch.einsum("btij,btj->bti", yaw0_t, br_f - br_f[:, :1])
        root_traj_win = torch.stack((win_disp[..., 0], br_f[..., 1], win_disp[..., 2]), dim=-1)
        root_tilt = torch.matmul(yaw_t, root_rot)
        root_tilt_6d = matrix_to_rotation_6d(root_tilt.reshape(-1, 3, 3)).reshape(bs, seq, 6)

        z3 = torch.zeros((bs, seq, 3), device=device, dtype=torch.float32)
        z4 = torch.zeros((bs, seq, 4), device=device, dtype=torch.float32)
        z6 = torch.zeros((bs, seq, 6), device=device, dtype=torch.float32)
        z1 = torch.zeros((bs, seq, 1), device=device, dtype=torch.float32)

        pos_in_ho = torch.cat(
            (
                z3, z3, z4, z3,
                lhand_rel_root, rhand_rel_root, z3, z3,
                root_traj_win, root_tilt_6d, bp_f,
            ),
            dim=-1,
        ).to(dtype)

        s1_root_vel_loc = torch.einsum("btij,btj->bti", yaw_t, b2._backward_diff_vel(br_f, fps))
        lh_step_loc = torch.einsum("btij,btj->bti", yaw_t, b2._backward_diff_vel(lh_f, fps))
        rh_step_loc = torch.einsum("btij,btj->bti", yaw_t, b2._backward_diff_vel(rh_f, fps))
        lh_rel_step_loc = torch.einsum("btij,btj->bti", yaw_t, b2._backward_diff_vel(lh_f - br_f, fps))
        rh_rel_step_loc = torch.einsum("btij,btj->bti", yaw_t, b2._backward_diff_vel(rh_f - br_f, fps))
        hum_acc_all = himu_f[:, :, :, :3].reshape(bs, seq, 18)
        root_y = br_f[..., 1:2]

        vel_in_ho = torch.cat(
            (
                s1_root_vel_loc, z3, z3,
                lh_step_loc, rh_step_loc, lh_rel_step_loc, rh_rel_step_loc,
                z3, z3,
                z3, z1, z6,
                hum_acc_all, z4, z3,
                lhand_rel_root, rhand_rel_root, root_tilt_6d, root_y, bp_f,
            ),
            dim=-1,
        ).to(dtype)

        # Contact gate g(t) in [0, 1] (used ONLY by ho_gated and b2_full135; ho_ungated uses ones!)
        hand_act = torch.maximum(cp_f[..., 0], cp_f[..., 1])
        fk_w = (wt_f[..., 0] + wt_f[..., 1]).clamp(0.0, 1.0)
        gate_contact = torch.maximum(hand_act, fk_w).clamp(0.0, 1.0).unsqueeze(-1)
        gate_ones = torch.ones_like(gate_contact)

    return {
        "pos_in_ho": pos_in_ho,
        "vel_in_ho": vel_in_ho,
        "yaw_rot": yaw_rot,
        "gate_contact": gate_contact,
        "gate_ones": gate_ones,
    }


def verify_human_only_unit_tests(device: torch.device):
    """Verify:
    1) Exact parameter equality (566,079 params) between Human-Only and B2-Gate 135D.
    2) Exact zero object leakage: arbitrary perturbation of (fused_pos, obj_vel, weights,
       contact_prob, obj_imu) yields 0.0 difference on pos_in_ho, vel_in_ho, and ho_ungated outputs.
    3) Exact SE(2) equivariance (< 1e-4) for both ho_ungated and ho_gated.
    """
    torch.manual_seed(777)
    B, T = 2, 60
    pos_ho = b2.DecoupledPoseYHead().to(device).eval()
    vel_un = b2.LeakyGatedVelHead(135, gamma=b2.LEAKY_GAMMA).to(device).eval()
    vel_gt = b2.LeakyGatedVelHead(135, gamma=b2.LEAKY_GAMMA).to(device).eval()
    nn.init.normal_(pos_ho.net.linear2.weight, std=0.05)
    nn.init.normal_(vel_un.net.linear2.weight, std=0.05)
    nn.init.normal_(vel_gt.net.linear2.weight, std=0.05)

    n_pos = sum(p.numel() for p in pos_ho.parameters())
    n_vel = sum(p.numel() for p in vel_un.parameters())
    assert n_pos == 284221 and n_vel == 281858, f"Unexpected param counts: {n_pos}, {n_vel}"

    base_pose = torch.randn(B, T, 60, device=device)
    base_root = torch.cumsum(torch.randn(B, T, 3, device=device) * 0.02, dim=1)
    base_root[..., 1] = 0.95 + 0.05 * torch.randn(B, T, device=device)
    lhand = base_root + torch.randn(B, T, 3, device=device) * 0.25
    rhand = base_root + torch.randn(B, T, 3, device=device) * 0.25
    rand_m = torch.linalg.qr(torch.randn(B, T, 3, 3, device=device))[0]
    root_rot = rand_m * torch.det(rand_m).sign().unsqueeze(-1).unsqueeze(-1)
    himu = torch.randn(B, T, 6, 9, device=device)
    himu[:, :, 0, 3:9] = matrix_to_rotation_6d(root_rot.reshape(-1, 3, 3)).reshape(B, T, 6)

    # Arbitrary object inputs #1 vs #2
    fpos1 = torch.randn(B, T, 3, device=device) * 5.0
    ovel1 = torch.randn(B, T, 3, device=device) * 5.0
    wt1 = F.softmax(torch.randn(B, T, 4, device=device), dim=-1)
    cp1 = torch.sigmoid(torch.randn(B, T, 3, device=device))
    oimu1 = torch.randn(B, T, 9, device=device) * 10.0

    fpos2 = torch.randn(B, T, 3, device=device) * 50.0
    ovel2 = torch.randn(B, T, 3, device=device) * 50.0
    wt2 = F.softmax(torch.randn(B, T, 4, device=device), dim=-1)
    cp2 = torch.sigmoid(torch.randn(B, T, 3, device=device))
    oimu2 = torch.randn(B, T, 9, device=device) * 100.0
    ones_ho = torch.ones(B, device=device)

    with torch.inference_mode():
        fa = build_human_only_and_b2_features(base_pose, base_root, fpos1, ovel1, wt1, cp1, lhand, rhand, himu, oimu1)
        fb = build_human_only_and_b2_features(base_pose, base_root, fpos2, ovel2, wt2, cp2, lhand, rhand, himu, oimu2)
        assert fa["pos_in_ho"].shape[-1] == 94 and fa["vel_in_ho"].shape[-1] == 135
        assert (fa["pos_in_ho"] - fb["pos_in_ho"]).abs().max().item() == 0.0, "Object leakage in pos_in_ho!"
        assert (fa["vel_in_ho"] - fb["vel_in_ho"]).abs().max().item() == 0.0, "Object leakage in vel_in_ho!"

        po_a = pos_ho(fa["pos_in_ho"], base_pose, base_root, ones_ho)
        po_b = pos_ho(fb["pos_in_ho"], base_pose, base_root, ones_ho)
        assert (po_a["refined_pose"] - po_b["refined_pose"]).abs().max().item() == 0.0
        assert (po_a["refined_y"] - po_b["refined_y"]).abs().max().item() == 0.0

        vu_a = vel_un(fa["vel_in_ho"], base_root, fa["yaw_rot"], fa["gate_ones"], ones_ho)
        vu_b = vel_un(fb["vel_in_ho"], base_root, fb["yaw_rot"], fb["gate_ones"], ones_ho)
        assert (vu_a["refined_xz"] - vu_b["refined_xz"]).abs().max().item() == 0.0, "Object leakage in ho_ungated!"

        # Check exact alignment with b2_full135 masked channels
        b2f = b2.build_se2_shared_features(base_pose, base_root, fpos1, ovel1, wt1, cp1, lhand, rhand, himu, oimu1)
        pos_keep_idx = list(range(13, 19)) + list(range(25, 94))
        vel_keep_idx = list(range(0, 3)) + list(range(9, 21)) + list(range(37, 55)) + list(range(62, 135))
        assert (fa["pos_in_ho"][..., pos_keep_idx] - b2f["pos_in"][..., pos_keep_idx]).abs().max().item() < 1e-6
        assert (fa["vel_in_ho"][..., vel_keep_idx] - b2f["b2_full135"][..., vel_keep_idx]).abs().max().item() < 1e-6

        # SE(2) equivariance test
        ang = 2.216568
        c, s = math.cos(ang), math.sin(ang)
        q = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=device)
        t_xz = torch.tensor([42.5, 0.0, -73.8], device=device).view(1, 1, 3)
        tr_p = lambda p: torch.einsum("ij,btj->bti", q, p) + t_xz
        himu_r = himu.clone()
        himu_r[:, :, 0, 3:9] = matrix_to_rotation_6d(
            torch.einsum("ij,btjk->btik", q, root_rot).reshape(-1, 3, 3)
        ).reshape(B, T, 6)
        fr = build_human_only_and_b2_features(base_pose, tr_p(base_root), fpos1, ovel1, wt1, cp1, tr_p(lhand), tr_p(rhand), himu_r, oimu1)
        po_r = pos_ho(fr["pos_in_ho"], base_pose, tr_p(base_root), ones_ho)
        assert (po_a["refined_pose"] - po_r["refined_pose"]).abs().max().item() < 1e-4
        assert (po_a["refined_y"] - po_r["refined_y"]).abs().max().item() < 1e-4
        for vh, gkey in ((vel_un, "gate_ones"), (vel_gt, "gate_contact")):
            v1 = vh(fa["vel_in_ho"], base_root, fa["yaw_rot"], fa[gkey], ones_ho)
            v2 = vh(fr["vel_in_ho"], tr_p(base_root), fr["yaw_rot"], fr[gkey], ones_ho)
            r1 = torch.stack((v1["refined_xz"][..., 0], po_a["refined_y"], v1["refined_xz"][..., 1]), dim=-1)
            r2 = torch.stack((v2["refined_xz"][..., 0], po_r["refined_y"], v2["refined_xz"][..., 1]), dim=-1)
            assert (tr_p(r1) - r2).abs().max().item() < 1e-4

    print(f"[SelfTest] PASSED! Exact 566,079 params, 0.0 object leakage, exact feature parity, SE(2) < 1e-4.", flush=True)


def extract_train_windows_cpu(
    model, cfg, ds: str, device: torch.device, target_train_wins: int,
    train_cache_dir: Path | None, test_cache_dir: Path | None,
    extract_bs: int = 128, hb_path: Path | None = None, tag: str = "",
):
    """Extract 100% training-split 60-frame windows into CPU RAM (low VRAM!)."""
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

    # Only store tensors needed for Human-Only + Contact Gate training (saves CPU RAM & copy bandwidth!)
    buf = {k: [] for k in (
        "weights", "contact_prob", "lhand", "rhand",
        "base_root", "base_pose", "human_imu", "has_object", "pose_gt_6d", "trans_gt",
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

                buf["weights"].append(ot_out["gating_weights"][:, :win_out].to(torch.float16).cpu())
                buf["contact_prob"].append(vc_out["pred_hand_contact_prob"][:, :win_out, :3].to(torch.float16).cpu())
                buf["lhand"].append(palms[:, :, 0].cpu())
                buf["rhand"].append(palms[:, :, 1].cpu())
                buf["base_root"].append(hp_out["root_trans_pred"][:, :win_out].float().cpu())
                buf["base_pose"].append(hp_out["p_pred"][:, :win_out].to(torch.float16).cpu())
                buf["human_imu"].append(himu.to(torch.float16).cpu())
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
    root_gap_cm = float((tr_buf["base_root"] - tr_buf["trans_gt"]).norm(dim=-1).mean().item() * 100.0)
    print(
        f"  [Extract bs={extract_bs}, win={win_extract}->{win_out}, lat={hp_latency}] "
        f"train={tr_buf['base_root'].shape[0]} wins, root_err={root_gap_cm:.3f}cm ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return tr_buf


def train_human_only_heads_cpu_buf(
    tr_buf: dict, device: torch.device, steps: int, batch_size: int = 512,
    micro_batch_size: int = 256, hb_path: Path | None = None, tag: str = "",
):
    """Train shared Human-Only pos_head (94D zero-masked) + 2 vel_heads (ho_ungated g=1, ho_gated g=nu_t).
    Keeps tr_buf in CPU RAM, uses epoch-shuffled contiguous slicing for fast CPU->GPU streaming,
    and micro-batch gradient accumulation (micro_bs=256 x 2 == exact eff_bs=512, no BatchNorm)
    to cut peak training VRAM in half.
    """
    t0 = time.time()
    torch.manual_seed(42)
    pos_head = b2.DecoupledPoseYHead().to(device)
    vel_heads = {
        "ho_ungated": b2.LeakyGatedVelHead(135, gamma=b2.LEAKY_GAMMA).to(device),
        "ho_gated": b2.LeakyGatedVelHead(135, gamma=b2.LEAKY_GAMMA).to(device),
    }

    opt_pos = torch.optim.AdamW(pos_head.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch_pos = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pos, T_max=steps, eta_min=1e-5)
    opts_vel = {k: torch.optim.AdamW(vel_heads[k].parameters(), lr=1.5e-3, weight_decay=1e-4) for k in HO_VARIANTS}
    schs_vel = {k: torch.optim.lr_scheduler.CosineAnnealingLR(opts_vel[k], T_max=steps, eta_min=1e-5) for k in HO_VARIANTS}

    n_tr = tr_buf["base_root"].shape[0]
    gen_cpu = torch.Generator(device="cpu").manual_seed(42)
    accum = max(1, batch_size // micro_batch_size)
    assert accum * micro_batch_size == batch_size, "batch_size must be divisible by micro_batch_size"

    # Pre-shuffle once per epoch for fast contiguous slicing (5x faster than per-step random gather)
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
        for vkey in HO_VARIANTS:
            opts_vel[vkey].zero_grad(set_to_none=True)

        step_loss_p = 0.0
        step_loss_v = {k: 0.0 for k in HO_VARIANTS}

        for _ in range(accum):
            if cursor + micro_batch_size > n_tr:
                perm = torch.randperm(n_tr, generator=gen_cpu)
                shuf_buf = {k: v[perm].contiguous() for k, v in tr_buf.items()}
                cursor = 0
            s_i, e_i = cursor, cursor + micro_batch_size
            cursor = e_i

            b_pose = shuf_buf["base_pose"][s_i:e_i].to(device=device, dtype=torch.float32, non_blocking=True)
            b_root = shuf_buf["base_root"][s_i:e_i].to(device=device, non_blocking=True)
            b_w = shuf_buf["weights"][s_i:e_i].to(device=device, dtype=torch.float32, non_blocking=True)
            b_cp = shuf_buf["contact_prob"][s_i:e_i].to(device=device, dtype=torch.float32, non_blocking=True)
            b_lh = shuf_buf["lhand"][s_i:e_i].to(device=device, non_blocking=True)
            b_rh = shuf_buf["rhand"][s_i:e_i].to(device=device, non_blocking=True)
            b_himu = shuf_buf["human_imu"][s_i:e_i].to(device=device, dtype=torch.float32, non_blocking=True)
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
            dummy_z = torch.zeros((bs, seq, 3), device=device, dtype=torch.float32)

            with torch.no_grad():
                feats = build_human_only_and_b2_features(
                    b_pose, b_root, dummy_z, dummy_z, b_w, b_cp, b_lh, b_rh, b_himu, dummy_z,
                )
            del dummy_z, b_w, b_cp, b_lh, b_rh, b_himu

            # 1. Shared Human-Only Pose+Y head (zero object info!)
            with autocast(enabled=True, dtype=torch.bfloat16):
                pout = pos_head(feats["pos_in_ho"], b_pose, b_root, ones_ho)
                l_pose = F.mse_loss(pout["refined_pose"].float()[m_exp], b_pgt[m_exp])
                l_y = F.mse_loss(pout["refined_y"].float()[m_exp], b_tgt[..., 1][m_exp])
                loss_p = (100.0 * l_pose + 10.0 * l_y) / accum
            loss_p.backward()
            step_loss_p += float(loss_p.item())
            del pout, l_pose, l_y, loss_p

            # 2. Disjoint Human-Only Vel heads: ho_ungated (g==1) and ho_gated (g==nu_t)
            for vkey, gkey, hmask in (
                ("ho_ungated", "gate_ones", ones_ho),
                ("ho_gated", "gate_contact", b_ho),
            ):
                with autocast(enabled=True, dtype=torch.bfloat16):
                    vout = vel_heads[vkey](feats["vel_in_ho"], b_root, feats["yaw_rot"], feats[gkey], hmask)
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
                step_loss_v[vkey] += float(loss_v.item())
                del vout, ref_xz_v, l_rel_xz, v_pred, l_vel1, l_h, l_reg, loss_v

            del feats, b_pose, b_root, b_ho, b_pgt, b_tgt, gt_xz_v, gt_rel_xz, v_gt, d_gt_h

        clip_grad_norm_(pos_head.parameters(), max_norm=1.0)
        opt_pos.step()
        sch_pos.step()
        for vkey in HO_VARIANTS:
            clip_grad_norm_(vel_heads[vkey].parameters(), max_norm=1.0)
            opts_vel[vkey].step()
            schs_vel[vkey].step()
            if step == steps:
                last_losses[vkey] = step_loss_v[vkey]

        if step == steps:
            last_losses["pos_y"] = step_loss_p
        if time.time() - last_hb > 4.0:
            _write_hb(hb_path, tag, "train", step / steps)
            last_hb = time.time()

    pos_head.eval()
    for vh in vel_heads.values():
        vh.eval()
    del shuf_buf, opt_pos, sch_pos, opts_vel, schs_vel
    torch.cuda.empty_cache()
    print(
        f"  [Train {steps} steps, bs={batch_size} (micro={micro_batch_size}x{accum}), n_tr={n_tr} in {time.time()-t0:.1f}s] "
        f"posY={last_losses.get('pos_y', 0):.4f} | "
        f"ho_ungated={last_losses.get('ho_ungated', 0):.4f} | "
        f"ho_gated={last_losses.get('ho_gated', 0):.4f}",
        flush=True,
    )
    return pos_head, vel_heads


def run_online_all_streams(
    ho_pos_head, ho_vel_heads: dict, b2_pos_head, b2_vel_head,
    pred: dict, sample: dict, device: torch.device, T: int,
    stress_se2: bool = False, win_chunk: int = 64,
):
    """Exact online W=60, L=10 causal replay for both Human-Only controls AND reference B2-Gate 135D."""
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
        ho_f = build_human_only_and_b2_features(bp, br, fp, ov, wt, cp, lh, rh, hi, oi)
        ho_po = ho_pos_head(ho_f["pos_in_ho"], bp, br, ones_m)
        ho_vu = ho_vel_heads["ho_ungated"](ho_f["vel_in_ho"], br, ho_f["yaw_rot"], ho_f["gate_ones"], ones_m)
        ho_vg = ho_vel_heads["ho_gated"](ho_f["vel_in_ho"], br, ho_f["yaw_rot"], ho_f["gate_contact"], ho_m)
        out = {
            "ho_pose": ho_po["refined_pose"],
            "ho_y": ho_po["refined_y"],
            "ho_ungated_step": ho_vu["step_corr_world_xz"],
            "ho_gated_step": ho_vg["step_corr_world_xz"],
        }
        if b2_pos_head is not None and not stress_se2:
            b2_f = b2.build_se2_shared_features(bp, br, fp, ov, wt, cp, lh, rh, hi, oi)
            b2_po = b2_pos_head(b2_f["pos_in"], bp, br, ho_m)
            b2_vo = b2_vel_head(b2_f["b2_full135"], br, b2_f["yaw_rot"], b2_f["gate"], ho_m)
            out["b2_pose"] = b2_po["refined_pose"]
            out["b2_y"] = b2_po["refined_y"]
            out["b2_step"] = b2_vo["step_corr_world_xz"]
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
    for vname, skey, ykey in (
        ("ho_ungated", "ho_ungated_step", "ho_y"),
        ("ho_gated", "ho_gated_step", "ho_y"),
    ):
        b_xz = b2.leaky_integrate_seq_xz(seq_out[skey], b2.LEAKY_GAMMA)
        rr = torch.stack((base_root[:, 0] + b_xz[:, 0], seq_out[ykey], base_root[:, 2] + b_xz[:, 1]), dim=-1)
        if stress_se2:
            rr = torch.einsum("ji,tj->ti", q_yaw, rr - t_xz)
        roots[vname] = rr

    b2_pose = None
    if "b2_step" in seq_out:
        b_xz = b2.leaky_integrate_seq_xz(seq_out["b2_step"], b2.LEAKY_GAMMA)
        roots["b2_full135"] = torch.stack(
            (base_root[:, 0] + b_xz[:, 0], seq_out["b2_y"], base_root[:, 2] + b_xz[:, 1]), dim=-1
        )
        b2_pose = seq_out["b2_pose"]

    return seq_out["ho_pose"], b2_pose, roots


def evaluate_all_variants(
    model, ho_pos_head, ho_vel_heads: dict, b2_pos_head, b2_vel_head,
    pred_cache: dict, sample_cache: list, device: torch.device,
    hb_path: Path | None = None, tag: str = "",
):
    hp_mod = model.human_pose_module
    variants = ("stage1", "b2_full135", "ho_ungated", "ho_gated")
    agg = {
        v: {
            "mpjpe": [], "mpjre": [], "root": [], "root_xz": [], "root_y": [],
            "palm_loc": [], "obj": [], "hoi": [], "obj_jit_mm": [], "hum_jit_mm": [],
        }
        for v in variants
    }
    max_se2_diff = {"ho_ungated": 0.0, "ho_gated": 0.0}
    last_hb = time.time()

    def _compute_fk(pose_seq, root_ref, s1_full, sample, T):
        if hasattr(hp_mod, "fk_orientation_6d"):
            orient_6d = hp_mod.fk_orientation_6d(sample["human_imu"][:T].float().to(device).unsqueeze(0))
            orient_mat = rotation_6d_to_matrix(orient_6d.reshape(-1, 6)).reshape(1, T, -1, 3, 3)
            jloc = hp_mod._compute_fk_joints_batched(pose_seq.unsqueeze(0), orient_mat.clone(), sample.get("body_model_type"))[0]
            full = hp_mod._reduced_glb_6d_to_full_glb_mat(pose_seq.reshape(T, -1, 6), orient_mat[0, :, :6]).reshape(T, 24, 3, 3)
        else:
            tmp = {
                "p_pred": pose_seq.unsqueeze(0),
                "root_trans_pred": root_ref.unsqueeze(0),
                "stage1_pred_full_pose_rotmat": s1_full.unsqueeze(0),
            }
            hp_mod.derive_refined_human_outputs(tmp, {"body_model_type": sample.get("body_model_type")})
            jloc = tmp["pred_joints_local"][0]
            full = tmp["pred_full_pose_rotmat"][0]
        return jloc, full

    def _jit_mm(pos_m: torch.Tensor) -> float:
        if pos_m.shape[0] < 3:
            return 0.0
        acc = pos_m[2:] - 2.0 * pos_m[1:-1] + pos_m[:-2]
        return float(acc.norm(dim=-1).mean().item() * 1000.0)

    n_seq = len(sample_cache)
    with torch.inference_mode():
        for seq_idx, sample in enumerate(sample_cache):
            raw_pred = pred_cache[sample["_cache_key"]]
            pred = {
                k: (v[0] if isinstance(v, torch.Tensor) and v.dim() >= 2 and v.shape[0] == 1 else v)
                for k, v in raw_pred.items()
            }
            T = min(int(pred["p_pred"].shape[0]), int(sample["trans"].shape[0]))
            if T < 5:
                continue

            gt_trans = sample["trans"][:T].float().to(device)
            gt_obj = sample["obj_trans"][:T].float().to(device)
            gt_joints = _to_smpl24_joint_positions(sample["position_global"][:T].float().to(device))
            gt_palms = select_hand_anchor_positions(gt_joints)
            gt_palms_loc = gt_palms - gt_trans.unsqueeze(1)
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

            ho_pose, b2_pose, roots = run_online_all_streams(
                ho_pos_head, ho_vel_heads, b2_pos_head, b2_vel_head, pred, sample, device, T, stress_se2=False
            )
            if seq_idx < 8:
                _, _, roots_s = run_online_all_streams(
                    ho_pos_head, ho_vel_heads, None, None, pred, sample, device, T, stress_se2=True
                )
                for vn in HO_VARIANTS:
                    diff_cm = float((roots_s[vn] - roots[vn]).abs().max().item() * 100.0)
                    max_se2_diff[vn] = max(max_se2_diff[vn], diff_cm)

            ho_jloc, ho_full = _compute_fk(ho_pose, roots["ho_ungated"], s1_full, sample, T)
            ho_mpjpe = float(((ho_jloc[:, :22] - ho_jloc[:, 0:1]) - (gt_joints[:, :22] - gt_joints[:, 0:1])).norm(dim=-1).mean().item() * 100.0)
            ho_mpjre = b2.compute_mpjre(ho_full, gt_pose, hp_mod)
            ho_palms_loc = select_hand_anchor_positions(ho_jloc)
            ho_ploc_err = float((ho_palms_loc - gt_palms_loc).norm(dim=-1).mean().item() * 100.0)

            b2_jloc, b2_full = _compute_fk(b2_pose, roots["b2_full135"], s1_full, sample, T)
            b2_mpjpe = float(((b2_jloc[:, :22] - b2_jloc[:, 0:1]) - (gt_joints[:, :22] - gt_joints[:, 0:1])).norm(dim=-1).mean().item() * 100.0)
            b2_mpjre = b2.compute_mpjre(b2_full, gt_pose, hp_mod)
            b2_palms_loc = select_hand_anchor_positions(b2_jloc)
            b2_ploc_err = float((b2_palms_loc - gt_palms_loc).norm(dim=-1).mean().item() * 100.0)

            for vname in variants:
                if vname == "stage1":
                    cur_root, cur_jloc, cur_palms, cur_obj = s1_root, s1_jloc, s1_palms, raw_obj
                    mpjpe_v = float(((s1_jloc[:, :22] - s1_jloc[:, 0:1]) - (gt_joints[:, :22] - gt_joints[:, 0:1])).norm(dim=-1).mean().item() * 100.0)
                    mpjre_v = b2.compute_mpjre(s1_full, gt_pose, hp_mod)
                    ploc_v = float(((s1_palms - s1_root.unsqueeze(1)) - gt_palms_loc).norm(dim=-1).mean().item() * 100.0)
                elif vname == "b2_full135":
                    cur_root, cur_jloc = roots["b2_full135"], b2_jloc
                    cur_palms = b2_palms_loc + cur_root.unsqueeze(1)
                    cur_obj = _build_published_object_trans(raw_obj, s1_palms, cur_palms, l_fk, r_fk, imu_p, sta_p, gw)
                    mpjpe_v, mpjre_v, ploc_v = b2_mpjpe, b2_mpjre, b2_ploc_err
                else:
                    cur_root, cur_jloc = roots[vname], ho_jloc
                    cur_palms = ho_palms_loc + cur_root.unsqueeze(1)
                    cur_obj = _build_published_object_trans(raw_obj, s1_palms, cur_palms, l_fk, r_fk, imu_p, sta_p, gw)
                    mpjpe_v, mpjre_v, ploc_v = ho_mpjpe, ho_mpjre, ho_ploc_err

                rdiff = cur_root - gt_trans
                r_err_t = rdiff.norm(dim=-1) * 100.0
                o_err_t = (cur_obj - gt_obj).norm(dim=-1) * 100.0
                agg[vname]["mpjpe"].append(mpjpe_v)
                agg[vname]["mpjre"].append(mpjre_v)
                agg[vname]["root"].append(float(r_err_t.mean().item()))
                agg[vname]["root_xz"].append(float(rdiff[:, [0, 2]].norm(dim=-1).mean().item() * 100.0))
                agg[vname]["root_y"].append(float(rdiff[:, 1].abs().mean().item() * 100.0))
                agg[vname]["palm_loc"].append(ploc_v)
                agg[vname]["obj"].append(float(o_err_t.mean().item()))
                agg[vname]["obj_jit_mm"].append(_jit_mm(cur_obj))
                agg[vname]["hum_jit_mm"].append(_jit_mm(cur_jloc[:, :22] + cur_root.unsqueeze(1)))
                hoi_v = compute_hoi_error_at_gt_contact(cur_obj, gt_obj, cur_palms, gt_palms, l_gt, r_gt)
                if hoi_v is not None and not np.isnan(float(hoi_v)):
                    agg[vname]["hoi"].append(float(hoi_v))

            if time.time() - last_hb > 4.0:
                _write_hb(hb_path, tag, "eval_metrics", (seq_idx + 1) / max(1, n_seq))
                last_hb = time.time()

    res = {
        vn: {mk: (float(np.mean(mv)) if len(mv) > 0 else None) for mk, mv in md.items()}
        for vn, md in agg.items()
    }
    return res, max_se2_diff


def run_single_tag(
    tag: str, device: torch.device, extract_bs: int = 64,
    eval_online_bs: int | None = None, online_chunk: int = 8, force: bool = False,
):
    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    RES_OUT.mkdir(parents=True, exist_ok=True)
    HB_OUT.mkdir(parents=True, exist_ok=True)
    hb_path = HB_OUT / f"{tag}.json"
    res_path = RES_OUT / f"{tag}.json"
    ckpt_path = CKPT_OUT / f"{tag}_ho_b2_leaky.pt"

    if res_path.is_file() and ckpt_path.is_file() and not force:
        print(f"[SkipDone] {tag} already completed at {res_path}", flush=True)
        return

    specs_by_tag = {s["tag"]: s for s in b2.resolve_all_25_specs()}
    if tag not in specs_by_tag:
        raise ValueError(f"Unknown tag: {tag}")
    sp = specs_by_tag[tag]
    ds = sp["ds"]
    ext_m = sp["ext_method"]

    t_start = time.time()
    print(f"\n=== [Human-Only Plan B] {sp['label']} (tag={tag}, ds={ds}, host={ext_m or 'IMU-HOI++'}) ===", flush=True)
    _write_hb(hb_path, tag, "init", 0.0)

    # Resolve train & test configs/caches (IMHD^2 uses synthetic train -> REAL object-IMU S2R test!)
    tr_cdir, te_cdir = (None, None)
    hp_ckpt = sp["hp_ckpt"]
    vc_ckpt = sp["vc_ckpt"]
    ot_ckpt = sp["orig_ot_ckpt"]

    if ext_m is not None:
        tr_cdir, te_cdir = b2.ensure_full_noitom_ext_caches(ds, ext_m)
        hp_ckpt = str(te_cdir / "manifest.json")

    train_cfg, _ = b2.load_base_eval_cfg(ds)
    train_cfg.enable_ot_refine = True
    train_cfg.refine_coord_frame = "world"
    if te_cdir is not None:
        train_cfg.external_hp_cache_dir = str(te_cdir)
        train_cfg.external_hp_method = ext_m

    # For IMHD^2 S2R evaluation, match eval_imhd_s2r_b2.py configs/caches/np1 checkpoints exactly
    if ds == "imhd":
        if ext_m is None:
            eval_cfg = load_config(str(IMHD_CAMP / "configs/diag_recorded_main__full__imhd.yaml"))
            eval_te_cdir = None
            eval_hp_ckpt = str(IMHD_CAMP / "inputs/hp_imhd/best.pt")
            eval_vc_ckpt = vc_ckpt
            eval_ot_ckpt = ot_ckpt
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
        eval_protocol = "imhd_real_obj_imu_s2r"
    else:
        eval_cfg = train_cfg
        eval_hp_ckpt, eval_vc_ckpt, eval_ot_ckpt = hp_ckpt, vc_ckpt, ot_ckpt
        test_data_path = resolve_dataset_path(get_full_sequence_test_path(train_cfg.datasets[ds]), str(WS))
        eval_protocol = "sim_noitom"

    # Build test_ds first (body model resolution)
    b2.u_mod.setup_seed(42)
    test_ds = IMUDataset(
        data_dir=str(test_data_path), window_size=60, debug=False,
        simulate_imu_noise=True, simulate_imu_noise_seed=42, min_obj_contact_frames=0,
        full_sequence=True, resolve_bimanual_contact_conflicts=False, require_canonical_skeleton=True,
    )
    body_path, _, _ = resolve_evaluation_body_model_path(eval_cfg, eval_cfg.datasets[ds], test_ds.sequence_info)
    train_cfg.body_model_path = body_path
    eval_cfg.body_model_path = body_path

    # Phase 1: Extract training windows (if checkpoint not already trained)
    target_wins = 48000 if ds == "omomo" else (32000 if ds in ("behave", "hodome") else 24000)
    train_steps = 3000 if ds == "omomo" else 2000

    if ckpt_path.is_file() and not force:
        ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        ho_pos_head = b2.DecoupledPoseYHead().to(device).eval()
        ho_pos_head.load_state_dict(ck["pos_head"])
        ho_vel_heads = {}
        for vk in HO_VARIANTS:
            vh = b2.LeakyGatedVelHead(135, gamma=float(ck["gamma"])).to(device).eval()
            vh.load_state_dict(ck["vel_heads"][vk])
            ho_vel_heads[vk] = vh
        print(f"  [CkptReuse] Loaded existing {ckpt_path.name}", flush=True)
        t_extract = 0.0
        t_train = 0.0
    else:
        t_ex0 = time.time()
        train_model = load_model(
            train_cfg, device, no_trans=False,
            module_paths={"human_pose": hp_ckpt, "velocity_contact": vc_ckpt, "object_trans": ot_ckpt},
            object_trans_arch="v2", velocity_contact_arch="v5",
        )
        train_model.eval()
        _write_hb(hb_path, tag, "extract", 0.0)
        tr_buf = extract_train_windows_cpu(
            train_model, train_cfg, ds, device,
            target_train_wins=target_wins, train_cache_dir=tr_cdir, test_cache_dir=te_cdir,
            extract_bs=extract_bs, hb_path=hb_path, tag=tag,
        )
        t_extract = time.time() - t_ex0
        # Free model VRAM completely before training heads
        del train_model
        gc.collect()
        torch.cuda.empty_cache()

        # Phase 2: Train shared Human-Only pos_head + 2 vel_heads (ho_ungated, ho_gated)
        t_tr0 = time.time()
        _write_hb(hb_path, tag, "train", 0.0)
        ho_pos_head, ho_vel_heads = train_human_only_heads_cpu_buf(
            tr_buf, device, steps=train_steps, batch_size=512, hb_path=hb_path, tag=tag,
        )
        t_train = time.time() - t_tr0
        del tr_buf
        gc.collect()
        torch.cuda.empty_cache()

        tmp_ck = ckpt_path.with_suffix(".tmp.pt")
        torch.save(
            {
                "protocol": "human_only_zero_masked_b2_plan_b",
                "tag": tag,
                "ds": ds,
                "ext_method": ext_m,
                "target_wins": target_wins,
                "train_steps": train_steps,
                "batch_size": 512,
                "tau_sec": b2.LEAKY_TAU_SEC,
                "gamma": b2.LEAKY_GAMMA,
                "params_per_variant": sum(p.numel() for p in ho_pos_head.parameters()) + sum(p.numel() for p in ho_vel_heads["ho_ungated"].parameters()),
                "pos_head": ho_pos_head.state_dict(),
                "vel_heads": {k: v.state_dict() for k, v in ho_vel_heads.items()},
            },
            str(tmp_ck),
        )
        os.replace(tmp_ck, ckpt_path)

    # Phase 3: Full-test-set online evaluation (including B2-Gate 135D parity verification)
    t_ev0 = time.time()
    _write_hb(hb_path, tag, "eval_online", 0.0)
    eval_model = load_model(
        eval_cfg, device, no_trans=False,
        module_paths={"human_pose": eval_hp_ckpt, "velocity_contact": eval_vc_ckpt, "object_trans": eval_ot_ckpt},
        object_trans_arch="v2", velocity_contact_arch="v5",
    )
    eval_model.eval()

    # Load existing Table 3 B2-Gate 135D checkpoint for built-in parity check
    b2_ck = torch.load(str(b2.CKPT_DIR / f"{tag}_b2_leaky.pt"), map_location=device, weights_only=False)
    b2_pos_head = b2.DecoupledPoseYHead().to(device).eval()
    b2_pos_head.load_state_dict(b2_ck["pos_head"])
    b2_vel_head = b2.LeakyGatedVelHead(135, gamma=float(b2_ck["gamma"])).to(device).eval()
    b2_vel_head.load_state_dict(b2_ck["vel_heads"]["b2_full135"])

    b2.u_mod.setup_seed(42)
    online_bs = eval_online_bs if eval_online_bs is not None else (24 if ds in ("omomo", "pahoi") else 12)
    hb_stop = threading.Event()
    def _eval_hb_loop():
        while not hb_stop.wait(15.0):
            _write_hb(hb_path, tag, "eval_online", 0.5)
    hb_thr = threading.Thread(target=_eval_hb_loop, daemon=True)
    hb_thr.start()
    try:
        with torch.inference_mode():
            pred_cache, sample_cache = _batched_online_predict_dataset(
                eval_model, test_ds, eval_cfg, device,
                online_batch_size=online_bs,
                online_window=resolve_online_window(eval_cfg, 60),
                online_lookahead=resolve_online_lookahead(eval_cfg, 10),
                use_object_data=True,
                compute_fk=False,
                refine_human=True,
                sort_desc=True,
                eval_imu_noise=False,
                eval_imu_noise_seed=None,
                online_chunk=online_chunk,
            )
    finally:
        hb_stop.set()
        hb_thr.join(timeout=2.0)
    torch.cuda.empty_cache()

    _write_hb(hb_path, tag, "eval_metrics", 0.0)
    metrics, max_se2 = evaluate_all_variants(
        eval_model, ho_pos_head, ho_vel_heads, b2_pos_head, b2_vel_head,
        pred_cache, sample_cache, device, hb_path=hb_path, tag=tag,
    )
    t_eval = time.time() - t_ev0
    t_total = time.time() - t_start

    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_resv_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)

    # Load saved paper-parity Table 3 numbers to compute parity diff
    parity_diff = None
    pp_path = B2_SCRATCH / "b2_gate_all25_paper_parity_results.json"
    if pp_path.is_file():
        pp_all = json.loads(pp_path.read_text(encoding="utf-8"))
        pp_row = next((r for r in pp_all if r["tag"] == tag), None)
        if pp_row is not None:
            ref_b2 = pp_row["metrics"]["b2_full135"]
            cur_b2 = metrics["b2_full135"]
            parity_diff = {
                k: round(float(cur_b2[k] - ref_b2[k]), 4)
                for k in ("obj", "hoi", "mpjpe", "root")
            }

    print(
        f"  [DONE {tag}] extract={t_extract:.1f}s train={t_train:.1f}s eval={t_eval:.1f}s total={t_total:.1f}s | "
        f"peakAlloc={peak_alloc_mb:.0f}MiB peakResv={peak_resv_mb:.0f}MiB | "
        f"maxSE2={max(max_se2.values()):.5f}cm | parity_b2={parity_diff}",
        flush=True,
    )
    for vn in ("stage1", "ho_ungated", "ho_gated", "b2_full135"):
        m = metrics[vn]
        print(
            f"    {vn:<11} | Obj {m['obj']:6.2f} | HOI {m['hoi']:6.2f} | Pos {m['mpjpe']:5.2f} | "
            f"Root {m['root']:6.2f} (XZ {m['root_xz']:6.2f}, Y {m['root_y']:5.2f})",
            flush=True,
        )

    payload = {
        "kind": sp["kind"],
        "tag": tag,
        "label": sp["label"],
        "ds": ds,
        "ext_method": ext_m,
        "protocol": eval_protocol,
        "n_test": len(sample_cache),
        "target_wins": target_wins,
        "train_steps": train_steps,
        "params_per_variant": 566079,
        "ckpt_path": str(ckpt_path),
        "timing_sec": {
            "extract": round(t_extract, 2),
            "train": round(t_train, 2),
            "eval": round(t_eval, 2),
            "total": round(t_total, 2),
        },
        "vram_mb": {
            "peak_alloc": round(peak_alloc_mb, 1),
            "peak_reserved": round(peak_resv_mb, 1),
        },
        "max_se2_diff_cm": max_se2,
        "parity_vs_tab3_b2_full135": parity_diff,
        "metrics": metrics,
    }
    tmp_res = res_path.with_suffix(".tmp.json")
    tmp_res.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_res, res_path)
    _write_hb(hb_path, tag, "done", 1.0)

    del test_ds, pred_cache, sample_cache, eval_model, ho_pos_head, ho_vel_heads, b2_pos_head, b2_vel_head
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default=None, help="Pipeline tag to run.")
    ap.add_argument("--self_test", action="store_true", help="Run zero-leakage & SE(2) unit tests only.")
    ap.add_argument("--list_tags", action="store_true", help="Print all 25 tags in LPT schedule order.")
    ap.add_argument("--mem_frac", type=float, default=None, help="Hard per-process CUDA memory fraction cap.")
    ap.add_argument("--extract_bs", type=int, default=64)
    ap.add_argument("--eval_online_bs", type=int, default=None)
    ap.add_argument("--online_chunk", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.list_tags:
        for s in b2.resolve_all_25_specs():
            print(s["tag"])
        return 0

    device = torch.device("cuda:0")
    if args.mem_frac is not None and 0.0 < args.mem_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, device=0)
        print(f"[VRAMCap] Set per-process CUDA allocator fraction = {args.mem_frac:.4f}", flush=True)

    if args.self_test:
        verify_human_only_unit_tests(device)
        return 0

    if not args.tag:
        ap.error("--tag is required unless --self_test or --list_tags is set.")

    try:
        run_single_tag(
            args.tag, device,
            extract_bs=args.extract_bs,
            eval_online_bs=args.eval_online_bs,
            online_chunk=args.online_chunk,
            force=args.force,
        )
        return 0
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    raise SystemExit(main())
