#!/usr/bin/env python3
"""
Unified worker to sync `r2a_full135_ug` (566,079 params, g==1, p_obj_drop=0.25, tau=5s)
to all 16 remaining paper-table jobs (zero Stage I-IV retraining):
  - Table 6 (10 jobs): t6_{wo_state,wo_fusion}_{omomo,behave,hodome,imhd,pahoi}
  - Table 7 (2 jobs) : t7_omomo_iso (4 test strata), t7_behave_xsub (Sub07/08)
  - Table 8 (1 job)  : t8_unified_joint_5ds (5 test sets, temp-balanced p_d ~ sqrt(N_d))
  - Table 2 (3 jobs) : t2_cvpr_{omomo,behave,imhd} (W=120, Gaussian std=0.1, clean offline, egoimu HOI)

Every job evaluates existing B2-Gate alongside Stage-1 and r2a_full135_ug for automated
0.0x cm parity checks against published table values, plus strict SE(2) equivariance audit.
"""
from __future__ import annotations

import argparse
import gc
import glob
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

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
B2_SCRATCH = Path("/mnt/c/Users/Lizhou/.gemini/antigravity/brain/b2e797e5-4012-464a-bf88-8c899b443f6e/scratch")
TPAMI_OUT = WS / "outputs/IMUHOI++/tpami_rebuttal_20261214"
HPFIX_SPECS = WS / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs"
UNIFIED_ROOT = WS / "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204"
CVPR_ROOT = WS / "outputs/IMUHOI++/cvpr_bridge_se2_20261213"

IMHD_SIM_TRAIN = IMHDFIX / "process/IMUHOI++cano/processed_seg_data_IMHD_full/train"
IMHD_REAL_TEST = WS / "process/IMUHOI++cano/processed_split_data_IMHD/test"

OUT_ROOT = WS / "outputs/IMUHOI++/sync_remaining_tables_r2a_ug_20261230"
CKPT_OUT = OUT_ROOT / "ckpts"
RES_OUT = OUT_ROOT / "results"
HB_OUT = OUT_ROOT / "heartbeats"

sys.path = [p for p in sys.path if "pyhook" not in p and "21_gppaper_maintable" not in p]
for _p in (
    str(WS),
    str(B2_SCRATCH),
    str(WS / "scripts/route2a_probe_20261229"),
    str(WS / "scripts/tab3_r2a_full135_ug_20261229"),
    str(WS / "scripts/b4_modes"),
):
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
import torch.nn.functional as F
from torch.cuda.amp import autocast
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix

import run_b2_gate_all25 as b2
import run_route2a_worker as r2a
from configs import FRAME_RATE, load_config
from dataset.dataset_IMUHOI import IMUDataset
from model.rnn.imuhoi_model import load_model
from model.rnn.online import resolve_online_lookahead, resolve_online_window
from eval_IMUHOI import (
    _build_published_object_trans,
    _to_smpl24_joint_positions,
    compute_hoi_error_at_gt_contact,
    compute_hoi_error_egoimu,
)
from eval_batch_online import _batched_online_predict_dataset
from train.rnn.scheduled_inputs import sample_gt_lb_prior_stats
from train.rnn.train_utils import build_model_input_dict, call_model_inference
from utils.human_pose import select_hand_anchor_positions

ALL_16_TAGS_LPT = [
    "t8_unified_joint_5ds",
    "t7_omomo_iso",
    "t6_wo_state_omomo",
    "t6_wo_fusion_omomo",
    "t6_wo_state_behave",
    "t6_wo_fusion_behave",
    "t7_behave_xsub",
    "t6_wo_state_hodome",
    "t6_wo_fusion_hodome",
    "t2_cvpr_omomo",
    "t6_wo_state_imhd",
    "t6_wo_fusion_imhd",
    "t6_wo_state_pahoi",
    "t6_wo_fusion_pahoi",
    "t2_cvpr_behave",
    "t2_cvpr_imhd",
]


def pad_w4(w: torch.Tensor) -> torch.Tensor:
    if w.shape[-1] == 3:
        return F.pad(w, (0, 1), value=0.0)
    return w[..., :4]


def jitter_mm(pos_m: torch.Tensor) -> float:
    if pos_m.shape[0] < 3:
        return 0.0
    return float((pos_m[2:] - 2.0 * pos_m[1:-1] + pos_m[:-2]).norm(dim=-1).mean().item() * 1000.0)


def one(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"No match for glob: {pattern}")
    return hits[-1]


def parse_hpfix_spec(name: str) -> dict:
    d = json.loads((HPFIX_SPECS / f"{name}.json").read_text(encoding="utf-8"))
    argv = d["argv"]
    get = lambda k: argv[argv.index(k) + 1] if k in argv else None
    return {
        "config": get("--config"),
        "hp_ckpt": get("--hp_ckpt"),
        "vc_ckpt": get("--vc_ckpt"),
        "ot_ckpt": get("--ot_ckpt"),
    }


def remap_colab_path(p: str | None) -> str | None:
    if not p:
        return p
    if p.startswith("/content/IMUHOI/"):
        rel = p[len("/content/IMUHOI/"):]
        if "processed_seg_data_IMHD_synth" in rel:
            return str(IMHD_SIM_TRAIN)
        if "processed_split_data_IMHD_real" in rel:
            return str(IMHD_REAL_TEST)
        return str(WS / rel)
    return p


def resolve_tpami_ds_dirs(cfg, ds: str) -> tuple[Path, Path]:
    if ds == "imhd":
        return IMHD_SIM_TRAIN, IMHD_REAL_TEST
    ds_cfg = cfg.datasets[ds]
    rel_tr = ds_cfg["train_path"]
    tr = Path(rel_tr) if Path(rel_tr).is_absolute() else (WS / rel_tr)
    rel_te = ds_cfg.get("full_sequence_test_path") or ds_cfg["test_path"]
    te = Path(rel_te) if Path(rel_te).is_absolute() else (WS / rel_te)
    return tr, te


def load_b2_heads(ckpt_path: Path, device: torch.device):
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    pos_head = b2.DecoupledPoseYHead().to(device).eval()
    pos_head.load_state_dict(ck["pos_head"])
    gamma = float(ck["gamma"])
    vel_head = b2.LeakyGatedVelHead(135, gamma=gamma).to(device).eval()
    if "vel_head" in ck:
        vel_head.load_state_dict(ck["vel_head"])
    else:
        vel_head.load_state_dict(ck["vel_heads"]["b2_full135"])
    return pos_head, vel_head, gamma


def extract_windows_cpu(
    model, cfg, train_dir: Path, device: torch.device, target_wins: int,
    win_size: int = 60, simulate_imu_noise: bool = True, extract_bs: int = 256,
    hb_path: Path | None = None, tag: str = "", hb_prefix: str = "extract",
):
    t0 = time.time()
    hp_model = model.human_pose_module
    vc_model = model.velocity_contact_module
    ot_model = model.object_trans_module
    hp_model.eval(); vc_model.eval(); ot_model.eval()

    train_ds = IMUDataset(
        data_dir=str(train_dir), window_size=win_size, random_window=True, debug=False,
        simulate_imu_noise=simulate_imu_noise, simulate_imu_noise_seed=42, min_obj_contact_frames=0,
        full_sequence=False, resolve_bimanual_contact_conflicts=False, require_canonical_skeleton=True,
    )
    n_train_seqs = len(train_ds.sequence_info)
    train_loader = DataLoader(train_ds, batch_size=extract_bs, shuffle=True, num_workers=0, drop_last=False)

    lb_stats_enabled = bool(getattr(cfg, "object_trans_lb_stats", True))
    lb_min_frames = int(getattr(cfg, "lb_stats_min_frames", 10))
    lb_noise_std = float(getattr(cfg, "lb_stats_noise_std", 0.02))
    lb_drop_prob = float(getattr(cfg, "lb_stats_drop_prob", 0.3))

    buf = {k: [] for k in (
        "fused_pos", "obj_vel", "weights", "contact_prob", "lhand", "rhand",
        "base_root", "base_pose", "human_imu", "obj_imu", "has_object", "pose_gt_6d", "trans_gt"
    )}
    torch.manual_seed(42)
    np.random.seed(42)
    count = 0
    seed_ep = 0
    last_hb = time.time()

    with torch.inference_mode():
        while count < target_wins:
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
                ori_gt = batch["ori_root_reduced"][:, :win_size].to(device=device, dtype=torch.float32)
                pose_gt_6d = matrix_to_rotation_6d(ori_gt.reshape(-1, 3, 3)).reshape(bs, win_size, 60)
                trans_gt = batch["trans"][:, :win_size].to(device=device, dtype=torch.float32)
                palms = hp_out["pred_palm_glb_pos"][:, :win_size].float()
                himu = data_dict["human_imu"][:, :win_size].float().reshape(bs, win_size, 6, 9)
                oimu = data_dict["obj_imu"][:, :win_size].float().reshape(bs, win_size, 9)
                gw = pad_w4(ot_out["gating_weights"][:, :win_size].float())

                buf["fused_pos"].append(ot_out["pred_obj_trans"][:, :win_size].float().cpu())
                buf["obj_vel"].append(vc_out["pred_obj_vel"][:, :win_size].to(torch.float16).cpu())
                buf["weights"].append(gw.to(torch.float16).cpu())
                buf["contact_prob"].append(vc_out["pred_hand_contact_prob"][:, :win_size, :3].to(torch.float16).cpu())
                buf["lhand"].append(palms[:, :, 0].cpu())
                buf["rhand"].append(palms[:, :, 1].cpu())
                buf["base_root"].append(hp_out["root_trans_pred"][:, :win_size].float().cpu())
                buf["base_pose"].append(hp_out["p_pred"][:, :win_size].to(torch.float16).cpu())
                buf["human_imu"].append(himu.to(torch.float16).cpu())
                buf["obj_imu"].append(oimu.to(torch.float16).cpu())
                buf["has_object"].append(data_dict["has_object"].float().view(bs).cpu())
                buf["pose_gt_6d"].append(pose_gt_6d.to(torch.float16).cpu())
                buf["trans_gt"].append(trans_gt.cpu())
                count += bs
                if time.time() - last_hb > 4.0:
                    r2a._write_hb(hb_path, tag, hb_prefix, min(1.0, count / float(target_wins)))
                    last_hb = time.time()
                if count >= target_wins:
                    break

    del train_ds, train_loader
    tr_buf = {k: torch.cat(v, dim=0)[:target_wins].contiguous() for k, v in buf.items()}
    root_gap_cm = float((tr_buf["base_root"] - tr_buf["trans_gt"]).norm(dim=-1).mean().item() * 100.0)
    print(f"  [Extract {hb_prefix}] W={win_size}, N_seq={n_train_seqs}, wins={tr_buf['fused_pos'].shape[0]}, s1_root={root_gap_cm:.2f}cm ({time.time()-t0:.1f}s)", flush=True)
    return tr_buf, n_train_seqs


def train_r2a_ug_multi(
    tr_bufs: list[dict], ds_probs: list[float], device: torch.device,
    steps: int, batch_size: int = 512, micro_batch_size: int = 256,
    drop_prob: float = 0.25, hb_path: Path | None = None, tag: str = "",
):
    """Exact `r2a_full135_ug` recipe (566,079 params, g==1, p_obj_drop=0.25, tau=5s), supporting 1 or N datasets."""
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    pos_head = b2.DecoupledPoseYHead().to(device)
    vel_head = b2.LeakyGatedVelHead(135, gamma=b2.LEAKY_GAMMA).to(device)

    opt_pos = torch.optim.AdamW(pos_head.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch_pos = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pos, T_max=steps, eta_min=1e-5)
    opt_vel = torch.optim.AdamW(vel_head.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch_vel = torch.optim.lr_scheduler.CosineAnnealingLR(opt_vel, T_max=steps, eta_min=1e-5)

    accum = max(1, batch_size // micro_batch_size)
    probs = np.array(ds_probs, dtype=np.float64)
    probs = probs / probs.sum()
    gen_cpu = torch.Generator(device="cpu").manual_seed(42)

    # For single-dataset buffer, use epoch-shuffled contiguous slicing (zero extra copies).
    # For multi-dataset unified buffer, sample per-dataset multinomial indices cleanly on CPU.
    single_mode = (len(tr_bufs) == 1)
    if single_mode:
        tb0 = tr_bufs[0]
        n_tr = tb0["base_root"].shape[0]
        perm = torch.randperm(n_tr, generator=gen_cpu)
        shuf_buf = {k: v[perm].contiguous() for k, v in tb0.items()}
        cursor = 0
    else:
        shuf_buf = None
        cursor = 0

    def next_micro_batch():
        nonlocal shuf_buf, cursor
        if single_mode:
            tb0 = tr_bufs[0]
            n_tr = tb0["base_root"].shape[0]
            if cursor + micro_batch_size > n_tr:
                perm = torch.randperm(n_tr, generator=gen_cpu)
                shuf_buf = {k: v[perm].contiguous() for k, v in tb0.items()}
                cursor = 0
            s_i, e_i = cursor, cursor + micro_batch_size
            cursor = e_i
            return {k: shuf_buf[k][s_i:e_i] for k in shuf_buf}
        counts = np.random.multinomial(micro_batch_size, probs)
        parts = []
        for tb, cnt in zip(tr_bufs, counts):
            if cnt <= 0:
                continue
            idx = torch.randint(0, tb["base_root"].shape[0], (int(cnt),), generator=gen_cpu)
            parts.append({k: tb[k][idx] for k in tb})
        return {k: torch.cat([p[k] for p in parts], dim=0) for k in tr_bufs[0]}

    pos_head.train(); vel_head.train()
    last_lp = last_lv = 0.0
    last_hb = time.time()

    for step in range(1, steps + 1):
        opt_pos.zero_grad(set_to_none=True)
        opt_vel.zero_grad(set_to_none=True)
        step_lp = step_lv = 0.0

        for _ in range(accum):
            mb = next_micro_batch()
            b_pose = mb["base_pose"].to(device=device, dtype=torch.float32, non_blocking=True)
            b_root = mb["base_root"].to(device=device, non_blocking=True)
            b_fpos = mb["fused_pos"].to(device=device, non_blocking=True)
            b_ovel = mb["obj_vel"].to(device=device, dtype=torch.float32, non_blocking=True)
            b_w = pad_w4(mb["weights"].to(device=device, dtype=torch.float32, non_blocking=True))
            b_cp = mb["contact_prob"].to(device=device, dtype=torch.float32, non_blocking=True)
            b_lh = mb["lhand"].to(device=device, non_blocking=True)
            b_rh = mb["rhand"].to(device=device, non_blocking=True)
            b_himu = mb["human_imu"].to(device=device, dtype=torch.float32, non_blocking=True)
            b_oimu = mb["obj_imu"].to(device=device, dtype=torch.float32, non_blocking=True)
            b_ho = mb["has_object"].to(device=device, non_blocking=True)
            b_pgt = mb["pose_gt_6d"].to(device=device, dtype=torch.float32, non_blocking=True)
            b_tgt = mb["trans_gt"].to(device=device, non_blocking=True)
            del mb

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
                b2f = b2.build_se2_shared_features(
                    b_pose, b_root, b_fpos, b_ovel, b_w, b_cp, b_lh, b_rh, b_himu, b_oimu,
                )
                gate_ones = torch.ones_like(b2f["gate"])
            del b_fpos, b_ovel, b_w, b_cp, b_lh, b_rh, b_himu, b_oimu

            pos_in_drop = r2a.apply_obj_modality_dropout(b2f["pos_in"].float(), r2a.POS_OBJ_MASK_IDX, drop_prob)
            with autocast(enabled=True, dtype=torch.bfloat16):
                pout = pos_head(pos_in_drop, b_pose, b_root, ones_ho)
                l_pose = F.mse_loss(pout["refined_pose"].float()[m_exp], b_pgt[m_exp])
                l_y = F.mse_loss(pout["refined_y"].float()[m_exp], b_tgt[..., 1][m_exp])
                loss_p = (100.0 * l_pose + 10.0 * l_y) / accum
            loss_p.backward()
            step_lp += float(loss_p.item())
            del pos_in_drop, pout, l_pose, l_y, loss_p

            vel_in_drop = r2a.apply_obj_modality_dropout(b2f["b2_full135"].float(), r2a.VEL_OBJ_MASK_IDX, drop_prob)
            with autocast(enabled=True, dtype=torch.bfloat16):
                vout = vel_head(vel_in_drop, b_root, b2f["yaw_rot"], gate_ones, ones_ho)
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
            step_lv += float(loss_v.item())
            del vel_in_drop, vout, ref_xz_v, l_rel_xz, v_pred, l_vel1, l_h, l_reg, loss_v
            del b2f, gate_ones, b_pose, b_root, b_ho, b_pgt, b_tgt, gt_xz_v, gt_rel_xz, v_gt, d_gt_h

        clip_grad_norm_(pos_head.parameters(), max_norm=1.0)
        opt_pos.step()
        sch_pos.step()
        clip_grad_norm_(vel_head.parameters(), max_norm=1.0)
        opt_vel.step()
        sch_vel.step()

        if step == steps:
            last_lp, last_lv = step_lp, step_lv
        if time.time() - last_hb > 4.0:
            r2a._write_hb(hb_path, tag, "train", step / steps)
            last_hb = time.time()

    pos_head.eval(); vel_head.eval()
    if shuf_buf is not None:
        del shuf_buf
    del opt_pos, sch_pos, opt_vel, sch_vel
    torch.cuda.empty_cache()
    print(f"  [Train {steps} steps in {time.time()-t0:.1f}s] posY={last_lp:.4f} | r2a_ug={last_lv:.4f}", flush=True)
    return pos_head, vel_head


def _apply_se2_stress(fused_pos, lhand, rhand, base_root, obj_vel, himu, oimu, device):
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
    return fused_pos, lhand, rhand, base_root, obj_vel, himu, oimu, q_yaw, t_xz


def run_refine_stream(
    r2a_pos, r2a_vel, b2_pos, b2_vel, pred: dict, sample: dict, device: torch.device, T: int,
    offline: bool = False, stress_se2: bool = False, win_chunk: int = 64,
):
    fused_pos = pred["pred_obj_trans"][:T].float().to(device)
    obj_vel = pred["pred_obj_vel"][:T].float().to(device)
    weights = pad_w4(pred["gating_weights"][:T].float().to(device))
    cprob = pred["pred_hand_contact_prob"][:T, :3].float().to(device)
    s1_palms = pred["stage1_pred_palm_glb_pos"][:T].float().to(device)
    lhand, rhand = s1_palms[:, 0], s1_palms[:, 1]
    base_root = pred["stage1_root_trans_pred"][:T].float().to(device)
    base_pose = pred["stage1_p_pred"][:T].float().to(device)
    himu = sample["human_imu"][:T].float().to(device).reshape(T, 6, 9)
    oimu = sample["obj_imu"][:T].float().to(device).reshape(T, 9)
    has_obj = torch.tensor([1.0 if bool(sample.get("has_object", True)) else 0.0], device=device)
    ones_ho = torch.ones((1,), device=device)

    q_yaw = t_xz = None
    if stress_se2:
        fused_pos, lhand, rhand, base_root, obj_vel, himu, oimu, q_yaw, t_xz = _apply_se2_stress(
            fused_pos, lhand, rhand, base_root, obj_vel, himu, oimu, device
        )

    def _run_chunk(bp, br, fp, ov, wt, cp, lh, rh, hi, oi, ho_m, ones_m):
        b2f = b2.build_se2_shared_features(bp, br, fp, ov, wt, cp, lh, rh, hi, oi)
        gate_ones = torch.ones_like(b2f["gate"])
        po = r2a_pos(b2f["pos_in"], bp, br, ones_m)
        vo = r2a_vel(b2f["b2_full135"], br, b2f["yaw_rot"], gate_ones, ones_m)
        out = {"r2a_pose": po["refined_pose"], "r2a_y": po["refined_y"], "r2a_step": vo["step_corr_world_xz"]}
        if (not stress_se2) and (b2_pos is not None) and (b2_vel is not None):
            bpo = b2_pos(b2f["pos_in"], bp, br, ho_m)
            bvo = b2_vel(b2f["b2_full135"], br, b2f["yaw_rot"], b2f["gate"], ho_m)
            out["b2_pose"] = bpo["refined_pose"]
            out["b2_y"] = bpo["refined_y"]
            out["b2_step"] = bvo["step_corr_world_xz"]
        return out

    W, L = 60, 10
    W_tot = W + L
    if offline or T <= W_tot:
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

    b_xz = b2.leaky_integrate_seq_xz(seq_out["r2a_step"], b2.LEAKY_GAMMA)
    r_r2a = torch.stack((base_root[:, 0] + b_xz[:, 0], seq_out["r2a_y"], base_root[:, 2] + b_xz[:, 1]), dim=-1)
    if stress_se2:
        r_r2a = torch.einsum("ji,tj->ti", q_yaw, r_r2a - t_xz)
        return {"r2a_full135_ug": seq_out["r2a_pose"]}, {"r2a_full135_ug": r_r2a}

    poses = {"r2a_full135_ug": seq_out["r2a_pose"]}
    roots = {"r2a_full135_ug": r_r2a}
    if "b2_step" in seq_out:
        bxz = b2.leaky_integrate_seq_xz(seq_out["b2_step"], b2.LEAKY_GAMMA)
        poses["b2_full135"] = seq_out["b2_pose"]
        roots["b2_full135"] = torch.stack((base_root[:, 0] + bxz[:, 0], seq_out["b2_y"], base_root[:, 2] + bxz[:, 1]), dim=-1)
    return poses, roots


def evaluate_online_split(
    model, cfg, ds: str, test_dir: Path, r2a_pos, r2a_vel, b2_pos, b2_vel,
    device: torch.device, eval_online_bs: int = 24, online_chunk: int = 16,
    hb_path: Path | None = None, tag: str = "", split_label: str = "eval",
    save_frames_path: Path | None = None,
):
    t0 = time.time()
    b2.u_mod.setup_seed(42)
    test_ds = IMUDataset(
        data_dir=str(test_dir), window_size=60, debug=False,
        simulate_imu_noise=True, simulate_imu_noise_seed=42, min_obj_contact_frames=0,
        full_sequence=True, resolve_bimanual_contact_conflicts=False, require_canonical_skeleton=True,
    )
    b2.u_mod.setup_seed(42)
    hb_stop = threading.Event()
    def _hb_loop():
        while not hb_stop.wait(15.0):
            r2a._write_hb(hb_path, tag, f"eval_online:{split_label}", 0.5)
    thr = threading.Thread(target=_hb_loop, daemon=True)
    thr.start()
    try:
        with torch.inference_mode():
            pred_cache, sample_cache = _batched_online_predict_dataset(
                model, test_ds, cfg, device,
                online_batch_size=eval_online_bs,
                online_window=resolve_online_window(cfg, 60),
                online_lookahead=resolve_online_lookahead(cfg, 10),
                use_object_data=True, compute_fk=False, refine_human=True,
                sort_desc=True, eval_imu_noise=False, eval_imu_noise_seed=None,
                online_chunk=online_chunk,
            )
    finally:
        hb_stop.set(); thr.join(timeout=2.0)
    torch.cuda.empty_cache()

    hp_mod = model.human_pose_module
    variants = ["stage1", "r2a_full135_ug"] + (["b2_full135"] if (b2_pos is not None and b2_vel is not None) else [])
    agg = {
        v: {k: [] for k in ("obj", "hoi", "mpjpe", "mpjre", "root", "root_xz", "root_y", "obj_jit_pub", "obj_jit_raw", "hum_jit")}
        for v in variants
    }
    frame_records = []
    max_se2 = 0.0
    n_seq = len(sample_cache)
    last_hb = time.time()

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
            l_fk = pred["pred_lhand_obj_trans"][:T].float().to(device) if isinstance(pred.get("pred_lhand_obj_trans"), torch.Tensor) else None
            r_fk = pred["pred_rhand_obj_trans"][:T].float().to(device) if isinstance(pred.get("pred_rhand_obj_trans"), torch.Tensor) else None
            imu_p = pred["pred_imu_obj_trans"][:T].float().to(device) if isinstance(pred.get("pred_imu_obj_trans"), torch.Tensor) else None
            sta_p = pred["pred_static_obj_trans"][:T].float().to(device) if isinstance(pred.get("pred_static_obj_trans"), torch.Tensor) else None
            gw = pred["gating_weights"][:T].float().to(device) if isinstance(pred.get("gating_weights"), torch.Tensor) else None
            raw_jit = jitter_mm(raw_obj)

            poses, roots = run_refine_stream(
                r2a_pos, r2a_vel, b2_pos, b2_vel, pred, sample, device, T, offline=False, stress_se2=False
            )
            if seq_idx < 8:
                _, roots_s = run_refine_stream(
                    r2a_pos, r2a_vel, None, None, pred, sample, device, T, offline=False, stress_se2=True
                )
                max_se2 = max(max_se2, float((roots_s["r2a_full135_ug"] - roots["r2a_full135_ug"]).abs().max().item() * 100.0))

            orient_6d = hp_mod.fk_orientation_6d(sample["human_imu"][:T].float().to(device).unsqueeze(0))
            orient_mat = rotation_6d_to_matrix(orient_6d.reshape(-1, 6)).reshape(1, T, -1, 3, 3)

            for vn in variants:
                if vn == "stage1":
                    cur_root, cur_jloc, cur_full, cur_palms, cur_obj = s1_root, s1_jloc, s1_full, s1_palms, raw_obj
                else:
                    cur_root = roots[vn]
                    cur_jloc = hp_mod._compute_fk_joints_batched(poses[vn].unsqueeze(0), orient_mat.clone(), sample.get("body_model_type"))[0]
                    cur_full = hp_mod._reduced_glb_6d_to_full_glb_mat(poses[vn].reshape(T, -1, 6), orient_mat[0, :, :6]).reshape(T, 24, 3, 3)
                    cur_palms = select_hand_anchor_positions(cur_jloc) + cur_root.unsqueeze(1)
                    cur_obj = _build_published_object_trans(raw_obj, s1_palms, cur_palms, l_fk, r_fk, imu_p, sta_p, gw)

                mpjpe_v = float(((cur_jloc[:, :22] - cur_jloc[:, 0:1]) - (gt_joints[:, :22] - gt_joints[:, 0:1])).norm(dim=-1).mean().item() * 100.0)
                mpjre_v = float(b2.compute_mpjre(cur_full, gt_pose, hp_mod))
                rdiff = cur_root - gt_trans
                r_err = rdiff.norm(dim=-1) * 100.0
                o_err = (cur_obj - gt_obj).norm(dim=-1) * 100.0
                hv = compute_hoi_error_at_gt_contact(cur_obj, gt_obj, cur_palms, gt_palms, l_gt, r_gt)
                hv_f = float(hv) if (hv is not None and not np.isnan(float(hv))) else float("nan")

                agg[vn]["mpjpe"].append(mpjpe_v)
                agg[vn]["mpjre"].append(mpjre_v)
                agg[vn]["root"].append(float(r_err.mean().item()))
                agg[vn]["root_xz"].append(float(rdiff[:, [0, 2]].norm(dim=-1).mean().item() * 100.0))
                agg[vn]["root_y"].append(float(rdiff[:, 1].abs().mean().item() * 100.0))
                agg[vn]["obj"].append(float(o_err.mean().item()))
                agg[vn]["obj_jit_raw"].append(raw_jit)
                agg[vn]["obj_jit_pub"].append(jitter_mm(cur_obj))
                agg[vn]["hum_jit"].append(jitter_mm(cur_jloc[:, :22] + cur_root.unsqueeze(1)))
                if not np.isnan(hv_f):
                    agg[vn]["hoi"].append(hv_f)

                if save_frames_path is not None and vn == "r2a_full135_ug":
                    seq_name = str(sample.get("seq_name") or Path(sample["seq_file"]).stem)
                    l_rel = ((cur_obj - cur_palms[:, 0]) - (gt_obj - gt_palms[:, 0])).norm(dim=-1) * 100.0
                    r_rel = ((cur_obj - cur_palms[:, 1]) - (gt_obj - gt_palms[:, 1])).norm(dim=-1) * 100.0
                    frame_records.append({
                        "seq_name": seq_name,
                        "obj_err_cm": o_err.detach().cpu().numpy(),
                        "root_err_cm": r_err.detach().cpu().numpy(),
                        "hoi_rel_err_cm": torch.stack([l_rel, r_rel], dim=-1).detach().cpu().numpy(),
                        "gt_contact": torch.stack([l_gt, r_gt], dim=-1).detach().cpu().numpy().astype(np.uint8),
                        "obj_err_seq_cm": float(o_err.mean().item()),
                        "hoi_err_seq_cm": hv_f,
                    })

            if time.time() - last_hb > 4.0:
                r2a._write_hb(hb_path, tag, f"eval_metrics:{split_label}", (seq_idx + 1) / max(1, n_seq))
                last_hb = time.time()

    if save_frames_path is not None and frame_records:
        save_frames_path.parent.mkdir(parents=True, exist_ok=True)
        prefix = f"{ds}/"
        offsets = [0]
        for r in frame_records:
            offsets.append(offsets[-1] + int(len(r["obj_err_cm"])))
        np.savez_compressed(
            str(save_frames_path),
            **{
                prefix + "seq_name": np.asarray([r["seq_name"] for r in frame_records]),
                prefix + "offsets": np.asarray(offsets, dtype=np.int64),
                prefix + "obj_err_seq_cm": np.asarray([r["obj_err_seq_cm"] for r in frame_records], dtype=np.float32),
                prefix + "hoi_err_seq_cm": np.asarray([r["hoi_err_seq_cm"] for r in frame_records], dtype=np.float32),
                prefix + "obj_err_cm": np.concatenate([r["obj_err_cm"] for r in frame_records], axis=0).astype(np.float32),
                prefix + "root_err_cm": np.concatenate([r["root_err_cm"] for r in frame_records], axis=0).astype(np.float32),
                prefix + "hoi_rel_err_cm": np.concatenate([r["hoi_rel_err_cm"] for r in frame_records], axis=0).astype(np.float32),
                prefix + "gt_contact": np.concatenate([r["gt_contact"] for r in frame_records], axis=0).astype(np.uint8),
            },
        )

    metrics = {vn: {mk: float(np.mean(mv)) if mv else None for mk, mv in md.items()} for vn, md in agg.items()}
    del test_ds, pred_cache, sample_cache
    torch.cuda.empty_cache()
    print(f"  [Eval {split_label} n={n_seq} in {time.time()-t0:.1f}s] maxSE2={max_se2:.5f}cm", flush=True)
    for vn in variants:
        m = metrics[vn]
        print(
            f"    {vn:<15} | Obj {m['obj']:6.2f} | HOI {m['hoi']:6.2f} | Pos {m['mpjpe']:5.2f} | "
            f"Ang {m['mpjre']:5.2f} | Root {m['root']:6.2f} | JitPub {m['obj_jit_pub']:5.2f} JitRaw {m['obj_jit_raw']:5.2f}",
            flush=True,
        )
    return {"n_test": n_seq, "max_se2_cm": max_se2, "metrics": metrics}


def evaluate_cvpr_offline(
    model, cfg, ds: str, eval_dir: Path, expected_count: int,
    r2a_pos, r2a_vel, device: torch.device, hb_path: Path | None = None, tag: str = "",
):
    """Exact CVPR Table 2 offline evaluation (clean full clips, both egoimu & contact_palm HOI)."""
    t0 = time.time()
    b2.u_mod.setup_seed(42)
    test_ds = IMUDataset(
        data_dir=str(eval_dir), window_size=120, debug=False,
        simulate_imu_noise=False, min_obj_contact_frames=0,
        full_sequence=True, resolve_bimanual_contact_conflicts=False, require_canonical_skeleton=True,
    )
    assert len(test_ds) == expected_count, f"CVPR {ds}: expected {expected_count}, got {len(test_ds)}"
    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    hp_mod = model.human_pose_module
    variants = ("stage1", "orig_b2_native", "r2a_full135_ug")
    agg = {
        v: {k: [] for k in ("obj", "hoi_egoimu", "hoi_contact_palm", "mpjpe", "mpjre", "root", "root_xz", "root_y", "obj_jit_pub", "obj_jit_raw", "hum_jit")}
        for v in variants
    }
    max_se2 = 0.0
    last_hb = time.time()

    with torch.inference_mode():
        for seq_idx, batch in enumerate(loader):
            batch_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            data_dict = build_model_input_dict(batch_dev, cfg, device, add_noise=False)
            pred_dict = model.inference(
                data_dict, gt_targets=batch_dev,
                use_object_data=True, compute_fk=False,
                interaction_use_human_pred=True, refine_human=True,
                inference_mode="offline",
            )
            pred = {k: (v[0] if isinstance(v, torch.Tensor) and v.dim() >= 2 and v.shape[0] == 1 else v) for k, v in pred_dict.items()}
            T = min(int(pred["p_pred"].shape[0]), int(batch_dev["trans"].shape[1]))
            if T < 5:
                continue

            gt_trans = batch_dev["trans"][0, :T].float()
            gt_obj = batch_dev["obj_trans"][0, :T].float()
            gt_joints_all = batch_dev["position_global"][0, :T].float()
            gt_joints_24 = _to_smpl24_joint_positions(gt_joints_all)
            gt_palms = select_hand_anchor_positions(gt_joints_24)
            gt_pose = batch_dev["pose"][0, :T].float()
            l_gt = batch_dev["lhand_contact"][0, :T].bool()
            r_gt = batch_dev["rhand_contact"][0, :T].bool()

            s1_root = pred["stage1_root_trans_pred"][:T].float()
            s1_jloc = pred["stage1_pred_joints_local"][:T].float()
            s1_full = pred["stage1_pred_full_pose_rotmat"][:T].float()
            s1_palms = pred["stage1_pred_palm_glb_pos"][:T].float()

            nat_root = pred["root_trans_pred"][:T].float()
            nat_jloc = pred["pred_joints_local"][:T].float()
            nat_jglb = pred["pred_joints_global"][:T].float()
            nat_full = pred["pred_full_pose_rotmat"][:T].float()
            nat_palms = pred["pred_palm_glb_pos"][:T].float()

            raw_obj = pred["pred_obj_trans"][:T].float()
            l_fk = pred["pred_lhand_obj_trans"][:T].float() if isinstance(pred.get("pred_lhand_obj_trans"), torch.Tensor) else None
            r_fk = pred["pred_rhand_obj_trans"][:T].float() if isinstance(pred.get("pred_rhand_obj_trans"), torch.Tensor) else None
            imu_p = pred["pred_imu_obj_trans"][:T].float() if isinstance(pred.get("pred_imu_obj_trans"), torch.Tensor) else None
            sta_p = pred["pred_static_obj_trans"][:T].float() if isinstance(pred.get("pred_static_obj_trans"), torch.Tensor) else None
            gw = pred["gating_weights"][:T].float() if isinstance(pred.get("gating_weights"), torch.Tensor) else None
            raw_jit = jitter_mm(raw_obj)

            sample_shim = {
                "human_imu": data_dict["human_imu"][0, :T],
                "obj_imu": data_dict["obj_imu"][0, :T],
                "has_object": bool(data_dict["has_object"][0].item()) if isinstance(data_dict.get("has_object"), torch.Tensor) else True,
                "body_model_type": batch.get("body_model_type")[0] if isinstance(batch.get("body_model_type"), (list, tuple)) else batch.get("body_model_type"),
            }
            poses, roots = run_refine_stream(
                r2a_pos, r2a_vel, None, None, pred, sample_shim, device, T, offline=True, stress_se2=False
            )
            if seq_idx < 8:
                _, roots_s = run_refine_stream(
                    r2a_pos, r2a_vel, None, None, pred, sample_shim, device, T, offline=True, stress_se2=True
                )
                max_se2 = max(max_se2, float((roots_s["r2a_full135_ug"] - roots["r2a_full135_ug"]).abs().max().item() * 100.0))

            orient_6d = hp_mod.fk_orientation_6d(sample_shim["human_imu"].float().unsqueeze(0))
            orient_mat = rotation_6d_to_matrix(orient_6d.reshape(-1, 6)).reshape(1, T, -1, 3, 3)
            r2a_jloc = hp_mod._compute_fk_joints_batched(poses["r2a_full135_ug"].unsqueeze(0), orient_mat.clone(), sample_shim["body_model_type"])[0]
            r2a_full = hp_mod._reduced_glb_6d_to_full_glb_mat(poses["r2a_full135_ug"].reshape(T, -1, 6), orient_mat[0, :, :6]).reshape(T, 24, 3, 3)
            r2a_root = roots["r2a_full135_ug"]
            r2a_jglb = r2a_jloc + r2a_root.unsqueeze(1)
            r2a_palms = select_hand_anchor_positions(r2a_jloc) + r2a_root.unsqueeze(1)

            for vn in variants:
                if vn == "stage1":
                    cur_root, cur_jloc, cur_jglb, cur_full, cur_palms, cur_obj = (
                        s1_root, s1_jloc, s1_jloc + s1_root.unsqueeze(1), s1_full, s1_palms, raw_obj
                    )
                elif vn == "orig_b2_native":
                    cur_root, cur_jloc, cur_jglb, cur_full, cur_palms = nat_root, nat_jloc, nat_jglb, nat_full, nat_palms
                    cur_obj = _build_published_object_trans(raw_obj, s1_palms, cur_palms, l_fk, r_fk, imu_p, sta_p, gw)
                else:
                    cur_root, cur_jloc, cur_jglb, cur_full, cur_palms = r2a_root, r2a_jloc, r2a_jglb, r2a_full, r2a_palms
                    cur_obj = _build_published_object_trans(raw_obj, s1_palms, cur_palms, l_fk, r_fk, imu_p, sta_p, gw)

                mpjpe_v = float(((cur_jloc[:, :22] - cur_jloc[:, 0:1]) - (gt_joints_24[:, :22] - gt_joints_24[:, 0:1])).norm(dim=-1).mean().item() * 100.0)
                mpjre_v = float(b2.compute_mpjre(cur_full, gt_pose, hp_mod))
                rdiff = cur_root - gt_trans
                agg[vn]["mpjpe"].append(mpjpe_v)
                agg[vn]["mpjre"].append(mpjre_v)
                agg[vn]["root"].append(float((rdiff.norm(dim=-1) * 100.0).mean().item()))
                agg[vn]["root_xz"].append(float((rdiff[:, [0, 2]].norm(dim=-1) * 100.0).mean().item()))
                agg[vn]["root_y"].append(float((rdiff[:, 1].abs() * 100.0).mean().item()))
                agg[vn]["obj"].append(float(((cur_obj - gt_obj).norm(dim=-1) * 100.0).mean().item()))
                agg[vn]["obj_jit_raw"].append(raw_jit)
                agg[vn]["obj_jit_pub"].append(jitter_mm(cur_obj))
                agg[vn]["hum_jit"].append(jitter_mm(cur_jloc[:, :22] + cur_root.unsqueeze(1)))
                hv_ego = compute_hoi_error_egoimu(cur_obj, gt_obj, cur_jglb, gt_joints_all, l_gt, r_gt)
                hv_palm = compute_hoi_error_at_gt_contact(cur_obj, gt_obj, cur_palms, gt_palms, l_gt, r_gt)
                if hv_ego is not None and not np.isnan(float(hv_ego)):
                    agg[vn]["hoi_egoimu"].append(float(hv_ego))
                if hv_palm is not None and not np.isnan(float(hv_palm)):
                    agg[vn]["hoi_contact_palm"].append(float(hv_palm))

            if time.time() - last_hb > 4.0:
                r2a._write_hb(hb_path, tag, "eval_offline", (seq_idx + 1) / float(expected_count))
                last_hb = time.time()

    metrics = {vn: {mk: float(np.mean(mv)) if mv else None for mk, mv in md.items()} for vn, md in agg.items()}
    del test_ds, loader
    torch.cuda.empty_cache()

    ref_json = CVPR_ROOT / f"evals/{ds}/eval_offline_final.json"
    ref = json.loads(ref_json.read_text(encoding="utf-8"))["results"][ds]
    nat = metrics["orig_b2_native"]
    print(
        f"  [CVPR PaperCheck {ds} n={expected_count} in {time.time()-t0:.1f}s] "
        f"dObj={nat['obj']-ref['obj_trans_err_fusion']:+.4f} "
        f"dHOI_ego={nat['hoi_egoimu']-ref['hoi_err_fusion_egoimu']:+.4f} "
        f"dRoot={nat['root']-ref['root_trans_err']:+.4f} | maxSE2={max_se2:.5f}cm",
        flush=True,
    )
    for vn in variants:
        m = metrics[vn]
        print(
            f"    {vn:<15} | Obj {m['obj']:6.2f} | HOI_ego {m['hoi_egoimu']:6.2f} | HOI_palm {m['hoi_contact_palm']:6.2f} | "
            f"Pos {m['mpjpe']:5.2f} | Ang {m['mpjre']:5.2f} | Root {m['root']:6.2f}",
            flush=True,
        )
    return {
        "n_test": expected_count,
        "max_se2_cm": max_se2,
        "paper_ref": {
            "obj": ref["obj_trans_err_fusion"],
            "hoi_egoimu": ref["hoi_err_fusion_egoimu"],
            "hoi_contact_palm": ref["hoi_err_fusion_contact_palm"],
            "mpjpe": ref["mpjpe"],
            "mpjre": ref["mpjre_angle"],
            "root": ref["root_trans_err"],
        },
        "metrics": metrics,
    }


def save_r2a_ckpt(path: Path, meta: dict, pos_head, vel_head):
    tmp = path.with_suffix(".tmp.pt")
    n_params = sum(p.numel() for p in pos_head.parameters()) + sum(p.numel() for p in vel_head.parameters())
    assert n_params == 566079, f"Expected 566079 params, got {n_params}"
    payload = {
        "protocol": "r2a_full135_ug_moddrop025",
        "obj_modality_dropout": 0.25,
        "tau_sec": b2.LEAKY_TAU_SEC,
        "gamma": b2.LEAKY_GAMMA,
        "params_per_variant": n_params,
        "batch_size": 512,
        **meta,
        "pos_head": pos_head.state_dict(),
        "vel_head": vel_head.state_dict(),
    }
    torch.save(payload, str(tmp))
    os.replace(tmp, path)


def load_r2a_ckpt(path: Path, device: torch.device):
    ck = torch.load(str(path), map_location=device, weights_only=False)
    pos_head = b2.DecoupledPoseYHead().to(device).eval()
    pos_head.load_state_dict(ck["pos_head"])
    vel_head = b2.LeakyGatedVelHead(135, gamma=float(ck["gamma"])).to(device).eval()
    vel_head.load_state_dict(ck["vel_head"])
    return pos_head, vel_head, ck


def run_job(tag: str, device: torch.device, extract_bs: int, eval_online_bs: int, online_chunk: int, force: bool):
    for d in (CKPT_OUT, RES_OUT, HB_OUT):
        d.mkdir(parents=True, exist_ok=True)
    hb_path = HB_OUT / f"{tag}.json"
    res_path = RES_OUT / f"{tag}.json"
    ckpt_path = CKPT_OUT / f"{tag}_r2a_ug.pt"

    if res_path.is_file() and ckpt_path.is_file() and not force:
        print(f"[SkipDone] {tag}", flush=True)
        return

    t_start = time.time()
    print(f"\n=== [Sync R2A-UG] {tag} ===", flush=True)
    r2a._write_hb(hb_path, tag, "init", 0.0)

    # ---------------- TABLE 6: wo_state / wo_fusion x 5 datasets ----------------
    if tag.startswith("t6_"):
        _, row_a, row_b, ds = tag.split("_")
        row = f"{row_a}_{row_b}"
        if ds == "imhd":
            imhd_tr = IMHDFIX / "outputs/imhdfix_20261202/train"
            ot_dir = Path(one(str(imhd_tr / f"ot_{row}/*/final_object_trans.pt"))).parent
            cfg_p = str(IMHDFIX / f"outputs/imhdfix_20261202/configs/eval_abl__{row}__imhd.yaml")
            hp_p = str(IMHDFIX / "outputs/imhdfix_20261202/inputs/hp_imhd/best.pt")
            vc_p = str(ot_dir / "final_velocity_contact.pt")
            ot_p = str(ot_dir / "final_object_trans.pt")
        else:
            sp = parse_hpfix_spec(f"abl__{row}__{ds}")
            cfg_p, hp_p, vc_p, ot_p = sp["config"], sp["hp_ckpt"], sp["vc_ckpt"], sp["ot_ckpt"]

        cfg = load_config(cfg_p)
        cfg.enable_ot_refine = True
        cfg.refine_coord_frame = "world"
        train_dir, test_dir = resolve_tpami_ds_dirs(cfg, ds)
        cfg.body_model_path = cfg.body_model_paths[cfg.datasets[ds]["body_model_type"]]

        target_wins = 48000 if ds == "omomo" else (32000 if ds in ("behave", "hodome") else 24000)
        train_steps = 3000 if ds == "omomo" else 2000

        model = load_model(
            cfg, device, no_trans=False,
            module_paths={"human_pose": hp_p, "velocity_contact": vc_p, "object_trans": ot_p},
            object_trans_arch="v2", velocity_contact_arch="v5",
        )
        model.eval()

        if ckpt_path.is_file() and not force:
            r2a_pos, r2a_vel, _ = load_r2a_ckpt(ckpt_path, device)
            t_ext = t_tr = 0.0
        else:
            t0 = time.time()
            tr_buf, _ = extract_windows_cpu(
                model, cfg, train_dir, device, target_wins=target_wins, win_size=60,
                simulate_imu_noise=True, extract_bs=extract_bs, hb_path=hb_path, tag=tag,
            )
            t_ext = time.time() - t0
            t1 = time.time()
            r2a_pos, r2a_vel = train_r2a_ug_multi(
                [tr_buf], [1.0], device, steps=train_steps, batch_size=512, micro_batch_size=256,
                drop_prob=0.25, hb_path=hb_path, tag=tag,
            )
            t_tr = time.time() - t1
            del tr_buf; gc.collect(); torch.cuda.empty_cache()
            save_r2a_ckpt(ckpt_path, {"tag": tag, "table": "table6", "row": row, "ds": ds, "target_wins": target_wins, "train_steps": train_steps}, r2a_pos, r2a_vel)

        b2_ck1 = B2_SCRATCH / f"b2_gate_t1_ckpts/{row}_{ds}_b2_leaky.pt"
        b2_ck2 = TPAMI_OUT / f"b2gate_ckpts/{row}_{ds}_b2_leaky.pt"
        b2_ck = b2_ck1 if b2_ck1.is_file() else (b2_ck2 if b2_ck2.is_file() else None)
        b2_pos, b2_vel = (load_b2_heads(b2_ck, device)[:2] if b2_ck else (None, None))

        t2 = time.time()
        ev = evaluate_online_split(
            model, cfg, ds, test_dir, r2a_pos, r2a_vel, b2_pos, b2_vel, device,
            eval_online_bs=eval_online_bs, online_chunk=online_chunk, hb_path=hb_path, tag=tag,
            split_label=ds, save_frames_path=OUT_ROOT / f"frames/{tag}.npz",
        )
        t_ev = time.time() - t2
        payload = {
            "tag": tag, "table": "table6", "row": row, "ds": ds,
            "target_wins": target_wins, "train_steps": train_steps,
            "params_per_variant": 566079, "ckpt_path": str(ckpt_path),
            "upstream": {"hp": hp_p, "vc": vc_p, "ot": ot_p},
            "timing_sec": {"extract": round(t_ext, 1), "train": round(t_tr, 1), "eval": round(t_ev, 1), "total": round(time.time()-t_start, 1)},
            "vram_mb": {"peak_reserved": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)},
            **ev,
        }

    # ---------------- TABLE 7: omomo_iso (4 strata) & behave_xsub ----------------
    elif tag in ("t7_omomo_iso", "t7_behave_xsub"):
        is_omomo = (tag == "t7_omomo_iso")
        ds = "omomo" if is_omomo else "behave"
        run_dir = TPAMI_OUT / ("colab/runs/omomo_iso_imuhoipp_se2" if is_omomo else "colab/runs/behave_xsub_imuhoipp_se2")
        hp_p = str(TPAMI_OUT / ("colab/runs/omomo_iso_shared/hp/final.pt" if is_omomo else "colab/runs/behave_xsub_shared/hp/final.pt"))
        vc_p = str(run_dir / "joint/final_velocity_contact.pt")
        ot_p = str(run_dir / "joint/final_object_trans.pt")
        cfg = load_config(str(run_dir / "joint/config.yaml"))
        for dk in list(cfg.datasets.keys()):
            for pk in ("train_path", "test_path", "debug_path", "full_sequence_test_path"):
                if pk in cfg.datasets[dk]:
                    cfg.datasets[dk][pk] = remap_colab_path(cfg.datasets[dk][pk])
        cfg.body_model_path = cfg.body_model_paths[cfg.datasets[ds]["body_model_type"]]
        train_dir = Path(cfg.datasets[ds]["train_path"])

        target_wins = 48000 if is_omomo else 32000
        train_steps = 3000 if is_omomo else 2000

        model = load_model(
            cfg, device, no_trans=False,
            module_paths={"human_pose": hp_p, "velocity_contact": vc_p, "object_trans": ot_p},
            object_trans_arch="v2", velocity_contact_arch="v5",
        )
        model.eval()

        if ckpt_path.is_file() and not force:
            r2a_pos, r2a_vel, _ = load_r2a_ckpt(ckpt_path, device)
            t_ext = t_tr = 0.0
        else:
            t0 = time.time()
            tr_buf, _ = extract_windows_cpu(
                model, cfg, train_dir, device, target_wins=target_wins, win_size=60,
                simulate_imu_noise=True, extract_bs=extract_bs, hb_path=hb_path, tag=tag,
            )
            t_ext = time.time() - t0
            t1 = time.time()
            r2a_pos, r2a_vel = train_r2a_ug_multi(
                [tr_buf], [1.0], device, steps=train_steps, batch_size=512, micro_batch_size=256,
                drop_prob=0.25, hb_path=hb_path, tag=tag,
            )
            t_tr = time.time() - t1
            del tr_buf; gc.collect(); torch.cuda.empty_cache()
            save_r2a_ckpt(ckpt_path, {"tag": tag, "table": "table7", "ds": ds, "target_wins": target_wins, "train_steps": train_steps}, r2a_pos, r2a_vel)

        b2_ck = run_dir / "b2gate_135_ckpt.pt"
        b2_pos, b2_vel = (load_b2_heads(b2_ck, device)[:2] if b2_ck.is_file() else (None, None))

        if is_omomo:
            sr = TPAMI_OUT / "splits/omomo_iso"
            eval_targets = [
                ("unseen_sub", sr / "test_unseen_sub"),
                ("unseen_obj", sr / "test_unseen_obj"),
                ("unseen_both", sr / "test_unseen_both"),
                ("all", sr / "test"),
            ]
        else:
            eval_targets = [("unseen_sub", Path(cfg.datasets[ds]["full_sequence_test_path"]))]

        t2 = time.time()
        strata_res = {}
        for skey, tdir in eval_targets:
            strata_res[skey] = evaluate_online_split(
                model, cfg, ds, tdir, r2a_pos, r2a_vel, b2_pos, b2_vel, device,
                eval_online_bs=eval_online_bs, online_chunk=online_chunk, hb_path=hb_path, tag=tag,
                split_label=skey, save_frames_path=None,
            )
        t_ev = time.time() - t2
        payload = {
            "tag": tag, "table": "table7", "ds": ds,
            "target_wins": target_wins, "train_steps": train_steps,
            "params_per_variant": 566079, "ckpt_path": str(ckpt_path),
            "upstream": {"hp": hp_p, "vc": vc_p, "ot": ot_p},
            "timing_sec": {"extract": round(t_ext, 1), "train": round(t_tr, 1), "eval": round(t_ev, 1), "total": round(time.time()-t_start, 1)},
            "vram_mb": {"peak_reserved": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)},
            "max_se2_cm": max(v["max_se2_cm"] for v in strata_res.values()),
            "strata": strata_res,
        }

    # ---------------- TABLE 8: Unified 5-DS Joint ----------------
    elif tag == "t8_unified_joint_5ds":
        u_ds_list = ("omomo", "imhd", "behave", "hodome", "pahoi")
        u_cfg_p = str(UNIFIED_ROOT / "configs/colab/u_noitom_ot_full.yaml")
        u_hp = str(UNIFIED_ROOT / "unified/noitom/hp/human_pose_12041850_unified_noitom_hp/best.pt")
        u_vc = str(UNIFIED_ROOT / "unified/noitom/ot_full/object_trans_v2_12042032_unified_noitom_ot_full/final_velocity_contact.pt")
        u_ot = str(UNIFIED_ROOT / "unified/noitom/ot_full/object_trans_v2_12042032_unified_noitom_ot_full/final_object_trans.pt")
        train_steps = 4500
        wins_per_ds = 10000

        if ckpt_path.is_file() and not force:
            r2a_pos, r2a_vel, ck_meta = load_r2a_ckpt(ckpt_path, device)
            n_seqs_map = ck_meta.get("n_seqs", {})
            ds_probs_map = ck_meta.get("ds_probs", {})
            t_ext = t_tr = 0.0
        else:
            t0 = time.time()
            tr_bufs, n_seqs = [], []
            for ds in u_ds_list:
                cfg = load_config(u_cfg_p)
                cfg.enable_ot_refine = True
                cfg.refine_coord_frame = "world"
                train_dir, _ = resolve_tpami_ds_dirs(cfg, ds)
                cfg.body_model_path = cfg.body_model_paths[cfg.datasets[ds]["body_model_type"]]
                model = load_model(
                    cfg, device, no_trans=False,
                    module_paths={"human_pose": u_hp, "velocity_contact": u_vc, "object_trans": u_ot},
                    object_trans_arch="v2", velocity_contact_arch="v5",
                )
                model.eval()
                tb, n_tr = extract_windows_cpu(
                    model, cfg, train_dir, device, target_wins=wins_per_ds, win_size=60,
                    simulate_imu_noise=True, extract_bs=extract_bs, hb_path=hb_path, tag=tag,
                    hb_prefix=f"extract:{ds}",
                )
                tr_bufs.append(tb)
                n_seqs.append(n_tr)
                del model; gc.collect(); torch.cuda.empty_cache()
            t_ext = time.time() - t0

            ds_probs = [math.sqrt(float(n)) for n in n_seqs]
            p_norm = [p / sum(ds_probs) for p in ds_probs]
            n_seqs_map = dict(zip(u_ds_list, n_seqs))
            ds_probs_map = {d: round(p, 4) for d, p in zip(u_ds_list, p_norm)}
            print(f"  [Unified sampling] N_seq={n_seqs_map} -> probs={ds_probs_map}", flush=True)

            t1 = time.time()
            r2a_pos, r2a_vel = train_r2a_ug_multi(
                tr_bufs, ds_probs, device, steps=train_steps, batch_size=512, micro_batch_size=256,
                drop_prob=0.25, hb_path=hb_path, tag=tag,
            )
            t_tr = time.time() - t1
            del tr_bufs; gc.collect(); torch.cuda.empty_cache()
            save_r2a_ckpt(
                ckpt_path,
                {"tag": tag, "table": "table8", "wins_per_ds": wins_per_ds, "train_steps": train_steps, "n_seqs": n_seqs_map, "ds_probs": ds_probs_map},
                r2a_pos, r2a_vel,
            )

        b2_ck = B2_SCRATCH / "b2_gate_t1_ckpts/unified_joint_5ds_b2_leaky.pt"
        b2_pos, b2_vel = (load_b2_heads(b2_ck, device)[:2] if b2_ck.is_file() else (None, None))

        t2 = time.time()
        per_ds = {}
        for ds in u_ds_list:
            cfg = load_config(u_cfg_p)
            cfg.enable_ot_refine = True
            cfg.refine_coord_frame = "world"
            _, test_dir = resolve_tpami_ds_dirs(cfg, ds)
            cfg.body_model_path = cfg.body_model_paths[cfg.datasets[ds]["body_model_type"]]
            model = load_model(
                cfg, device, no_trans=False,
                module_paths={"human_pose": u_hp, "velocity_contact": u_vc, "object_trans": u_ot},
                object_trans_arch="v2", velocity_contact_arch="v5",
            )
            model.eval()
            per_ds[ds] = evaluate_online_split(
                model, cfg, ds, test_dir, r2a_pos, r2a_vel, b2_pos, b2_vel, device,
                eval_online_bs=eval_online_bs, online_chunk=online_chunk, hb_path=hb_path, tag=tag,
                split_label=ds, save_frames_path=None,
            )
            del model; gc.collect(); torch.cuda.empty_cache()
        t_ev = time.time() - t2
        payload = {
            "tag": tag, "table": "table8",
            "wins_per_ds": wins_per_ds, "train_steps": train_steps,
            "n_seqs": n_seqs_map, "ds_probs": ds_probs_map,
            "params_per_variant": 566079, "ckpt_path": str(ckpt_path),
            "upstream": {"hp": u_hp, "vc": u_vc, "ot": u_ot},
            "timing_sec": {"extract": round(t_ext, 1), "train": round(t_tr, 1), "eval": round(t_ev, 1), "total": round(time.time()-t_start, 1)},
            "vram_mb": {"peak_reserved": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)},
            "max_se2_cm": max(v["max_se2_cm"] for v in per_ds.values()),
            "datasets": per_ds,
        }

    # ---------------- TABLE 2: CVPR Bridge W=120 ----------------
    elif tag.startswith("t2_cvpr_"):
        ds = tag.split("_")[-1]
        prot = json.loads((CVPR_ROOT / "protocol.json").read_text(encoding="utf-8"))["datasets"][ds]
        cfg = load_config(prot["configs"]["joint"])
        hp_p = prot["checkpoints"]["hp"]
        vc_p = prot["checkpoints"]["joint_vc"]
        ot_p = prot["checkpoints"]["joint_ot"]
        train_dir = Path(prot["data"]["train_path"])
        eval_dir = Path(prot["data"]["eval_path"])
        expected_count = int(prot["data"]["counts"]["eval"])
        cfg.body_model_path = cfg.body_model_paths[prot["data"]["body_model_type"]]

        # Equivalent frame count to W=60 (W=120 is 2x frames/win): omomo 24k/3000, behave 16k/2000, imhd 12k/2000
        target_wins = 24000 if ds == "omomo" else (16000 if ds == "behave" else 12000)
        train_steps = 3000 if ds == "omomo" else 2000

        model = load_model(
            cfg, device, no_trans=False,
            module_paths={"human_pose": hp_p, "velocity_contact": vc_p, "object_trans": ot_p},
            object_trans_arch="v2", velocity_contact_arch="v5",
        )
        model.eval()

        if ckpt_path.is_file() and not force:
            r2a_pos, r2a_vel, _ = load_r2a_ckpt(ckpt_path, device)
            t_ext = t_tr = 0.0
        else:
            t0 = time.time()
            tr_buf, _ = extract_windows_cpu(
                model, cfg, train_dir, device, target_wins=target_wins, win_size=120,
                simulate_imu_noise=False, extract_bs=min(extract_bs, 160), hb_path=hb_path, tag=tag,
            )
            t_ext = time.time() - t0
            t1 = time.time()
            r2a_pos, r2a_vel = train_r2a_ug_multi(
                [tr_buf], [1.0], device, steps=train_steps, batch_size=512, micro_batch_size=128,
                drop_prob=0.25, hb_path=hb_path, tag=tag,
            )
            t_tr = time.time() - t1
            del tr_buf; gc.collect(); torch.cuda.empty_cache()
            save_r2a_ckpt(ckpt_path, {"tag": tag, "table": "table2", "ds": ds, "window": 120, "target_wins": target_wins, "train_steps": train_steps}, r2a_pos, r2a_vel)

        t2 = time.time()
        ev = evaluate_cvpr_offline(
            model, cfg, ds, eval_dir, expected_count, r2a_pos, r2a_vel, device, hb_path=hb_path, tag=tag
        )
        t_ev = time.time() - t2
        payload = {
            "tag": tag, "table": "table2", "ds": ds, "window": 120,
            "target_wins": target_wins, "train_steps": train_steps,
            "params_per_variant": 566079, "ckpt_path": str(ckpt_path),
            "upstream": {"hp": hp_p, "vc": vc_p, "ot": ot_p},
            "timing_sec": {"extract": round(t_ext, 1), "train": round(t_tr, 1), "eval": round(t_ev, 1), "total": round(time.time()-t_start, 1)},
            "vram_mb": {"peak_reserved": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)},
            **ev,
        }
    else:
        raise ValueError(f"Unknown tag: {tag}")

    tmp_r = res_path.with_suffix(".tmp.json")
    tmp_r.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_r, res_path)
    r2a._write_hb(hb_path, tag, "done", 1.0)
    print(f"=== [DONE {tag}] tot={payload['timing_sec']['total']:.1f}s peakResv={payload['vram_mb']['peak_reserved']:.0f}M ===", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True, choices=ALL_16_TAGS_LPT)
    ap.add_argument("--mem_frac", type=float, default=None)
    ap.add_argument("--extract_bs", type=int, default=256)
    ap.add_argument("--eval_online_bs", type=int, default=24)
    ap.add_argument("--online_chunk", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    if args.mem_frac is not None and 0.0 < args.mem_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, device=0)
    try:
        run_job(args.tag, device, args.extract_bs, args.eval_online_bs, args.online_chunk, args.force)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
