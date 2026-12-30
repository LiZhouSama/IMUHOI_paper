#!/usr/bin/env python3
"""
Single-pipeline worker for Table 3 full 25-pipeline Route 2A (`r2a_full135_ug`):
  - Exact same 94D pos_head + 135D vel_head architecture (exact 566,079 params = 1.000x).
  - Removes hard contact gate on vel_head (g == 1; contact & fusion weights remain soft inputs).
  - Applies object modality dropout (p=0.25) during training to both pos_head (19D obj) and
    vel_head (29D obj) to eliminate offline-to-online OT exposure shift & small-dataset overfitting.
  - Evaluates in one online pass alongside Stage-1, HO-Ungated, HO-Gated, and Table-3 B2-135.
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
OUT_ROOT = WS / "outputs/IMUHOI++/tab3_r2a_full135_ug_20261229"
CKPT_OUT = OUT_ROOT / "ckpts"
RES_OUT = OUT_ROOT / "results"
HB_OUT = OUT_ROOT / "heartbeats"

sys.path = [p for p in sys.path if "pyhook" not in p and "21_gppaper_maintable" not in p]
for _p in (
    str(WS),
    str(B2_SCRATCH),
    str(WS / "scripts/tab3_human_only_refine_20261229"),
    str(WS / "scripts/route2a_probe_20261229"),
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
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix

import run_b2_gate_all25 as b2
import run_human_only_worker as ho_w
import run_route2a_worker as r2a
from configs import FRAME_RATE, load_config
from dataset.dataset_IMUHOI import IMUDataset
from model.rnn.imuhoi_model import load_model
from model.rnn.online import resolve_online_lookahead, resolve_online_window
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


def train_r2a_full135_ug(
    tr_buf: dict, device: torch.device, steps: int, batch_size: int = 512,
    micro_batch_size: int = 256, drop_prob: float = 0.25,
    hb_path: Path | None = None, tag: str = "",
):
    t0 = time.time()
    torch.manual_seed(42)
    pos_head = b2.DecoupledPoseYHead().to(device)
    vel_head = b2.LeakyGatedVelHead(135, gamma=b2.LEAKY_GAMMA).to(device)

    opt_pos = torch.optim.AdamW(pos_head.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch_pos = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pos, T_max=steps, eta_min=1e-5)
    opt_vel = torch.optim.AdamW(vel_head.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch_vel = torch.optim.lr_scheduler.CosineAnnealingLR(opt_vel, T_max=steps, eta_min=1e-5)

    n_tr = tr_buf["base_root"].shape[0]
    gen_cpu = torch.Generator(device="cpu").manual_seed(42)
    accum = max(1, batch_size // micro_batch_size)
    perm = torch.randperm(n_tr, generator=gen_cpu)
    shuf_buf = {k: v[perm].contiguous() for k, v in tr_buf.items()}
    cursor = 0

    pos_head.train()
    vel_head.train()
    last_lp = last_lv = 0.0
    last_hb = time.time()

    for step in range(1, steps + 1):
        opt_pos.zero_grad(set_to_none=True)
        opt_vel.zero_grad(set_to_none=True)
        step_lp = step_lv = 0.0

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

    pos_head.eval()
    vel_head.eval()
    del shuf_buf, opt_pos, sch_pos, opt_vel, sch_vel
    torch.cuda.empty_cache()
    print(f"  [Train {steps} steps in {time.time()-t0:.1f}s] posY={last_lp:.4f} | r2a_full135_ug={last_lv:.4f}", flush=True)
    return pos_head, vel_head


def run_online_r2a_ug_streams(
    r2a_pos, r2a_vel, ho_pos, ho_vel_un, ho_vel_gt, b2_pos, b2_vel,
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
        b2f = b2.build_se2_shared_features(bp, br, fp, ov, wt, cp, lh, rh, hi, oi)
        gate_ones = torch.ones_like(b2f["gate"])
        po = r2a_pos(b2f["pos_in"], bp, br, ones_m)
        vo = r2a_vel(b2f["b2_full135"], br, b2f["yaw_rot"], gate_ones, ones_m)
        out = {"r2a_pose": po["refined_pose"], "r2a_y": po["refined_y"], "r2a_step": vo["step_corr_world_xz"]}
        if not stress_se2:
            hof = ho_w.build_human_only_and_b2_features(bp, br, fp, ov, wt, cp, lh, rh, hi, oi)
            hpo = ho_pos(hof["pos_in_ho"], bp, br, ones_m)
            hvu = ho_vel_un(hof["vel_in_ho"], br, hof["yaw_rot"], hof["gate_ones"], ones_m)
            hvg = ho_vel_gt(hof["vel_in_ho"], br, hof["yaw_rot"], hof["gate_contact"], ho_m)
            out["ho_pose"] = hpo["refined_pose"]
            out["ho_y"] = hpo["refined_y"]
            out["ho_un_step"] = hvu["step_corr_world_xz"]
            out["ho_gt_step"] = hvg["step_corr_world_xz"]

            bpo = b2_pos(b2f["pos_in"], bp, br, ho_m)
            bvo = b2_vel(b2f["b2_full135"], br, b2f["yaw_rot"], b2f["gate"], ho_m)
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

    b_xz = b2.leaky_integrate_seq_xz(seq_out["r2a_step"], b2.LEAKY_GAMMA)
    r_r2a = torch.stack((base_root[:, 0] + b_xz[:, 0], seq_out["r2a_y"], base_root[:, 2] + b_xz[:, 1]), dim=-1)
    if stress_se2:
        r_r2a = torch.einsum("ji,tj->ti", q_yaw, r_r2a - t_xz)
        return {"r2a_full135_ug": seq_out["r2a_pose"]}, {"r2a_full135_ug": r_r2a}

    roots = {"r2a_full135_ug": r_r2a}
    poses = {
        "r2a_full135_ug": seq_out["r2a_pose"],
        "ho": seq_out["ho_pose"],
        "b2_full135": seq_out["b2_pose"],
    }
    for name, skey, ykey in (
        ("ho_ungated", "ho_un_step", "ho_y"),
        ("ho_gated", "ho_gt_step", "ho_y"),
        ("b2_full135", "b2_step", "b2_y"),
    ):
        bxz = b2.leaky_integrate_seq_xz(seq_out[skey], b2.LEAKY_GAMMA)
        roots[name] = torch.stack((base_root[:, 0] + bxz[:, 0], seq_out[ykey], base_root[:, 2] + bxz[:, 1]), dim=-1)
    return poses, roots


def evaluate_all(
    model, r2a_pos, r2a_vel, ho_pos, ho_vel_un, ho_vel_gt, b2_pos, b2_vel,
    pred_cache: dict, sample_cache: list, device: torch.device,
    hb_path: Path | None = None, tag: str = "",
):
    hp_mod = model.human_pose_module
    variants = ("stage1", "ho_ungated", "ho_gated", "b2_full135", "r2a_full135_ug")
    agg = {v: {k: [] for k in ("mpjpe", "mpjre", "root", "root_xz", "root_y", "obj", "hoi", "obj_jit_mm", "hum_jit_mm")} for v in variants}
    max_se2 = 0.0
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

            poses, roots = run_online_r2a_ug_streams(
                r2a_pos, r2a_vel, ho_pos, ho_vel_un, ho_vel_gt, b2_pos, b2_vel, pred, sample, device, T, stress_se2=False
            )
            if seq_idx < 8:
                _, roots_s = run_online_r2a_ug_streams(
                    r2a_pos, r2a_vel, ho_pos, ho_vel_un, ho_vel_gt, b2_pos, b2_vel, pred, sample, device, T, stress_se2=True
                )
                max_se2 = max(max_se2, float((roots_s["r2a_full135_ug"] - roots["r2a_full135_ug"]).abs().max().item() * 100.0))

            fk_cache = {}
            for pk, rkey in (("r2a_full135_ug", "r2a_full135_ug"), ("ho", "ho_ungated"), ("b2_full135", "b2_full135")):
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
                    fk_k = "ho" if vname in ("ho_ungated", "ho_gated") else vname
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
                r2a._write_hb(hb_path, tag, "eval_metrics", (seq_idx + 1) / max(1, n_seq))
                last_hb = time.time()

    res = {vn: {mk: float(np.mean(mv)) if mv else None for mk, mv in md.items()} for vn, md in agg.items()}
    return res, max_se2


def run_single_tag(tag: str, device: torch.device, extract_bs: int = 192, eval_online_bs: int = 12, online_chunk: int = 8, force: bool = False):
    for d in (CKPT_OUT, RES_OUT, HB_OUT):
        d.mkdir(parents=True, exist_ok=True)
    hb_path = HB_OUT / f"{tag}.json"
    res_path = RES_OUT / f"{tag}.json"
    ckpt_path = CKPT_OUT / f"{tag}_r2a_ug.pt"

    if res_path.is_file() and ckpt_path.is_file() and not force:
        print(f"[SkipDone] {tag}", flush=True)
        return

    sp = next(s for s in b2.resolve_all_25_specs() if s["tag"] == tag)
    ds, ext_m = sp["ds"], sp["ext_method"]
    t_start = time.time()
    print(f"\n=== [Tab3 R2A-Full135-UG] {sp['label']} ({tag}) ===", flush=True)
    r2a._write_hb(hb_path, tag, "init", 0.0)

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
        eval_protocol = "imhd_real_obj_imu_s2r"
    else:
        eval_cfg = train_cfg
        eval_hp_ckpt, eval_vc_ckpt, eval_ot_ckpt = hp_ckpt, vc_ckpt, ot_ckpt
        test_data_path = resolve_dataset_path(get_full_sequence_test_path(train_cfg.datasets[ds]), str(WS))
        eval_protocol = "sim_noitom"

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
        r2a_vel = b2.LeakyGatedVelHead(135, gamma=float(ck["gamma"])).to(device).eval()
        r2a_vel.load_state_dict(ck["vel_head"])
        t_extract = t_train = 0.0
    else:
        t0 = time.time()
        train_model = load_model(
            train_cfg, device, no_trans=False,
            module_paths={"human_pose": hp_ckpt, "velocity_contact": vc_ckpt, "object_trans": ot_ckpt},
            object_trans_arch="v2", velocity_contact_arch="v5",
        )
        train_model.eval()
        r2a._write_hb(hb_path, tag, "extract", 0.0)
        tr_buf = r2a.extract_train_windows_cpu(
            train_model, train_cfg, ds, device, target_wins, tr_cdir, te_cdir,
            extract_bs=extract_bs, hb_path=hb_path, tag=tag,
        )
        t_extract = time.time() - t0
        del train_model; gc.collect(); torch.cuda.empty_cache()

        t1 = time.time()
        r2a._write_hb(hb_path, tag, "train", 0.0)
        r2a_pos, r2a_vel = train_r2a_full135_ug(
            tr_buf, device, steps=train_steps, batch_size=512, drop_prob=0.25, hb_path=hb_path, tag=tag,
        )
        t_train = time.time() - t1
        del tr_buf; gc.collect(); torch.cuda.empty_cache()

        tmp_ck = ckpt_path.with_suffix(".tmp.pt")
        torch.save(
            {
                "protocol": "r2a_full135_ug_moddrop025",
                "tag": tag, "ds": ds, "ext_method": ext_m,
                "target_wins": target_wins, "train_steps": train_steps,
                "batch_size": 512, "obj_modality_dropout": 0.25,
                "tau_sec": b2.LEAKY_TAU_SEC, "gamma": b2.LEAKY_GAMMA,
                "params_per_variant": sum(p.numel() for p in r2a_pos.parameters()) + sum(p.numel() for p in r2a_vel.parameters()),
                "pos_head": r2a_pos.state_dict(),
                "vel_head": r2a_vel.state_dict(),
            },
            str(tmp_ck),
        )
        os.replace(tmp_ck, ckpt_path)

    # Full online evaluation alongside HO-Ungated, HO-Gated, and Table-3 B2-135
    t2 = time.time()
    r2a._write_hb(hb_path, tag, "eval_online", 0.0)
    eval_model = load_model(
        eval_cfg, device, no_trans=False,
        module_paths={"human_pose": eval_hp_ckpt, "velocity_contact": eval_vc_ckpt, "object_trans": eval_ot_ckpt},
        object_trans_arch="v2", velocity_contact_arch="v5",
    )
    eval_model.eval()

    ho_ck = torch.load(str(HO_ROOT / f"ckpts/{tag}_ho_b2_leaky.pt"), map_location=device, weights_only=False)
    ho_pos = b2.DecoupledPoseYHead().to(device).eval(); ho_pos.load_state_dict(ho_ck["pos_head"])
    ho_vel_un = b2.LeakyGatedVelHead(135, gamma=float(ho_ck["gamma"])).to(device).eval(); ho_vel_un.load_state_dict(ho_ck["vel_heads"]["ho_ungated"])
    ho_vel_gt = b2.LeakyGatedVelHead(135, gamma=float(ho_ck["gamma"])).to(device).eval(); ho_vel_gt.load_state_dict(ho_ck["vel_heads"]["ho_gated"])

    b2_ck = torch.load(str(b2.CKPT_DIR / f"{tag}_b2_leaky.pt"), map_location=device, weights_only=False)
    b2_pos = b2.DecoupledPoseYHead().to(device).eval(); b2_pos.load_state_dict(b2_ck["pos_head"])
    b2_vel = b2.LeakyGatedVelHead(135, gamma=float(b2_ck["gamma"])).to(device).eval(); b2_vel.load_state_dict(b2_ck["vel_heads"]["b2_full135"])

    b2.u_mod.setup_seed(42)
    hb_stop = threading.Event()
    def _hb_loop():
        while not hb_stop.wait(15.0):
            r2a._write_hb(hb_path, tag, "eval_online", 0.5)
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

    r2a._write_hb(hb_path, tag, "eval_metrics", 0.0)
    metrics, max_se2 = evaluate_all(
        eval_model, r2a_pos, r2a_vel, ho_pos, ho_vel_un, ho_vel_gt, b2_pos, b2_vel,
        pred_cache, sample_cache, device, hb_path=hb_path, tag=tag,
    )
    t_eval = time.time() - t2
    t_total = time.time() - t_start
    peak_resv = torch.cuda.max_memory_reserved() / (1024 ** 2)

    print(f"  [DONE {tag}] ext={t_extract:.1f}s tr={t_train:.1f}s ev={t_eval:.1f}s tot={t_total:.1f}s | peakResv={peak_resv:.0f}M | maxSE2={max_se2:.5f}cm", flush=True)
    for vn in ("stage1", "ho_ungated", "ho_gated", "b2_full135", "r2a_full135_ug"):
        m = metrics[vn]
        print(f"    {vn:<15} | Obj {m['obj']:6.2f} | HOI {m['hoi']:6.2f} | Pos {m['mpjpe']:5.2f} | Root {m['root']:6.2f} (XZ {m['root_xz']:6.2f}, Y {m['root_y']:5.2f})", flush=True)

    payload = {
        "kind": sp["kind"], "tag": tag, "label": sp["label"], "ds": ds, "ext_method": ext_m,
        "protocol": eval_protocol, "n_test": len(sample_cache),
        "target_wins": target_wins, "train_steps": train_steps,
        "params_per_variant": 566079, "ckpt_path": str(ckpt_path),
        "timing_sec": {"extract": round(t_extract, 1), "train": round(t_train, 1), "eval": round(t_eval, 1), "total": round(t_total, 1)},
        "vram_mb": {"peak_reserved": round(peak_resv, 1)},
        "max_se2_diff_cm": max_se2,
        "metrics": metrics,
    }
    tmp_r = res_path.with_suffix(".tmp.json")
    tmp_r.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_r, res_path)
    r2a._write_hb(hb_path, tag, "done", 1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--mem_frac", type=float, default=None)
    ap.add_argument("--extract_bs", type=int, default=192)
    ap.add_argument("--eval_online_bs", type=int, default=12)
    ap.add_argument("--online_chunk", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    if args.mem_frac is not None and 0.0 < args.mem_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, device=0)
    try:
        run_single_tag(args.tag, device, args.extract_bs, args.eval_online_bs, args.online_chunk, args.force)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
