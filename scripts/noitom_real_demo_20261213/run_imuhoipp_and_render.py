#!/usr/bin/env python3
"""Run latest IMU-HOI++ (v5ar + v2c_lg_static_biclose + SE(2) refine) on all 10 CVPR
Noitom real-world captures, compute GT-free physical/kinematic diagnostics, and render
3D shaded side-by-side keyframe filmstrips, timeline plots, and MP4 comparison videos.
"""
from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyrender
import torch
import trimesh
import yaml
import pytorch3d.transforms as t3d
from easydict import EasyDict as edict
from PIL import Image, ImageDraw, ImageFont

IMUHOI_ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
EGOIMU_ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/EgoIMU")
REBUTTAL_ROOT = Path("/mnt/d/a_WORK/Projects/PhD/paper_work/IMUHOI-CVPR/Rebuttal")
OUT_ROOT = IMUHOI_ROOT / "outputs/IMUHOI++/noitom_real_demo_20261213"

os.chdir(IMUHOI_ROOT)
sys.path.insert(0, str(IMUHOI_ROOT))

from configs import _REDUCED_POSE_NAMES, _SENSOR_ROT_INDICES
from eval_IMUHOI import _build_published_object_trans
from human_body_prior.body_model.body_model import BodyModel
from model.rnn.imuhoi_model import load_model
from utils.human_pose import clamp_num_betas, select_hand_anchor_positions, select_wrist_positions

CAPTURES = {
    "shoe004": {
        "path": EGOIMU_ROOT / "noitom/7IMU/shoe004.pt",
        "group": "7IMU (CVPR Rebuttal Fig 1)",
        "object": "shoe",
        "mesh": REBUTTAL_ROOT / "shoe_transformed.obj",
        "mesh_mode": "direct",
        "rebuttal_photos": [REBUTTAL_ROOT / f"shoe-r-{i}.png" for i in range(1, 7)],
        "render_filmstrip": True,
        "render_video": True,
    },
    "bottol004": {
        "path": EGOIMU_ROOT / "noitom/7IMU/bottol004.pt",
        "group": "7IMU (CVPR Rebuttal Fig 1)",
        "object": "bottle",
        "mesh": REBUTTAL_ROOT / "bottle_transformed.obj",
        "mesh_mode": "direct",
        "rebuttal_photos": [REBUTTAL_ROOT / f"bottol-r-{i}.png" for i in range(1, 4)],
        "render_filmstrip": True,
        "render_video": True,
    },
    "bottol006": {
        "path": EGOIMU_ROOT / "noitom/7IMU/bottol006.pt",
        "group": "7IMU (CVPR Rebuttal)",
        "object": "bottle",
        "mesh": REBUTTAL_ROOT / "bottle_transformed.obj",
        "mesh_mode": "direct",
        "rebuttal_photos": [],
        "render_filmstrip": True,
        "render_video": False,
    },
    "wine002": {
        "path": EGOIMU_ROOT / "noitom/7IMU/wine002.pt",
        "group": "7IMU (CVPR Rebuttal)",
        "object": "wine_bottle",
        "mesh": REBUTTAL_ROOT / "Wine.obj",
        "mesh_mode": "center_height_0.30",
        "rebuttal_photos": [],
        "render_filmstrip": True,
        "render_video": True,
    },
    "7imu_demo": {
        "path": EGOIMU_ROOT / "noitom/7IMU/demo_data_dict.pt",
        "group": "7IMU (CVPR Rebuttal)",
        "object": "wine_bottle",
        "mesh": REBUTTAL_ROOT / "Wine.obj",
        "mesh_mode": "center_height_0.30",
        "rebuttal_photos": [],
        "render_filmstrip": False,
        "render_video": False,
    },
    "0740": {
        "path": EGOIMU_ROOT / "noitom/0740.pt",
        "group": "6IMU+STAG (CVPR Submission)",
        "object": "box",
        "mesh": None,
        "mesh_mode": "box_30x20x15",
        "rebuttal_photos": [],
        "render_filmstrip": True,
        "render_video": True,
    },
    "take005": {
        "path": EGOIMU_ROOT / "noitom/6IMU/take005.pt",
        "group": "6IMU+Obj (Jan 2026)",
        "object": "box",
        "mesh": None,
        "mesh_mode": "box_30x20x15",
        "rebuttal_photos": [],
        "render_filmstrip": True,
        "render_video": False,
    },
    "take006": {
        "path": EGOIMU_ROOT / "noitom/6IMU/take006.pt",
        "group": "6IMU+STAG (CVPR Submission)",
        "object": "box",
        "mesh": None,
        "mesh_mode": "box_30x20x15",
        "rebuttal_photos": [],
        "render_filmstrip": False,
        "render_video": False,
    },
    "take007": {
        "path": EGOIMU_ROOT / "noitom/6IMU/take007.pt",
        "group": "6IMU+Obj (Jan 2026)",
        "object": "box",
        "mesh": None,
        "mesh_mode": "box_30x20x15",
        "rebuttal_photos": [],
        "render_filmstrip": False,
        "render_video": False,
    },
    "1204_1": {
        "path": EGOIMU_ROOT / "noitom/6IMU/1204_1.pt",
        "group": "6IMU+Obj (Long 44s)",
        "object": "box",
        "mesh": None,
        "mesh_mode": "box_30x20x15",
        "rebuttal_photos": [],
        "render_filmstrip": True,
        "render_video": True,
    },
}

MODELS = {
    "imuhoipp_omomo_noitom_online": {
        "label": "IMU-HOI++ OMOMO (Noitom-SE2, Online)",
        "short": "++ OMOMO (Noitom, Online)",
        "mode": "online",
        "body_model_path": "datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz",
        "body_model_type": "smplx",
        "hp": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt",
        "vc": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/object_trans_v2_11110906_omomo_ot_v2c_lg_static_biclose_combo_omomo_v2c_lg_static_biclose_s42/final_velocity_contact.pt",
        "ot": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/se2_refine_noitom_20261211/main/omomo/final_object_trans.pt",
    },
    "imuhoipp_omomo_noitom_offline": {
        "label": "IMU-HOI++ OMOMO (Noitom-SE2, Offline)",
        "short": "++ OMOMO (Noitom, Offline)",
        "mode": "offline",
        "body_model_path": "datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz",
        "body_model_type": "smplx",
        "hp": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt",
        "vc": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/object_trans_v2_11110906_omomo_ot_v2c_lg_static_biclose_combo_omomo_v2c_lg_static_biclose_s42/final_velocity_contact.pt",
        "ot": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/se2_refine_noitom_20261211/main/omomo/final_object_trans.pt",
    },
    "imuhoipp_omomo_cvpr_online": {
        "label": "IMU-HOI++ OMOMO (CVPR-Gauss-SE2, Online)",
        "short": "++ OMOMO (CVPR-σ0.1, Online)",
        "mode": "online",
        "body_model_path": "datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz",
        "body_model_type": "smplx",
        "hp": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/cvpr_bridge_se2_20261213/runs/omomo/hp/final.pt",
        "vc": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/cvpr_bridge_se2_20261213/runs/omomo/joint/final_velocity_contact.pt",
        "ot": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/cvpr_bridge_se2_20261213/runs/omomo/joint/final_object_trans.pt",
    },
    "imuhoipp_behave_noitom_online": {
        "label": "IMU-HOI++ BEHAVE (Noitom-SE2, Online)",
        "short": "++ BEHAVE (Noitom, Online)",
        "mode": "online",
        "body_model_path": "datasets/smpl_models/smplh/neutral/model.npz",
        "body_model_type": "smplh",
        "hp": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/behave_full_trust_20260911/hp/human_pose_09111505_behave_hp_20260911/best.pt",
        "vc": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/behave/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/object_trans_v2_11112220_behave_ot_v2c_lg_static_biclose_combo_behave_v2c_lg_static_biclose_s42/final_velocity_contact.pt",
        "ot": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/se2_refine_noitom_20261211/main/behave/final_object_trans.pt",
    },
    "imuhoipp_pahoi_noitom_online": {
        "label": "IMU-HOI++ PAHOI (Noitom-SE2, Online)",
        "short": "++ PAHOI (Noitom, Online)",
        "mode": "online",
        "body_model_path": "datasets/smpl_models/smplh/neutral/model.npz",
        "body_model_type": "smplh",
        "hp": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/hp/human_pose_10100950_pahoi_hp_remaining3_20261010/best.pt",
        "vc": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/pahoi/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/object_trans_v2_11111824_pahoi_ot_v2c_lg_static_biclose_combo_pahoi_v2c_lg_static_biclose_s42/final_velocity_contact.pt",
        "ot": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/se2_refine_noitom_20261211/main/pahoi/final_object_trans.pt",
    },
}

ALL_MODEL_ORDER = [
    ("egoimu_cvpr_offline", "IMU-HOI CVPR (OMOMO, Offline)", "CVPR EgoIMU (Offline)"),
    ("egoimu_cvpr_online", "IMU-HOI CVPR (OMOMO, Online)", "CVPR EgoIMU (Online)"),
    ("imuhoipp_omomo_noitom_online", MODELS["imuhoipp_omomo_noitom_online"]["label"], MODELS["imuhoipp_omomo_noitom_online"]["short"]),
    ("imuhoipp_omomo_noitom_offline", MODELS["imuhoipp_omomo_noitom_offline"]["label"], MODELS["imuhoipp_omomo_noitom_offline"]["short"]),
    ("imuhoipp_omomo_cvpr_online", MODELS["imuhoipp_omomo_cvpr_online"]["label"], MODELS["imuhoipp_omomo_cvpr_online"]["short"]),
    ("imuhoipp_behave_noitom_online", MODELS["imuhoipp_behave_noitom_online"]["label"], MODELS["imuhoipp_behave_noitom_online"]["short"]),
    ("imuhoipp_pahoi_noitom_online", MODELS["imuhoipp_pahoi_noitom_online"]["label"], MODELS["imuhoipp_pahoi_noitom_online"]["short"]),
]


def build_imuhoipp_cfg(spec: dict, device: torch.device) -> edict:
    cfg = edict(yaml.safe_load((IMUHOI_ROOT / "configs/IMUHOI_train_rnn.yaml").read_text(encoding="utf-8")))
    cfg.device = str(device)
    cfg.gpus = [0]
    cfg.model_arch = "rnn"
    cfg.body_model_path = spec["body_model_path"]
    cfg.velocity_contact_arch = "v5"
    cfg.v4_boundary_bidirectional = True
    cfg.v4_boundary_use_joint_acc = True
    cfg.v4_boundary_smooth_window = 5
    cfg.v4_heading_normalize = True
    cfg.v4_anticipation_horizon = 15
    cfg.v5_heading_normalize_imu = False
    cfg.object_trans_arch = "v2"
    cfg.v2_fk_filter_alpha = 0.35
    cfg.v2_fk_filter_beta = 0.05
    cfg.object_trans_forearm_obj_rotation = True
    cfg.object_trans_bimanual_closure = True
    cfg.object_trans_biclose_fk_context = True
    cfg.object_trans_v2_fusion = "learned"
    cfg.object_trans_three_heads = True
    cfg.object_trans_gate_hidden_dim = 64
    cfg.object_trans_gate_num_layers = 1
    cfg.object_trans_state_feedback = True
    cfg.object_trans_static_candidate = True
    cfg.object_trans_static_gate = "imu"
    cfg.object_trans_lb_stats = True
    cfg.enable_ot_refine = True
    cfg.refine_coord_frame = "se2"
    cfg.human_pose_smoothing_half_width = 7
    cfg.human_pose_smoothing_polyorder = 2
    cfg.online_obj_vel_init_diff_frames = 3
    return cfg


def prepare_input_pp(path: Path, body_model_type: str, device: torch.device) -> dict:
    raw = torch.load(str(path), map_location=device, weights_only=False)
    data = {}
    for k, v in raw.items():
        if torch.is_tensor(v):
            t = v.to(device=device)
            if k == "human_imu" and t.dim() == 3:
                t = t.unsqueeze(0)
            if k == "obj_imu" and t.dim() == 2:
                t = t.unsqueeze(0)
            data[k] = t
        else:
            data[k] = v
    data["has_object"] = torch.ones(1, dtype=torch.bool, device=device)
    data["use_object_data"] = True
    data["body_model_type"] = body_model_type
    c = data.get("contact_init")
    if c is None:
        data["contact_init"] = torch.zeros(1, 3, device=device)
    elif c.shape[-1] > 3:
        data["contact_init"] = c[..., :3].contiguous()
    return data


def run_all_imuhoipp(device: torch.device) -> None:
    loaded_models = {}
    for tag, spec in MODELS.items():
        out_dir = OUT_ROOT / "preds" / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        model_key = (spec["hp"], spec["vc"], spec["ot"])
        if model_key not in loaded_models:
            cfg = build_imuhoipp_cfg(spec, device)
            model = load_model(
                cfg,
                device,
                no_trans=False,
                module_paths={
                    "human_pose": spec["hp"],
                    "velocity_contact": spec["vc"],
                    "object_trans": spec["ot"],
                },
                object_trans_arch="v2",
                velocity_contact_arch="v5",
            )
            model.eval()
            assert int(model.object_trans_module._ot_ablation_code.item()) == 210
            assert model.object_trans_module.refine_coord_frame == "se2"
            assert int(model.object_trans_module._refine_coord_frame_code.item()) == 2
            loaded_models[model_key] = (cfg, model)
        cfg, model = loaded_models[model_key]

        for name, cinfo in CAPTURES.items():
            t0 = time.monotonic()
            data_dict = prepare_input_pp(cinfo["path"], spec["body_model_type"], device)
            with torch.inference_mode():
                outputs = model.inference(
                    data_dict,
                    gt_targets=None,
                    use_object_data=True,
                    compute_fk=False,
                    refine_human=True,
                    inference_mode=spec["mode"],
                    online_window=60,
                    online_lookahead=10,
                )
            p_seq = outputs["p_pred"][0]
            root_trans = outputs["root_trans_pred"][0]
            T = int(p_seq.shape[0])
            stage1_root = outputs.get("stage1_root_trans_pred")
            stage1_root = stage1_root[0, :T] if isinstance(stage1_root, torch.Tensor) else root_trans

            human_imu = data_dict["human_imu"][0, :T]
            obj_imu = data_dict["obj_imu"][0, :T]
            hm = model.human_pose_module
            ori_6d = hm.fk_orientation_6d(data_dict["human_imu"])[0, :T]
            ori_mat = t3d.rotation_6d_to_matrix(ori_6d.reshape(-1, 6)).reshape(T, human_imu.shape[1], 3, 3)
            full_glb = hm._reduced_glb_6d_to_full_glb_mat(
                p_seq.view(T, len(_REDUCED_POSE_NAMES), 6),
                ori_mat[:, : len(_SENSOR_ROT_INDICES)],
            )
            local_rot = hm._global2local(full_glb, hm._chain_parents())
            pose_aa = t3d.matrix_to_axis_angle(local_rot.reshape(-1, 3, 3)).reshape(T, 24, 3)
            root_orient = pose_aa[:, 0, :]
            pose_body = pose_aa[:, 1:22, :].reshape(T, 63)

            joints24 = outputs["pred_joints_global"][0, :T]
            wrists = select_wrist_positions(joints24)
            palms = select_hand_anchor_positions(joints24)
            stage1_palms = outputs.get("stage1_pred_palm_glb_pos")
            stage1_palms = stage1_palms[0, :T] if isinstance(stage1_palms, torch.Tensor) else palms

            raw_obj = outputs["pred_obj_trans"][0, :T]

            def _t(key):
                v = outputs.get(key)
                return v[0, :T] if isinstance(v, torch.Tensor) and v.dim() >= 2 else None

            pub_obj = _build_published_object_trans(
                raw_obj,
                stage1_palms,
                palms,
                _t("pred_lhand_obj_trans"),
                _t("pred_rhand_obj_trans"),
                _t("pred_imu_obj_trans"),
                _t("pred_static_obj_trans"),
                _t("gating_weights"),
            )

            obj_rot_mat = t3d.rotation_6d_to_matrix(obj_imu[:, 3:9].reshape(-1, 6)).reshape(T, 3, 3)
            r0_inv = obj_rot_mat[0].transpose(0, 1)
            obj_rot_rel = torch.matmul(r0_inv.unsqueeze(0), obj_rot_mat)

            payload = {
                "T": T,
                "model_tag": tag,
                "capture": name,
                "body_model_type": spec["body_model_type"],
                "elapsed_s": round(time.monotonic() - t0, 3),
                "root_orient": root_orient.detach().cpu().float(),
                "pose_body": pose_body.detach().cpu().float(),
                "root_trans": root_trans.detach().cpu().float(),
                "stage1_root_trans": stage1_root.detach().cpu().float(),
                "joints24": joints24.detach().cpu().float(),
                "wrists": wrists.detach().cpu().float(),
                "palms": palms.detach().cpu().float(),
                "obj_trans": pub_obj.detach().cpu().float(),
                "obj_trans_raw": raw_obj.detach().cpu().float(),
                "obj_rot_rel": obj_rot_rel.detach().cpu().float(),
                "obj_imu": obj_imu.detach().cpu().float(),
                "contact_prob": outputs["pred_hand_contact_prob"][0, :T].detach().cpu().float(),
                "gating_weights": _t("gating_weights").detach().cpu().float() if _t("gating_weights") is not None else None,
                "obj_vel": _t("pred_obj_vel").detach().cpu().float() if _t("pred_obj_vel") is not None else None,
            }
            torch.save(payload, out_dir / f"{name}.pt")
            print(
                f"[{tag:30s}] {name:10s} T={T:4d} ({payload['elapsed_s']:.2f}s) "
                f"cL={float((payload['contact_prob'][:,0]>0.5).float().mean()):.2f} "
                f"cR={float((payload['contact_prob'][:,1]>0.5).float().mean()):.2f} "
                f"objY=[{float(payload['obj_trans'][:,1].min()):.2f},{float(payload['obj_trans'][:,1].max()):.2f}]",
                flush=True,
            )


def compute_diagnostics() -> Tuple[List[dict], dict]:
    rows = []
    by_cap_model: Dict[str, Dict[str, dict]] = {}
    fps = 30.0
    for cap in CAPTURES:
        by_cap_model[cap] = {}
        # Align to common published length across online & offline models for fair stats
        min_T = min(
            int(torch.load(str(OUT_ROOT / "preds" / tag / f"{cap}.pt"), map_location="cpu", weights_only=False)["T"])
            for tag, _, _ in ALL_MODEL_ORDER
        )
        for tag, label, short in ALL_MODEL_ORDER:
            p = torch.load(str(OUT_ROOT / "preds" / tag / f"{cap}.pt"), map_location="cpu", weights_only=False)
            T = min_T
            j = p["joints24"][:T]  # [T, 24, 3]
            palms = p["palms"][:T]  # [T, 2, 3]
            obj = p["obj_trans"][:T]  # [T, 3]
            root = p["root_trans"][:T]  # [T, 3]
            s1_root = p["stage1_root_trans"][:T]
            cprob = p["contact_prob"][:T]  # [T, 3]
            gating = p["gating_weights"][:T] if p["gating_weights"] is not None else None

            cL = cprob[:, 0] > 0.5
            cR = cprob[:, 1] > 0.5
            cObj = cprob[:, 2] > 0.5
            cAny = cL | cR
            cBi = cL & cR

            # Hand-to-object distance during predicted contact (active palm to obj center, cm)
            dL = torch.linalg.norm(obj - palms[:, 0], dim=-1) * 100.0
            dR = torch.linalg.norm(obj - palms[:, 1], dim=-1) * 100.0
            active_dists = []
            if cL.any():
                active_dists.append(dL[cL])
            if cR.any():
                active_dists.append(dR[cR])
            if active_dists:
                ad = torch.cat(active_dists)
                ho_dist_mean = float(ad.mean().item())
                ho_dist_p90 = float(torch.quantile(ad, 0.90).item())
                ho_dist_max = float(ad.max().item())
            else:
                ho_dist_mean = ho_dist_p90 = ho_dist_max = float("nan")

            # Contact-segment object-to-hand distance drift (std of ||obj - palm|| within continuous contact)
            ho_dist_stds = []
            for mask, dist in ((cL, dL), (cR, dR)):
                if int(mask.sum().item()) >= 10:
                    ho_dist_stds.append(float(dist[mask].std().item()))
            ho_dist_std = float(np.mean(ho_dist_stds)) if ho_dist_stds else float("nan")

            # Static / non-contact object drift speed (cm/s)
            obj_speed = torch.linalg.norm(obj[1:] - obj[:-1], dim=-1) * fps * 100.0
            static_mask = (~cAny[:-1]) & (~cObj[:-1])
            static_speed = float(obj_speed[static_mask].mean().item()) if static_mask.any() else float("nan")
            nocontact_mask = ~cAny[:-1]
            nocontact_speed = float(obj_speed[nocontact_mask].mean().item()) if nocontact_mask.any() else float("nan")

            # Jitter (mm / frame^2)
            hum_jit = float(torch.linalg.norm(j[2:] - 2 * j[1:-1] + j[:-2], dim=-1).mean().item() * 1000.0)
            obj_jit = float(torch.linalg.norm(obj[2:] - 2 * obj[1:-1] + obj[:-2], dim=-1).mean().item() * 1000.0)

            # Floor / height sanity
            feet_y = j[:, [7, 8, 10, 11], 1]
            min_foot_y_cm = float(feet_y.min().item() * 100.0)
            obj_y_min_cm = float(obj[:, 1].min().item() * 100.0)
            obj_y_max_cm = float(obj[:, 1].max().item() * 100.0)
            obj_y_end_delta_cm = float((obj[-1, 1] - obj[0, 1]).item() * 100.0)
            obj_disp_max_cm = float(torch.linalg.norm(obj - obj[0:1], dim=-1).max().item() * 100.0)
            root_disp_max_cm = float(torch.linalg.norm(root - root[0:1], dim=-1).max().item() * 100.0)
            root_y_range_cm = float((root[:, 1].max() - root[:, 1].min()).item() * 100.0)
            refine_root_delta_cm = float(torch.linalg.norm(root - s1_root, dim=-1).mean().item() * 100.0)

            flips_L = int((cL[1:] != cL[:-1]).sum().item())
            flips_R = int((cR[1:] != cR[:-1]).sum().item())

            g_means = [float(gating[:, i].mean().item()) for i in range(gating.shape[1])] if gating is not None else []
            row = {
                "capture": cap,
                "group": CAPTURES[cap]["group"],
                "object": CAPTURES[cap]["object"],
                "frames": T,
                "model": tag,
                "model_label": label,
                "cL_pct": round(float(cL.float().mean().item() * 100.0), 1),
                "cR_pct": round(float(cR.float().mean().item() * 100.0), 1),
                "cAny_pct": round(float(cAny.float().mean().item() * 100.0), 1),
                "cBi_pct": round(float(cBi.float().mean().item() * 100.0), 1),
                "cObj_pct": round(float(cObj.float().mean().item() * 100.0), 1),
                "flips_LR": flips_L + flips_R,
                "ho_dist_mean_cm": round(ho_dist_mean, 2) if math.isfinite(ho_dist_mean) else None,
                "ho_dist_p90_cm": round(ho_dist_p90, 2) if math.isfinite(ho_dist_p90) else None,
                "ho_dist_max_cm": round(ho_dist_max, 2) if math.isfinite(ho_dist_max) else None,
                "ho_dist_std_cm": round(ho_dist_std, 2) if math.isfinite(ho_dist_std) else None,
                "static_speed_cms": round(static_speed, 2) if math.isfinite(static_speed) else None,
                "nocontact_speed_cms": round(nocontact_speed, 2) if math.isfinite(nocontact_speed) else None,
                "hum_jit": round(hum_jit, 2),
                "obj_jit": round(obj_jit, 2),
                "min_foot_y_cm": round(min_foot_y_cm, 1),
                "obj_y_min_cm": round(obj_y_min_cm, 1),
                "obj_y_max_cm": round(obj_y_max_cm, 1),
                "obj_y_end_delta_cm": round(obj_y_end_delta_cm, 1),
                "obj_disp_max_cm": round(obj_disp_max_cm, 1),
                "root_disp_max_cm": round(root_disp_max_cm, 1),
                "root_y_range_cm": round(root_y_range_cm, 1),
                "refine_root_cm": round(refine_root_delta_cm, 2),
                "gate_w": [round(x, 3) for x in g_means],
            }
            rows.append(row)
            by_cap_model[cap][tag] = row
    return rows, by_cap_model


def load_obj_mesh(cinfo: dict) -> Tuple[np.ndarray, np.ndarray]:
    mode = cinfo["mesh_mode"]
    if mode == "direct" and cinfo["mesh"] and cinfo["mesh"].is_file():
        m = trimesh.load(str(cinfo["mesh"]), force="mesh")
        if isinstance(m, trimesh.Scene):
            m = m.dump(concatenate=True)
        return np.asarray(m.vertices, dtype=np.float32), np.asarray(m.faces, dtype=np.int32)
    if mode == "center_height_0.30" and cinfo["mesh"] and cinfo["mesh"].is_file():
        m = trimesh.load(str(cinfo["mesh"]), force="mesh")
        if isinstance(m, trimesh.Scene):
            m = m.dump(concatenate=True)
        v = np.asarray(m.vertices, dtype=np.float32)
        bmin, bmax = v.min(axis=0), v.max(axis=0)
        ext = bmax - bmin
        scale = 0.30 / max(float(ext[1]), 1e-6)
        v = (v - (bmin + bmax) * 0.5) * scale
        # Place top near y=0 (sensor on top/cap)
        v[:, 1] -= float(v[:, 1].max())
        return v.astype(np.float32), np.asarray(m.faces, dtype=np.int32)
    # Default EgoIMU demo box: 0.30 x 0.20 x 0.15 m, top at y=0, bottom at -0.15
    box = trimesh.creation.box(extents=[0.30, 0.15, 0.20])
    v = np.asarray(box.vertices, dtype=np.float32)
    v[:, 1] -= 0.075
    return v, np.asarray(box.faces, dtype=np.int32)


def make_floor_mesh(cx: float, cz: float, y: float = 0.0, size: float = 6.0) -> pyrender.Mesh:
    half = size / 2.0
    v = np.array(
        [
            [cx - half, y, cz - half],
            [cx + half, y, cz - half],
            [cx + half, y, cz + half],
            [cx - half, y, cz + half],
        ],
        dtype=np.float32,
    )
    f = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
    tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
    mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.52, 0.58, 0.68, 1.0],
        metallicFactor=0.0,
        roughnessFactor=0.95,
    )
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


class BodyModelCache:
    def __init__(self, device: torch.device):
        self.device = device
        self.cache = {}

    def get(self, bm_type: str):
        if bm_type not in self.cache:
            if bm_type == "smplx":
                path = str(IMUHOI_ROOT / "datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz")
            elif bm_type == "smplh_male":
                path = str(EGOIMU_ROOT / "datasets/smpl_models/smplh/male/model.npz")
            else:
                path = str(IMUHOI_ROOT / "datasets/smpl_models/smplh/neutral/model.npz")
            bm = BodyModel(bm_fname=path, num_betas=clamp_num_betas(path, 16)).to(self.device).eval()
            faces = bm.f.detach().cpu().numpy() if torch.is_tensor(bm.f) else np.asarray(bm.f, dtype=np.int32)
            self.cache[bm_type] = (bm, faces)
        return self.cache[bm_type]

    def verts_at(self, payload: dict, frame_indices: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        bm, faces = self.get(payload["body_model_type"])
        idx = torch.tensor(frame_indices, dtype=torch.long)
        pb = payload["pose_body"][idx].to(self.device)
        ro = payload["root_orient"][idx].to(self.device)
        tr = payload["root_trans"][idx].to(self.device)
        out_verts = []
        with torch.no_grad():
            for s in range(0, len(frame_indices), 128):
                smpl_out = bm(pose_body=pb[s : s + 128], root_orient=ro[s : s + 128], trans=tr[s : s + 128])
                out_verts.append(smpl_out.v.detach().cpu().numpy())
        return np.concatenate(out_verts, axis=0), faces


def render_frame_pyrender(
    renderer: pyrender.OffscreenRenderer,
    human_v: np.ndarray,
    human_f: np.ndarray,
    obj_v: np.ndarray,
    obj_f: np.ndarray,
    center: np.ndarray,
    floor_y: float,
    contact_lr: Tuple[bool, bool],
    cam_offset: np.ndarray,
) -> np.ndarray:
    scene = pyrender.Scene(bg_color=[0.62, 0.63, 0.65, 1.0], ambient_light=[0.35, 0.35, 0.35])
    # Human mesh (warm peach matching CVPR Fig 1)
    hm_tm = trimesh.Trimesh(vertices=human_v, faces=human_f, process=False)
    hm_mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.88, 0.65, 0.39, 1.0],
        metallicFactor=0.05,
        roughnessFactor=0.65,
    )
    scene.add(pyrender.Mesh.from_trimesh(hm_tm, material=hm_mat, smooth=True))

    # Object mesh (vivid purple during contact, teal-blue when released)
    obj_color = [0.64, 0.35, 0.85, 1.0] if (contact_lr[0] or contact_lr[1]) else [0.22, 0.58, 0.82, 1.0]
    om_tm = trimesh.Trimesh(vertices=obj_v, faces=obj_f, process=False)
    om_mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=obj_color,
        metallicFactor=0.1,
        roughnessFactor=0.5,
    )
    scene.add(pyrender.Mesh.from_trimesh(om_tm, material=om_mat, smooth=True))

    # Floor plane at min foot level
    scene.add(make_floor_mesh(float(center[0]), float(center[2]), y=floor_y, size=8.0))

    # Key + fill lights
    key_light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.6)
    fill_light = pyrender.DirectionalLight(color=[0.85, 0.90, 1.0], intensity=1.2)
    scene.add(key_light, pose=look_at(center + np.array([2.5, 4.0, 2.5]), center))
    scene.add(fill_light, pose=look_at(center + np.array([-3.0, 2.5, -1.5]), center))

    cam = pyrender.PerspectiveCamera(yfov=np.pi / 4.2)
    eye = center + cam_offset
    scene.add(cam, pose=look_at(eye, center))
    color, _ = renderer.render(scene)
    return color


def pick_action_keyframes(cap: str, n_frames: int = 6) -> List[int]:
    """Select keyframes covering start, contact/high-motion interaction peaks, and end."""
    p = torch.load(str(OUT_ROOT / "preds/imuhoipp_omomo_noitom_online" / f"{cap}.pt"), map_location="cpu", weights_only=False)
    T = int(p["T"])
    # Spread evenly from 5% to 92% of published sequence
    return [int(round(T * frac)) for frac in np.linspace(0.06, 0.92, n_frames)]


def render_filmstrips_and_videos(bm_cache: BodyModelCache) -> None:
    vis_dir = OUT_ROOT / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    compare_tags = [
        ("egoimu_cvpr_offline", "CVPR IMU-HOI (OMOMO, Offline)"),
        ("imuhoipp_omomo_noitom_online", "Latest IMU-HOI++ (OMOMO Noitom-SE2, Online)"),
        ("imuhoipp_omomo_cvpr_online", "Latest IMU-HOI++ (OMOMO CVPR-σ0.1-SE2, Online)"),
        ("imuhoipp_pahoi_noitom_online", "Latest IMU-HOI++ (PAHOI Noitom-SE2, Online)"),
    ]

    r_strip = pyrender.OffscreenRenderer(360, 360)
    try:
        for cap, cinfo in CAPTURES.items():
            if not cinfo["render_filmstrip"]:
                continue
            obj_base_v, obj_f = load_obj_mesh(cinfo)
            kframes = pick_action_keyframes(cap, n_frames=6)
            preds = {
                tag: torch.load(str(OUT_ROOT / "preds" / tag / f"{cap}.pt"), map_location="cpu", weights_only=False)
                for tag, _ in compare_tags
            }
            # Estimate consistent floor y from initial feet across models (feet at t=0)
            row_imgs = []
            for tag, title in compare_tags:
                p = preds[tag]
                T = int(p["T"])
                idxs = [min(k, T - 1) for k in kframes]
                hverts, hfaces = bm_cache.verts_at(p, idxs)
                # Consistent floor from initial standing feet
                floor_y = float(p["joints24"][: min(30, T), [7, 8, 10, 11], 1].median().item()) - 0.04
                tiles = []
                for i, t_idx in enumerate(idxs):
                    R_obj = p["obj_rot_rel"][t_idx].numpy()
                    t_obj = p["obj_trans"][t_idx].numpy()
                    ov = obj_base_v @ R_obj.T + t_obj[None, :]
                    root_pt = p["root_trans"][t_idx].numpy()
                    center = np.array([root_pt[0], floor_y + 0.90, root_pt[2]], dtype=np.float32)
                    cL = bool(p["contact_prob"][t_idx, 0].item() > 0.5)
                    cR = bool(p["contact_prob"][t_idx, 1].item() > 0.5)
                    img = render_frame_pyrender(
                        r_strip,
                        hverts[i],
                        hfaces,
                        ov,
                        obj_f,
                        center,
                        floor_y,
                        (cL, cR),
                        cam_offset=np.array([1.25, 0.85, 2.15], dtype=np.float32),
                    )
                    pil = Image.fromarray(img)
                    draw = ImageDraw.Draw(pil)
                    dL = float(torch.linalg.norm(p["obj_trans"][t_idx] - p["palms"][t_idx, 0]).item() * 100.0)
                    dR = float(torch.linalg.norm(p["obj_trans"][t_idx] - p["palms"][t_idx, 1]).item() * 100.0)
                    c_str = ("L" if cL else "-") + ("R" if cR else "-")
                    txt = f"t={t_idx} ({t_idx/30.0:.1f}s) c={c_str} dL={dL:.0f} dR={dR:.0f}cm"
                    draw.rectangle([4, 4, 356, 26], fill=(20, 20, 20))
                    draw.text((8, 8), txt, fill=(245, 245, 245))
                    tiles.append(np.asarray(pil))
                strip = np.concatenate(tiles, axis=1)
                # Add row banner
                banner = Image.new("RGB", (strip.shape[1], 32), (32, 36, 44))
                ImageDraw.Draw(banner).text((12, 8), f"{cap} | {title}", fill=(255, 255, 255))
                row_imgs.append(np.concatenate([np.asarray(banner), strip], axis=0))
            full_img = np.concatenate(row_imgs, axis=0)
            out_png = vis_dir / f"{cap}_filmstrip.png"
            Image.fromarray(full_img).save(out_png)
            print(f"[FILMSTRIP] Saved {out_png} ({full_img.shape[1]}x{full_img.shape[0]})", flush=True)
    finally:
        r_strip.delete()

    # Render side-by-side 30fps MP4 videos (EgoIMU Offline vs IMU-HOI++ OMOMO Noitom-SE2 Online vs PAHOI Online)
    video_tags = [
        ("egoimu_cvpr_offline", "CVPR IMU-HOI (OMOMO Offline)"),
        ("imuhoipp_omomo_noitom_online", "IMU-HOI++ OMOMO (Noitom-SE2 Online)"),
        ("imuhoipp_pahoi_noitom_online", "IMU-HOI++ PAHOI (Noitom-SE2 Online)"),
    ]
    r_vid = pyrender.OffscreenRenderer(420, 420)
    try:
        for cap, cinfo in CAPTURES.items():
            if not cinfo["render_video"]:
                continue
            obj_base_v, obj_f = load_obj_mesh(cinfo)
            preds = {
                tag: torch.load(str(OUT_ROOT / "preds" / tag / f"{cap}.pt"), map_location="cpu", weights_only=False)
                for tag, _ in video_tags
            }
            T = min(int(p["T"]) for p in preds.values())
            # Subsample by 2 for 15fps smooth fast video (or 30fps with step=1? step=2 is 15fps -> ~220-660 frames, super fast!)
            step = 2 if T > 600 else 1
            fps_out = 30 // step
            idxs = list(range(0, T, step))
            all_hverts = {}
            all_hfaces = {}
            all_floor = {}
            for tag, _ in video_tags:
                p = preds[tag]
                hv, hf = bm_cache.verts_at(p, idxs)
                all_hverts[tag] = hv
                all_hfaces[tag] = hf
                all_floor[tag] = float(p["joints24"][: min(30, T), [7, 8, 10, 11], 1].median().item()) - 0.04

            mp4_path = vis_dir / f"{cap}_compare.mp4"
            W_tot, H_tot = 420 * len(video_tags), 452
            proc = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{W_tot}x{H_tot}", "-pix_fmt", "rgb24", "-r", str(fps_out),
                    "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    "-loglevel", "error", str(mp4_path),
                ],
                stdin=subprocess.PIPE,
            )
            assert proc.stdin is not None
            for fi, t_idx in enumerate(idxs):
                panels = []
                for tag, title in video_tags:
                    p = preds[tag]
                    R_obj = p["obj_rot_rel"][t_idx].numpy()
                    t_obj = p["obj_trans"][t_idx].numpy()
                    ov = obj_base_v @ R_obj.T + t_obj[None, :]
                    root_pt = p["root_trans"][t_idx].numpy()
                    fy = all_floor[tag]
                    center = np.array([root_pt[0], fy + 0.90, root_pt[2]], dtype=np.float32)
                    cL = bool(p["contact_prob"][t_idx, 0].item() > 0.5)
                    cR = bool(p["contact_prob"][t_idx, 1].item() > 0.5)
                    img = render_frame_pyrender(
                        r_vid,
                        all_hverts[tag][fi],
                        all_hfaces[tag],
                        ov,
                        obj_f,
                        center,
                        fy,
                        (cL, cR),
                        cam_offset=np.array([1.25, 0.85, 2.15], dtype=np.float32),
                    )
                    header = Image.new("RGB", (420, 32), (28, 32, 40))
                    c_str = ("L" if cL else "-") + ("R" if cR else "-")
                    ImageDraw.Draw(header).text(
                        (8, 8), f"{title} | t={t_idx} c={c_str}", fill=(245, 245, 245)
                    )
                    panels.append(np.concatenate([np.asarray(header), img], axis=0))
                frame = np.concatenate(panels, axis=1)
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            rc = proc.wait()
            assert rc == 0, f"ffmpeg failed for {cap} rc={rc}"
            print(f"[VIDEO] Saved {mp4_path} ({len(idxs)} frames @ {fps_out}fps)", flush=True)
    finally:
        r_vid.delete()


def render_timelines() -> None:
    vis_dir = OUT_ROOT / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    tags = [
        ("egoimu_cvpr_offline", "CVPR EgoIMU (Off)", "#555555"),
        ("imuhoipp_omomo_noitom_online", "++ OMOMO Noitom-SE2 (On)", "#d62728"),
        ("imuhoipp_omomo_cvpr_online", "++ OMOMO CVPR-σ0.1 (On)", "#ff7f0e"),
        ("imuhoipp_pahoi_noitom_online", "++ PAHOI Noitom-SE2 (On)", "#1f77b4"),
    ]
    for cap in ("shoe004", "bottol004", "bottol006", "wine002", "0740", "take005", "1204_1"):
        preds = {
            tag: torch.load(str(OUT_ROOT / "preds" / tag / f"{cap}.pt"), map_location="cpu", weights_only=False)
            for tag, _, _ in tags
        }
        T = min(int(p["T"]) for p in preds.values())
        t = np.arange(T) / 30.0
        fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
        for tag, lbl, col in tags:
            p = preds[tag]
            obj = p["obj_trans"][:T].numpy()
            palms = p["palms"][:T].numpy()
            c = p["contact_prob"][:T].numpy()
            d_min = np.minimum(
                np.linalg.norm(obj - palms[:, 0], axis=-1),
                np.linalg.norm(obj - palms[:, 1], axis=-1),
            ) * 100.0
            axes[0].plot(t, obj[:, 1] * 100.0, label=lbl, color=col, lw=1.6)
            axes[1].plot(t, d_min, label=lbl, color=col, lw=1.4)
            axes[2].plot(t, np.maximum(c[:, 0], c[:, 1]), label=lbl, color=col, lw=1.3)
        # Panel 4: IMU-HOI++ OMOMO Noitom-SE2 gating weights
        p_main = preds["imuhoipp_omomo_noitom_online"]
        if p_main["gating_weights"] is not None:
            gw = p_main["gating_weights"][:T].numpy()
            for gi, glbl in enumerate(["w_L", "w_R", "w_IMU", "w_Static"][: gw.shape[1]]):
                axes[3].plot(t, gw[:, gi], label=glbl, lw=1.4)
        axes[0].set_ylabel("Obj Height Y (cm)")
        axes[0].set_title(f"Real Noitom Capture `{cap}` ({CAPTURES[cap]['group']} | {CAPTURES[cap]['object']})")
        axes[0].legend(loc="upper right", ncol=2, fontsize=8)
        axes[1].set_ylabel("Min Hand-Obj Dist (cm)")
        axes[2].set_ylabel("Max Hand Contact Prob")
        axes[2].axhline(0.5, color="k", ls="--", lw=0.8)
        axes[3].set_ylabel("OT Gate Weights\n(++ OMOMO Noitom)")
        axes[3].set_xlabel("Time (s)")
        axes[3].legend(loc="upper right", ncol=4, fontsize=8)
        for ax in axes:
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out_png = vis_dir / f"{cap}_timeline.png"
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        print(f"[TIMELINE] Saved {out_png}", flush=True)


def write_summary(rows: List[dict], by_cap_model: dict) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "metrics.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (OUT_ROOT / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Aggregate mean across 10 captures per model
    lines = [
        "# CVPR 真实 Noitom 采集 Demo：原版 IMU-HOI vs 最新 IMU-HOI++ (SE(2)) 综合评测与可视化报告",
        "",
        "## 1. 数据来源与模型对照",
        "- 数据目录：`../EgoIMU/noitom/`（10 条独立真实 Noitom 采集序列，涵盖 CVPR Rebuttal Fig 1 的 `shoe004`、`bottol004`、`bottol006`、`wine002`、`7imu_demo` 以及早期 6IMU+物体系 `0740`、`take005~007`、`1204_1`；注：`noitom/demo_data_dict.pt` 与 `7IMU/shoe004.pt` 逐元素完全一致）。",
        "- 评测说明：真实采集 Demo 无动捕物体 GT，因此采用 **无 GT 物理/运动学一致性指标** + **3D 网格渲染关键帧/视频目视核验**。",
        "",
        "## 2. 10 条真实 Noitom 序列均值汇总（按模型）",
        "",
        "| 模型 | 接触占比 L/R/Any (%) | 接触抖动 flips | 接触时掌物距 Mean/P90 (cm) | 接触期距标准差 (cm) | 静止时物体漂移 (cm/s) | Hum Jit | Obj Jit | 最低脚高 (cm) | Refine ΔRoot (cm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _mean(sub, k):
        vals = [r[k] for r in sub if r[k] is not None and math.isfinite(r[k])]
        return sum(vals) / len(vals) if vals else float("nan")

    for tag, label, _ in ALL_MODEL_ORDER:
        sub = [r for r in rows if r["model"] == tag]
        lines.append(
            f"| {label} | {_mean(sub,'cL_pct'):.1f}/{_mean(sub,'cR_pct'):.1f}/{_mean(sub,'cAny_pct'):.1f} | "
            f"{_mean(sub,'flips_LR'):.1f} | {_mean(sub,'ho_dist_mean_cm'):.1f}/{_mean(sub,'ho_dist_p90_cm'):.1f} | "
            f"{_mean(sub,'ho_dist_std_cm'):.2f} | {_mean(sub,'static_speed_cms'):.2f} | "
            f"{_mean(sub,'hum_jit'):.2f} | {_mean(sub,'obj_jit'):.2f} | "
            f"{_mean(sub,'min_foot_y_cm'):.1f} | {_mean(sub,'refine_root_cm'):.2f} |"
        )

    lines += [
        "",
        "## 3. 分序列核心对照（CVPR EgoIMU Offline vs IMU-HOI++ OMOMO Noitom-SE2 Online vs CVPR-σ0.1 Online vs PAHOI Online）",
        "",
        "| 序列 | 物体 | 帧数 | 模型 | 接触 L/R (%) | Flips | 接触掌物距 Mean/Max (cm) | 静止漂移 (cm/s) | Obj Y 范围 (cm) | Hum/Obj Jit |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    focus_tags = [
        "egoimu_cvpr_offline",
        "imuhoipp_omomo_noitom_online",
        "imuhoipp_omomo_cvpr_online",
        "imuhoipp_behave_noitom_online",
        "imuhoipp_pahoi_noitom_online",
    ]
    for cap in CAPTURES:
        for tag in focus_tags:
            r = by_cap_model[cap][tag]
            dm = "--" if r["ho_dist_mean_cm"] is None else f"{r['ho_dist_mean_cm']:.1f}/{r['ho_dist_max_cm']:.1f}"
            ss = "--" if r["static_speed_cms"] is None else f"{r['static_speed_cms']:.2f}"
            lines.append(
                f"| {cap} | {r['object']} | {r['frames']} | {tag} | {r['cL_pct']:.1f}/{r['cR_pct']:.1f} | "
                f"{r['flips_LR']} | {dm} | {ss} | [{r['obj_y_min_cm']:.0f}, {r['obj_y_max_cm']:.0f}] | "
                f"{r['hum_jit']:.2f}/{r['obj_jit']:.2f} |"
            )

    (OUT_ROOT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[REPORT] Saved {OUT_ROOT / 'report.md'}", flush=True)


def main():
    render_only = "--render-only" in sys.argv
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if not render_only:
        print("=== Step 1: Running IMU-HOI++ models on 10 Noitom captures ===", flush=True)
        run_all_imuhoipp(device)
    print("=== Step 2: Computing GT-free diagnostics ===", flush=True)
    rows, by_cap_model = compute_diagnostics()
    write_summary(rows, by_cap_model)
    print("=== Step 3: Rendering 3D filmstrips, timelines, and MP4 videos ===", flush=True)
    bm_cache = BodyModelCache(device)
    render_timelines()
    render_filmstrips_and_videos(bm_cache)
    print("ALL NOITOM REAL DEMO BENCHMARKS & VISUALS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
