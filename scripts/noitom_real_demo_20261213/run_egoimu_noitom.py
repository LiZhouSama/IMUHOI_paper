#!/usr/bin/env python3
"""Run original CVPR EgoIMU OMOMO checkpoint on all CVPR Noitom real-world captures.

Executed with ../EgoIMU as cwd/sys.path to avoid module name collisions with IMUHOI++.
Saves standardized prediction caches (pose_aa, root_orient, root_trans, joints_smpl24,
obj_trans, obj_rot_mat, contact_prob, gating_weights, hand_anchors) for side-by-side
quantitative diagnostics and 3D rendering against IMU-HOI++.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
import pytorch3d.transforms as t3d
from easydict import EasyDict as edict

EGOIMU_ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/EgoIMU")
IMUHOI_ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
OUT_ROOT = IMUHOI_ROOT / "outputs/IMUHOI++/noitom_real_demo_20261213"

os.chdir(EGOIMU_ROOT)
sys.path.insert(0, str(EGOIMU_ROOT))

from configs.global_config_IMUHOI import _REDUCED_POSE_NAMES, _SENSOR_ROT_INDICES
from human_body_prior.body_model.body_model import BodyModel
from models.IMUHOI_stage_net import TransPoseNet
from eval_online_IMUHOI import NativeOnline

CAPTURES = {
    "shoe004": EGOIMU_ROOT / "noitom/7IMU/shoe004.pt",
    "bottol004": EGOIMU_ROOT / "noitom/7IMU/bottol004.pt",
    "bottol006": EGOIMU_ROOT / "noitom/7IMU/bottol006.pt",
    "wine002": EGOIMU_ROOT / "noitom/7IMU/wine002.pt",
    "7imu_demo": EGOIMU_ROOT / "noitom/7IMU/demo_data_dict.pt",
    "0740": EGOIMU_ROOT / "noitom/0740.pt",
    "take005": EGOIMU_ROOT / "noitom/6IMU/take005.pt",
    "take006": EGOIMU_ROOT / "noitom/6IMU/take006.pt",
    "take007": EGOIMU_ROOT / "noitom/6IMU/take007.pt",
    "1204_1": EGOIMU_ROOT / "noitom/6IMU/1204_1.pt",
}


def load_egoimu_model(device: torch.device):
    cfg_path = EGOIMU_ROOT / "configs/IMUHOI_train.yaml"
    cfg = edict(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
    cfg.device = str(device)
    cfg.gpus = [0]
    cfg.body_model_path = "datasets/smpl_models/smplh/male/model.npz"
    model = TransPoseNet(
        cfg,
        pretrained_modules={
            "velocity_contact": str(EGOIMU_ROOT / "outputs/IMUHOI/omomo/modules/velocity_contact_best.pt"),
            "human_pose": str(EGOIMU_ROOT / "outputs/IMUHOI/omomo/modules/human_pose_best.pt"),
            "object_trans": str(EGOIMU_ROOT / "outputs/IMUHOI/omomo/modules/object_trans_best.pt"),
        },
    )
    joint_ckpt = EGOIMU_ROOT / "outputs/IMUHOI/omomo/stage_best_joint_training.pt"
    ckpt = torch.load(str(joint_ckpt), map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()
    smpl = BodyModel(bm_fname=str(EGOIMU_ROOT / "datasets/smpl_models/smplh/male/model.npz"), num_betas=16, model_type="smplh").to(device).eval()
    return cfg, model, smpl


def prepare_input(path: Path, device: torch.device) -> dict:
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
    # EgoIMU expects 6-dim contact_init = [c3, obj_vel_init3]
    c = data.get("contact_init")
    ov = data.get("obj_vel_init", torch.zeros(1, 3, device=device))
    if c is None:
        data["contact_init"] = torch.cat([torch.zeros(1, 3, device=device), ov], dim=-1)
    elif c.shape[-1] == 3:
        data["contact_init"] = torch.cat([c, ov], dim=-1)
    elif c.shape[-1] > 6:
        data["contact_init"] = c[..., :6]
    return data


def extract_standard_payload(model, smpl, data_dict: dict, outputs: dict, device: torch.device) -> dict:
    p_seq = outputs["p_pred"][0]  # [T, 60]
    root_trans = outputs["root_trans_pred"][0]  # [T, 3]
    T = int(p_seq.shape[0])
    human_imu = data_dict["human_imu"][0, :T]
    obj_imu = data_dict["obj_imu"][0, :T]

    reduced_pose = p_seq.view(T, len(_REDUCED_POSE_NAMES), 6)
    imu_rot_mat = t3d.rotation_6d_to_matrix(human_imu[:, :, -6:].reshape(-1, 6)).reshape(T, human_imu.shape[1], 3, 3)
    imu_subset = imu_rot_mat[:, : len(_SENSOR_ROT_INDICES)]
    hm = model.human_pose_module
    full_glb = hm._reduced_glb_6d_to_full_glb_mat(reduced_pose, imu_subset)
    local_rot = hm._global2local(full_glb, hm.smpl_parents.tolist())
    pose_aa = t3d.matrix_to_axis_angle(local_rot.reshape(-1, 3, 3)).reshape(T, 24, 3)
    root_orient = pose_aa[:, 0, :]
    pose_body = pose_aa[:, 1:22, :].reshape(T, 63)

    with torch.no_grad():
        smpl_out = smpl(pose_body=pose_body, root_orient=root_orient, trans=root_trans)
        jtr = smpl_out.Jtr  # [T, 52, 3]
    # Build SMPL-24 joints: 0..21 body + palms (SMPL-H middle1 MCP 25, 40)
    joints24 = torch.cat([jtr[:, :22], jtr[:, [25, 40]]], dim=1)  # [T, 24, 3]
    wrists = jtr[:, [20, 21]]  # [T, 2, 3]
    palms = jtr[:, [25, 40]]  # [T, 2, 3]

    obj_trans = outputs["pred_obj_trans"][0, :T]
    obj_rot_mat = t3d.rotation_6d_to_matrix(obj_imu[:, 3:9].reshape(-1, 6)).reshape(T, 3, 3)
    r0_inv = obj_rot_mat[0].transpose(0, 1)
    obj_rot_rel = torch.matmul(r0_inv.unsqueeze(0), obj_rot_mat)

    contact_prob = outputs["pred_hand_contact_prob"][0, :T]
    gating = outputs.get("gating_weights")
    gating = gating[0, :T] if isinstance(gating, torch.Tensor) else None
    obj_vel = outputs.get("pred_obj_vel")
    obj_vel = obj_vel[0, :T] if isinstance(obj_vel, torch.Tensor) else None

    return {
        "T": T,
        "body_model_type": "smplh_male",
        "root_orient": root_orient.detach().cpu().float(),
        "pose_body": pose_body.detach().cpu().float(),
        "root_trans": root_trans.detach().cpu().float(),
        "stage1_root_trans": root_trans.detach().cpu().float(),
        "joints24": joints24.detach().cpu().float(),
        "wrists": wrists.detach().cpu().float(),
        "palms": palms.detach().cpu().float(),
        "obj_trans": obj_trans.detach().cpu().float(),
        "obj_trans_raw": obj_trans.detach().cpu().float(),
        "obj_rot_rel": obj_rot_rel.detach().cpu().float(),
        "obj_imu": obj_imu.detach().cpu().float(),
        "contact_prob": contact_prob.detach().cpu().float(),
        "gating_weights": gating.detach().cpu().float() if gating is not None else None,
        "obj_vel": obj_vel.detach().cpu().float() if obj_vel is not None else None,
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg, model, smpl = load_egoimu_model(device)
    online_runner = NativeOnline(model)
    for mode in ("offline", "online"):
        out_dir = OUT_ROOT / "preds" / f"egoimu_cvpr_{mode}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, pt_path in CAPTURES.items():
            t0 = time.monotonic()
            data_dict = prepare_input(pt_path, device)
            with torch.inference_mode():
                if mode == "offline":
                    outputs = model(data_dict, use_object_data=True, compute_fk=False)
                else:
                    outputs = online_runner.predict(data_dict, 60, 10, 16)
            payload = extract_standard_payload(model, smpl, data_dict, outputs, device)
            payload["model_tag"] = f"egoimu_cvpr_{mode}"
            payload["capture"] = name
            payload["elapsed_s"] = round(time.monotonic() - t0, 3)
            torch.save(payload, out_dir / f"{name}.pt")
            print(
                f"[EgoIMU {mode:7s}] {name:10s} T={payload['T']:4d} ({payload['elapsed_s']:.2f}s) "
                f"cL={float((payload['contact_prob'][:,0]>0.5).float().mean()):.2f} "
                f"cR={float((payload['contact_prob'][:,1]>0.5).float().mean()):.2f} "
                f"objY=[{float(payload['obj_trans'][:,1].min()):.2f},{float(payload['obj_trans'][:,1].max()):.2f}]",
                flush=True,
            )


if __name__ == "__main__":
    main()
