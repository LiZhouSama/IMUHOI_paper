#!/usr/bin/env python3
"""Run Unified 5-DS IMU-HOI (frozen HP) baseline on Plan A badminton sequences
(7 IMUs + t=0 initial state only) and render 3-panel 3-way comparison MP4 videos
(1620x648 @ 30fps) and keyframe comparison PNGs against GT and Plan A IMU-HOI++.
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
            sys.modules.setdefault("numpy._core" + _mod_name[len("numpy.core") :], _mod_obj)

import pyrender
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont
from pytorch3d.transforms import axis_angle_to_matrix, rotation_6d_to_matrix

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
for _p in (str(PROJECT_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from configs import (  # noqa: E402
    FRAME_RATE,
    _REDUCED_POSE_NAMES,
    _SENSOR_ROT_INDICES,
    load_config,
)
from human_body_prior.body_model.body_model import BodyModel  # noqa: E402
from model.rnn.imuhoi_model import load_model  # noqa: E402
from run_eval_and_render import (  # noqa: E402
    COLOR_GT_HUMAN,
    COLOR_GT_RACKET,
    COLOR_PRED_HUMAN,
    COLOR_PRED_RACKET,
    ORIGIN_Z_OFFSETS,
    SMPLH_NEUTRAL_PATH,
    UNIFIED_ROOT,
    _load_font,
    _smooth_camera_centers,
    _smplh_verts_chunked,
    build_inference_data_dict,
    compute_sequence_metrics,
    detect_floor_y,
    load_display_racket_mesh,
    look_at,
    make_checker_floor,
    make_rigid_pose,
    select_keyframes,
)
from utils.human_pose import clamp_num_betas  # noqa: E402
from utils.rotation_conversions import (  # noqa: E402
    matrix_to_axis_angle as canonical_matrix_to_axis_angle,
)

# --- Official Unified 5-DS IMU-HOI (frozen HP, Noitom noise) ---
IMUHOI_UNIFIED_DIR = UNIFIED_ROOT / "unified/noitom"
IMUHOI_CFG = (
    IMUHOI_UNIFIED_DIR
    / "ot_imuhoi3b/object_trans_IMUHOI_vc_IMUHOI_12042339_unified_noitom_ot_imuhoi3b/config.yaml"
)
IMUHOI_HP_CKPT = IMUHOI_UNIFIED_DIR / "hp/human_pose_12041850_unified_noitom_hp/best.pt"
IMUHOI_VC_CKPT = (
    IMUHOI_UNIFIED_DIR
    / "vc_imuhoi/velocity_contact_IMUHOI_12042242_unified_noitom_vc_imuhoi/best.pt"
)
IMUHOI_OT_CKPT = (
    IMUHOI_UNIFIED_DIR
    / "ot_imuhoi3b/object_trans_IMUHOI_vc_IMUHOI_12042339_unified_noitom_ot_imuhoi3b/best.pt"
)

DEFAULT_PLAN_A_DIR = PROJECT_ROOT / "outputs/badminton_eval_20261217/plan_a"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs/badminton_eval_20261217/plan_a_vs_imuhoi"

# Distinct high-contrast color palette (RGBA float32)
COLOR_IMUHOI_HUMAN = (0.62, 0.28, 0.88, 1.0)    # translucent violet/magenta human
COLOR_IMUHOI_RACKET = (0.68, 0.10, 0.94, 1.0)   # crisp vivid purple/magenta racket


def load_unified_imuhoi_frozen_hp_model(device: torch.device) -> Tuple[Any, Any]:
    """Load official Unified 5-DS IMU-HOI (frozen HP) baseline (Noitom noise)."""
    for path in (IMUHOI_CFG, IMUHOI_HP_CKPT, IMUHOI_VC_CKPT, IMUHOI_OT_CKPT):
        if not path.is_file():
            raise FileNotFoundError(f"Required IMU-HOI checkpoint/config missing: {path}")

    cfg = load_config(str(IMUHOI_CFG))
    cfg.device = str(device)
    cfg.gpus = [device.index if device.index is not None else 0] if device.type == "cuda" else []
    cfg.body_model_path = str(SMPLH_NEUTRAL_PATH)
    if isinstance(cfg.get("body_model_paths"), dict):
        cfg.body_model_paths["smplh"] = str(SMPLH_NEUTRAL_PATH)
    cfg.enable_ot_refine = False
    cfg.velocity_contact_arch = "imuhoi"
    cfg.object_trans_arch = "imuhoi"

    model = load_model(
        cfg,
        device,
        no_trans=False,
        module_paths={
            "human_pose": str(IMUHOI_HP_CKPT),
            "velocity_contact": str(IMUHOI_VC_CKPT),
            "object_trans": str(IMUHOI_OT_CKPT),
        },
        object_trans_arch="imuhoi",
        velocity_contact_arch="imuhoi",
    )
    assert model.velocity_contact_arch == "imuhoi", f"Unexpected VC arch: {model.velocity_contact_arch}"
    assert model.object_trans_arch == "imuhoi", f"Unexpected OT arch: {model.object_trans_arch}"
    model.eval()
    return model, cfg


@torch.inference_mode()
def run_imuhoi_inference(
    model,
    data_dict: Dict[str, Any],
    origin: str = "palm",
    online_window: int = 60,
    online_lookahead: int = 10,
    online_chunk: int = 16,
) -> Dict[str, Any]:
    """Run online Unified 5-DS IMU-HOI (frozen HP) inference (zero t>0 GT leakage)."""
    t0 = time.monotonic()
    outputs = model.inference(
        data_dict,
        gt_targets=None,
        use_object_data=True,
        compute_fk=False,
        refine_human=False,
        inference_mode="online",
        online_window=online_window,
        online_lookahead=online_lookahead,
        online_chunk=online_chunk,
    )
    elapsed_s = time.monotonic() - t0

    p_pred = outputs["p_pred"][0]               # [T_pub, 60]
    root_trans = outputs["root_trans_pred"][0]  # [T_pub, 3]
    T_pub = int(p_pred.shape[0])

    pred_joints24 = outputs["pred_joints_global"][0, :T_pub]
    pred_palms = outputs["pred_palm_glb_pos"][0, :T_pub]

    # Reconstruct local SMPL-H axis-angle pose from p_pred + smoothed FK sensor orientations
    hm = model.human_pose_module
    ori_6d = hm.fk_orientation_6d(data_dict["human_imu"])[0, :T_pub]
    ori_mat = rotation_6d_to_matrix(ori_6d.reshape(-1, 6)).reshape(T_pub, 6, 3, 3)
    full_glb = hm._reduced_glb_6d_to_full_glb_mat(
        p_pred.reshape(T_pub, len(_REDUCED_POSE_NAMES), 6),
        ori_mat[:, : len(_SENSOR_ROT_INDICES)],
    )
    local_rot = hm._global2local(full_glb, hm._chain_parents())
    pose_aa = (
        canonical_matrix_to_axis_angle(local_rot.reshape(-1, 3, 3).double())
        .float()
        .reshape(T_pub, 24, 3)
    )
    pred_root_orient = pose_aa[:, 0, :]
    pred_pose_body = pose_aa[:, 1:22, :].reshape(T_pub, 63)

    # IMU-HOI (frozen HP) has no refinement, so published object translation == pred_obj_trans.
    pub_obj = outputs["pred_obj_trans"][0, :T_pub]
    obj_imu_pub = data_dict["obj_imu"][0, :T_pub]
    obj_rot = rotation_6d_to_matrix(obj_imu_pub[:, 3:9].reshape(-1, 6)).reshape(T_pub, 3, 3)
    z_off = ORIGIN_Z_OFFSETS[origin]
    z_vec = torch.tensor([0.0, 0.0, z_off], device=pub_obj.device, dtype=pub_obj.dtype)
    pred_handle = pub_obj - torch.einsum("tij,j->ti", obj_rot, z_vec)

    def _opt(key: str) -> Optional[torch.Tensor]:
        val = outputs.get(key)
        return val[0, :T_pub].detach().cpu().float() if isinstance(val, torch.Tensor) and val.dim() >= 2 else None

    return {
        "method": "imuhoi_frozenhp",
        "T_pub": T_pub,
        "origin": origin,
        "z_off": z_off,
        "elapsed_s": elapsed_s,
        "p_pred": p_pred.detach().cpu().float(),
        "root_trans": root_trans.detach().cpu().float(),
        "root_orient": pred_root_orient.detach().cpu().float(),
        "pose_body": pred_pose_body.detach().cpu().float(),
        "full_glb_rotmat": full_glb.detach().cpu().float(),
        "joints24": pred_joints24.detach().cpu().float(),
        "joints_local": outputs["pred_joints_local"][0, :T_pub].detach().cpu().float(),
        "palms": pred_palms.detach().cpu().float(),
        "obj_trans_pub": pub_obj.detach().cpu().float(),
        "obj_trans_raw": pub_obj.detach().cpu().float(),
        "pred_handle": pred_handle.detach().cpu().float(),
        "obj_rot": obj_rot.detach().cpu().float(),
        "contact_prob": outputs["pred_hand_contact_prob"][0, :T_pub].detach().cpu().float(),
        "gating_weights": _opt("gating_weights"),
        "obj_vel": _opt("pred_obj_vel"),
        "pred_rhand_lb": _opt("pred_rhand_lb"),
    }


def compute_3way_camera_params(
    gt_root_orient: torch.Tensor,
    gt_verts: np.ndarray,
    pp_verts: np.ndarray,
    ih_verts: np.ndarray,
    gt_ov_samp: np.ndarray,
    pp_ov_samp: np.ndarray,
    ih_ov_samp: np.ndarray,
    gt_trans: np.ndarray,
    pp_trans: np.ndarray,
    ih_handle: np.ndarray,
    floor_y: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute smooth tracking centers [T, 3] and fixed 3/4 view offset keeping all 3 rackets in frame."""
    R_root = axis_angle_to_matrix(gt_root_orient.float()).numpy()
    fwd = R_root[:, :, 2].mean(axis=0)
    fwd[1] = 0.0
    nrm = float(np.linalg.norm(fwd))
    fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64) if nrm < 1e-4 else (fwd / nrm)

    yaw = math.radians(28.0)
    c, s = math.cos(yaw), math.sin(yaw)
    front = np.array([c * fwd[0] + s * fwd[2], 0.0, -s * fwd[0] + c * fwd[2]], dtype=np.float64)
    front /= max(float(np.linalg.norm(front)), 1e-6)
    elev = math.radians(14.5)
    view_dir = front * math.cos(elev) + np.array([0.0, math.sin(elev), 0.0], dtype=np.float64)
    view_dir /= np.linalg.norm(view_dir)

    # Vertical span across GT, IMU-HOI++, and 95th-percentile bounded IMU-HOI racket
    ih_y_hi = float(np.quantile(ih_ov_samp[..., 1].max(axis=1), 0.95))
    ih_y_lo = float(np.quantile(ih_ov_samp[..., 1].min(axis=1), 0.05))
    y_max = float(
        max(
            gt_verts[..., 1].max(),
            pp_verts[..., 1].max(),
            ih_verts[..., 1].max(),
            gt_ov_samp[..., 1].max(),
            pp_ov_samp[..., 1].max(),
            min(ih_y_hi, 2.70),
            2.15,
        )
    )
    y_min = float(min(floor_y - 0.05, gt_verts[..., 1].min(), max(ih_y_lo, floor_y - 0.35)))
    target_y = 0.5 * (y_min + y_max) + 0.03

    # Horizontal spread including GT, IMU-HOI++, and IMU-HOI racket (p90 capped so humans stay clearly sized)
    raw_centers = 0.5 * (gt_trans + pp_trans)
    spread_pp_xz = np.linalg.norm((pp_trans - gt_trans)[:, [0, 2]], axis=-1)
    spread_ih_xz = np.linalg.norm((ih_handle - raw_centers)[:, [0, 2]], axis=-1)
    p95_pp = float(np.quantile(spread_pp_xz, 0.95))
    p90_ih = float(min(np.quantile(spread_ih_xz, 0.90), 1.65))

    half_v = max(0.55 * (y_max - y_min), 1.25)
    half_h = max(0.95 + 0.65 * p95_pp, 0.70 + 0.85 * p90_ih, 1.30)
    yfov = math.radians(38.0)
    dist_v = half_v / math.tan(0.5 * yfov)
    dist_h = half_h / math.tan(0.5 * yfov)
    dist = float(np.clip(max(dist_v, dist_h) * 1.12, 3.8, 6.8))

    raw_centers[:, 1] = target_y
    centers = _smooth_camera_centers(raw_centers, sigma_frames=14.0)
    cam_offset = (view_dir * dist).astype(np.float32)
    return centers, cam_offset


class ThreeWayOverlayRenderer:
    """Fast EGL pyrender renderer for Ground Truth | IMU-HOI++ | 3D 3-Way Overlay (zero Z-fighting)."""

    def __init__(self, panel_size: int = 540):
        self.panel_size = int(panel_size)
        self.renderer = pyrender.OffscreenRenderer(self.panel_size, self.panel_size)
        self.mat_gt_h = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=COLOR_GT_HUMAN, metallicFactor=0.05, roughnessFactor=0.62
        )
        self.mat_gt_o = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=COLOR_GT_RACKET, metallicFactor=0.12, roughnessFactor=0.40
        )
        self.mat_pp_h = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=COLOR_PRED_HUMAN, metallicFactor=0.05, roughnessFactor=0.60
        )
        self.mat_pp_o = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=COLOR_PRED_RACKET, metallicFactor=0.12, roughnessFactor=0.40
        )
        self.mat_ih_h = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=COLOR_IMUHOI_HUMAN, metallicFactor=0.05, roughnessFactor=0.62
        )
        self.mat_ih_o = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=COLOR_IMUHOI_RACKET, metallicFactor=0.12, roughnessFactor=0.38
        )
        self.bg_rgb = np.array([0.925, 0.935, 0.950], dtype=np.float32)

    def close(self) -> None:
        self.renderer.delete()

    def make_static_object_meshes(
        self, racket_v: np.ndarray, racket_f: np.ndarray
    ) -> Tuple[pyrender.Mesh, pyrender.Mesh, pyrender.Mesh]:
        tm = trimesh.Trimesh(vertices=racket_v, faces=racket_f, process=False)
        return (
            pyrender.Mesh.from_trimesh(tm, material=self.mat_gt_o, smooth=True),
            pyrender.Mesh.from_trimesh(tm, material=self.mat_pp_o, smooth=True),
            pyrender.Mesh.from_trimesh(tm, material=self.mat_ih_o, smooth=True),
        )

    def _build_base_scene(
        self,
        center: np.ndarray,
        cam_offset: np.ndarray,
        floor_mesh: Optional[pyrender.Mesh],
        transparent_bg: bool = False,
    ) -> pyrender.Scene:
        bg = (
            [0.0, 0.0, 0.0, 0.0]
            if transparent_bg
            else [float(self.bg_rgb[0]), float(self.bg_rgb[1]), float(self.bg_rgb[2]), 1.0]
        )
        scene = pyrender.Scene(bg_color=bg, ambient_light=[0.35, 0.35, 0.38])
        if floor_mesh is not None:
            scene.add(floor_mesh)
        cam = pyrender.PerspectiveCamera(yfov=math.radians(38.0), aspectRatio=1.0, znear=0.05, zfar=50.0)
        scene.add(cam, pose=look_at(center + cam_offset, center))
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

    @staticmethod
    def _blend_layer(
        canvas_f: np.ndarray,
        layer_rgba: np.ndarray,
        alpha_map: np.ndarray,
    ) -> np.ndarray:
        return layer_rgba[..., :3].astype(np.float32) * alpha_map + canvas_f * (1.0 - alpha_map)

    def render_3way_frame(
        self,
        gt_hv: np.ndarray,
        pp_hv: np.ndarray,
        ih_hv: np.ndarray,
        h_faces: np.ndarray,
        m_gt_o: pyrender.Mesh,
        pose_gt_o: np.ndarray,
        m_pp_o: pyrender.Mesh,
        pose_pp_o: np.ndarray,
        m_ih_o: pyrender.Mesh,
        pose_ih_o: np.ndarray,
        center: np.ndarray,
        cam_offset: np.ndarray,
        floor_mesh: pyrender.Mesh,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render (gt_rgb, pp_rgb, overlay_3way_rgb) with depth-aware multi-pass compositing (0 Z-fighting)."""
        m_gt_h = self._make_mesh(gt_hv, h_faces, self.mat_gt_h)
        m_pp_h = self._make_mesh(pp_hv, h_faces, self.mat_pp_h)
        m_ih_h = self._make_mesh(ih_hv, h_faces, self.mat_ih_h)

        # Panel 1: Ground Truth (slate-blue human + cyan racket)
        sc_gt = self._build_base_scene(center, cam_offset, floor_mesh, transparent_bg=False)
        sc_gt.add(m_gt_h)
        sc_gt.add(m_gt_o, pose=pose_gt_o)
        gt_rgb, _ = self.renderer.render(sc_gt)

        # Panel 2: IMU-HOI++ (Ours) — opaque warm gold human + vivid orange-red racket
        sc_pp = self._build_base_scene(center, cam_offset, floor_mesh, transparent_bg=False)
        sc_pp.add(m_pp_h)
        sc_pp.add(m_pp_o, pose=pose_pp_o)
        pp_rgb, pp_depth = self.renderer.render(sc_pp)

        # Panel 3: 3D World Overlay — starts from opaque IMU-HOI++ base
        ov_f = pp_rgb.astype(np.float32)
        occ_depth = pp_depth.copy()

        # Pass A: IMU-HOI (frozen HP) human (translucent violet; smooth alpha prevents Z-fighting with near-coincident gold human)
        sc_ih_h = self._build_base_scene(center, cam_offset, floor_mesh=None, transparent_bg=True)
        sc_ih_h.add(m_ih_h)
        ih_h_rgba, ih_h_depth = self.renderer.render(sc_ih_h, flags=pyrender.RenderFlags.RGBA)
        ih_h_mask = ih_h_rgba[..., 3:4].astype(np.float32) / 255.0
        ih_h_valid = ih_h_depth > 0.0
        # Smooth ramp across [-0.03, +0.03] m relative depth so near-coincident Stage1 vs B2-Gate humans never speckle!
        rel_d = np.where((occ_depth > 0.0) & ih_h_valid, ih_h_depth - occ_depth, -1.0)
        t_front = np.clip((0.025 - rel_d) / 0.050, 0.0, 1.0)  # 1.0 when >=2.5cm in front, 0.0 when >=2.5cm behind
        ih_h_alpha = (0.10 + 0.16 * t_front)[..., None] * ih_h_mask
        ov_f = self._blend_layer(ov_f, ih_h_rgba, ih_h_alpha)

        # Pass B: GT human (translucent slate-blue ghost with smooth depth ramp -> zero hard intersection seam)
        sc_gt_h = self._build_base_scene(center, cam_offset, floor_mesh=None, transparent_bg=True)
        sc_gt_h.add(m_gt_h)
        gt_h_rgba, gt_h_depth = self.renderer.render(sc_gt_h, flags=pyrender.RenderFlags.RGBA)
        gt_h_mask = gt_h_rgba[..., 3:4].astype(np.float32) / 255.0
        gt_h_valid = gt_h_depth > 0.0
        rel_d_gt = np.where((occ_depth > 0.0) & gt_h_valid, gt_h_depth - occ_depth, -1.0)
        t_gt_front = np.clip((0.025 - rel_d_gt) / 0.050, 0.0, 1.0)
        gt_h_alpha = (0.13 + 0.15 * t_gt_front)[..., None] * gt_h_mask
        ov_f = self._blend_layer(ov_f, gt_h_rgba, gt_h_alpha)

        # Pass C: IMU-HOI (frozen HP) racket — CRISP OPAQUE vivid purple/magenta (unmistakable!)
        sc_ih_o = self._build_base_scene(center, cam_offset, floor_mesh=None, transparent_bg=True)
        sc_ih_o.add(m_ih_o, pose=pose_ih_o)
        ih_o_rgba, ih_o_depth = self.renderer.render(sc_ih_o, flags=pyrender.RenderFlags.RGBA)
        ih_o_mask = ih_o_rgba[..., 3:4].astype(np.float32) / 255.0
        ih_o_front = (ih_o_depth > 0.0) & ((occ_depth <= 0.0) | (ih_o_depth < occ_depth - 0.002))
        ih_o_alpha = np.where(ih_o_front[..., None], 0.96, 0.42) * ih_o_mask
        ov_f = self._blend_layer(ov_f, ih_o_rgba, ih_o_alpha)
        occ_depth = np.where(ih_o_front, ih_o_depth, occ_depth)

        # Pass D: GT racket — crisp cyan/teal so all 3 rackets (Cyan GT, Purple IMU-HOI, Orange IMU-HOI++) pop clearly!
        sc_gt_o = self._build_base_scene(center, cam_offset, floor_mesh=None, transparent_bg=True)
        sc_gt_o.add(m_gt_o, pose=pose_gt_o)
        gt_o_rgba, gt_o_depth = self.renderer.render(sc_gt_o, flags=pyrender.RenderFlags.RGBA)
        gt_o_mask = gt_o_rgba[..., 3:4].astype(np.float32) / 255.0
        gt_o_front = (gt_o_depth > 0.0) & ((occ_depth <= 0.0) | (gt_o_depth < occ_depth - 0.002))
        gt_o_alpha = np.where(gt_o_front[..., None], 0.80, 0.36) * gt_o_mask
        ov_f = self._blend_layer(ov_f, gt_o_rgba, gt_o_alpha)

        overlay_rgb = np.clip(ov_f + 0.5, 0.0, 255.0).astype(np.uint8)
        return gt_rgb, pp_rgb, overlay_rgb


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    try:
        bb = draw.textbbox((0, 0), text, font=font)
        return int(bb[2] - bb[0])
    except Exception:
        return len(text) * 8


def compose_3way_video_frame(
    gt_rgb: np.ndarray,
    pp_rgb: np.ndarray,
    ov_rgb: np.ndarray,
    seq_name: str,
    frame_idx: int,
    total_frames: int,
    gt_contact: bool,
    ih_rprob: float,
    pp_rprob: float,
    ih_handle_cm: float,
    pp_handle_cm: float,
    ih_hoi_cm: float,
    pp_hoi_cm: float,
    pp_mpjpe_cm: float,
    fonts: Tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont],
) -> np.ndarray:
    """Compose 1620x648 3-panel frame with crisp 3-way legend and side-by-side IMU-HOI vs IMU-HOI++ HUD."""
    f_title, f_sub, f_hud = fonts
    P = gt_rgb.shape[0]
    W = P * 3
    top_h = 46
    sub_h = 28
    bot_h = 34
    H = top_h + sub_h + P + bot_h

    canvas = Image.new("RGB", (W, H), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)

    # Top bar: left title + right color legend (dynamically measured so zero overlap!)
    title_txt = f"{seq_name}  |  Unified 5-DS: GT vs IMU-HOI (frozen HP) vs IMU-HOI++"
    draw.text((14, 13), title_txt, fill=(245, 247, 252), font=f_title)

    legend_items = [
        ((87, 133, 199), (15, 194, 204), "GT: Blue/Cyan"),
        ((158, 71, 224), (173, 26, 240), "IMU-HOI (frozen HP): Purple"),
        ((237, 166, 71), (242, 71, 36), "IMU-HOI++: Gold/Orange"),
    ]
    # Compute total right-aligned legend width
    pad_item = 18
    swatch_w = 24
    item_widths = [swatch_w + 6 + _text_width(draw, lbl, f_sub) for _, _, lbl in legend_items]
    total_leg_w = sum(item_widths) + pad_item * (len(legend_items) - 1)
    lx = W - total_leg_w - 14
    for (c1, c2, lbl), iw in zip(legend_items, item_widths):
        draw.rectangle([lx, 15, lx + 11, 29], fill=c1, outline=(225, 228, 236))
        draw.rectangle([lx + 11, 15, lx + 22, 29], fill=c2, outline=(225, 228, 236))
        draw.text((lx + swatch_w + 4, 14), lbl, fill=(236, 240, 248), font=f_sub)
        lx += iw + pad_item

    # Panel sub-headers
    sub_titles = [
        "Ground Truth (Xsens SMPL-H + Tactile/IMU)",
        "IMU-HOI++ (Ours, Unified 5-DS + B2-Gate)",
        "3D Overlay (GT + IMU-HOI + IMU-HOI++)",
    ]
    draw.rectangle([0, top_h, W, top_h + sub_h], fill=(38, 44, 56))
    for i, st in enumerate(sub_titles):
        draw.text((i * P + 14, top_h + 6), st, fill=(232, 236, 246), font=f_sub)

    # Paste 3 panels
    y_pan = top_h + sub_h
    canvas.paste(Image.fromarray(gt_rgb), (0, y_pan))
    canvas.paste(Image.fromarray(pp_rgb), (P, y_pan))
    canvas.paste(Image.fromarray(ov_rgb), (2 * P, y_pan))
    draw.line([(P, top_h), (P, y_pan + P)], fill=(65, 72, 86), width=2)
    draw.line([(2 * P, top_h), (2 * P, y_pan + P)], fill=(65, 72, 86), width=2)

    # Bottom HUD comparing IMU-HOI vs IMU-HOI++ frame-by-frame
    y_bot = y_pan + P
    draw.rectangle([0, y_bot, W, H], fill=(24, 28, 36))
    gt_c_str = "HELD" if gt_contact else "UNHELD"
    hud_left = (
        f"t={frame_idx:4d}/{total_frames - 1:4d} ({frame_idx / FRAME_RATE:5.2f}s)  |  "
        f"GT={gt_c_str}  p_R: IMU-HOI={ih_rprob:.2f}  IMU-HOI++={pp_rprob:.2f}"
    )
    draw.text((14, y_bot + 8), hud_left, fill=(225, 235, 248), font=f_hud)

    if gt_contact:
        hud_ih = f"IMU-HOI: Obj {ih_handle_cm:5.1f}cm  HOI {ih_hoi_cm:5.1f}cm"
        hud_pp = f"IMU-HOI++: Obj {pp_handle_cm:5.1f}cm  HOI {pp_hoi_cm:4.1f}cm  MPJPE {pp_mpjpe_cm:4.1f}cm"
    else:
        hud_ih = f"IMU-HOI: Obj {ih_handle_cm:5.1f}cm  (unheld)"
        hud_pp = f"IMU-HOI++: Obj {pp_handle_cm:5.1f}cm  (unheld)  MPJPE {pp_mpjpe_cm:4.1f}cm"
    sep = "   |   "
    w_pp = _text_width(draw, hud_pp, f_hud)
    w_sep = _text_width(draw, sep, f_hud)
    w_ih = _text_width(draw, hud_ih, f_hud)
    x_right = W - 16 - w_pp - w_sep - w_ih
    draw.text((x_right, y_bot + 8), hud_ih, fill=(214, 150, 255), font=f_hud)
    draw.text((x_right + w_ih, y_bot + 8), sep, fill=(130, 140, 160), font=f_hud)
    draw.text((x_right + w_ih + w_sep, y_bot + 8), hud_pp, fill=(255, 218, 138), font=f_hud)
    return np.asarray(canvas, dtype=np.uint8)


def render_3way_sequence_deliverables(
    seq: Dict[str, Any],
    pp_pred: Dict[str, Any],
    pp_metrics: Dict[str, Any],
    pp_pf: Dict[str, np.ndarray],
    ih_pred: Dict[str, Any],
    ih_metrics: Dict[str, Any],
    ih_pf: Dict[str, np.ndarray],
    bm: BodyModel,
    racket_v: np.ndarray,
    racket_f: np.ndarray,
    renders_dir: Path,
    device: torch.device,
    panel_size: int = 540,
    keyframe_tile: int = 380,
    test_frame_only: bool = False,
) -> Dict[str, Any]:
    """Render 3-panel 1620x648 MP4 video, midframe PNG, and 3x6 keyframe 3-way comparison PNG."""
    seq_name = str(seq["seq_name"])
    T = min(int(pp_pred["T_pub"]), int(ih_pred["T_pub"]))
    renders_dir.mkdir(parents=True, exist_ok=True)

    h_faces = bm.f.detach().cpu().numpy().astype(np.int32) if torch.is_tensor(bm.f) else np.asarray(bm.f, dtype=np.int32)

    gt_pose = torch.as_tensor(seq["pose"], dtype=torch.float32)[:T]
    gt_pose_hand = torch.as_tensor(seq["pose_hand"], dtype=torch.float32)[:T] if "pose_hand" in seq else None
    gt_trans = torch.as_tensor(seq["trans"], dtype=torch.float32)[:T]

    gt_verts = _smplh_verts_chunked(bm, gt_pose[:, :3], gt_pose[:, 3:66], gt_trans, gt_pose_hand, device)
    pp_verts = _smplh_verts_chunked(bm, pp_pred["root_orient"][:T], pp_pred["pose_body"][:T], pp_pred["root_trans"][:T], None, device)
    ih_verts = _smplh_verts_chunked(bm, ih_pred["root_orient"][:T], ih_pred["pose_body"][:T], ih_pred["root_trans"][:T], None, device)

    obj_rot_np = pp_pred["obj_rot"][:T].numpy()
    gt_handle_np = torch.as_tensor(seq["obj_trans_gt_palm"], dtype=torch.float32)[:T].numpy()
    pp_handle_np = pp_pred["pred_handle"][:T].numpy()
    ih_handle_np = ih_pred["pred_handle"][:T].numpy()

    sample_idx = np.linspace(0, T - 1, min(60, T)).round().astype(np.int64)
    gt_ov_samp = np.einsum("tij,vj->tvi", obj_rot_np[sample_idx], racket_v) + gt_handle_np[sample_idx, None, :]
    pp_ov_samp = np.einsum("tij,vj->tvi", obj_rot_np[sample_idx], racket_v) + pp_handle_np[sample_idx, None, :]
    ih_ov_samp = np.einsum("tij,vj->tvi", obj_rot_np[sample_idx], racket_v) + ih_handle_np[sample_idx, None, :]

    floor_y = detect_floor_y(gt_verts)
    centers, cam_offset = compute_3way_camera_params(
        gt_pose[:, :3],
        gt_verts[sample_idx],
        pp_verts[sample_idx],
        ih_verts[sample_idx],
        gt_ov_samp,
        pp_ov_samp,
        ih_ov_samp,
        gt_trans.numpy(),
        pp_pred["root_trans"][:T].numpy(),
        ih_handle_np,
        floor_y=floor_y,
    )

    mean_cx = float(centers[:, 0].mean())
    mean_cz = float(centers[:, 2].mean())
    max_rad = float(np.linalg.norm(centers[:, [0, 2]] - np.array([mean_cx, mean_cz]), axis=-1).max()) + 5.0
    floor_mesh = make_checker_floor(mean_cx, mean_cz, y=floor_y, half_extent=max(5.5, max_rad), tile=0.5)

    fonts = (_load_font(16), _load_font(13), _load_font(14))
    mp4_path = renders_dir / f"{seq_name}_gt_imuhoi_imuhoipp.mp4"
    midframe_png = renders_dir / f"{seq_name}_video_midframe_3way.png"
    mid_idx = T // 2

    P = int(panel_size)
    W_tot, H_tot = P * 3, 46 + 28 + P + 34
    assert (W_tot, H_tot) == (1620, 648) or P != 540

    t0 = time.monotonic()
    r_vid = ThreeWayOverlayRenderer(panel_size=P)
    m_gt_o, m_pp_o, m_ih_o = r_vid.make_static_object_meshes(racket_v, racket_f)

    if test_frame_only:
        try:
            R_o = obj_rot_np[mid_idx]
            gt_rgb, pp_rgb, ov_rgb = r_vid.render_3way_frame(
                gt_verts[mid_idx], pp_verts[mid_idx], ih_verts[mid_idx], h_faces,
                m_gt_o, make_rigid_pose(R_o, gt_handle_np[mid_idx]),
                m_pp_o, make_rigid_pose(R_o, pp_handle_np[mid_idx]),
                m_ih_o, make_rigid_pose(R_o, ih_handle_np[mid_idx]),
                centers[mid_idx], cam_offset, floor_mesh,
            )
            frame = compose_3way_video_frame(
                gt_rgb, pp_rgb, ov_rgb,
                seq_name=seq_name,
                frame_idx=mid_idx,
                total_frames=T,
                gt_contact=bool(pp_pf["gt_rhand_contact"][mid_idx]),
                ih_rprob=float(ih_pf["pred_rhand_prob"][mid_idx]),
                pp_rprob=float(pp_pf["pred_rhand_prob"][mid_idx]),
                ih_handle_cm=float(ih_pf["handle_err_cm"][mid_idx]),
                pp_handle_cm=float(pp_pf["handle_err_cm"][mid_idx]),
                ih_hoi_cm=float(ih_pf["hoi_err_cm"][mid_idx]),
                pp_hoi_cm=float(pp_pf["hoi_err_cm"][mid_idx]),
                pp_mpjpe_cm=float(pp_pf["mpjpe22_cm"][mid_idx]),
                fonts=fonts,
            )
            Image.fromarray(frame).save(midframe_png)
            print(f"[TestFrame] Saved {midframe_png} ({W_tot}x{H_tot}) in {time.monotonic() - t0:.2f}s", flush=True)
        finally:
            r_vid.close()
        return {"video_midframe_png": str(midframe_png)}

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
    try:
        for t in range(T):
            R_o = obj_rot_np[t]
            gt_rgb, pp_rgb, ov_rgb = r_vid.render_3way_frame(
                gt_verts[t], pp_verts[t], ih_verts[t], h_faces,
                m_gt_o, make_rigid_pose(R_o, gt_handle_np[t]),
                m_pp_o, make_rigid_pose(R_o, pp_handle_np[t]),
                m_ih_o, make_rigid_pose(R_o, ih_handle_np[t]),
                centers[t], cam_offset, floor_mesh,
            )
            frame = compose_3way_video_frame(
                gt_rgb, pp_rgb, ov_rgb,
                seq_name=seq_name,
                frame_idx=t,
                total_frames=T,
                gt_contact=bool(pp_pf["gt_rhand_contact"][t]),
                ih_rprob=float(ih_pf["pred_rhand_prob"][t]),
                pp_rprob=float(pp_pf["pred_rhand_prob"][t]),
                ih_handle_cm=float(ih_pf["handle_err_cm"][t]),
                pp_handle_cm=float(pp_pf["handle_err_cm"][t]),
                ih_hoi_cm=float(ih_pf["hoi_err_cm"][t]),
                pp_hoi_cm=float(pp_pf["hoi_err_cm"][t]),
                pp_mpjpe_cm=float(pp_pf["mpjpe22_cm"][t]),
                fonts=fonts,
            )
            proc.stdin.write(frame.tobytes())
            if t == mid_idx:
                Image.fromarray(frame).save(midframe_png)
    finally:
        proc.stdin.close()
        rc = proc.wait()
        r_vid.close()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc} for {mp4_path}")
    print(f"[Render MP4] {mp4_path.name}: {T} frames @ 30fps ({W_tot}x{H_tot}) in {time.monotonic() - t0:.1f}s", flush=True)

    # Keyframe comparison PNG (3 rows: GT | IMU-HOI++ | 3D Overlay (GT + IMU-HOI + IMU-HOI++) x 6 columns)
    keyframes = select_keyframes(seq, pp_pf, n_frames=6)
    K = int(keyframe_tile)
    r_kf = ThreeWayOverlayRenderer(panel_size=K)
    m_gt_o_kf, m_pp_o_kf, m_ih_o_kf = r_kf.make_static_object_meshes(racket_v, racket_f)
    try:
        gt_tiles, pp_tiles, ov_tiles = [], [], []
        f_lbl = _load_font(12)
        for f_idx, phase_lbl in keyframes:
            R_o = obj_rot_np[f_idx]
            gt_rgb, pp_rgb, ov_rgb = r_kf.render_3way_frame(
                gt_verts[f_idx], pp_verts[f_idx], ih_verts[f_idx], h_faces,
                m_gt_o_kf, make_rigid_pose(R_o, gt_handle_np[f_idx]),
                m_pp_o_kf, make_rigid_pose(R_o, pp_handle_np[f_idx]),
                m_ih_o_kf, make_rigid_pose(R_o, ih_handle_np[f_idx]),
                centers[f_idx], cam_offset, floor_mesh,
            )
            held_f = bool(pp_pf["gt_rhand_contact"][f_idx])
            if held_f:
                ov_tag = (
                    f"Obj: IH {ih_pf['handle_err_cm'][f_idx]:.1f} vs ++ {pp_pf['handle_err_cm'][f_idx]:.1f}cm | "
                    f"HOI: {ih_pf['hoi_err_cm'][f_idx]:.1f} vs {pp_pf['hoi_err_cm'][f_idx]:.1f}"
                )
            else:
                ov_tag = f"Obj: IH {ih_pf['handle_err_cm'][f_idx]:.1f} vs ++ {pp_pf['handle_err_cm'][f_idx]:.1f}cm (unheld)"
            for arr, tag_txt, dest in (
                (gt_rgb, f"t={f_idx} ({f_idx / FRAME_RATE:.1f}s) [{phase_lbl}]", gt_tiles),
                (pp_rgb, f"IMU-HOI++: Obj={pp_pf['handle_err_cm'][f_idx]:.1f}cm | p_R={pp_pf['pred_rhand_prob'][f_idx]:.2f}", pp_tiles),
                (ov_rgb, ov_tag, ov_tiles),
            ):
                im = Image.fromarray(arr)
                d = ImageDraw.Draw(im)
                d.rectangle([4, 4, K - 4, 24], fill=(24, 28, 36))
                d.text((8, 6), tag_txt, fill=(242, 245, 250), font=f_lbl)
                dest.append(np.asarray(im))
    finally:
        r_kf.close()

    n_col = len(keyframes)
    hdr_h = 68
    row_lbl_w = 152
    kf_w = row_lbl_w + n_col * K
    kf_h = hdr_h + 3 * K
    sheet = Image.new("RGB", (kf_w, kf_h), (24, 28, 36))
    sdraw = ImageDraw.Draw(sheet)

    ih_f, ih_h = ih_metrics["full"], ih_metrics["held"]
    pp_f, pp_h = pp_metrics["full"], pp_metrics["held"]
    f_b1 = _load_font(16)
    f_b2 = _load_font(14)

    line1 = (
        f"{seq_name} (palm)  |  "
        f"IMU-HOI (frozen HP): Full Obj {ih_f['handle_obj_err_cm']:.1f} / Held Obj {ih_h['handle_obj_err_cm']:.1f} / "
        f"Held HOI {ih_h['hoi_err_cm']:.1f} cm / R-F1 {ih_metrics['rhand_contact_th05']['f1']:.1f}%"
    )
    line2 = (
        f"IMU-HOI++ (Ours): Full Obj {pp_f['handle_obj_err_cm']:.1f} / Held Obj {pp_h['handle_obj_err_cm']:.1f} / "
        f"Held HOI {pp_h['hoi_err_cm']:.1f} cm / R-F1 {pp_metrics['rhand_contact_th05']['f1']:.1f}%  "
        f"(MPJPE {pp_f['mpjpe_22_cm']:.1f} cm, Root {pp_f['root_err_cm']:.1f} cm)"
    )
    sdraw.text((14, 10), line1, fill=(224, 174, 255), font=f_b1)
    sdraw.text((14, 38), line2, fill=(255, 224, 150), font=f_b2)

    # Right-aligned compact color legend on line 2
    kf_legend = [
        ((87, 133, 199), (15, 194, 204), "GT: Blue/Cyan"),
        ((158, 71, 224), (173, 26, 240), "IMU-HOI: Purple"),
        ((237, 166, 71), (242, 71, 36), "IMU-HOI++: Gold/Orange"),
    ]
    sw = 20
    pad_l = 16
    lws = [sw + 5 + _text_width(sdraw, lb, f_b2) for _, _, lb in kf_legend]
    lx = kf_w - (sum(lws) + pad_l * (len(kf_legend) - 1)) - 14
    for (c1, c2, lb), iw in zip(kf_legend, lws):
        sdraw.rectangle([lx, 39, lx + 9, 53], fill=c1, outline=(225, 228, 236))
        sdraw.rectangle([lx + 9, 39, lx + 18, 53], fill=c2, outline=(225, 228, 236))
        sdraw.text((lx + sw + 4, 38), lb, fill=(236, 240, 248), font=f_b2)
        lx += iw + pad_l

    row_specs = [
        ("Ground\nTruth", (87, 133, 199), gt_tiles),
        ("IMU-HOI++\n(Ours)", (237, 166, 71), pp_tiles),
        ("3D Overlay\nGT +\nIMU-HOI +\nIMU-HOI++", (173, 26, 240), ov_tiles),
    ]
    f_row = _load_font(15)
    for r_i, (rlbl, rcol, tiles) in enumerate(row_specs):
        y0 = hdr_h + r_i * K
        sdraw.rectangle([0, y0, row_lbl_w, y0 + K], fill=(34, 40, 52))
        sdraw.rectangle([8, y0 + K // 2 - 42, 16, y0 + K // 2 + 42], fill=rcol)
        sdraw.text((24, y0 + K // 2 - 36), rlbl, fill=(240, 244, 250), font=f_row)
        for c_i, tile_arr in enumerate(tiles):
            sheet.paste(Image.fromarray(tile_arr), (row_lbl_w + c_i * K, y0))
        sdraw.line([(0, y0), (kf_w, y0)], fill=(70, 78, 92), width=2)

    kf_path = renders_dir / f"{seq_name}_keyframes_3way.png"
    sheet.save(kf_path)
    print(f"[Render PNG] {kf_path.name} ({kf_w}x{kf_h})", flush=True)
    return {
        "mp4": str(mp4_path),
        "keyframes_png": str(kf_path),
        "video_midframe_png": str(midframe_png),
        "keyframes": [{"frame": f, "label": lbl} for f, lbl in keyframes],
    }


def _aggregate_method_summary(mlist: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    return {
        "mean_full_mpjpe22_cm": float(np.mean([x["full"]["mpjpe_22_cm"] for x in mlist])),
        "mean_full_mpjpe24_cm": float(np.mean([x["full"]["mpjpe_24_cm"] for x in mlist])),
        "mean_full_mpjre_deg": float(np.mean([x["full"]["mpjre_deg"] for x in mlist])),
        "mean_full_root_cm": float(np.mean([x["full"]["root_err_cm"] for x in mlist])),
        "mean_full_rpalm_cm": float(np.mean([x["full"]["rpalm_err_cm"] for x in mlist])),
        "mean_full_handle_obj_cm": float(np.mean([x["full"]["handle_obj_err_cm"] for x in mlist])),
        "mean_full_hoi_cm": float(np.mean([x["full"]["hoi_err_cm"] for x in mlist])),
        "mean_held_handle_obj_cm": float(np.mean([x["held"]["handle_obj_err_cm"] for x in mlist])),
        "mean_held_hoi_cm": float(np.mean([x["held"]["hoi_err_cm"] for x in mlist])),
        "mean_rhand_f1_th05": float(np.mean([x["rhand_contact_th05"]["f1"] for x in mlist])),
        "mean_obj_move_f1_th05": float(np.mean([x["obj_move_th05"]["f1"] for x in mlist])),
        "mean_hum_jitter_mm": float(np.mean([x["hum_jitter_mm"] for x in mlist])),
        "mean_obj_jitter_mm": float(np.mean([x["obj_jitter_mm"] for x in mlist])),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan-a-dir", type=Path, default=DEFAULT_PLAN_A_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--online-window", type=int, default=60)
    ap.add_argument("--online-lookahead", type=int, default=10)
    ap.add_argument("--online-chunk", type=int, default=16)
    ap.add_argument("--panel-size", type=int, default=540)
    ap.add_argument("--keyframe-tile", type=int, default=380)
    ap.add_argument("--racket-max-faces", type=int, default=12000)
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--test-frame-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.plan_a_dir / "data"
    plan_a_res_dir = args.plan_a_dir / "results"
    results_dir = args.out_dir / "results"
    renders_dir = args.out_dir / "renders"
    results_dir.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)

    pt_files = sorted(data_dir.glob("*.pt"))
    if args.sequences:
        wanted = set(args.sequences)
        pt_files = [p for p in pt_files if p.stem in wanted]
    if not pt_files:
        raise FileNotFoundError(f"No sequence .pt files found under {data_dir}")

    model = None
    if not args.render_only:
        model, _ = load_unified_imuhoi_frozen_hp_model(device)

    seqs_cache: Dict[str, Dict[str, Any]] = {}
    pp_preds: Dict[str, Dict[str, Any]] = {}
    pp_pfs: Dict[str, Dict[str, np.ndarray]] = {}
    pp_metrics_list: List[Dict[str, Any]] = []
    ih_preds: Dict[str, Dict[str, Any]] = {}
    ih_pfs: Dict[str, Dict[str, np.ndarray]] = {}
    ih_metrics_list: List[Dict[str, Any]] = []
    stage1_hp_parity: Dict[str, Dict[str, float]] = {}

    for pt_path in pt_files:
        seq = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        seq_name = str(seq.get("seq_name") or pt_path.stem)
        seq["seq_name"] = seq_name
        seqs_cache[seq_name] = seq

        # Load verified Plan A IMU-HOI++ (palm) prediction untouched
        pp_pred_pt = plan_a_res_dir / f"{seq_name}__palm__pred.pt"
        pp_met_json = plan_a_res_dir / f"{seq_name}__palm__metrics.json"
        if not pp_pred_pt.is_file() or not pp_met_json.is_file():
            raise FileNotFoundError(f"Missing Plan A IMU-HOI++ prediction: {pp_pred_pt}")
        pp_saved = torch.load(str(pp_pred_pt), map_location="cpu", weights_only=False)
        pp_pred = pp_saved["pred"]
        pp_pf = pp_saved["per_frame"]
        pp_met = json.loads(pp_met_json.read_text(encoding="utf-8"))
        pp_met["method"] = "imuhoipp"
        pp_preds[seq_name] = pp_pred
        pp_pfs[seq_name] = pp_pf
        pp_metrics_list.append(pp_met)

        # Run or load Unified 5-DS IMU-HOI (frozen HP)
        ih_pred_pt = results_dir / f"{seq_name}__imuhoi_frozenhp__pred.pt"
        ih_met_json = results_dir / f"{seq_name}__imuhoi_frozenhp__metrics.json"
        if args.render_only or (ih_pred_pt.is_file() and ih_met_json.is_file() and not args.force):
            ih_saved = torch.load(str(ih_pred_pt), map_location="cpu", weights_only=False)
            ih_pred = ih_saved["pred"]
            ih_pf = ih_saved["per_frame"]
            ih_met = json.loads(ih_met_json.read_text(encoding="utf-8"))
            print(f"[Cache] Loaded {seq_name} (imuhoi_frozenhp)", flush=True)
        else:
            assert model is not None
            data_dict = build_inference_data_dict(seq, origin="palm", device=device)
            ih_pred = run_imuhoi_inference(
                model,
                data_dict,
                origin="palm",
                online_window=args.online_window,
                online_lookahead=args.online_lookahead,
                online_chunk=args.online_chunk,
            )
            ih_met, ih_pf = compute_sequence_metrics(seq, ih_pred, model.human_pose_module)
            ih_met["method"] = "imuhoi_frozenhp"
            torch.save({"pred": ih_pred, "per_frame": ih_pf}, str(ih_pred_pt))
            ih_met_json.write_text(json.dumps(ih_met, indent=2), encoding="utf-8")

        # Verify shared frozen Stage I HP exact parity against IMU-HOI++ stage1_*
        T_cmp = min(int(pp_pred["T_pub"]), int(ih_pred["T_pub"]))
        if "stage1_p_pred" in pp_pred and "stage1_root_trans" in pp_pred:
            pose_diff = float((ih_pred["p_pred"][:T_cmp] - pp_pred["stage1_p_pred"][:T_cmp]).abs().max().item())
            root_diff_cm = float((ih_pred["root_trans"][:T_cmp] - pp_pred["stage1_root_trans"][:T_cmp]).abs().max().item() * 100.0)
            stage1_hp_parity[seq_name] = {
                "max_stage1_p_pred_diff": pose_diff,
                "max_stage1_root_diff_cm": root_diff_cm,
            }

        ih_preds[seq_name] = ih_pred
        ih_pfs[seq_name] = ih_pf
        ih_metrics_list.append(ih_met)

        # Print head-to-head comparison + drift range
        gt_h = torch.as_tensor(seq["obj_trans_gt_palm"], dtype=torch.float32)[:T_cmp].numpy()
        ih_h_err = ih_pf["handle_err_cm"][:T_cmp]
        for tag, m in (("IMU-HOI(fHP)", ih_met), ("IMU-HOI++   ", pp_met)):
            fm, hm = m["full"], m["held"]
            print(
                f"[Eval] {seq_name:28s} | {tag} | MPJPE22={fm['mpjpe_22_cm']:4.1f} Root={fm['root_err_cm']:4.1f} | "
                f"Full(Obj={fm['handle_obj_err_cm']:5.1f} HOI={fm['hoi_err_cm']:5.1f}) | "
                f"Held(Obj={hm['handle_obj_err_cm']:5.1f} HOI={hm['hoi_err_cm']:5.1f}) | "
                f"R-F1={m['rhand_contact_th05']['f1']:5.1f}% M-F1={m['obj_move_th05']['f1']:5.1f}% | "
                f"Jit(H={m['hum_jitter_mm']:4.1f}, O={m['obj_jitter_mm']:4.1f})",
                flush=True,
            )
        print(
            f"       [IMU-HOI drift stats] p50={np.percentile(ih_h_err, 50):.1f}cm  "
            f"p90={np.percentile(ih_h_err, 90):.1f}cm  max={np.max(ih_h_err):.1f}cm  "
            f"stage1_parity={stage1_hp_parity.get(seq_name)}",
            flush=True,
        )

    summary_ih = _aggregate_method_summary(ih_metrics_list)
    summary_pp = _aggregate_method_summary(pp_metrics_list)
    print("\n[3-Seq Mean Head-to-Head]", flush=True)
    print("  IMU-HOI (frozen HP):", json.dumps({k: round(v, 2) for k, v in summary_ih.items()}), flush=True)
    print("  IMU-HOI++ (Ours)   :", json.dumps({k: round(v, 2) for k, v in summary_pp.items()}), flush=True)

    # Save head-to-head CSV
    csv_path = results_dir / "metrics_summary.csv"
    csv_fields = [
        "seq_name", "method", "origin", "T_pub", "held_ratio_pct",
        "full_mpjpe22_cm", "full_mpjpe24_cm", "full_mpjre_deg", "full_root_cm", "full_rpalm_cm",
        "full_handle_obj_cm", "full_hoi_cm",
        "held_handle_obj_cm", "held_hoi_cm",
        "rhand_f1_05", "obj_move_f1_05",
        "hum_jitter_mm", "obj_jitter_mm",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=csv_fields)
        w.writeheader()
        for seq_name in seqs_cache:
            for m in (
                next(x for x in ih_metrics_list if x["seq_name"] == seq_name),
                next(x for x in pp_metrics_list if x["seq_name"] == seq_name),
            ):
                fm, hm = m["full"], m["held"]
                w.writerow({
                    "seq_name": m["seq_name"],
                    "method": m["method"],
                    "origin": m["origin"],
                    "T_pub": m["T_pub"],
                    "held_ratio_pct": round(m["held_ratio_pct"], 2),
                    "full_mpjpe22_cm": round(fm["mpjpe_22_cm"], 2),
                    "full_mpjpe24_cm": round(fm["mpjpe_24_cm"], 2),
                    "full_mpjre_deg": round(fm["mpjre_deg"], 2),
                    "full_root_cm": round(fm["root_err_cm"], 2),
                    "full_rpalm_cm": round(fm["rpalm_err_cm"], 2),
                    "full_handle_obj_cm": round(fm["handle_obj_err_cm"], 2),
                    "full_hoi_cm": round(fm["hoi_err_cm"], 2),
                    "held_handle_obj_cm": round(hm["handle_obj_err_cm"], 2),
                    "held_hoi_cm": round(hm["hoi_err_cm"], 2),
                    "rhand_f1_05": round(m["rhand_contact_th05"]["f1"], 2),
                    "obj_move_f1_05": round(m["obj_move_th05"]["f1"], 2),
                    "hum_jitter_mm": round(m["hum_jitter_mm"], 2),
                    "obj_jitter_mm": round(m["obj_jitter_mm"], 2),
                })

    render_manifest: Dict[str, Any] = {}
    if not args.skip_render:
        if model is not None:
            del model
            torch.cuda.empty_cache()

        bm = BodyModel(
            bm_fname=str(SMPLH_NEUTRAL_PATH),
            num_betas=clamp_num_betas(str(SMPLH_NEUTRAL_PATH), 16),
        ).to(device).eval()

        first_seq = next(iter(seqs_cache.values()))
        mesh_path = Path(str(first_seq.get("racket_mesh_path") or (data_dir / "racket_handle_centered.obj")))
        if not mesh_path.is_file():
            mesh_path = data_dir / "racket_handle_centered.obj"
        racket_v, racket_f = load_display_racket_mesh(mesh_path, max_faces=args.racket_max_faces)
        print(f"[Racket Mesh] {mesh_path} -> display verts={len(racket_v)}, faces={len(racket_f)}", flush=True)

        for seq_name, seq in seqs_cache.items():
            pp_met = next(x for x in pp_metrics_list if x["seq_name"] == seq_name)
            ih_met = next(x for x in ih_metrics_list if x["seq_name"] == seq_name)
            render_manifest[seq_name] = render_3way_sequence_deliverables(
                seq=seq,
                pp_pred=pp_preds[seq_name],
                pp_metrics=pp_met,
                pp_pf=pp_pfs[seq_name],
                ih_pred=ih_preds[seq_name],
                ih_metrics=ih_met,
                ih_pf=ih_pfs[seq_name],
                bm=bm,
                racket_v=racket_v,
                racket_f=racket_f,
                renders_dir=renders_dir,
                device=device,
                panel_size=args.panel_size,
                keyframe_tile=args.keyframe_tile,
                test_frame_only=args.test_frame_only,
            )

    summary_payload = {
        "comparison": "GT vs Unified 5-DS IMU-HOI (frozen HP) vs Unified 5-DS IMU-HOI++ (B2-Gate 135D)",
        "origin": "palm",
        "imuhoi_frozenhp_checkpoints": {
            "config": str(IMUHOI_CFG),
            "human_pose": str(IMUHOI_HP_CKPT),
            "velocity_contact": str(IMUHOI_VC_CKPT),
            "object_trans": str(IMUHOI_OT_CKPT),
        },
        "imuhoipp_source_dir": str(plan_a_res_dir),
        "protocol": {
            "inference_mode": "online",
            "online_window": args.online_window,
            "online_lookahead": args.online_lookahead,
            "online_chunk": args.online_chunk,
        },
        "stage1_hp_parity_vs_imuhoipp": stage1_hp_parity,
        "mean_summary": {
            "imuhoi_frozenhp": summary_ih,
            "imuhoipp": summary_pp,
        },
        "sequences": {
            "imuhoi_frozenhp": ih_metrics_list,
            "imuhoipp": pp_metrics_list,
        },
        "renders": render_manifest,
    }
    summary_json = results_dir / "summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"[Done] Saved {summary_json} and {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
