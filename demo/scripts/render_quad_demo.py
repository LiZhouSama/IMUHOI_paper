#!/usr/bin/env python3
"""Render reusable 2x2 four-panel ('quad') 30 FPS demo videos pairing synced third-person RGB with IMU-HOI++ 3D results.

Layout (1600x1028, 30 FPS, H.264 crf=19, yuv420p, +faststart):
  Top banner (44px) + 2 sub-header bars (24px each) + 2x2 grid of 800x450 (16:9) panels + bottom HUD (36px)
  - Top-Left     : 1. Real Third-Person RGB (Synced, PTS-decoded 30fps from alignment_manifest.json)
  - Top-Right    : 2. Xsens GT Human (17-IMU) + Online Pred Object (.obj at TB100 rot + online pred pos)
  - Bottom-Left  : 3. Online IMU-HOI++ Pred (7-IMU, W=60, D=10) + 2s Trail
  - Bottom-Right : 4. Depth-Aware Overlay (GT Ghost + Online Pred)

Virtual 3D camera azimuth is aligned to the real third-person tripod camera using `solved_camera_yaw_deg`
from `alignment_manifest.json` so screen-space left/right movement and facing match 1-to-1.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_ROOT = REPO_ROOT / "demo"
for _p in (str(DEMO_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.config import CAPTURES_DIR, SMPLH_NEUTRAL_PATH, resolve_mesh_file
from human_body_prior.body_model.body_model import BodyModel

from scripts.render_online_vis import (
    GT_GHOST_ALPHA,
    GT_HUMAN_RGBA,
    OBJ_COLORS_RGBA,
    PRED_HUMAN_RGBA,
    _build_trail_mesh,
    _compute_smplh_verts_and_joints,
    _moving_avg,
    look_at,
    make_checker_floor,
    make_rigid_pose,
)

PANEL_W = 800
PANEL_H = 450
TOP_H = 44
SUB_H = 24
BOT_H = 36
CANVAS_W = PANEL_W * 2                           # 1600
CANVAS_H = TOP_H + SUB_H + PANEL_H + SUB_H + PANEL_H + BOT_H  # 1028
TARGET_FPS = 30


def _load_quad_fonts() -> Tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont]:
    bold_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    reg_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    bold_fp = next((p for p in bold_candidates if os.path.isfile(p)), None)
    reg_fp = next((p for p in reg_candidates if os.path.isfile(p)), bold_fp)
    if bold_fp and reg_fp:
        return (
            ImageFont.truetype(bold_fp, 19),
            ImageFont.truetype(bold_fp, 14),
            ImageFont.truetype(reg_fp, 14),
        )
    d = ImageFont.load_default()
    return d, d, d


def compute_matched_camera_track(
    gt_trans: np.ndarray,
    pred_obj: np.ndarray,
    cam_right_yaw_deg: float,
    dist_horiz: float = 3.15,
    height_offset: float = 0.78,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth tracking target and 3D camera offset matching the real tripod camera azimuth.

    In `sync_and_trim_capture_videos.py`, `u_right = [cos(theta), 0, sin(theta)]` aligns SMPL XZ
    motion with rightward pixel motion in the real video. For pyrender's OpenGL `look_at(eye, target)`:
      z_back = (eye - target) / ||eye - target||
      x_right = cross([0, 1, 0], z_back)
    Solving `cross([0, 1, 0], z_back) = [cos(theta), 0, sin(theta)]` uniquely gives:
      z_back = [-sin(theta), 0, cos(theta)] = cross(u_right, [0, 1, 0]).
    """
    mid = 0.68 * gt_trans + 0.32 * pred_obj
    mid[:, 1] = np.clip(0.58 * gt_trans[:, 1] + 0.32 * pred_obj[:, 1], 0.58, 1.12)
    centers = _moving_avg(mid.astype(np.float64), radius=24).astype(np.float32)

    th = math.radians(float(cam_right_yaw_deg))
    u_right = np.array([math.cos(th), 0.0, math.sin(th)], dtype=np.float32)
    z_back = np.array([-math.sin(th), 0.0, math.cos(th)], dtype=np.float32)
    cam_offset = (z_back * float(dist_horiz) + np.array([0.0, float(height_offset), 0.0], dtype=np.float32))
    return centers, cam_offset, u_right, z_back


class Quad3DRenderer:
    """Offscreen 16:9 (800x450) EGL renderer for Panels 2, 3, and 4."""

    def __init__(self, width: int = PANEL_W, height: int = PANEL_H):
        self.width = int(width)
        self.height = int(height)
        self.renderer = pyrender.OffscreenRenderer(self.width, self.height)
        self.cam = pyrender.PerspectiveCamera(
            yfov=np.deg2rad(38.0),
            aspectRatio=float(self.width) / float(self.height),
            znear=0.05,
            zfar=30.0,
        )
        self.key_light = pyrender.DirectionalLight(color=[1.0, 0.98, 0.95], intensity=3.2)
        self.fill_light = pyrender.DirectionalLight(color=[0.74, 0.86, 1.0], intensity=1.6)
        self.mat_gt_h = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=GT_HUMAN_RGBA, metallicFactor=0.08, roughnessFactor=0.58
        )
        self.mat_pred_h = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=PRED_HUMAN_RGBA, metallicFactor=0.08, roughnessFactor=0.52
        )

    def _base_scene(
        self,
        center: np.ndarray,
        cam_offset: np.ndarray,
        u_right: np.ndarray,
        z_back: np.ndarray,
        floor: Optional[pyrender.Mesh],
        transparent: bool,
    ) -> pyrender.Scene:
        bg = [0.0, 0.0, 0.0, 0.0] if transparent else [0.07, 0.09, 0.13, 1.0]
        sc = pyrender.Scene(bg_color=bg, ambient_light=[0.35, 0.37, 0.43])
        eye = center + cam_offset
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        sc.add(self.cam, pose=look_at(eye, center))
        # Orient lights in camera frame so shading stays consistent at any azimuth
        sc.add(self.key_light, pose=look_at(eye + 1.4 * u_right + 2.2 * up + 0.6 * z_back, center))
        sc.add(self.fill_light, pose=look_at(eye - 1.8 * u_right + 1.0 * up - 0.5 * z_back, center))
        if floor is not None:
            sc.add(floor)
        return sc

    def render_three_panels(
        self,
        gt_hv: np.ndarray,
        pred_hv: np.ndarray,
        h_faces: np.ndarray,
        obj_mesh_gt_panel: pyrender.Mesh,
        obj_mesh_pred_panel: pyrender.Mesh,
        obj_pose: np.ndarray,
        trail_mesh: Optional[pyrender.Mesh],
        center: np.ndarray,
        cam_offset: np.ndarray,
        u_right: np.ndarray,
        z_back: np.ndarray,
        floor: pyrender.Mesh,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        m_gt = pyrender.Mesh.from_trimesh(
            trimesh.Trimesh(gt_hv, h_faces, process=False), material=self.mat_gt_h, smooth=True
        )
        m_pr = pyrender.Mesh.from_trimesh(
            trimesh.Trimesh(pred_hv, h_faces, process=False), material=self.mat_pred_h, smooth=True
        )

        # Panel 2 (Top-Right): Xsens GT Human (17-IMU) + Online Pred Object
        sc2 = self._base_scene(center, cam_offset, u_right, z_back, floor, transparent=False)
        sc2.add(m_gt)
        sc2.add(obj_mesh_gt_panel, pose=obj_pose)
        rgb2, _ = self.renderer.render(sc2)

        # Panel 3 (Bottom-Left): Online IMU-HOI++ Pred + .obj + 2s trail
        sc3 = self._base_scene(center, cam_offset, u_right, z_back, floor, transparent=False)
        sc3.add(m_pr)
        sc3.add(obj_mesh_pred_panel, pose=obj_pose)
        if trail_mesh is not None:
            sc3.add(trail_mesh)
        rgb3, pr_depth = self.renderer.render(sc3)

        # Panel 4 (Bottom-Right): Depth-Aware Overlay (GT Ghost + Online Pred)
        sc4 = self._base_scene(center, cam_offset, u_right, z_back, None, transparent=True)
        sc4.add(m_gt)
        gt_rgba, gt_depth = self.renderer.render(sc4, flags=pyrender.RenderFlags.RGBA)
        gt_mask = gt_rgba[..., 3:4].astype(np.float32) / 255.0
        gt_in_front = (gt_depth > 0.0) & ((pr_depth <= 0.0) | (gt_depth < pr_depth + 0.015))
        alpha = np.where(gt_in_front[..., None], GT_GHOST_ALPHA, GT_GHOST_ALPHA * 0.45) * gt_mask
        rgb4 = np.clip(
            gt_rgba[..., :3].astype(np.float32) * alpha + rgb3.astype(np.float32) * (1.0 - alpha) + 0.5,
            0,
            255,
        ).astype(np.uint8)
        return rgb2, rgb3, rgb4

    def close(self) -> None:
        self.renderer.delete()


def compose_quad_frame(
    p1_rgb: np.ndarray,
    p2_gt: np.ndarray,
    p3_pred: np.ndarray,
    p4_ov: np.ndarray,
    seq_name: str,
    obj_cls: str,
    mesh_filename: str,
    frame_idx: int,
    total_frames: int,
    mpjpe_cm: float,
    root_cm: float,
    contact: np.ndarray,
    fonts: Tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont],
) -> np.ndarray:
    """Compose crisp 1600x1028 2x2 quad frame with non-overlapping top legend & bottom telemetry HUD."""
    f_title, f_sub, f_hud = fonts
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)

    # Top banner (y = 0..44)
    draw.rectangle([0, 0, CANVAS_W, TOP_H], fill=(18, 23, 33))
    title = f"{seq_name} ({mesh_filename})  |  Online IMU-HOI++ (7-IMU, W=60, D=10)"
    draw.text((16, 11), title, fill=(242, 246, 255), font=f_title)

    # Dynamically right-aligned legend pills (guaranteed zero clipping for any obj_cls!)
    base_cls = obj_cls.split("_")[0]
    obj_rgb = tuple(
        int(round(c * 255))
        for c in OBJ_COLORS_RGBA.get(obj_cls, OBJ_COLORS_RGBA.get(base_cls, [0.92, 0.65, 0.25, 1.0]))[:3]
    )
    legend_items = [
        ((87, 138, 214), "Xsens GT Human"),
        ((240, 163, 61), "Online Pred Human"),
        (obj_rgb, f"Pred {base_cls}.obj"),
    ]
    item_widths = []
    for _, txt in legend_items:
        bb = draw.textbbox((0, 0), txt, font=f_hud)
        tw = bb[2] - bb[0]
        item_widths.append(14 + 6 + tw)
    gap = 20
    total_lw = sum(item_widths) + gap * (len(legend_items) - 1)
    lx = CANVAS_W - 16 - total_lw
    for (col, txt), iw in zip(legend_items, item_widths):
        draw.rounded_rectangle([lx, 15, lx + 14, 29], radius=3, fill=col)
        draw.text((lx + 20, 14), txt, fill=(215, 224, 238), font=f_hud)
        lx += iw + gap

    # Row 1 sub-headers (y = 44..68)
    y_sub1 = TOP_H
    y_row1 = y_sub1 + SUB_H
    draw.rectangle([0, y_sub1, CANVAS_W, y_row1], fill=(24, 30, 42))
    draw.text((14, y_sub1 + 4), "1. Real Third-Person RGB (Synced)", fill=(130, 215, 250), font=f_sub)
    draw.text(
        (PANEL_W + 14, y_sub1 + 4),
        "2. Xsens GT Human (17-IMU) + Online Pred Object",
        fill=(130, 215, 250),
        font=f_sub,
    )

    # Row 1 panels (y = 68..518)
    canvas.paste(Image.fromarray(p1_rgb), (0, y_row1))
    canvas.paste(Image.fromarray(p2_gt), (PANEL_W, y_row1))

    # Row 2 sub-headers (y = 518..542)
    y_sub2 = y_row1 + PANEL_H
    y_row2 = y_sub2 + SUB_H
    draw.rectangle([0, y_sub2, CANVAS_W, y_row2], fill=(24, 30, 42))
    draw.text(
        (14, y_sub2 + 4),
        "3. Online IMU-HOI++ Pred (7-IMU, W=60, D=10) + 2s Trail",
        fill=(130, 215, 250),
        font=f_sub,
    )
    draw.text(
        (PANEL_W + 14, y_sub2 + 4),
        "4. Depth-Aware Overlay (GT Ghost + Online Pred)",
        fill=(130, 215, 250),
        font=f_sub,
    )

    # Row 2 panels (y = 542..992)
    canvas.paste(Image.fromarray(p3_pred), (0, y_row2))
    canvas.paste(Image.fromarray(p4_ov), (PANEL_W, y_row2))

    # Clean panel dividers
    by = y_row2 + PANEL_H  # 992
    draw.line([(PANEL_W, TOP_H), (PANEL_W, by)], fill=(54, 68, 90), width=2)
    draw.line([(0, y_sub2), (CANVAS_W, y_sub2)], fill=(54, 68, 90), width=2)
    draw.line([(0, TOP_H), (CANVAS_W, TOP_H)], fill=(42, 54, 74), width=1)
    draw.line([(0, by), (CANVAS_W, by)], fill=(42, 54, 74), width=1)

    # Bottom telemetry HUD (y = 992..1028)
    draw.rectangle([0, by, CANVAS_W, CANVAS_H], fill=(13, 17, 24))
    t_s = frame_idx / float(TARGET_FPS)
    lh, rh, om = float(contact[0]), float(contact[1]), float(contact[2])
    hud = (
        f"F {frame_idx + 1:04d}/{total_frames:04d} ({t_s:05.2f}s)   |   "
        f"MPJPE: {mpjpe_cm:4.1f}cm   |   Root: {root_cm:4.1f}cm   |   "
        f"P(L / R / Obj): {lh:.2f} / {rh:.2f} / {om:.2f}"
    )
    draw.text((16, by + 10), hud, fill=(218, 230, 246), font=f_hud)

    # Contact indicator badges on bottom right
    badge_w, badge_h, badge_gap = 88, 22, 10
    badges = [
        ("L-HAND", lh, (16, 185, 129)),
        ("R-HAND", rh, (56, 189, 248)),
        ("MOVING", om, (245, 158, 11)),
    ]
    bx = CANVAS_W - 16 - (badge_w * len(badges) + badge_gap * (len(badges) - 1))
    for lbl, val, active_col in badges:
        on = val >= 0.5
        fill_c = active_col if on else (36, 44, 58)
        txt_c = (10, 14, 20) if on else (122, 136, 158)
        draw.rounded_rectangle([bx, by + 7, bx + badge_w, by + 7 + badge_h], radius=5, fill=fill_c)
        bb = draw.textbbox((0, 0), lbl, font=f_hud)
        tw = bb[2] - bb[0]
        draw.text((bx + (badge_w - tw) // 2, by + 10), lbl, fill=txt_c, font=f_hud)
        bx += badge_w + badge_gap

    return np.asarray(canvas, dtype=np.uint8)


def grab_rgb_frame_pts(mp4_path: Path, frame_idx: int, width: int = PANEL_W, height: int = PANEL_H) -> np.ndarray:
    """Extract one exact PTS-synced RGB frame at `t = frame_idx / 30.0` (used for fast test strips)."""
    t_sec = frame_idx / float(TARGET_FPS)
    t_pre = max(0.0, t_sec - 2.0)
    t_fine = t_sec - t_pre
    cmd = [
        "ffmpeg", "-v", "error", "-threads", "2",
        "-ss", f"{t_pre:.6f}", "-i", str(mp4_path),
        "-ss", f"{t_fine:.6f}", "-frames:v", "1",
        "-vf", f"scale={width}:{height}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    n_bytes = width * height * 3
    if len(raw) < n_bytes:
        raise RuntimeError(f"Short frame decode at t={t_sec:.3f}s from {mp4_path}")
    return np.frombuffer(raw[:n_bytes], dtype=np.uint8).reshape(height, width, 3).copy()


def resolve_take_entry(manifest_path: Path, take_query: str) -> Dict[str, Any]:
    """Find take entry in `alignment_manifest.json` by `seq_name` or `take_id`."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for row in data.get("takes", []):
        if row["seq_name"] == take_query or row["take_id"] == take_query:
            return row
    raise ValueError(f"Take {take_query!r} not found in {manifest_path}")


def probe_output_mp4(mp4_path: Path) -> Dict[str, Any]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(mp4_path)]
    )
    info = json.loads(out)
    fmt = info["format"]
    vstream = next(s for s in info["streams"] if s["codec_type"] == "video")
    return {
        "mp4_duration_s": round(float(fmt["duration"]), 4),
        "mp4_width": int(vstream["width"]),
        "mp4_height": int(vstream["height"]),
        "mp4_codec": str(vstream["codec_name"]),
        "mp4_pix_fmt": str(vstream.get("pix_fmt", "")),
        "mp4_avg_frame_rate": str(vstream.get("avg_frame_rate", "")),
        "mp4_nb_frames": int(vstream["nb_frames"]) if vstream.get("nb_frames") else None,
        "mp4_size_mb": round(mp4_path.stat().st_size / (1024 * 1024), 2),
    }


def render_quad_take(
    entry: Dict[str, Any],
    out_dir: Path,
    pt_file: Optional[str] = None,
    infer_file: Optional[str] = None,
    yaw_override_deg: Optional[float] = None,
    test_strip_path: Optional[Path] = None,
    test_frames: int = 4,
) -> Dict[str, Any]:
    take_id = str(entry["take_id"])
    seq_name = str(entry["seq_name"])
    obj_cls = str(entry["obj_cls"])
    base_cls = obj_cls.split("_")[0]
    take_dir = CAPTURES_DIR / take_id
    exports_dir = take_dir / "exports"

    trimmed_rel = entry.get("trimmed_video") or entry.get("trimmed_mp4")
    trimmed_mp4 = (REPO_ROOT / trimmed_rel) if not os.path.isabs(trimmed_rel) else Path(trimmed_rel)
    if not trimmed_mp4.is_file():
        raise FileNotFoundError(f"Missing synced trimmed video: {trimmed_mp4}")

    if pt_file:
        pt_path = Path(pt_file) if Path(pt_file).is_absolute() else (exports_dir / pt_file)
    else:
        pt_path = exports_dir / entry["pt_file"]
    if infer_file:
        inf_path = Path(infer_file) if Path(infer_file).is_absolute() else (exports_dir / infer_file)
    else:
        inf_path = pt_path.with_name(f"{pt_path.stem}_infer.pt")
    if not pt_path.is_file():
        raise FileNotFoundError(f"Missing PT file: {pt_path}")
    if not inf_path.is_file():
        raise FileNotFoundError(f"Missing inference file: {inf_path}")

    src = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    inf = torch.load(str(inf_path), map_location="cpu", weights_only=False)

    mesh_ref = str(src.get("obj_mesh_path") or f"demo/profiles/meshes/{obj_cls}.obj")
    mesh_path = resolve_mesh_file(mesh_ref)
    if mesh_path is None:
        raise FileNotFoundError(f"Cannot resolve mesh {mesh_ref}")

    # Load calibrated .obj WITHOUT subtracting centroid (exact TB100 profile origin!)
    obj_tm = trimesh.load(str(mesh_path), force="mesh", process=False)
    if isinstance(obj_tm, trimesh.Scene):
        obj_tm = obj_tm.dump(concatenate=True)

    obj_name_pt = str(src.get("obj_name") or obj_cls)
    obj_rgba = OBJ_COLORS_RGBA.get(obj_name_pt, OBJ_COLORS_RGBA.get(base_cls, [0.85, 0.65, 0.25, 1.0]))
    mat_obj_gt = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=obj_rgba, metallicFactor=0.14, roughnessFactor=0.46, doubleSided=True
    )
    mat_obj_pred = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=obj_rgba, metallicFactor=0.14, roughnessFactor=0.42, doubleSided=True
    )
    m_obj_gt = pyrender.Mesh.from_trimesh(obj_tm, material=mat_obj_gt, smooth=True)
    m_obj_pr = pyrender.Mesh.from_trimesh(obj_tm, material=mat_obj_pred, smooth=True)

    gt_q = src["local_quats_xyzw"].numpy()
    gt_tr = src["trans"].numpy()
    pr_q = inf["local_quats_xyzw"].numpy()
    pr_tr = inf["root_trans"].numpy()
    obj_rot = src["obj_rot"].numpy()
    pred_obj = inf["pred_obj_trans"].numpy()
    pred_contact = inf["pred_contact"].numpy()

    T = min(len(gt_q), len(pr_q), len(obj_rot), len(pred_obj))
    pt_dur_s = T / float(TARGET_FPS)

    cam_yaw_deg = float(yaw_override_deg) if yaw_override_deg is not None else float(entry["solved_camera_yaw_deg"])
    centers, cam_offset, u_right, z_back = compute_matched_camera_track(
        gt_tr[:T], pred_obj[:T], cam_right_yaw_deg=cam_yaw_deg
    )
    floor_mesh = make_checker_floor(
        float(centers[:, 0].mean()), float(centers[:, 2].mean()), half_extent=6.5, tile=0.5
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bm = BodyModel(bm_fname=str(SMPLH_NEUTRAL_PATH), num_betas=16).to(device)
    bm.eval()
    gt_verts, gt_j22 = _compute_smplh_verts_and_joints(bm, gt_q[:T], gt_tr[:T], device)
    pr_verts, pr_j22 = _compute_smplh_verts_and_joints(bm, pr_q[:T], pr_tr[:T], device)
    h_faces = bm.f.detach().cpu().numpy().astype(np.int32)
    # Free SMPL-H body model VRAM before EGL rendering
    del bm
    if device.type == "cuda":
        torch.cuda.empty_cache()

    gt_j_rel = gt_j22 - gt_j22[:, :1, :]
    pr_j_rel = pr_j22 - pr_j22[:, :1, :]
    mpjpe_per_f = np.linalg.norm(pr_j_rel - gt_j_rel, axis=-1).mean(axis=-1) * 100.0
    root_per_f = np.linalg.norm(pr_tr[:T] - gt_tr[:T], axis=-1) * 100.0

    fonts = _load_quad_fonts()
    renderer = Quad3DRenderer(width=PANEL_W, height=PANEL_H)

    try:
        # Fast N-frame visual test-strip mode (validates camera direction & layout in ~3 seconds!)
        if test_strip_path is not None:
            test_strip_path.parent.mkdir(parents=True, exist_ok=True)
            indices = np.linspace(int(T * 0.15), int(T * 0.90), max(1, int(test_frames))).astype(int).tolist()
            frames_out = []
            for idx in indices:
                p1 = grab_rgb_frame_pts(trimmed_mp4, idx, PANEL_W, PANEL_H)
                obj_pose = make_rigid_pose(obj_rot[idx], pred_obj[idx])
                trail = _build_trail_mesh(pred_obj[max(0, idx - 60): idx + 1: 2])
                p2, p3, p4 = renderer.render_three_panels(
                    gt_verts[idx], pr_verts[idx], h_faces,
                    m_obj_gt, m_obj_pr, obj_pose, trail,
                    centers[idx], cam_offset, u_right, z_back, floor_mesh,
                )
                frames_out.append(
                    compose_quad_frame(
                        p1, p2, p3, p4,
                        seq_name, obj_cls, mesh_path.name,
                        idx, T, float(mpjpe_per_f[idx]), float(root_per_f[idx]), pred_contact[idx], fonts,
                    )
                )
            tw = 1280
            th = int(round(CANVAS_H * (tw / float(CANVAS_W))))
            strip = Image.new("RGB", (tw, th * len(frames_out)), (13, 17, 24))
            for k, fr in enumerate(frames_out):
                strip.paste(Image.fromarray(fr).resize((tw, th), Image.LANCZOS), (0, k * th))
            strip.save(str(test_strip_path), quality=90)
            print(
                f"[TEST STRIP] Saved {test_strip_path} ({len(frames_out)} frames, yaw={cam_yaw_deg:+.2f} deg, "
                f"MPJPE={mpjpe_per_f.mean():.2f}cm, Root={root_per_f.mean():.2f}cm)",
                flush=True,
            )
            return {
                "seq_name": seq_name,
                "take_id": take_id,
                "test_strip": str(test_strip_path),
                "mean_mpjpe_cm": round(float(mpjpe_per_f.mean()), 2),
                "mean_root_err_cm": round(float(root_per_f.mean()), 2),
                "cam_yaw_deg": round(cam_yaw_deg, 2),
            }

        # Full 30 FPS quad video rendering
        out_dir.mkdir(parents=True, exist_ok=True)
        sb_dir = out_dir / "storyboards"
        sb_dir.mkdir(parents=True, exist_ok=True)

        out_mp4 = out_dir / f"{base_cls}_{seq_name}_quad.mp4"
        sb_jpg = sb_dir / f"{base_cls}_{seq_name}_quad_storyboard.jpg"
        stats_json = out_dir / f"stats_{seq_name}.json"

        # Stream PTS-resampled 30 FPS 800x450 real RGB frames from trimmed_mp4
        dec_cmd = [
            "ffmpeg", "-v", "error", "-threads", "2",
            "-i", str(trimmed_mp4),
            "-vf", f"fps={TARGET_FPS},scale={PANEL_W}:{PANEL_H}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=PANEL_W * PANEL_H * 3 * 4)
        assert dec_proc.stdout is not None

        fd_mp4, tmp_mp4_str = tempfile.mkstemp(prefix=f".tmp_{seq_name}_", suffix=".mp4", dir=str(out_dir))
        os.close(fd_mp4)
        tmp_mp4 = Path(tmp_mp4_str)

        enc_cmd = [
            "ffmpeg", "-y", "-v", "error", "-threads", "4",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{CANVAS_W}x{CANVAS_H}", "-r", str(TARGET_FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "19",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(tmp_mp4),
        ]
        enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, bufsize=CANVAS_W * CANVAS_H * 3 * 2)
        assert enc_proc.stdin is not None

        frame_bytes = PANEL_W * PANEL_H * 3
        sb_indices = set(np.linspace(int(T * 0.08), int(T * 0.92), 6).astype(int).tolist())
        sb_frames: List[np.ndarray] = []
        last_rgb = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
        decoded_frames = 0
        held_frames = 0

        t0 = time.monotonic()
        try:
            for i in range(T):
                buf = dec_proc.stdout.read(frame_bytes)
                if len(buf) == frame_bytes:
                    p1_rgb = np.frombuffer(buf, dtype=np.uint8).reshape(PANEL_H, PANEL_W, 3)
                    last_rgb = p1_rgb
                    decoded_frames += 1
                else:
                    p1_rgb = last_rgb
                    held_frames += 1

                obj_pose = make_rigid_pose(obj_rot[i], pred_obj[i])
                trail = _build_trail_mesh(pred_obj[max(0, i - 60): i + 1: 2])
                p2, p3, p4 = renderer.render_three_panels(
                    gt_verts[i], pr_verts[i], h_faces,
                    m_obj_gt, m_obj_pr, obj_pose, trail,
                    centers[i], cam_offset, u_right, z_back, floor_mesh,
                )
                quad_rgb = compose_quad_frame(
                    p1_rgb, p2, p3, p4,
                    seq_name, obj_cls, mesh_path.name,
                    i, T, float(mpjpe_per_f[i]), float(root_per_f[i]), pred_contact[i], fonts,
                )
                enc_proc.stdin.write(quad_rgb.tobytes())
                if i in sb_indices:
                    sb_frames.append(quad_rgb.copy())
                if (i + 1) % 300 == 0 or (i + 1) == T:
                    el = time.monotonic() - t0
                    print(
                        f"  [{seq_name}] {i + 1}/{T} frames ({(i + 1) / max(el, 1e-3):.1f} fps)",
                        flush=True,
                    )

            enc_proc.stdin.close()
            enc_rc = enc_proc.wait()
            dec_proc.stdout.close()
            try:
                dec_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                dec_proc.terminate()
                dec_proc.wait(timeout=5)
            if enc_rc != 0:
                raise RuntimeError(f"ffmpeg encode failed (rc={enc_rc}) for {out_mp4}")
            os.replace(str(tmp_mp4), str(out_mp4))
        except Exception:
            if tmp_mp4.exists():
                tmp_mp4.unlink()
            try:
                dec_proc.kill()
            except Exception:
                pass
            try:
                enc_proc.kill()
            except Exception:
                pass
            raise

        # Save 6-frame storyboard atomically
        if sb_frames:
            tw = 1280
            th = int(round(CANVAS_H * (tw / float(CANVAS_W))))
            board = Image.new("RGB", (tw, th * len(sb_frames)), (13, 17, 24))
            for k, fr in enumerate(sb_frames):
                board.paste(Image.fromarray(fr).resize((tw, th), Image.LANCZOS), (0, k * th))
            fd_sb, tmp_sb = tempfile.mkstemp(prefix=f".tmp_sb_{seq_name}_", suffix=".jpg", dir=str(sb_dir))
            os.close(fd_sb)
            try:
                board.save(tmp_sb, format="JPEG", quality=88)
                os.replace(tmp_sb, str(sb_jpg))
            except Exception:
                if os.path.exists(tmp_sb):
                    os.remove(tmp_sb)
                raise

        probe = probe_output_mp4(out_mp4)
        elapsed = time.monotonic() - t0
        stat = {
            "take_id": take_id,
            "seq_name": seq_name,
            "obj_cls": base_cls,
            "obj_name_pt": obj_name_pt,
            "pt_file": pt_path.name,
            "infer_file": inf_path.name,
            "obj_mesh_path": str(mesh_path.relative_to(REPO_ROOT)),
            "trimmed_rgb_mp4": str(trimmed_mp4.relative_to(REPO_ROOT)),
            "quad_mp4": str(out_mp4.relative_to(REPO_ROOT)),
            "storyboard_jpg": str(sb_jpg.relative_to(REPO_ROOT)),
            "num_frames": T,
            "pt_duration_s": round(pt_dur_s, 4),
            "decoded_rgb_frames": decoded_frames,
            "held_rgb_frames": held_frames,
            "cam_yaw_deg": round(cam_yaw_deg, 2),
            "mean_mpjpe_cm": round(float(mpjpe_per_f.mean()), 2),
            "mean_root_err_cm": round(float(root_per_f.mean()), 2),
            "hand_contact_pct": round(float(((pred_contact[:T, 0] >= 0.5) | (pred_contact[:T, 1] >= 0.5)).mean() * 100.0), 1),
            "obj_move_pct": round(float((pred_contact[:T, 2] >= 0.5).mean() * 100.0), 1),
            "render_s": round(elapsed, 1),
            "duration_err_s": round(probe["mp4_duration_s"] - pt_dur_s, 4),
            **probe,
        }

        fd_j, tmp_j = tempfile.mkstemp(prefix=f".tmp_stats_{seq_name}_", suffix=".json", dir=str(out_dir))
        os.close(fd_j)
        try:
            with open(tmp_j, "w", encoding="utf-8") as fh:
                json.dump(stat, fh, indent=2)
            os.replace(tmp_j, str(stats_json))
        except Exception:
            if os.path.exists(tmp_j):
                os.remove(tmp_j)
            raise

        print(
            f"[DONE] {seq_name} -> {out_mp4.name} ({probe['mp4_width']}x{probe['mp4_height']} "
            f"{probe['mp4_duration_s']:.3f}s err={stat['duration_err_s']:+.4f}s, {probe['mp4_size_mb']}MB) | "
            f"MPJPE={stat['mean_mpjpe_cm']}cm Root={stat['mean_root_err_cm']}cm | "
            f"yaw={cam_yaw_deg:+.1f} deg | {elapsed:.1f}s",
            flush=True,
        )
        return stat
    finally:
        renderer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 2x2 quad-view synced RGB + online IMU-HOI++ demo video.")
    ap.add_argument("--take", required=True, help="Take seq_name (e.g. badmin_006) or take_id.")
    ap.add_argument("--pt-file", default=None, help="Optional explicit .pt filename (e.g. badmin_006_handle.pt).")
    ap.add_argument("--infer-file", default=None, help="Optional explicit *_infer.pt filename.")
    ap.add_argument(
        "--manifest",
        default="demo/captures/videos/capture_trimmed/alignment_manifest.json",
        help="Path to alignment_manifest.json.",
    )
    ap.add_argument(
        "--out-dir",
        default="demo/captures/videos/quad_demo_videos",
        help="Output directory for quad MP4s, storyboards, and per-take stats_*.json.",
    )
    ap.add_argument("--yaw-deg", type=float, default=None, help="Optional manual override for 3D camera yaw (deg).")
    ap.add_argument("--test-strip", default=None, help="If set, only render an N-frame test strip JPG and exit.")
    ap.add_argument("--test-frames", type=int, default=4, help="Number of frames in --test-strip mode.")
    args = ap.parse_args()

    manifest_path = (REPO_ROOT / args.manifest) if not os.path.isabs(args.manifest) else Path(args.manifest)
    out_dir = (REPO_ROOT / args.out_dir) if not os.path.isabs(args.out_dir) else Path(args.out_dir)
    test_strip_path = Path(args.test_strip) if args.test_strip else None

    entry = resolve_take_entry(manifest_path, args.take)
    render_quad_take(
        entry=entry,
        out_dir=out_dir,
        pt_file=args.pt_file,
        infer_file=args.infer_file,
        yaw_override_deg=args.yaw_deg,
        test_strip_path=test_strip_path,
        test_frames=args.test_frames,
    )


if __name__ == "__main__":
    main()
