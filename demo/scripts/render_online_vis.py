"""Render 3-panel 30 FPS online IMU-HOI++ visualization videos with calibrated .obj meshes.

Panels (left -> right):
  1. Xsens GT Human + Online Pred Object (.obj at TB100 rot + online pred pos)
  2. Online IMU-HOI++ Pred (7-IMU, W=60, D=10): Pred Human + Pred Object + 2s trail
  3. Depth-Aware Overlay (Xsens GT ghost + Online Pred Human & Object)

Uses exact .obj origin (0,0,0) = TB100 center (NO centroid subtraction).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import torch
import trimesh
import pyrender
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_ROOT = REPO_ROOT / "demo"
for p in (str(DEMO_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.config import CAPTURES_DIR, SMPLH_NEUTRAL_PATH, resolve_mesh_file
from human_body_prior.body_model.body_model import BodyModel

OBJ_COLORS_RGBA: Dict[str, List[float]] = {
    "chair": [0.36, 0.55, 0.74, 1.0],
    "monitor": [0.22, 0.25, 0.30, 1.0],
    "box": [0.20, 0.23, 0.26, 1.0],
    "bag": [0.56, 0.59, 0.62, 1.0],
    "badmin": [0.92, 0.76, 0.18, 1.0],
    "mob": [0.72, 0.58, 0.38, 1.0],
}

OBJ_PRED_ACCENT_RGBA = [0.96, 0.42, 0.16, 1.0]
GT_HUMAN_RGBA = [0.34, 0.54, 0.84, 1.0]
PRED_HUMAN_RGBA = [0.94, 0.64, 0.24, 1.0]
GT_GHOST_ALPHA = 0.42


def _load_fonts() -> Tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont]:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for fp in candidates:
        if os.path.isfile(fp):
            return (
                ImageFont.truetype(fp, 20),
                ImageFont.truetype(fp, 15),
                ImageFont.truetype(fp, 14),
            )
    d = ImageFont.load_default()
    return d, d, d


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    z = eye - target
    z /= np.linalg.norm(z) + 1e-12
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(np.array([1.0, 0.0, 0.0]), z)
    x /= np.linalg.norm(x) + 1e-12
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float32)
    T[:3, 0] = x
    T[:3, 1] = y
    T[:3, 2] = z
    T[:3, 3] = eye
    return T


def make_rigid_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.astype(np.float32)
    T[:3, 3] = t.astype(np.float32)
    return T


def make_checker_floor(cx: float, cz: float, half_extent: float = 4.5, tile: float = 0.5) -> pyrender.Mesh:
    verts, faces, colors = [], [], []
    idx = 0
    x_min = np.floor((cx - half_extent) / tile) * tile
    z_min = np.floor((cz - half_extent) / tile) * tile
    n = int(round((2.0 * half_extent) / tile))
    for ix in range(n):
        x0 = x_min + ix * tile
        for iz in range(n):
            z0 = z_min + iz * tile
            col = [36, 44, 58, 255] if (ix + iz) % 2 == 0 else [28, 35, 48, 255]
            verts.extend([
                [x0, 0.0, z0],
                [x0 + tile, 0.0, z0],
                [x0 + tile, 0.0, z0 + tile],
                [x0, 0.0, z0 + tile],
            ])
            faces.extend([[idx, idx + 2, idx + 1], [idx, idx + 3, idx + 2]])
            colors.extend([col] * 4)
            idx += 4
    tm = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        vertex_colors=np.asarray(colors, dtype=np.uint8),
        process=False,
    )
    mat = pyrender.MetallicRoughnessMaterial(metallicFactor=0.0, roughnessFactor=0.95)
    return pyrender.Mesh.from_trimesh(tm, material=mat, smooth=False)


def _moving_avg(arr: np.ndarray, radius: int = 18) -> np.ndarray:
    if len(arr) <= 1 or radius <= 0:
        return arr.copy()
    k = 2 * radius + 1
    pad = np.pad(arr, ((radius, radius), (0, 0)), mode="edge")
    csum = np.cumsum(np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), pad]), axis=0)
    return (csum[k:] - csum[:-k]) / float(k)


def _compute_smplh_verts_and_joints(
    bm: BodyModel,
    local_quats_xyzw: np.ndarray,
    root_trans: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute SMPL-H [T, 6890, 3] vertices and [T, 22, 3] body joints from [T, 52, 4] xyzw quats."""
    T = int(local_quats_xyzw.shape[0])
    q_flat = local_quats_xyzw.reshape(-1, 4).astype(np.float64)
    nrm = np.linalg.norm(q_flat, axis=-1, keepdims=True)
    q_flat = np.where(nrm > 1e-8, q_flat / np.maximum(nrm, 1e-8), np.array([0.0, 0.0, 0.0, 1.0]))
    aa = Rotation.from_quat(q_flat).as_rotvec().reshape(T, 52, 3).astype(np.float32)

    verts_out = np.empty((T, 6890, 3), dtype=np.float32)
    jnts_out = np.empty((T, 22, 3), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, T, batch_size):
            e = min(T, s + batch_size)
            aa_t = torch.from_numpy(aa[s:e]).to(device)
            tr_t = torch.from_numpy(root_trans[s:e].astype(np.float32)).to(device)
            out = bm(
                root_orient=aa_t[:, 0, :],
                pose_body=aa_t[:, 1:22, :].reshape(e - s, 63),
                pose_hand=aa_t[:, 22:52, :].reshape(e - s, 90),
                trans=tr_t,
            )
            verts_out[s:e] = out.v.detach().cpu().numpy()
            jnts_out[s:e] = out.Jtr[:, :22, :].detach().cpu().numpy()
    return verts_out, jnts_out


def _compute_camera_track(
    gt_trans: np.ndarray,
    pred_obj: np.ndarray,
    gt_local_quats: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth tracking center + consistent front-3/4 viewing offset based on subject facing."""
    mid = 0.65 * gt_trans + 0.35 * pred_obj
    mid[:, 1] = np.clip(0.55 * gt_trans[:, 1] + 0.35 * pred_obj[:, 1], 0.55, 1.15)
    centers = _moving_avg(mid.astype(np.float64), radius=24).astype(np.float32)

    # Estimate mean subject forward vector from root orientation (+Z in SMPL)
    root_R = Rotation.from_quat(gt_local_quats[:, 0, :].astype(np.float64)).as_matrix()
    fwd = root_R[:, :, 2].mean(axis=0)
    fwd[1] = 0.0
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-4:
        fwd = np.array([0.0, 0.0, 1.0])
    else:
        fwd /= fn
    right = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    right /= np.linalg.norm(right) + 1e-8

    # Camera sits cinematic front-right 3/4 (+2.60m forward, +1.45m right, +0.78m height)
    cam_offset = (fwd * 2.60 + right * 1.45 + np.array([0.0, 0.78, 0.0])).astype(np.float32)
    return centers, cam_offset


def _build_trail_mesh(pts: np.ndarray, radius: float = 0.008) -> Optional[pyrender.Mesh]:
    """Vectorized 4-sided tube ribbon along 3D trajectory points (~0.15ms per frame)."""
    if pts is None or len(pts) < 2:
        return None
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    keep_mask = np.concatenate([[True], diffs >= 0.006])
    arr = pts[keep_mask].astype(np.float32)
    if len(arr) < 2:
        return None
    N = len(arr)
    tangents = np.zeros_like(arr)
    tangents[0] = arr[1] - arr[0]
    tangents[-1] = arr[-1] - arr[-2]
    if N > 2:
        tangents[1:-1] = arr[2:] - arr[:-2]
    tnorm = np.linalg.norm(tangents, axis=-1, keepdims=True)
    tangents = tangents / np.maximum(tnorm, 1e-6)
    up = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), tangents.shape)
    alt = np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float32), tangents.shape)
    ref = np.where(np.abs(tangents[:, 1:2]) < 0.92, up, alt)
    u = np.cross(tangents, ref)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-6)
    v = np.cross(tangents, u)
    # 4 vertices per ring (diamond tube cross-section)
    r = np.float32(radius)
    rings = np.stack([arr + r * u, arr + r * v, arr - r * u, arr - r * v], axis=1)  # [N, 4, 3]
    verts = rings.reshape(-1, 3)
    idx = np.arange(N - 1, dtype=np.int32)[:, None] * 4
    c = np.arange(4, dtype=np.int32)[None, :]
    cn = (c + 1) % 4
    f1 = np.stack([idx + c, idx + cn, idx + 4 + cn], axis=-1)
    f2 = np.stack([idx + c, idx + 4 + cn, idx + 4 + c], axis=-1)
    faces = np.concatenate([f1.reshape(-1, 3), f2.reshape(-1, 3)], axis=0)
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.68, 0.50, 0.98, 0.88],
        metallicFactor=0.0,
        roughnessFactor=0.6,
        doubleSided=True,
    )
    return pyrender.Mesh.from_trimesh(tm, material=mat, smooth=False)


class OnlineTriptychRenderer:
    def __init__(self, panel_size: int = 512):
        self.panel_size = int(panel_size)
        self.renderer = pyrender.OffscreenRenderer(self.panel_size, self.panel_size)
        self.cam = pyrender.PerspectiveCamera(yfov=np.deg2rad(38.0), aspectRatio=1.0, znear=0.05, zfar=30.0)
        self.key_light = pyrender.DirectionalLight(color=[1.0, 0.98, 0.95], intensity=3.2)
        self.fill_light = pyrender.DirectionalLight(color=[0.74, 0.86, 1.0], intensity=1.6)
        self.mat_gt_h = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=GT_HUMAN_RGBA, metallicFactor=0.08, roughnessFactor=0.58
        )
        self.mat_pred_h = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=PRED_HUMAN_RGBA, metallicFactor=0.08, roughnessFactor=0.52
        )

    def _base_scene(self, center: np.ndarray, cam_offset: np.ndarray, floor: Optional[pyrender.Mesh], transparent: bool):
        bg = [0.0, 0.0, 0.0, 0.0] if transparent else [0.07, 0.09, 0.13, 1.0]
        sc = pyrender.Scene(bg_color=bg, ambient_light=[0.34, 0.36, 0.42])
        eye = center + cam_offset
        cam_pose = look_at(eye, center)
        sc.add(self.cam, pose=cam_pose)
        sc.add(self.key_light, pose=look_at(eye + np.array([1.2, 2.2, 1.0], dtype=np.float32), center))
        sc.add(self.fill_light, pose=look_at(eye + np.array([-1.8, 1.0, -1.2], dtype=np.float32), center))
        if floor is not None:
            sc.add(floor)
        return sc

    def render_frame(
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
        floor: pyrender.Mesh,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        m_gt = pyrender.Mesh.from_trimesh(trimesh.Trimesh(gt_hv, h_faces, process=False), material=self.mat_gt_h, smooth=True)
        m_pr = pyrender.Mesh.from_trimesh(trimesh.Trimesh(pred_hv, h_faces, process=False), material=self.mat_pred_h, smooth=True)

        # Panel 1: Xsens GT Human (17-IMU Ref) + Initial t=0 Object Anchor
        sc1 = self._base_scene(center, cam_offset, floor, transparent=False)
        sc1.add(m_gt)
        sc1.add(obj_mesh_gt_panel, pose=obj_pose)
        rgb1, _ = self.renderer.render(sc1)

        # Panel 2: Online IMU-HOI++ Pred Human + Pred .obj (realistic color) + 2s trail
        sc2 = self._base_scene(center, cam_offset, floor, transparent=False)
        sc2.add(m_pr)
        sc2.add(obj_mesh_pred_panel, pose=obj_pose)
        if trail_mesh is not None:
            sc2.add(trail_mesh)
        rgb2, pr_depth = self.renderer.render(sc2)

        # Panel 3: Depth-Aware Overlay (GT Human ghost + Online Pred Human & Object)
        sc3 = self._base_scene(center, cam_offset, None, transparent=True)
        sc3.add(m_gt)
        gt_rgba, gt_depth = self.renderer.render(sc3, flags=pyrender.RenderFlags.RGBA)
        gt_mask = gt_rgba[..., 3:4].astype(np.float32) / 255.0
        gt_in_front = (gt_depth > 0.0) & ((pr_depth <= 0.0) | (gt_depth < pr_depth + 0.015))
        alpha = np.where(gt_in_front[..., None], GT_GHOST_ALPHA, GT_GHOST_ALPHA * 0.45) * gt_mask
        ov = np.clip(gt_rgba[..., :3].astype(np.float32) * alpha + rgb2.astype(np.float32) * (1.0 - alpha) + 0.5, 0, 255).astype(np.uint8)
        return rgb1, rgb2, ov

    def close(self) -> None:
        self.renderer.delete()


def compose_frame(
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    seq_name: str,
    obj_cls: str,
    frame_idx: int,
    total_frames: int,
    mpjpe_cm: float,
    root_cm: float,
    contact: np.ndarray,
    fonts: Tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont],
) -> np.ndarray:
    f_title, f_sub, f_hud = fonts
    P = p1.shape[0]
    W = P * 3
    top_h, sub_h, bot_h = 42, 26, 34
    H = top_h + sub_h + P + bot_h

    canvas = Image.new("RGB", (W, H), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (14, 11),
        f"{seq_name} ({obj_cls}.obj) | Online IMU-HOI++ (7-IMU, W=60, D=10)",
        fill=(242, 246, 255),
        font=f_title,
    )
    # Legend pills on top right (strictly non-overlapping for panel_size >= 448)
    obj_rgb = tuple(
        int(round(c * 255))
        for c in OBJ_COLORS_RGBA.get(obj_cls, OBJ_COLORS_RGBA.get(obj_cls.split("_")[0], [0.92, 0.65, 0.25, 1.0]))[:3]
    )
    lx = W - 490
    for col, txt in [
        ((87, 138, 214), "Xsens GT Human"),
        ((240, 163, 61), "Online Pred Human"),
        (obj_rgb, f"Pred {obj_cls}.obj"),
    ]:
        draw.rectangle([lx, 14, lx + 13, 27], fill=col)
        draw.text((lx + 18, 12), txt, fill=(210, 220, 235), font=f_hud)
        lx += 162

    subs = [
        "1. Xsens GT Human + Pred Object (.obj)",
        "2. Online Pred (7-IMU) + .obj + 2s Trail",
        "3. Overlay: GT Human Ghost + Online Pred",
    ]
    for i, st in enumerate(subs):
        draw.rectangle([i * P, top_h, (i + 1) * P - 1, top_h + sub_h - 1], fill=(24, 30, 42))
        draw.text((i * P + 12, top_h + 4), st, fill=(130, 215, 250), font=f_sub)

    canvas.paste(Image.fromarray(p1), (0, top_h + sub_h))
    canvas.paste(Image.fromarray(p2), (P, top_h + sub_h))
    canvas.paste(Image.fromarray(p3), (2 * P, top_h + sub_h))

    # Divider lines
    draw.line([(P, top_h), (P, top_h + sub_h + P)], fill=(50, 62, 82), width=2)
    draw.line([(2 * P, top_h), (2 * P, top_h + sub_h + P)], fill=(50, 62, 82), width=2)

    # Bottom telemetry HUD (compact so it never touches right contact pills)
    by = top_h + sub_h + P
    draw.rectangle([0, by, W, H], fill=(14, 18, 25))
    t_s = frame_idx / 30.0
    lh, rh, om = float(contact[0]), float(contact[1]), float(contact[2])
    hud = (
        f"F {frame_idx + 1:04d}/{total_frames:04d} ({t_s:05.2f}s)  |  "
        f"MPJPE: {mpjpe_cm:4.1f}cm  |  Root: {root_cm:4.1f}cm  |  "
        f"P(L/R/Obj): {lh:.2f} / {rh:.2f} / {om:.2f}"
    )
    draw.text((14, by + 9), hud, fill=(215, 228, 245), font=f_hud)

    # Visual contact indicator badges at bottom right
    bx = W - 296
    for lbl, val, active_col in [
        ("L-HAND", lh, (16, 185, 129)),
        ("R-HAND", rh, (56, 189, 248)),
        ("MOVING", om, (245, 158, 11)),
    ]:
        on = val >= 0.5
        fill_c = active_col if on else (38, 46, 60)
        txt_c = (12, 16, 22) if on else (120, 134, 155)
        draw.rounded_rectangle([bx, by + 6, bx + 86, by + 28], radius=5, fill=fill_c)
        draw.text((bx + 11, by + 9), lbl, fill=txt_c, font=f_hud)
        bx += 94

    return np.asarray(canvas, dtype=np.uint8)


def render_take(
    take_dir: Path,
    out_mp4: Path,
    storyboard_jpg: Optional[Path],
    bm: BodyModel,
    renderer: OnlineTriptychRenderer,
    device: torch.device,
    fonts: Tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont],
    pt_file: Optional[str] = None,
    infer_file: Optional[str] = None,
) -> dict:
    exports_dir = take_dir / "exports"
    if pt_file:
        pt_path = Path(pt_file) if Path(pt_file).is_absolute() else (exports_dir / pt_file)
    else:
        pts = sorted(p for p in exports_dir.glob("*.pt") if not p.name.startswith(".") and not p.stem.endswith("_infer"))
        if not pts:
            raise FileNotFoundError(f"No exported .pt in {exports_dir}")
        pt_path = pts[0]
    if infer_file:
        inf_path = Path(infer_file) if Path(infer_file).is_absolute() else (exports_dir / infer_file)
    else:
        inf_path = pt_path.with_name(f"{pt_path.stem}_infer.pt")
    if not inf_path.is_file():
        raise FileNotFoundError(f"Missing online inference file {inf_path}; run bind_and_infer_captures.py first.")

    src = torch.load(str(pt_path), map_location="cpu")
    inf = torch.load(str(inf_path), map_location="cpu")

    seq_name = str(src.get("seq_name") or pt_path.stem)
    obj_cls = str(src.get("obj_name") or "box")
    base_cls = obj_cls.split("_")[0]
    mesh_ref = str(src.get("obj_mesh_path") or f"demo/profiles/meshes/{obj_cls}.obj")
    mesh_path = resolve_mesh_file(mesh_ref)
    if mesh_path is None:
        raise FileNotFoundError(f"Cannot resolve mesh {mesh_ref}")

    # Load calibrated .obj WITHOUT subtracting centroid (exact profile origin!)
    obj_tm = trimesh.load(str(mesh_path), force="mesh", process=False)
    if isinstance(obj_tm, trimesh.Scene):
        obj_tm = obj_tm.dump(concatenate=True)

    obj_rgba = OBJ_COLORS_RGBA.get(obj_cls, OBJ_COLORS_RGBA.get(base_cls, [0.85, 0.65, 0.25, 1.0]))
    mat_obj_gt = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=obj_rgba,
        metallicFactor=0.14,
        roughnessFactor=0.46,
        doubleSided=True,
    )
    mat_obj_pred = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=obj_rgba,
        metallicFactor=0.14,
        roughnessFactor=0.42,
        doubleSided=True,
    )
    m_obj_gt = pyrender.Mesh.from_trimesh(obj_tm, material=mat_obj_gt, smooth=True)
    m_obj_pr = pyrender.Mesh.from_trimesh(obj_tm, material=mat_obj_pred, smooth=True)

    gt_q = src["local_quats_xyzw"].numpy()
    gt_tr = src["trans"].numpy()
    pr_q = inf["local_quats_xyzw"].numpy()
    pr_tr = inf["root_trans"].numpy()
    obj_rot = src["obj_rot"].numpy()          # [T, 3, 3]
    pred_obj = inf["pred_obj_trans"].numpy()  # [T, 3]
    pred_contact = inf["pred_contact"].numpy()  # [T, 3]

    T = min(len(gt_q), len(pr_q), len(obj_rot), len(pred_obj))
    gt_verts, gt_j22 = _compute_smplh_verts_and_joints(bm, gt_q[:T], gt_tr[:T], device)
    pr_verts, pr_j22 = _compute_smplh_verts_and_joints(bm, pr_q[:T], pr_tr[:T], device)
    h_faces = bm.f.detach().cpu().numpy().astype(np.int32)

    # Align root for MPJPE (22 body joints) + global root error
    gt_j_rel = gt_j22 - gt_j22[:, :1, :]
    pr_j_rel = pr_j22 - pr_j22[:, :1, :]
    mpjpe_per_f = np.linalg.norm(pr_j_rel - gt_j_rel, axis=-1).mean(axis=-1) * 100.0
    root_per_f = np.linalg.norm(pr_tr[:T] - gt_tr[:T], axis=-1) * 100.0

    centers, cam_offset = _compute_camera_track(gt_tr[:T], pred_obj[:T], gt_q[:T])
    floor_mesh = make_checker_floor(float(centers[:, 0].mean()), float(centers[:, 2].mean()), half_extent=6.0, tile=0.5)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    P = renderer.panel_size
    W, H = P * 3, 42 + 26 + P + 34

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30",
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    # Pick 6 active storyboard frames evenly across the take (biasing toward active motion)
    sb_indices = set(np.linspace(int(T * 0.08), int(T * 0.92), 6).astype(int).tolist())
    sb_frames: List[np.ndarray] = []

    t0 = time.monotonic()
    for i in range(T):
        obj_pose = make_rigid_pose(obj_rot[i], pred_obj[i])
        trail = _build_trail_mesh(pred_obj[max(0, i - 60): i + 1: 2])
        p1, p2, p3 = renderer.render_frame(
            gt_verts[i], pr_verts[i], h_faces,
            m_obj_gt, m_obj_pr, obj_pose, trail,
            centers[i], cam_offset, floor_mesh,
        )
        frame_rgb = compose_frame(
            p1, p2, p3, seq_name, obj_cls, i, T,
            float(mpjpe_per_f[i]), float(root_per_f[i]), pred_contact[i], fonts,
        )
        proc.stdin.write(frame_rgb.tobytes())
        if i in sb_indices:
            sb_frames.append(frame_rgb)
        if (i + 1) % 400 == 0 or (i + 1) == T:
            el = time.monotonic() - t0
            print(f"    [{seq_name}] {i + 1}/{T} frames ({(i + 1) / max(el, 1e-3):.1f} fps)", flush=True)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc} for {out_mp4}")

    if storyboard_jpg is not None and sb_frames:
        storyboard_jpg.parent.mkdir(parents=True, exist_ok=True)
        # Stack 6 widescreen frames vertically resized to 1200px width
        tw = 1200
        th = int(round(H * (tw / W)))
        board = Image.new("RGB", (tw, th * len(sb_frames)), (14, 18, 25))
        for k, fr in enumerate(sb_frames):
            im = Image.fromarray(fr).resize((tw, th), Image.LANCZOS)
            board.paste(im, (0, k * th))
        board.save(str(storyboard_jpg), quality=88)

    elapsed = time.monotonic() - t0
    return {
        "take_id": take_dir.name,
        "seq_name": seq_name,
        "obj_cls": obj_cls,
        "num_frames": T,
        "duration_s": round(T / 30.0, 1),
        "mean_mpjpe_cm": round(float(mpjpe_per_f.mean()), 2),
        "mean_root_err_cm": round(float(root_per_f.mean()), 2),
        "render_s": round(elapsed, 1),
        "mp4_path": str(out_mp4),
        "storyboard_jpg": str(storyboard_jpg) if storyboard_jpg else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", nargs="*", default=[], help="Specific take_id or seq_name values to render")
    ap.add_argument("--one-per-object", action="store_true", help="Render 1 representative take per object class")
    ap.add_argument("--all", action="store_true", help="Render all captured takes")
    ap.add_argument("--panel-size", type=int, default=512)
    ap.add_argument("--pt-file", type=str, default=None, help="Explicit .pt filename or path (when rendering a single take)")
    ap.add_argument("--infer-file", type=str, default=None, help="Explicit *_infer.pt filename or path")
    ap.add_argument("--out-name", type=str, default=None, help="Explicit output mp4 stem (when rendering a single take)")
    ap.add_argument("--out-dir", type=Path, default=CAPTURES_DIR / "vis_online_videos")
    ap.add_argument("--storyboard-dir", type=Path, default=None)
    args = ap.parse_args()

    all_takes = sorted(p for p in CAPTURES_DIR.iterdir() if p.is_dir() and p.name != "videos" and (p / "session_meta.json").is_file())
    summary_path = CAPTURES_DIR / "online_inference_summary.json"
    summary_map = {}
    if summary_path.is_file():
        sdata = json.loads(summary_path.read_text(encoding="utf-8"))
        for row in sdata.get("takes", []):
            summary_map[row["take_id"]] = row

    selected: List[Path] = []
    if args.all:
        selected = all_takes
    elif args.takes:
        wanted = set(args.takes)
        for td in all_takes:
            meta = json.loads((td / "session_meta.json").read_text(encoding="utf-8"))
            if td.name in wanted or str(meta.get("seq_name")) in wanted:
                selected.append(td)
    elif args.one_per_object:
        # Pick the take with lowest root error & rich object travel for each of the 6 object classes
        by_cls: Dict[str, List[Tuple[float, Path]]] = {}
        for td in all_takes:
            meta = json.loads((td / "session_meta.json").read_text(encoding="utf-8"))
            cls = str(meta.get("obj_name") or str(meta.get("seq_name", "")).split("_")[0].lower())
            info = summary_map.get(td.name, {})
            # Prefer moderate length (35-65s), low root error, strong object motion & hand contact
            score = (
                -float(info.get("root_err_cm", 15.0))
                + 0.35 * float(info.get("hand_contact_pct", 30.0))
                + 2.0 * min(3.0, float(info.get("obj_max_disp_m", 1.0)))
                - 0.05 * max(0.0, float(info.get("duration_s", 50.0)) - 60.0)
            )
            by_cls.setdefault(cls, []).append((score, td))
        for cls in ("box", "badmin", "bag", "chair", "mob", "monitor"):
            cands = by_cls.get(cls) or []
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                selected.append(cands[0][1])
    else:
        raise SystemExit("Specify --one-per-object, --all, or --takes ...")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bm = BodyModel(bm_fname=str(SMPLH_NEUTRAL_PATH), num_betas=16).to(device)
    bm.eval()
    renderer = OnlineTriptychRenderer(panel_size=args.panel_size)
    fonts = _load_fonts()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    try:
        for idx, td in enumerate(selected, 1):
            meta = json.loads((td / "session_meta.json").read_text(encoding="utf-8"))
            sn = str(meta.get("seq_name") or td.name)
            cls = str(meta.get("obj_name") or sn.split("_")[0].lower())
            stem = args.out_name if (args.out_name and len(selected) == 1) else f"{cls}_{sn}_online"
            out_mp4 = args.out_dir / f"{stem}.mp4"
            sb_jpg = (args.storyboard_dir / f"{stem}_storyboard.jpg") if args.storyboard_dir else None
            print(f"[{idx}/{len(selected)}] Rendering {cls} ({sn}) -> {out_mp4.name} ...", flush=True)
            stat = render_take(
                td, out_mp4, sb_jpg, bm, renderer, device, fonts,
                pt_file=args.pt_file if len(selected) == 1 else None,
                infer_file=args.infer_file if len(selected) == 1 else None,
            )
            rendered.append(stat)
            print(
                f"  DONE in {stat['render_s']}s | MPJPE={stat['mean_mpjpe_cm']}cm | Root={stat['mean_root_err_cm']}cm | {out_mp4.name}",
                flush=True,
            )
    finally:
        renderer.close()

    manifest = args.out_dir / "render_manifest.json"
    manifest.write_text(json.dumps(rendered, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRendered {len(rendered)} online visualization videos -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
