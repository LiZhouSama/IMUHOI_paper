"""Stage 4: result export, audit sheets and overlay video.

Every picture is composed from one PyTorch3D z-buffer that holds the Xsens body and the recovered object together. The
nearest surface owns a pixel, so an arm in front of the object covers it and the object covers the torso behind it.
Drawings start from the exported world-frame pose and the calibrated camera ``t_cw_frames[t]``. The sheets therefore
check the numbers that are written to disk, including the registration ``w(t)`` and the native mesh origin {O}.

Colours keep their meaning in all panels: blue body, orange object. The mask panel mixes three layers additively: green
is the observed SAM mask, red the rendered object, blue the subject in front. Yellow is agreement and magenta marks the
part of the render that the subject hides, which no image term scores.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image, ImageDraw, ImageFont

from . import PIPELINE_VERSION
from .camera_calib import (COCO_BODY, COCO_LANDMARK_OFFSETS, IMAGE_H, IMAGE_W, SKELETON_BONES, CameraCalibration,
                           human_silhouette_iou, landmark_positions, opencv_to_pytorch3d_cameras, scale_intrinsics,
                           shade_mesh)
from .inputs import PT_FPS, REPO_ROOT, TB100_ROT_KEY, HumanMotion, StrictLoadAudit, TakeEntry, iter_video_frames
from .object_masks_depth import KIND_HELD, KIND_NONE, KIND_REST, ObjectObservations
from .pose_optimizer import PoseTrajectory

# The object colour exceeds one so that it stays bright orange on faces that point away from the light.
HUMAN_RGB, OBJECT_RGB = (0.30, 0.58, 1.00), (1.38, 0.64, 0.07)
OBSERVED_RGB, RENDERED_RGB, SUBJECT_RGB = (0, 210, 80), (255, 45, 40), (40, 100, 255)
CANVAS_RGB, TEXT_RGB, MUTED_RGB = (18, 22, 30), (240, 244, 252), (165, 178, 200)
PHASE_NAMES = {KIND_NONE: "NONE", KIND_HELD: "HELD", KIND_REST: "REST"}
VIEW_AZIMUTH_DEG, VIEW_ELEVATION_DEG = 50.0, 20.0

_SUFFIX = dict(pt="_visual_gt.pt", summary="_summary.json", calib_audit="_calib_audit.jpg",
               visual_audit="_visual_audit.jpg", overlay="_overlay.mp4")


# ---------------------------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------------------------

def artifact_paths(out_dir: Union[str, Path], take: TakeEntry, tag: str = "") -> Dict[str, Path]:
    """Files of one take: ``<out_dir>/<obj_cls>/<seq_name>__<take_id><tag>_*``."""
    folder = Path(out_dir) / take.obj_cls
    return {name: folder / (take.stem + tag + suffix) for name, suffix in _SUFFIX.items()}


def _plain(value: Any, digits: Optional[int] = None) -> Any:
    """Nested numpy containers to plain Python. ``digits`` rounds floats and maps non-finite ones to ``None``."""
    if isinstance(value, dict):
        return {str(k): _plain(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, digits) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return _plain(value.tolist(), digits)
    if isinstance(value, float) and digits is not None:
        return round(value, digits) if np.isfinite(value) else None
    return value


def _relative(path: Union[str, Path]) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(REPO_ROOT)) if REPO_ROOT in path.parents else str(path)


def keyframe_quality(traj: PoseTrajectory) -> Tuple[np.ndarray, np.ndarray]:
    """Visible IoU and depth error ``[K]`` measured on the keyframes, NaN where the object is not observed."""
    keys = np.asarray(traj.keyframe_indices)
    iou = traj.diagnostics.get("keyframe_iou", traj.per_frame_iou[keys])
    err = traj.diagnostics.get("keyframe_depth_err_m", traj.per_frame_depth_err_m[keys])
    return np.asarray(iou, dtype=np.float64), np.asarray(err, dtype=np.float64)


def _stat(fn, values: np.ndarray, *args: Any) -> Optional[float]:
    values = values[np.isfinite(values)]
    return float(fn(values, *args)) if len(values) else None


def _is_fixed_rot(audit: StrictLoadAudit, traj: PoseTrajectory) -> bool:
    return bool(traj.diagnostics.get("fixed_rot_mode")) or (TB100_ROT_KEY in audit.storages_read)


def write_summary(path: Path, take: TakeEntry, inputs: Dict[str, Any], audit: StrictLoadAudit, calib: CameraCalibration,
                  obs: ObjectObservations, traj: PoseTrajectory, runtime_s: Optional[Dict[str, Any]] = None,
                  outputs: Optional[Dict[str, Path]] = None) -> None:
    """Condensed diagnostics of all stages. The full record is ``diagnostics`` in the ``.pt`` file."""
    fixed_rot = _is_fixed_rot(audit, traj)
    iou, err = keyframe_quality(traj)
    keys, kind = np.asarray(traj.keyframe_indices), np.asarray(obs.kind)
    pose = {k: v for k, v in traj.diagnostics.items()
            if k not in ("keyframe_iou", "keyframe_depth_err_m", "anchors", "iou_mean", "iou_held", "iou_rest")}
    summary = dict(
        seq_name=take.seq_name, take_id=take.take_id, obj_cls=take.obj_cls, obj_name=inputs["obj_name"],
        obj_mesh_path=inputs["obj_mesh_path"], num_frames=int(inputs["num_frames"]), fps=float(inputs["fps"]),
        pipeline_version=PIPELINE_VERSION, strict_imu_free=not fixed_rot, strict_translation_free=True,
        pose_mode="fixed_tb100_rot" if fixed_rot else "strict_imu_free_6dof",
        rotation_source="tb100_obj_rot" if fixed_rot else "visual_6dof",
        keyframes=dict(count=len(keys), first=int(keys[0]), last=int(keys[-1]),
                       stride=int(np.median(np.diff(keys))) if len(keys) > 1 else None),
        stage1_camera=dict(focal_px=calib.K[0, 0], principal_point_px=calib.K[:2, 2], distortion=calib.dist,
                           camera_center_world_m=calib.camera_center, time_offset_s=calib.time_offset_s,
                           **calib.diagnostics),
        stage2_masks_depth=dict(work_size_wh=obs.image_size[::-1], held_keyframes=int((kind == KIND_HELD).sum()),
                                rest_keyframes=int((kind == KIND_REST).sum()),
                                **{k: v for k, v in obs.diagnostics.items()
                                   if k not in ("held_keyframes", "rest_keyframes", "cache_key")}),
        stage3_pose=dict(
            pose, visible_iou_mean=_stat(np.mean, iou), visible_iou_median=_stat(np.median, iou),
            visible_iou_p10=_stat(np.percentile, iou, 10), visible_iou_mean_held=_stat(np.mean, iou[kind == KIND_HELD]),
            visible_iou_mean_rest=_stat(np.mean, iou[kind == KIND_REST]), depth_err_median_m=_stat(np.median, err),
            anchor_count=traj.diagnostics.get("num_anchors")),
        runtime_s=runtime_s or {}, strict_load_audit=dataclasses.asdict(audit),
        outputs={k: _relative(v) for k, v in (outputs or {}).items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(summary, 5), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_visual_gt_outputs(out_dir: Union[str, Path], take: TakeEntry, inputs: Dict[str, Any], audit: StrictLoadAudit,
                           calib: CameraCalibration, obs: ObjectObservations, traj: PoseTrajectory,
                           runtime_s: Optional[Dict[str, Any]] = None, tag: str = "") -> Dict[str, Path]:
    """Write ``*_visual_gt.pt`` and ``*_summary.json`` and return their paths.

    ``obj_trans`` is the position of the native mesh origin {O} in the Xsens world, so ``x = obj_rot x_O + obj_trans``.
    ``x_cam = camera_R_cw (x + camera_world_offset[t]) + camera_t_cw`` projects it into the undistorted video.
    ``mask_conf``, ``kind`` and ``rest_id`` belong to ``keyframe_indices``. Poses outside the keyframe range hold the
    nearest keyframe.
    """
    def f32(x: Any) -> torch.Tensor:
        return torch.from_numpy(np.array(x, dtype=np.float32))

    def i64(x: Any) -> torch.Tensor:
        return torch.from_numpy(np.array(x, dtype=np.int64))

    fixed_rot = _is_fixed_rot(audit, traj)
    T, K = int(inputs["num_frames"]), len(traj.keyframe_indices)
    payload = dict(
        obj_rot=f32(traj.obj_rot), obj_trans=f32(traj.obj_trans), obj_rot_6d=f32(traj.obj_rot_6d),
        camera_K=f32(calib.K), camera_R_cw=f32(calib.R_cw), camera_t_cw=f32(calib.t_cw), camera_dist=f32(calib.dist),
        camera_world_offset=f32(calib.world_offset), camera_time_offset_s=float(calib.time_offset_s),
        per_frame_iou=f32(traj.per_frame_iou), per_frame_depth_err_m=f32(traj.per_frame_depth_err_m),
        keyframe_indices=i64(traj.keyframe_indices), mask_conf=f32(obs.mask_conf), kind=i64(obs.kind),
        rest_id=i64(obs.rest_id), obj_name=str(inputs["obj_name"]), obj_mesh_path=str(inputs["obj_mesh_path"]),
        obj_mesh_scale=float(inputs["obj_mesh_scale"]), seq_name=take.seq_name, take_id=take.take_id, num_frames=T,
        fps=float(inputs["fps"]), strict_imu_free=not fixed_rot, strict_translation_free=True,
        pose_mode="fixed_tb100_rot" if fixed_rot else "strict_imu_free_6dof",
        rotation_source="tb100_obj_rot" if fixed_rot else "visual_6dof", pipeline_version=PIPELINE_VERSION,
        strict_load_audit=dataclasses.asdict(audit),
        diagnostics=_plain(dict(camera=calib.diagnostics, observations=obs.diagnostics, pose=traj.diagnostics)))

    shapes = dict(obj_rot=(T, 3, 3), obj_trans=(T, 3), obj_rot_6d=(T, 6), camera_world_offset=(T, 3),
                  per_frame_iou=(T,), per_frame_depth_err_m=(T,), mask_conf=(K,), kind=(K,), rest_id=(K,))
    for key, shape in shapes.items():
        if tuple(payload[key].shape) != shape:
            raise ValueError("%s has shape %s, expected %s" % (key, tuple(payload[key].shape), shape))
    R = payload["obj_rot"]
    drift = (R @ R.transpose(1, 2) - torch.eye(3)).abs().max()
    if not (bool(torch.isfinite(payload["obj_trans"]).all()) and float(drift) < 1e-3 and bool((torch.det(R) > 0).all())):
        raise ValueError("The trajectory of %s contains invalid poses" % take.stem)

    paths = artifact_paths(out_dir, take, tag)
    paths["pt"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(paths["pt"]))
    written = {k: paths[k] for k in ("pt", "summary")}
    write_summary(paths["summary"], take, inputs, audit, calib, obs, traj, runtime_s, written)
    return written


# ---------------------------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class View:
    """Pinhole camera (OpenCV axes) with output size ``(H, W)``."""

    K: np.ndarray
    R_cw: np.ndarray
    t_cw: np.ndarray
    size: Tuple[int, int]


def crop_view(calib: CameraCalibration, frame: int, window: Tuple[int, int, int, int], size: Tuple[int, int]) -> View:
    """Calibrated camera of one frame seen through the image window ``(x0, y0, w, h)`` resampled to ``size``."""
    x0, y0, w, h = window
    sx, sy = size[1] / float(w), size[0] / float(h)
    K = np.array([[calib.K[0, 0] * sx, 0.0, (calib.K[0, 2] + 0.5 - x0) * sx - 0.5],
                  [0.0, calib.K[1, 1] * sy, (calib.K[1, 2] + 0.5 - y0) * sy - 0.5], [0.0, 0.0, 1.0]])
    return View(K, calib.R_cw, calib.t_cw_frames[frame], size)


def crop_image(image: np.ndarray, window: Tuple[int, int, int, int], size: Tuple[int, int]) -> np.ndarray:
    x0, y0, w, h = window
    how = cv2.INTER_AREA if w >= size[1] else cv2.INTER_CUBIC
    return cv2.resize(image[y0:y0 + h, x0:x0 + w], (size[1], size[0]), interpolation=how)


def fit_window(uv: np.ndarray, size: Tuple[int, int], margin: float, min_height: float = 120.0) -> Tuple[int, int, int, int]:
    """Smallest image window with the aspect of ``size`` that contains the points ``uv [N, 2]`` plus a margin."""
    lo, hi = np.maximum(uv.min(0), 0.0), np.minimum(uv.max(0), [IMAGE_W, IMAGE_H])
    extent, aspect = np.maximum(hi - lo, 1.0) * (1.0 + 2.0 * margin), size[1] / float(size[0])
    h = float(np.clip(max(extent[1], extent[0] / aspect, min_height), 1.0, min(IMAGE_H, IMAGE_W / aspect)))
    w = h * aspect
    x0, y0 = np.clip(0.5 * (lo + hi) - 0.5 * np.array([w, h]), 0.0, np.array([IMAGE_W - w, IMAGE_H - h]))
    return int(x0), int(y0), int(round(w)), int(round(h))


def oblique_view(calib: CameraCalibration, size: Tuple[int, int], points: np.ndarray, center: Optional[np.ndarray] = None,
                 distance: Optional[float] = None, fill: float = 0.86) -> Tuple[View, float]:
    """Virtual camera turned about the vertical axis away from the real one, which exposes depth errors.

    Without ``distance`` the camera retreats until the world points ``[N, 3]`` fill the share ``fill`` of the picture.
    """
    turn = np.radians(VIEW_AZIMUTH_DEG)
    ahead = calib.R_cw[2] * [1.0, 0.0, 1.0]
    ahead = np.array([[np.cos(turn), 0.0, np.sin(turn)], [0.0, 1.0, 0.0], [-np.sin(turn), 0.0, np.cos(turn)]]) @ ahead
    tilt = np.radians(VIEW_ELEVATION_DEG)
    z = np.cos(tilt) * ahead / np.linalg.norm(ahead) - np.array([0.0, np.sin(tilt), 0.0])
    x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    f = 0.5 * size[0] / np.tan(np.radians(15.0))
    center = 0.5 * (points.min(0) + points.max(0)) if center is None else center
    if distance is None:
        q = (points - center) @ R.T
        half = 0.5 * fill * np.array([size[1], size[0]]) / f
        distance = float((np.abs(q[:, :2]) / half - q[:, 2:]).max())
    K = np.array([[f, 0.0, 0.5 * size[1] - 0.5], [0.0, f, 0.5 * size[0] - 0.5], [0.0, 0.0, 1.0]])
    return View(K, R, -R @ (center - distance * z), size), distance


# ---------------------------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------------------------

BACKGROUND, HUMAN, OBJECT = 0, 1, 2


class SceneRenderer:
    """Phong renders of the body and the object in one z-buffer. Batches share the picture size."""

    SS = 2                      # supersampling per axis
    ALPHA = (0.0, 0.52, 0.74)   # overlay opacity of background, body and object

    def __init__(self, motion: HumanMotion, mesh_path: Union[str, Path], mesh_scale: float, obj_rot: np.ndarray,
                 obj_trans: np.ndarray, device: torch.device):
        mesh = trimesh.load(str(mesh_path), process=False, force="mesh")
        self.motion, self.device = motion, device
        self.obj_verts = np.asarray(mesh.vertices, dtype=np.float32) * float(mesh_scale)
        self.obj_rot, self.obj_trans = np.asarray(obj_rot, np.float32), np.asarray(obj_trans, np.float32)
        n = motion.verts.shape[1]
        self.num_human_faces = len(motion.faces)
        self.faces = torch.from_numpy(np.concatenate([motion.faces, np.asarray(mesh.faces, np.int64) + n])).to(device)
        self.colors = torch.tensor(HUMAN_RGB, device=device).repeat(n + len(self.obj_verts), 1)
        self.colors[n:] = torch.tensor(OBJECT_RGB, device=device)

    def object_vertices(self, frame: int) -> np.ndarray:
        """World vertices of the object, from the exported pose."""
        return self.obj_verts @ self.obj_rot[frame].T + self.obj_trans[frame]

    def points(self, frame: int, step: int = 12) -> np.ndarray:
        """Sparse body and object vertices for framing a picture."""
        return np.concatenate([self.motion.verts[frame][::step], self.object_vertices(frame)[::step]]).astype(np.float64)

    def _vertices(self, frames: Sequence[int]) -> torch.Tensor:
        return torch.from_numpy(np.stack([np.concatenate([self.motion.verts[f], self.object_vertices(f)])
                                          for f in frames])).to(self.device)

    def _rasterize(self, verts: torch.Tensor, faces: torch.Tensor, views: Sequence[View],
                   textures: Any = None) -> Tuple[Any, Any, Any, Any]:
        """Fragments, meshes and cameras of the region that the meshes cover, and a function that pastes it back.

        The meshes fill a small part of the picture. A tight region allows the finest bins, so every pixel tests few
        faces. The result equals a render of the complete picture.
        """
        from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
        from pytorch3d.structures import Meshes

        to = lambda x: torch.from_numpy(np.stack(x).astype(np.float32)).to(self.device)
        B, H, W = len(views), views[0].size[0] * self.SS, views[0].size[1] * self.SS
        K, R, t = to([scale_intrinsics(v.K, self.SS) for v in views]), to([v.R_cw for v in views]), to([v.t_cw for v in views])
        cam = verts @ R.transpose(1, 2) + t[:, None]
        limit = torch.tensor([W, H], device=self.device)
        if bool((cam[..., 2] < 0.05).any()):
            lo, extent = torch.zeros_like(K[:, 0, :2]), limit
        else:
            uv = cam[..., :2] / cam[..., 2:] * K[:, None, [0, 1], [0, 1]] + K[:, None, :2, 2]
            lo = (uv.amin(1) - 2.0).floor()
            extent = torch.minimum(((uv.amax(1) + 3.0).ceil() - lo).amax(0).clamp(min=16.0), limit)
        origin = torch.minimum(lo.clamp(min=0.0), limit - extent)
        w, h = (int(e) for e in extent)
        K = K.clone()
        K[:, :2, 2] -= origin
        cams = opencv_to_pytorch3d_cameras(K, R, t, (h, w), True)
        meshes = Meshes(verts=verts, faces=faces[None].expand(B, -1, -1), textures=textures)
        settings = RasterizationSettings(image_size=(h, w), blur_radius=0.0, faces_per_pixel=1, z_clip_value=0.05,
                                         bin_size=max(8, int(np.ceil(max(h, w) / 21.0))), max_faces_per_bin=len(faces))

        def paste(x: torch.Tensor) -> torch.Tensor:
            out = x.new_zeros((B, H, W) + tuple(x.shape[3:]))
            for b, (x0, y0) in enumerate(origin.long().tolist()):
                out[b, y0:y0 + h, x0:x0 + w] = x[b]
            return out

        return MeshRasterizer(cameras=cams, raster_settings=settings)(meshes), meshes, cams, paste

    @torch.no_grad()
    def render(self, frames: Sequence[int], views: Sequence[View],
               light: Sequence[float]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Supersampled colour ``[B, H, W, 3]``, surface owner and depth ``[B, H, W]``. ``light`` uses camera axes."""
        from pytorch3d.renderer import BlendParams, DirectionalLights, HardPhongShader, Materials, TexturesVertex

        B = len(views)
        verts = self._vertices(frames)
        frags, meshes, cams, paste = self._rasterize(verts, self.faces, views, TexturesVertex(self.colors[None].expand(B, -1, -1)))
        toward = np.stack([np.asarray(light) @ v.R_cw for v in views]).astype(np.float32)
        lights = DirectionalLights(ambient_color=((0.66,) * 3,), diffuse_color=((0.42,) * 3,),
                                   specular_color=((0.08,) * 3,), direction=torch.from_numpy(toward), device=self.device)
        shader = HardPhongShader(device=self.device, cameras=cams, lights=lights, materials=Materials(shininess=24, device=self.device),
                                 blend_params=BlendParams(background_color=(0.0, 0.0, 0.0)))
        rgb = shader(frags, meshes)[..., :3].clamp(0.0, 1.0)
        face = frags.pix_to_face[..., 0]
        local = face - torch.arange(B, device=self.device).view(B, 1, 1) * len(self.faces)
        owner = torch.where(face < 0, BACKGROUND, torch.where(local < self.num_human_faces, HUMAN, OBJECT))
        return paste(rgb), paste(owner), paste(frags.zbuf[..., 0])

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x.permute(0, 3, 1, 2), self.SS).permute(0, 2, 3, 1)

    def overlay(self, images: Sequence[np.ndarray], frames: Sequence[int], views: Sequence[View]) -> np.ndarray:
        """Translucent body and object over the pictures ``[B, H, W, 3]`` of the calibrated camera."""
        rgb, owner, _ = self.render(frames, views, (-0.35, -0.70, -0.62))
        alpha = torch.tensor(self.ALPHA, device=self.device)[owner][..., None]
        body = (owner == OBJECT).float()[:, None]
        edge = (F.max_pool2d(body, 5, 1, 2) + F.max_pool2d(1.0 - body, 5, 1, 2) - 1.0)[:, 0, ..., None]
        rgb = torch.where(edge > 0, torch.tensor([1.0, 0.72, 0.25], device=self.device), rgb)
        alpha = torch.where(edge > 0, torch.tensor(0.95, device=self.device), alpha)
        base = torch.from_numpy(np.stack(images)).to(self.device).float() / 255.0
        out = base * (1.0 - self._pool(alpha)) + self._pool(alpha * rgb)
        return (out * 255.0).round().clamp(0, 255).byte().cpu().numpy()

    def object_silhouette(self, frame: int, view: View) -> np.ndarray:
        """Coverage ``[H, W]`` in [0, 1] of the complete object outline, ignoring the body."""
        verts = torch.from_numpy(self.object_vertices(frame)).to(self.device)[None]
        faces = self.faces[self.num_human_faces:] - self.motion.verts.shape[1]
        with torch.no_grad():
            frags, _, _, paste = self._rasterize(verts, faces, [view])
        return self._pool(paste((frags.pix_to_face >= 0).float()))[0, ..., 0].cpu().numpy()

    @torch.no_grad()
    def world(self, frames: Sequence[int], views: Sequence[View]) -> np.ndarray:
        """Opaque pictures ``[B, H, W, 3]`` on the floor ``y = 0`` with a grid and vertical contact shadows."""
        rgb, owner, depth = self.render(frames, views, (-0.45, -0.75, -0.48))
        floor, floor_z = zip(*[self._floor(v, self.points(f).mean(0)) for f, v in zip(frames, views)])
        floor, floor_z = torch.stack(floor), torch.stack(floor_z)
        flat = self._vertices(frames)
        flat[..., 1] = 0.0
        frags, _, _, paste = self._rasterize(flat, self.faces, views)
        shade = paste((frags.pix_to_face[..., 0] >= 0).float())[:, None]
        k = 4 * self.SS + 1
        shade = F.avg_pool2d(F.avg_pool2d(shade, k, 1, k // 2), k, 1, k // 2)[:, 0, ..., None]
        floor = floor * (1.0 - 0.55 * shade)
        front = (owner != BACKGROUND) & (depth < floor_z)
        out = self._pool(torch.where(front[..., None], rgb, floor))
        return (out * 255.0).round().clamp(0, 255).byte().cpu().numpy()

    def _floor(self, view: View, center: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Analytic ground plane: colour and depth per supersampled pixel, infinite depth above the horizon."""
        H, W = view.size[0] * self.SS, view.size[1] * self.SS
        K, R = scale_intrinsics(view.K, self.SS), view.R_cw
        eye = -R.T @ view.t_cw
        v, u = torch.meshgrid(torch.arange(H, device=self.device).float(), torch.arange(W, device=self.device).float(), indexing="ij")
        ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1) \
            @ torch.from_numpy(R.astype(np.float32)).to(self.device)
        down = ray[..., 1] < -1e-4
        z = torch.where(down, -float(eye[1]) / ray[..., 1].clamp(max=-1e-4), torch.full_like(u, float("inf")))
        x = torch.where(down, float(eye[0]) + z * ray[..., 0], torch.zeros_like(u))
        y = torch.where(down, float(eye[2]) + z * ray[..., 2], torch.zeros_like(u))
        line = torch.zeros_like(u)
        for q in (x, y):
            # Anti-aliased lines: coverage of a 12 mm (24 mm every metre) stripe by the footprint of the pixel.
            foot = torch.maximum((q - q.roll(1, 1)).abs(), (q - q.roll(1, 0)).abs()).clamp(1e-4, 0.25)
            for pitch, half, strength in ((0.5, 0.006, 0.35), (1.0, 0.012, 0.75)):
                gap = ((q / pitch + 0.5) % 1.0 - 0.5).abs() * pitch
                line = torch.maximum(line, strength * ((half + 0.5 * foot - gap) / foot).clamp(0.0, 1.0))
        fade = torch.exp(-((x - float(center[0])) ** 2 + (y - float(center[2])) ** 2) / 3.2 ** 2)
        fade = torch.where(down, fade, torch.zeros_like(fade))[..., None]
        plain = torch.tensor([0.80, 0.83, 0.88], device=self.device)
        ink = torch.tensor([0.42, 0.48, 0.58], device=self.device)
        back = torch.tensor([0.93, 0.945, 0.965], device=self.device)
        surface = plain + (ink - plain) * line[..., None]
        return back + (surface - back) * fade, z


# ---------------------------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _font(size: int, bold: bool = True) -> Any:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/" + name, size)
    except OSError:
        return ImageFont.load_default()


def _write(image: np.ndarray, items: Sequence[Tuple[Tuple[int, int], str, int, bool, Tuple[int, int, int]]]) -> np.ndarray:
    """Draw ``(position, text, size, bold, colour)`` items on an RGB image."""
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    for xy, text, size, bold, colour in items:
        draw.text(xy, text, font=_font(size, bold), fill=colour)
    return np.array(canvas)


CAPTION_H = 34


def _caption(tile: np.ndarray, text: str) -> np.ndarray:
    """Append one line of text below the picture in the largest size that fits."""
    size = next((s for s in range(21, 12, -1) if _font(s).getlength(text) <= tile.shape[1] - 24), 12)
    strip = np.empty((CAPTION_H, tile.shape[1], 3), dtype=np.uint8)
    strip[:] = (36, 43, 58)
    return np.concatenate([tile, _write(strip, [((12, 4 + (21 - size) // 2), text, size, True, TEXT_RGB)])])


def _row(x: int, y: int, words: Sequence[Tuple[str, Tuple[int, int, int]]], size: int, gap: int = 22) -> List[Any]:
    """Words of different colour side by side, as items for ``_write``."""
    items = []
    for text, colour in words:
        items.append(((x, y), text, size, True, colour))
        x += int(_font(size).getlength(text)) + gap
    return items


def _save_jpeg(path: Path, image: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError("Could not write %s" % path)
    return path


def _undistorted_frames(take: TakeEntry, calib: CameraCalibration, frames: Sequence[int]) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield ``(capture frame, undistorted full-resolution RGB)`` in ascending order."""
    map1, map2 = calib.undistort_maps()
    for f, image in iter_video_frames(take.trimmed_mp4, frames, calib.time_offset_s):
        yield f, cv2.remap(image, map1, map2, cv2.INTER_LINEAR)


def _number(value: Optional[float], pattern: str, missing: str = "n/a") -> str:
    return pattern % value if value is not None and np.isfinite(value) else missing


# ---------------------------------------------------------------------------------------------
# Calibration audit
# ---------------------------------------------------------------------------------------------

def _detect_landmarks(images: Sequence[np.ndarray], device: torch.device,
                      keypoint_logit: float = 4.0) -> List[List[Tuple[np.ndarray, np.ndarray]]]:
    """Per image the persons as ``(uv [12, 2], reliable [12])``, with the detector and threshold of Stage 1."""
    from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn

    model = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1).to(device).eval()
    out = []
    with torch.no_grad():
        for image in images:
            p = model([torch.from_numpy(image).to(device).permute(2, 0, 1).float() / 255.0])[0]
            out.append([(kp[COCO_BODY, :2].cpu().numpy(), (logit[COCO_BODY] > keypoint_logit).cpu().numpy())
                        for score, kp, logit in zip(p["scores"], p["keypoints"], p["keypoints_scores"]) if float(score) > 0.8])
    return out


def render_calib_audit_sheet(path: Union[str, Path], take: TakeEntry, motion: HumanMotion, calib: CameraCalibration,
                             device: torch.device, count: int = 4) -> Path:
    """Projected Xsens body, skeleton and joints on evenly spaced undistorted frames, two per row.

    The numbers of each frame are measured on that frame: the median distance between projected body landmarks and
    detected 2D keypoints (white rings), and the overlap of the rendered body with the person mask.
    """
    T, tile = motion.num_frames, (540, 960)
    frames = np.unique(np.linspace(0.06 * T, 0.94 * T, count).astype(int))
    images = dict(_undistorted_frames(take, calib, frames))
    overlap = human_silhouette_iou(calib, motion, list(images), images, device)
    persons = _detect_landmarks(list(images.values()), device)
    to = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
    faces, K, R = torch.from_numpy(motion.faces).to(device), to(calib.K), to(calib.R_cw)
    tiles = []
    for (f, image), found in zip(images.items(), persons):
        with torch.no_grad():
            rgb, depth = shade_mesh(to(motion.verts[f]), faces, K, R, to(calib.t_cw_frames[f]), (IMAGE_H, IMAGE_W), HUMAN_RGB)
        hit = (depth > 0).cpu().numpy()[..., None]
        out = np.where(hit, 0.48 * image + 0.52 * 255.0 * rgb.cpu().numpy(), image).astype(np.uint8)
        uv = [tuple(int(round(c)) for c in p) for p in calib.project(motion.joints24[f], frame=f)]
        for width, colour in ((9, (25, 30, 40)), (4, (255, 225, 60))):
            for a, b in SKELETON_BONES:
                cv2.line(out, uv[a], uv[b], colour, width, cv2.LINE_AA)
        for p in uv:
            cv2.circle(out, p, 8, (25, 30, 40), -1, cv2.LINE_AA)
            cv2.circle(out, p, 5, (240, 60, 50), -1, cv2.LINE_AA)

        landmarks = landmark_positions(motion.joints24[[f]].astype(np.float64), motion.rot24[[f]].astype(np.float64),
                                       COCO_LANDMARK_OFFSETS)[0]
        predicted = calib.project(landmarks, frame=f)
        fits = [(float(np.median(np.linalg.norm(kp - predicted, axis=1)[ok])), kp, ok) for kp, ok in found if ok.sum() >= 4]
        error, used = None, 0
        if fits:
            error, kp, ok = min(fits, key=lambda item: item[0])
            used = int(ok.sum())
            for q, p in zip(kp[ok], predicted[ok]):
                q, p = tuple(int(round(c)) for c in q), tuple(int(round(c)) for c in p)
                cv2.line(out, q, p, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(out, q, 10, (255, 255, 255), 2, cv2.LINE_AA)
        pelvis = calib.R_cw @ motion.joints24[f, 0] + calib.t_cw_frames[f]
        tiles.append(_caption(cv2.resize(out, tile[::-1], interpolation=cv2.INTER_AREA),
                              "F %04d  %.1f s  |  reprojection %s (%d/12)  |  silhouette IoU %s  |  range %.1f m"
                              % (f, f / PT_FPS, _number(error, "%.1f px"), used, _number(overlap.get(f), "%.2f"), pelvis[2])))

    gap, head = 8, 96
    rows = int(np.ceil(len(tiles) / 2.0))
    pitch = tile[0] + CAPTION_H + gap
    sheet = np.empty((head + rows * pitch, 2 * tile[1] + 3 * gap, 3), dtype=np.uint8)
    sheet[:] = CANVAS_RGB
    for i, t in enumerate(tiles):
        y, x = head + (i // 2) * pitch, gap + (i % 2) * (tile[1] + gap)
        sheet[y:y + t.shape[0], x:x + tile[1]] = t
    d = calib.diagnostics
    sheet = _write(sheet, [
        ((14, 12), "%s   camera calibration   f %.0f px   k1 %+.3f   height %.2f m   time offset %+.0f ms"
         % (take.stem, calib.K[0, 0], calib.dist[0], calib.camera_center[1], 1000.0 * calib.time_offset_s), 27, True, TEXT_RGB),
        ((14, 54), "Whole take: reprojection %s median, %s p90; silhouette IoU %s.   Blue: Xsens body. Yellow and red: skeleton "
         "and 24 joints. White rings: detected keypoints."
         % (_number(d.get("reproj_median_px"), "%.1f px"), _number(d.get("reproj_p90_px"), "%.1f px"),
            _number(d.get("human_mask_iou_mean"), "%.2f")), 20, False, MUTED_RGB)])
    return _save_jpeg(Path(path), sheet)


# ---------------------------------------------------------------------------------------------
# Object audit
# ---------------------------------------------------------------------------------------------

def select_audit_keyframes(obs: ObjectObservations, count: int = 6) -> List[int]:
    """Keyframe slots for the audit sheet in temporal order.

    Rows are placed evenly in time and never by quality, so the sheet is a fair sample. Observed keyframes come first.
    If the object both rests and moves, a third of the rows shows the longest rest phases at their middle.
    """
    pool = np.where(np.asarray(obs.mask_conf) > 0)[0]
    if len(pool) < count:
        pool = np.arange(len(obs.frames))
    if len(pool) <= count:
        return pool.tolist()
    kind, rest_id = np.asarray(obs.kind), np.asarray(obs.rest_id)
    even = lambda idx, n: idx[((np.arange(n) + 0.5) / max(n, 1) * len(idx)).astype(int)].tolist()
    rest, moving = pool[kind[pool] == KIND_REST], pool[kind[pool] != KIND_REST]
    num_rest = min(len(rest), max(count // 3 if len(moving) else count, count - len(moving)))
    phases = sorted((rest[rest_id[rest] == i] for i in np.unique(rest_id[rest])), key=len, reverse=True)
    chosen = [int(p[len(p) // 2]) for p in phases[:num_rest]] if len(phases) >= num_rest else even(rest, num_rest)
    return sorted(chosen + even(moving, count - num_rest))


def _mask_panel(image: np.ndarray, obs: ObjectObservations, k: int, silhouette: np.ndarray,
                window: Tuple[int, int, int, int]) -> np.ndarray:
    """Observed mask (green), rendered object (red) and subject in front (blue) over the dimmed grey picture."""
    H, W = silhouette.shape
    scale = obs.image_size[1] / float(IMAGE_W)
    sx, sy = scale * window[2] / float(W), scale * window[3] / float(H)
    A = np.array([[sx, 0.0, window[0] * scale + 0.5 * sx - 0.5], [0.0, sy, window[1] * scale + 0.5 * sy - 0.5]])

    def upsample(mask: np.ndarray) -> np.ndarray:
        soft = cv2.warpAffine(mask.astype(np.float32), A, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        return np.clip((soft - 0.5) * max(1.0, 0.7 / sx) + 0.5, 0.0, 1.0)

    layers = [(upsample(obs.obj_soft[k] / 255.0), OBSERVED_RGB), (silhouette, RENDERED_RGB),
              (upsample(obs.human_occ_mask[k]), SUBJECT_RGB)]
    colour = np.clip(sum(m[..., None] * np.array(c, dtype=np.float32) for m, c in layers), 0.0, 255.0)
    alpha = 0.62 * np.max([m for m, _ in layers], axis=0)[..., None]
    grey = 0.55 * cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[..., None].astype(np.float32)
    out = (grey * (1.0 - alpha) + colour * alpha).astype(np.uint8)
    for m, c in layers[:2]:
        lines = cv2.findContours((m > 0.5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        cv2.drawContours(out, lines, -1, tuple(int(0.35 * 255 + 0.65 * v) for v in c), 2, cv2.LINE_AA)
    return out


def render_visual_audit_sheet(path: Union[str, Path], take: TakeEntry, mesh_path: Union[str, Path], mesh_scale: float,
                              motion: HumanMotion, calib: CameraCalibration, obs: ObjectObservations,
                              traj: PoseTrajectory, device: torch.device, count: int = 6) -> Path:
    """Rows of overlay, mask comparison and 3D view for keyframes that cover the rest and the carried phases."""
    size = (440, 660)
    scene = SceneRenderer(motion, mesh_path, mesh_scale, traj.obj_rot, traj.obj_trans, device)
    iou, err = keyframe_quality(traj)
    slot = {int(obs.frames[k]): k for k in select_audit_keyframes(obs, count)}
    rows = []
    for f, image in _undistorted_frames(take, calib, list(slot)):
        k = slot[f]
        obj_uv = calib.project(scene.object_vertices(f), frame=f)
        wide = fit_window(calib.project(scene.points(f), frame=f), size, 0.07)
        ys, xs = np.where(obs.obj_mask[k])
        seen = (np.stack([xs, ys], axis=1) + 0.5) * IMAGE_W / obs.image_size[1]
        close = fit_window(np.concatenate([obj_uv, seen]), size, 0.30)
        left = scene.overlay([crop_image(image, wide, size)], [f], [crop_view(calib, f, wide, size)])[0]
        corner = [(int((close[i] + d * close[2 + i] - wide[i]) * size[1 - i] / wide[2 + i])) for d in (0, 1) for i in (0, 1)]
        cv2.rectangle(left, tuple(corner[:2]), tuple(corner[2:]), (255, 255, 255), 1, cv2.LINE_AA)
        middle = _mask_panel(crop_image(image, close, size), obs, k,
                             scene.object_silhouette(f, crop_view(calib, f, close, size)), close)
        right = scene.world([f], [oblique_view(calib, size, scene.points(f))[0]])[0]
        low = float(scene.object_vertices(f)[:, 1].min())
        rows.append((
            _caption(left, "F %04d   %.1f s" % (f, f / PT_FPS)),
            _caption(middle, "F %04d  %s  |  visible IoU %s  |  depth %s"
                     % (f, PHASE_NAMES[int(obs.kind[k])], _number(iou[k], "%.2f"), _number(100.0 * err[k], "%.1f cm"))),
            _caption(right, "lowest object point %.2f m above floor" % low)))

    gap, head = 8, 150
    pitch = size[0] + CAPTION_H + gap
    sheet = np.empty((head + len(rows) * pitch, 3 * size[1] + 4 * gap, 3), dtype=np.uint8)
    sheet[:] = CANVAS_RGB
    column = [gap + i * (size[1] + gap) for i in range(3)]
    for r, row in enumerate(rows):
        y = head + r * pitch
        for x, tile in zip(column, row):
            sheet[y:y + tile.shape[0], x:x + size[1]] = tile
    kind, blind = np.asarray(obs.kind), np.asarray(obs.mask_conf) <= 0
    fixed_rot = bool(traj.diagnostics.get("fixed_rot_mode"))
    title = ("%s   object 3DoF position from RGB, Xsens body and CAD mesh (TB100 rotation fixed)"
             if fixed_rot else "%s   object pose from RGB, Xsens body and CAD mesh (no object IMU)") % take.stem
    sheet = _write(sheet, [
        ((14, 12), title, 27, True, TEXT_RGB),
        ((14, 52), "%d keyframes: %d held, %d rest, %d without object mask.   Visible IoU %s mean, %s median, %s at the 10th "
         "percentile.   Depth residual %s median."
         % (len(kind), int((kind == KIND_HELD).sum()), int((kind == KIND_REST).sum()), int(blind.sum()),
            _number(_stat(np.mean, iou), "%.2f"), _number(_stat(np.median, iou), "%.2f"),
            _number(_stat(np.percentile, iou, 10), "%.2f"), _number(_stat(np.median, 100.0 * err), "%.1f cm")), 20, False, MUTED_RGB),
        *_row(column[0] + 6, 92, [("Blue: Xsens body", (120, 165, 255)), ("Orange: recovered object", (255, 165, 80))], 21),
        ((column[0] + 6, 120), "the nearest surface is drawn; the white box marks the centre column", 17, False, MUTED_RGB),
        *_row(column[1] + 6, 92, [("Green: SAM mask", (90, 225, 130)), ("Red: render", (255, 110, 100)),
                                  ("Blue: subject in front", (120, 165, 255))], 21),
        ((column[1] + 6, 120), "yellow = agreement; magenta = hidden by the subject, not scored", 17, False, MUTED_RGB),
        ((column[2] + 6, 92), "3D view in the Xsens world", 21, True, TEXT_RGB),
        ((column[2] + 6, 120), "turned %.0f deg from the camera; floor y = 0, 0.5 m grid" % VIEW_AZIMUTH_DEG, 17, False, MUTED_RGB)])
    return _save_jpeg(Path(path), sheet)


# ---------------------------------------------------------------------------------------------
# Overlay video
# ---------------------------------------------------------------------------------------------

def _smooth(x: np.ndarray, radius: int) -> np.ndarray:
    pad = np.pad(x, ((radius, radius), (0, 0)), mode="edge")
    total = np.cumsum(np.concatenate([np.zeros((1, x.shape[1])), pad]), axis=0)
    return (total[2 * radius + 1:] - total[:-2 * radius - 1]) / (2 * radius + 1)


def render_overlay_video(path: Union[str, Path], take: TakeEntry, mesh_path: Union[str, Path], mesh_scale: float,
                         motion: HumanMotion, calib: CameraCalibration, obs: ObjectObservations, traj: PoseTrajectory,
                         device: torch.device, batch: int = 4) -> Path:
    """30 FPS H.264 video of the solved frame range: overlay on the left, 3D view with a tracking camera on the right."""
    size, bar = (540, 960), 40
    scene = SceneRenderer(motion, mesh_path, mesh_scale, traj.obj_rot, traj.obj_trans, device)
    keys = np.asarray(traj.keyframe_indices)
    stride = int(np.median(np.diff(keys))) if len(keys) > 1 else 1
    frames = np.arange(int(keys[0]), min(motion.num_frames, int(keys[-1]) + stride))
    nearest = np.abs(frames[:, None] - keys[None]).argmin(axis=1)

    # One zoom level for the whole video and a slowly moving target keep the 3D view steady.
    box = np.array([[p.min(0), p.max(0)] for p in (scene.points(f, 40) for f in frames)])
    target = _smooth(box.mean(axis=1), 30)
    reach = [oblique_view(calib, size, scene.points(frames[i], 40), target[i])[1] for i in range(0, len(frames), 10)]
    distance = float(np.max(reach))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name("." + path.name)           # a cancelled run leaves no truncated video under the final name
    full = (0, 0, IMAGE_W, IMAGE_H)
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (2 * size[1], size[0] + bar),
         "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         "-f", "mp4", str(partial)], stdin=subprocess.PIPE)
    assert encoder.stdin is not None

    def batches() -> Iterator[Tuple[List[int], List[np.ndarray]]]:
        ids: List[int] = []
        images: List[np.ndarray] = []
        for f, image in _undistorted_frames(take, calib, frames):
            ids.append(f)
            images.append(crop_image(image, full, size))
            if len(ids) == batch or f == frames[-1]:
                yield ids, images
                ids, images = [], []

    def draw(ids: List[int], images: List[np.ndarray]) -> None:
        rows = [f - int(frames[0]) for f in ids]
        left = scene.overlay(images, ids, [crop_view(calib, f, full, size) for f in ids])
        right = scene.world(ids, [oblique_view(calib, size, box[i], target[i], distance)[0] for i in rows])
        for f, i, a, b in zip(ids, rows, left, right):
            strip = np.empty((bar, 2 * size[1], 3), dtype=np.uint8)
            strip[:] = CANVAS_RGB
            text = "%s   F %04d / %d   %.2f s   |   %s   |   visible IoU %s   |   depth residual %s" % (
                take.seq_name, f, motion.num_frames, f / PT_FPS, PHASE_NAMES[int(obs.kind[nearest[i]])],
                _number(traj.per_frame_iou[f], "%.2f"), _number(100.0 * traj.per_frame_depth_err_m[f], "%.1f cm"))
            encoder.stdin.write(np.concatenate([np.concatenate([a, b], axis=1),
                                                _write(strip, [((14, 8), text, 20, True, TEXT_RGB)])]).tobytes())

    try:
        # A second thread decodes the next batch while the GPU draws the current one.
        with ThreadPoolExecutor(max_workers=1) as pool:
            source = batches()
            ahead = pool.submit(next, source, None)
            while True:
                item = ahead.result()
                if item is None:
                    break
                ahead = pool.submit(next, source, None)
                draw(*item)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode %s" % path)
        os.replace(str(partial), str(path))
    finally:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        if partial.exists():
            partial.unlink()
    return path
