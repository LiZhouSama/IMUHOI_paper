"""Stage 1: metric camera calibration from static room lines, 2D keypoints and Xsens SMPL-H joints.

The camera model is ``x_cam = R_cw (X_world + w(t)) + t_cw`` followed by a pinhole with radial distortion.

* Intrinsics and gravity come from vanishing points of straight room edges in the static plate. They do not
  depend on the inertial motion.
* Heading and position come from Xsens joints matched to COCO keypoints over the whole take.
* ``w(t)`` maps the inertial capture world to the room. Xsens root trajectories carry a horizontal stride gain
  and a slow positional drift, so one rigid transform cannot register a full take. ``w(t)`` holds a scalar gain
  on the horizontal root path plus a cubic spline with 5 s knots. The posed body itself is never deformed.

All matrices follow OpenCV (X right, Y down, Z forward). The world is the Y-up capture world of the export.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy.optimize import least_squares

from .inputs import HumanMotion, TakeEntry, iter_video_frames, load_video_median_plate

IMAGE_W, IMAGE_H = 1920, 1080
KEYPOINT_NOISE_PX = 5.0        # per axis, typical of the detector on real takes

# COCO-17 body keypoints and their SMPL joints. Both conventions use the subject's anatomical left and right,
# and SMPL left joints lie on +X of the rest pose (checked against the neutral SMPL-H template).
COCO_BODY = np.array([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
SMPL_BODY = np.array([16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])
LANDMARK_NAMES = ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
                  "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
# Joint whose rotation carries the segment that ends in each landmark.
SEGMENT_FRAME = np.array([9, 9, 16, 17, 18, 19, 0, 0, 1, 2, 4, 5])
# Segment-end corrections (metres, left side, mirrored for the right) from SMPL joint centres to COCO keypoints:
# torso-shoulder, shoulder-elbow, elbow-wrist, pelvis-hip, hip-knee, knee-ankle. COCO hips sit about 4 cm
# lateral of and above the SMPL hip centres, and COCO wrists about 5 cm towards the palm side.
COCO_LANDMARK_OFFSETS = 0.01 * np.array([
    [0.0, 0.5, 1.0], [0.3, -2.0, -3.0], [-2.5, 1.0, 5.0], [3.5, 4.0, 3.0], [-3.1, -2.4, -1.0], [1.5, 1.3, 1.6]])

SKELETON_BONES = ((0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (0, 1), (1, 4), (4, 7), (7, 10), (0, 2), (2, 5),
                  (5, 8), (8, 11), (9, 13), (13, 16), (16, 18), (18, 20), (20, 22), (9, 14), (14, 17), (17, 19),
                  (19, 21), (21, 23))


# ---------------------------------------------------------------------------------------------
# OpenCV <-> PyTorch3D
# ---------------------------------------------------------------------------------------------

def opencv_to_pytorch3d_cameras(K: torch.Tensor, R_cw: torch.Tensor, t_cw: torch.Tensor,
                                image_size: Tuple[int, int], raster_pixel_centers: bool = False):
    """Build ``PerspectiveCameras`` whose screen projection equals ``cv2.projectPoints`` without distortion.

    PyTorch3D stores row-vector rotations (``x_view = x R + T``) with +X left and +Y up, which transposes ``R_cw``
    and flips the first two view axes. ``raster_pixel_centers`` adds half a pixel because the rasterizer samples
    pixel ``i`` at screen coordinate ``i + 0.5`` while OpenCV places that pixel centre at ``i``.

    ``K [B, 3, 3]``, ``R_cw [B, 3, 3]``, ``t_cw [B, 3]``, ``image_size = (H, W)``.
    """
    from pytorch3d.renderer import PerspectiveCameras

    flip = torch.tensor([-1.0, -1.0, 1.0], device=K.device, dtype=K.dtype)
    shift = 0.5 if raster_pixel_centers else 0.0
    focal = torch.stack([K[:, 0, 0], K[:, 1, 1]], dim=-1)
    center = K[:, :2, 2] + shift
    size = torch.tensor([list(image_size)], device=K.device, dtype=K.dtype).expand(K.shape[0], 2)
    return PerspectiveCameras(focal_length=focal, principal_point=center, R=R_cw.transpose(1, 2) * flip,
                              T=t_cw * flip, in_ndc=False, image_size=size, device=K.device)


def scale_intrinsics(K: np.ndarray, scale: float) -> np.ndarray:
    """Intrinsics after area resampling by ``scale`` in the OpenCV pixel-centre convention."""
    out = np.array(K, dtype=np.float64)
    out[0, 0] *= scale
    out[1, 1] *= scale
    out[:2, 2] = (out[:2, 2] + 0.5) * scale - 0.5
    return out


def rasterize_depth(verts: torch.Tensor, faces: torch.Tensor, K: torch.Tensor, R_cw: torch.Tensor,
                    t_cw: torch.Tensor, image_size: Tuple[int, int], return_faces: bool = False):
    """Hard z-buffer ``[B, H, W]`` in metres, zero where nothing is hit. ``faces`` are shared by the batch."""
    from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
    from pytorch3d.structures import Meshes

    B = verts.shape[0]
    cams = opencv_to_pytorch3d_cameras(K.expand(B, 3, 3), R_cw.expand(B, 3, 3), t_cw.expand(B, 3), image_size, True)
    settings = RasterizationSettings(image_size=image_size, blur_radius=0.0, faces_per_pixel=1,
                                     max_faces_per_bin=20000, z_clip_value=0.05)
    frags = MeshRasterizer(cameras=cams, raster_settings=settings)(
        Meshes(verts=verts, faces=faces.unsqueeze(0).expand(B, -1, -1)))
    depth = frags.zbuf[..., 0].clamp(min=0.0)
    if not return_faces:
        return depth
    idx = frags.pix_to_face[..., 0]
    offset = torch.arange(B, device=idx.device).view(B, 1, 1) * faces.shape[0]
    return depth, torch.where(idx >= 0, idx - offset, idx)


# ---------------------------------------------------------------------------------------------
# Calibration container
# ---------------------------------------------------------------------------------------------

@dataclass
class CameraCalibration:
    """Static room camera plus the registration ``w(t)`` of the inertial world."""

    K: np.ndarray                 # [3, 3]
    dist: np.ndarray              # [5] OpenCV order (k1, k2, p1, p2, k3)
    R_cw: np.ndarray              # [3, 3]
    t_cw: np.ndarray              # [3]
    world_offset: np.ndarray      # [T, 3] w(t), zero-mean drift plus stride gain
    time_offset_s: float          # video time minus capture time of the same instant
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def t_cw_frames(self) -> np.ndarray:
        """Per-frame translation so that ``x_cam = R_cw X_world + t_cw_frames[t]``."""
        return self.t_cw[None] + self.world_offset @ self.R_cw.T

    @property
    def camera_center(self) -> np.ndarray:
        return -self.R_cw.T @ self.t_cw

    def undistort_maps(self) -> Tuple[np.ndarray, np.ndarray]:
        return cv2.initUndistortRectifyMap(self.K, self.dist, None, self.K, (IMAGE_W, IMAGE_H), cv2.CV_16SC2)

    def project(self, X: np.ndarray, frame: Optional[int] = None, distort: bool = False) -> np.ndarray:
        """Project ``[..., 3]`` world points to pixels of the (un)distorted image."""
        t = self.t_cw if frame is None else self.t_cw_frames[frame]
        cam = np.asarray(X, dtype=np.float64) @ self.R_cw.T + t
        return _pinhole(cam, self.K[0, 0], self.K[:2, 2], self.dist[0] if distort else 0.0,
                        self.dist[1] if distort else 0.0)

    def to_json(self) -> Dict[str, Any]:
        return dict(K=self.K.tolist(), dist=self.dist.tolist(), R_cw=self.R_cw.tolist(), t_cw=self.t_cw.tolist(),
                    camera_center_world=self.camera_center.tolist(), time_offset_s=self.time_offset_s,
                    image_size_wh=[IMAGE_W, IMAGE_H], convention="OpenCV x_cam = R_cw (X_world + world_offset[t]) + t_cw",
                    world_offset=np.round(self.world_offset, 5).tolist(), diagnostics=self.diagnostics)

    @staticmethod
    def from_json(path: Path) -> "CameraCalibration":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return CameraCalibration(K=np.array(d["K"]), dist=np.array(d["dist"]), R_cw=np.array(d["R_cw"]),
                                 t_cw=np.array(d["t_cw"]), world_offset=np.array(d["world_offset"]),
                                 time_offset_s=float(d["time_offset_s"]), diagnostics=d["diagnostics"])


def _pinhole(cam: np.ndarray, f: float, c: np.ndarray, k1: float, k2: float) -> np.ndarray:
    x = cam[..., :2] / np.maximum(cam[..., 2:], 0.1)
    r2 = (x ** 2).sum(axis=-1, keepdims=True)
    return x * (1.0 + k1 * r2 + k2 * r2 ** 2) * f + c


def _rodrigues(v: Sequence[float]) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(v, dtype=np.float64).reshape(3, 1))[0]


# ---------------------------------------------------------------------------------------------
# Room geometry from straight lines
# ---------------------------------------------------------------------------------------------

@dataclass
class SceneGeometry:
    """Focal length, radial distortion and gravity from three orthogonal vanishing points."""

    focal: float
    focal_sigma: float
    k1: float
    k1_sigma: float
    gravity_cam: np.ndarray       # unit world-down direction in camera axes
    num_lines: int
    angle_err_deg: float


def _vp_residual(direction: np.ndarray, seg: np.ndarray, f: float) -> np.ndarray:
    """Sine of the angle between each segment and the line from its midpoint to the vanishing point."""
    mid = 0.5 * (seg[:, :2] + seg[:, 2:])
    d = seg[:, 2:] - seg[:, :2]
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    to_vp = direction[:2][None] * f - direction[2] * mid
    to_vp = to_vp / (np.linalg.norm(to_vp, axis=1, keepdims=True) + 1e-9)
    return to_vp[:, 0] * d[:, 1] - to_vp[:, 1] * d[:, 0]


def estimate_scene_geometry(plate_rgb: np.ndarray, min_length: float = 70.0) -> Optional[SceneGeometry]:
    """Manhattan calibration of an indoor plate. Returns ``None`` if the lines do not support it."""
    gray = cv2.cvtColor(plate_rgb, cv2.COLOR_RGB2GRAY)
    found = cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV).detect(gray)[0]
    if found is None:
        return None
    h, w = gray.shape
    center = np.array([w / 2.0, h / 2.0])
    seg = found[:, 0].astype(np.float64) - np.tile(center, 2)
    length = np.linalg.norm(seg[:, 2:] - seg[:, :2], axis=1)
    seg, length = seg[length > min_length], length[length > min_length]
    if len(seg) < 40:
        return None
    angle = np.abs(np.degrees(np.arctan2(seg[:, 3] - seg[:, 1], seg[:, 2] - seg[:, 0])))
    vertical = np.abs(angle - 90.0) < 20.0
    if vertical.sum() < 8:
        return None

    # Coarse search: gravity from near-vertical edges, then heading of the horizontal pair for every focal length.
    best: Optional[Tuple[float, float, np.ndarray]] = None
    for f in np.arange(800.0, 2001.0, 50.0):
        def vertical_cost(z: np.ndarray) -> np.ndarray:
            r = _vp_residual(np.array([z[0], 1.0, z[1]]), seg[vertical], f)
            return np.arctan(r / 0.01) * np.sqrt(length[vertical])

        z = least_squares(vertical_cost, [0.0, 0.1], loss="soft_l1").x
        down = np.array([z[0], 1.0, z[1]])
        down /= np.linalg.norm(down)
        h0 = np.cross(down, [0.0, 0.0, 1.0])
        h0 /= np.linalg.norm(h0)
        h1 = np.cross(down, h0)
        for a in np.radians(np.arange(0.0, 90.0, 1.0)):
            d1 = np.cos(a) * h0 + np.sin(a) * h1
            axes = np.stack([d1, down, np.cross(down, d1)], axis=1)
            r = np.stack([_vp_residual(axes[:, i], seg, f) for i in range(3)])
            score = float((length * np.exp(-(np.abs(r).min(axis=0) / 0.012) ** 2)).sum())
            if best is None or score > best[0]:
                best = (score, f, axes)
    assert best is not None
    _, f0, axes0 = best

    def undistort(p: np.ndarray, k1: float, f: float) -> np.ndarray:
        x = p / f
        y = x.copy()
        for _ in range(5):
            y = x / (1.0 + k1 * (y ** 2).sum(axis=-1, keepdims=True))
        return y * f

    def residuals(z: np.ndarray) -> np.ndarray:
        f, axes = f0 * np.exp(z[0]), axes0 @ _rodrigues(z[1:4])
        s = np.concatenate([undistort(seg[:, :2], z[4], f), undistort(seg[:, 2:], z[4], f)], axis=1)
        return np.stack([_vp_residual(axes[:, i], s, f) for i in range(3)])

    z = np.zeros(5)
    sol, inlier, r = None, None, None
    for it in range(6):
        r = residuals(z)
        owner = np.abs(r).argmin(axis=0)
        inlier = np.abs(r).min(axis=0) < (0.03 if it < 2 else 0.012)

        def cost(v: np.ndarray) -> np.ndarray:
            rr = residuals(v)[owner, np.arange(len(owner))] * np.sqrt(length) / 0.05
            return np.concatenate([rr[inlier], [v[4] / 0.05]])

        sol = least_squares(cost, z, loss="soft_l1")
        z = sol.x
    n = int(inlier.sum())
    counts = [int((inlier & (owner == i)).sum()) for i in range(3)]
    if min(counts) < 6:
        return None
    cov = np.linalg.inv(sol.jac.T @ sol.jac) * 2.0 * sol.cost / max(1, n - 5)
    focal = f0 * float(np.exp(z[0]))
    down = (axes0 @ _rodrigues(z[1:4]))[:, 1]
    down = down * np.sign(down[1])
    return SceneGeometry(focal=focal, focal_sigma=focal * float(np.sqrt(cov[0, 0])), k1=float(z[4]),
                         k1_sigma=float(np.sqrt(cov[4, 4])), gravity_cam=down, num_lines=n,
                         angle_err_deg=float(np.degrees(np.median(np.abs(r).min(axis=0)[inlier]))))


# ---------------------------------------------------------------------------------------------
# 2D keypoints
# ---------------------------------------------------------------------------------------------

@dataclass
class KeypointSet:
    """Person detections pooled over frames. One frame may contribute several rows."""

    frame: np.ndarray   # [N] capture frame used to address the image
    uv: np.ndarray      # [N, 12, 2]
    valid: np.ndarray   # [N, 12]


def detect_person_keypoints(video: Path, frames: Sequence[int], device: torch.device,
                            person_score: float = 0.9, keypoint_logit: float = 4.0) -> KeypointSet:
    """COCO keypoints from Keypoint R-CNN.

    torchvision reports heat-map logits as keypoint scores, so reliability is thresholded on the logit scale
    (4.0 rejects occluded limbs, reliable joints sit around 8 to 15).
    """
    from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn

    model = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1).to(device).eval()
    F, UV, V = [], [], []
    with torch.no_grad():
        for i, image in iter_video_frames(video, frames):
            x = torch.from_numpy(image).to(device).permute(2, 0, 1).float() / 255.0
            pred = model([x])[0]
            for score, kp, logit in zip(pred["scores"], pred["keypoints"], pred["keypoints_scores"]):
                if float(score) < person_score:
                    continue
                F.append(i)
                UV.append(kp[COCO_BODY, :2].cpu().numpy())
                V.append((logit[COCO_BODY] > keypoint_logit).cpu().numpy())
    del model
    if not F:
        raise RuntimeError("No person detected in %s" % video)
    return KeypointSet(np.array(F), np.stack(UV).astype(np.float64), np.stack(V))


def landmark_positions(joints: np.ndarray, rot: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """COCO landmark positions ``[N, 12, 3]`` from SMPL joints and chained segment-end offsets ``[6, 3]``."""
    mirror = np.array([-1.0, 1.0, 1.0])
    both = np.stack([offsets, offsets * mirror], axis=1)
    e = np.einsum("nkij,kj->nki", rot[:, SEGMENT_FRAME], both.reshape(12, 3))
    e[:, 2:4] += e[:, 0:2]
    e[:, 4:6] += e[:, 2:4]
    e[:, 8:10] += e[:, 6:8]
    e[:, 10:12] += e[:, 8:10]
    return joints[:, SMPL_BODY] + e


# ---------------------------------------------------------------------------------------------
# Pose initialisation
# ---------------------------------------------------------------------------------------------

def multi_start_pnp(X: np.ndarray, uv: np.ndarray, focal_grid: Sequence[float],
                    image_size: Tuple[int, int] = (IMAGE_W, IMAGE_H), reproj_px: float = 25.0) -> Dict[str, Any]:
    """RANSAC PnP on pooled correspondences for every focal length. Keeps the largest consensus set."""
    best: Optional[Dict[str, Any]] = None
    for f in focal_grid:
        K = np.array([[f, 0.0, image_size[0] / 2.0], [0.0, f, image_size[1] / 2.0], [0.0, 0.0, 1.0]])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X, uv, K, None, iterationsCount=2000, reprojectionError=reproj_px,
                                                 flags=cv2.SOLVEPNP_EPNP)
        n = 0 if (not ok or inl is None) else len(inl)
        if n >= 6 and (best is None or n > best["inliers"]):
            rvec, tvec = cv2.solvePnPRefineLM(X[inl[:, 0]], uv[inl[:, 0]], K, None, rvec, tvec)
            best = dict(focal=float(f), inliers=n, total=len(X), R=_rodrigues(rvec), t=tvec.ravel())
    if best is None:
        raise RuntimeError("PnP failed for every focal length")
    return best


def heading_sweep(X: np.ndarray, uv: np.ndarray, focal: float, center: np.ndarray,
                  gravity_cam: np.ndarray, step_deg: float = 5.0) -> Dict[str, Any]:
    """With gravity known, sweep heading and solve translation linearly by reweighted least squares."""
    down = np.array([0.0, -1.0, 0.0])
    axis = np.cross(down, gravity_cam)
    s, c = np.linalg.norm(axis), float(down @ gravity_cam)
    R0 = _rodrigues(axis / max(s, 1e-12) * np.arctan2(s, c))
    x = (uv - center) / focal
    best: Optional[Dict[str, Any]] = None
    for yaw in np.radians(np.arange(0.0, 360.0, step_deg)):
        R = R0 @ _rodrigues([0.0, yaw, 0.0])
        cam = X @ R.T
        A = np.zeros((2 * len(X), 3))
        b = np.zeros(2 * len(X))
        A[0::2, 0], A[0::2, 2], b[0::2] = 1.0, -x[:, 0], x[:, 0] * cam[:, 2] - cam[:, 0]
        A[1::2, 1], A[1::2, 2], b[1::2] = 1.0, -x[:, 1], x[:, 1] * cam[:, 2] - cam[:, 1]
        w = np.ones(len(b))
        for _ in range(12):
            t = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]
            w = 1.0 / np.sqrt(np.maximum(np.abs(A @ t - b), 0.05))
        if (cam[:, 2] + t[2]).min() < 0.3:
            continue
        err = float(np.median(np.linalg.norm(_pinhole(cam + t, focal, center, 0.0, 0.0) - uv, axis=1)))
        if best is None or err < best["median_px"]:
            best = dict(median_px=err, R=R, t=t)
    if best is None:
        raise RuntimeError("No heading places the subject in front of the camera")
    return best


# ---------------------------------------------------------------------------------------------
# Bundle adjustment
# ---------------------------------------------------------------------------------------------

def _spline_basis(frames: np.ndarray, num_frames: int, knot_frames: float) -> np.ndarray:
    n = max(4, int(np.ceil(num_frames / knot_frames)) + 3)
    knots = np.concatenate([[0.0] * 3, np.linspace(0.0, num_frames, n - 2), [num_frames] * 3])
    x = np.clip(np.asarray(frames, dtype=np.float64), 0.0, num_frames - 1e-6)
    return np.stack([BSpline(knots, np.eye(n)[i], 3)(x) for i in range(n)], axis=1)


@dataclass
class BundleResult:
    K: np.ndarray
    dist: np.ndarray
    R_cw: np.ndarray
    t_cw: np.ndarray
    body_minus_video_s: float
    stride_gain: float
    drift_coef: np.ndarray
    landmark_offsets: np.ndarray
    world_offset: np.ndarray
    errors_px: np.ndarray        # [N, 12] for all rows
    kept: np.ndarray             # [N] rows used by the last fit


def bundle_adjust(joints: np.ndarray, rot: np.ndarray, kps: KeypointSet, R0: np.ndarray, t0: np.ndarray,
                  focal0: float, scene: Optional[SceneGeometry] = None, register_motion: bool = True,
                  landmark_offsets: Optional[np.ndarray] = COCO_LANDMARK_OFFSETS, landmark_sigma_m: float = 0.01,
                  knot_s: float = 5.0, fps: float = 30.0, row_gate_px: float = 45.0,
                  image_size: Tuple[int, int] = (IMAGE_W, IMAGE_H)) -> BundleResult:
    """Robust joint solve of the camera and, if ``register_motion``, of time offset, stride gain and drift.

    ``joints [T, J, 3]`` and ``rot [T, J, 3, 3]`` use capture indexing. With ``landmark_offsets=None`` the 12
    keypoints are treated as exact SMPL joint centres.

    Principal point, heading and drift nearly compensate each other, and without room lines only the keypoints separate
    them. The priors therefore have to be weighed against the real precision of the keypoints: the residuals are scaled
    by ``KEYPOINT_NOISE_PX`` and, if they turn out to be smaller, the last solve uses their measured spread.
    """
    T = joints.shape[0]
    use_landmarks = landmark_offsets is not None
    prior_lm = landmark_offsets if use_landmarks else np.zeros((6, 3))
    center0 = np.array([image_size[0] / 2.0, image_size[1] / 2.0])
    horizontal = np.array([1.0, 0.0, 1.0])
    root_mean = joints[:, 0].mean(axis=0) * horizontal
    basis = _spline_basis(kps.frame, T, knot_s * fps)
    n_knot = basis.shape[1]
    drift_scale = np.array([0.10, 0.03, 0.10])

    if scene is not None:
        focal0, k0 = scene.focal, scene.k1
        # The subject only constrains intrinsics through a template body, so the room lines dominate them.
        sig = dict(f=2.0, c=1.0, k1=0.001, k2=0.001)
    else:
        k0 = 0.0
        sig = dict(f=0.3 * focal0, c=15.0, k1=0.05, k2=0.05)

    n_static, n_motion, n_lm = 11, 2, 18
    def split(z: np.ndarray) -> Dict[str, Any]:
        m = z[n_static:]
        return dict(
            f=focal0 + z[0] * sig["f"], c=center0 + z[1:3] * sig["c"], k1=k0 + z[3] * sig["k1"], k2=z[4] * sig["k2"],
            R=_rodrigues(z[5:8] * 0.05) @ R0, t=t0 + z[8:11] * 0.2,
            dt=m[0] * 0.05 if register_motion else 0.0, gain=m[1] * 0.1 if register_motion else 0.0,
            lm=prior_lm + (m[2:20].reshape(6, 3) * landmark_sigma_m if (use_landmarks and register_motion) else 0.0),
            drift=m[20:].reshape(n_knot, 3) * drift_scale if register_motion else np.zeros((n_knot, 3)))

    def predict(p: Dict[str, Any]) -> np.ndarray:
        x = np.clip(kps.frame + p["dt"] * fps, 0.0, T - 1.0)
        a = np.floor(x).astype(int)
        b = np.minimum(a + 1, T - 1)
        w = (x - a)[:, None, None]
        J = joints[a] * (1.0 - w) + joints[b] * w
        X = landmark_positions(J, rot[a], p["lm"])
        shift = p["gain"] * (J[:, 0] * horizontal - root_mean) + basis @ p["drift"]
        cam = (X + shift[:, None]) @ p["R"].T + p["t"]
        return _pinhole(cam, p["f"], p["c"], p["k1"], p["k2"])

    def solve(z0: np.ndarray, kept: np.ndarray, noise_px: float = KEYPOINT_NOISE_PX) -> np.ndarray:
        mask = kps.valid & kept[:, None]

        def cost(z: np.ndarray) -> np.ndarray:
            p = split(z)
            terms = [((predict(p) - kps.uv)[mask] / noise_px).ravel(), z[:5]]
            if scene is not None:
                terms.append((p["R"] @ np.array([0.0, -1.0, 0.0]) - scene.gravity_cam) / np.radians(0.05))
            if register_motion:
                m = z[n_static:]
                d = m[20:].reshape(n_knot, 3)
                terms += [m[:1], m[1:2] * 0.3, m[2:20] * 4.0, d.ravel(), (np.diff(d, axis=0) * 3.0).ravel(),
                          d.mean(axis=0) * 40.0]
            return np.concatenate(terms)

        return least_squares(cost, z0, loss="soft_l1", max_nfev=60).x

    def errors(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        e = np.linalg.norm(predict(split(z)) - kps.uv, axis=-1)
        med = np.array([np.median(r[v]) if v.sum() >= 5 else np.inf for r, v in zip(e, kps.valid)])
        return e, med

    size = n_static + ((n_motion + n_lm + 3 * n_knot) if register_motion else 0)
    z = np.zeros(size)
    _, med = errors(z)
    kept = med < max(80.0, 1.8 * float(np.median(med[np.isfinite(med)])))
    for _ in range(3):
        z = solve(z, kept)
        e, med = errors(z)
        # Reflections and bystanders drop out here. Each frame keeps its best matching person.
        kept_new = med < row_gate_px
        for f in np.unique(kps.frame):
            rows = np.where(kps.frame == f)[0]
            kept_new[rows] &= rows == rows[np.argmin(med[rows])]
        if np.array_equal(kept_new, kept):
            break
        kept = kept_new
    for _ in range(2):
        noise_px = 1.4826 * float(np.median(np.abs((predict(split(z)) - kps.uv)[kps.valid & kept[:, None]])))
        if noise_px >= KEYPOINT_NOISE_PX:
            break
        z = solve(z, kept, max(noise_px, 0.1 * KEYPOINT_NOISE_PX))
        e, _ = errors(z)

    p = split(z)
    K = np.array([[p["f"], 0.0, p["c"][0]], [0.0, p["f"], p["c"][1]], [0.0, 0.0, 1.0]])
    # The images fix only the sum of camera position and mean drift. w(t) has zero mean over the take by convention.
    dense = _spline_basis(np.arange(T), T, knot_s * fps)
    constant = (dense @ p["drift"]).mean(axis=0)
    drift = p["drift"] - constant
    world_offset = p["gain"] * (joints[:, 0] * horizontal - root_mean) + dense @ drift
    return BundleResult(K=K, dist=np.array([p["k1"], p["k2"], 0.0, 0.0, 0.0]), R_cw=p["R"], t_cw=p["t"] + p["R"] @ constant,
                        body_minus_video_s=float(p["dt"]), stride_gain=1.0 + float(p["gain"]), drift_coef=drift,
                        landmark_offsets=p["lm"], world_offset=world_offset, errors_px=e, kept=kept)


# ---------------------------------------------------------------------------------------------
# Silhouette verification
# ---------------------------------------------------------------------------------------------

def segment_people(images: Sequence[np.ndarray], device: torch.device, score: float = 0.8) -> List[List[np.ndarray]]:
    """Boolean person masks per image from Mask R-CNN v2."""
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1).to(device).eval()
    out = []
    with torch.no_grad():
        for image in images:
            p = model([torch.from_numpy(image).to(device).permute(2, 0, 1).float() / 255.0])[0]
            keep = (p["labels"] == 1) & (p["scores"] > score)
            out.append([m[0].cpu().numpy() > 0.5 for m in p["masks"][keep]])
    del model
    return out


def human_silhouette_iou(calib: CameraCalibration, motion: HumanMotion, frames: Sequence[int],
                         images: Dict[int, np.ndarray], device: torch.device) -> Dict[int, float]:
    """IoU between the posed neutral SMPL-H body and the best matching person mask on undistorted frames."""
    people = segment_people([images[f] for f in frames], device)
    faces = torch.from_numpy(motion.faces).to(device)
    K = torch.from_numpy(calib.K).float().to(device)[None]
    R = torch.from_numpy(calib.R_cw).float().to(device)[None]
    result = {}
    for f, masks in zip(frames, people):
        verts = torch.from_numpy(motion.verts[f]).to(device)[None]
        t = torch.from_numpy(calib.t_cw_frames[f]).float().to(device)[None]
        body = rasterize_depth(verts, faces, K, R, t, (IMAGE_H, IMAGE_W))[0].cpu().numpy() > 0
        ious = [float((body & m).sum()) / max(1, int((body | m).sum())) for m in masks]
        if ious:
            result[int(f)] = max(ious)
    return result


# ---------------------------------------------------------------------------------------------
# Take-level entry point
# ---------------------------------------------------------------------------------------------

def spread_frames(joints: np.ndarray, count: int) -> np.ndarray:
    """Frames that cover the take uniformly in time and in horizontal root path length."""
    T = joints.shape[0]
    if T <= count:
        return np.arange(T)
    step = np.linalg.norm(np.diff(joints[:, 0, [0, 2]], axis=0), axis=1)
    path = np.concatenate([[0.0], np.cumsum(step)])
    progress = 0.5 * np.arange(T) / (T - 1) + 0.5 * path / max(path[-1], 1e-6)
    return np.unique(np.searchsorted(progress, np.linspace(0.0, progress[-1], count)).clip(0, T - 1))


def calibrate_take(take: TakeEntry, motion: HumanMotion, device: torch.device, cache_dir: Path,
                   num_keypoint_frames: int = 120, num_mask_frames: int = 14,
                   focal_grid: Sequence[float] = (800, 1000, 1200, 1400, 1600, 1800)) -> CameraCalibration:
    """Solve the camera of one take and verify it on joints and silhouettes."""
    joints, rot = motion.joints24.astype(np.float64), motion.rot24.astype(np.float64)
    scene = estimate_scene_geometry(load_video_median_plate(take.source_video, cache_dir))
    kps = detect_person_keypoints(take.trimmed_mp4, spread_frames(joints, num_keypoint_frames), device)

    X = landmark_positions(joints[kps.frame], rot[kps.frame], COCO_LANDMARK_OFFSETS)[kps.valid]
    uv = kps.uv[kps.valid]
    pnp = multi_start_pnp(X, uv, focal_grid)
    starts = [("pnp_ransac", pnp["R"], pnp["t"], pnp["focal"])]
    if scene is not None:
        sweep = heading_sweep(X, uv, scene.focal, np.array([IMAGE_W / 2.0, IMAGE_H / 2.0]), scene.gravity_cam)
        starts.append(("heading_sweep", sweep["R"], sweep["t"], scene.focal))

    def score(b: BundleResult) -> float:
        used = np.where(kps.valid & b.kept[:, None], np.minimum(b.errors_px, 60.0), np.nan)
        return float(np.nanmean(used)) - 0.05 * int(b.kept.sum())

    solved = [(name, bundle_adjust(joints, rot, kps, R0, t0, f0, scene)) for name, R0, t0, f0 in starts]
    name, ba = min(solved, key=lambda item: score(item[1]))
    static = bundle_adjust(joints, rot, kps, ba.R_cw, ba.t_cw, ba.K[0, 0], scene, register_motion=False)

    used = kps.valid & ba.kept[:, None]
    err = ba.errors_px[used]
    static_err = static.errors_px[used]
    calib = CameraCalibration(K=ba.K, dist=ba.dist, R_cw=ba.R_cw, t_cw=ba.t_cw, world_offset=ba.world_offset,
                              time_offset_s=-ba.body_minus_video_s)
    # Raw SMPL joint centres without the COCO landmark correction, for reference.
    frames_used = np.clip(np.rint(kps.frame + ba.body_minus_video_s * 30.0).astype(int), 0, len(joints) - 1)
    raw = np.stack([calib.project(joints[f][SMPL_BODY], frame=f, distort=True) for f in frames_used])
    raw_err = np.linalg.norm(raw - kps.uv, axis=-1)[used]

    mask_frames = np.unique(np.linspace(0.04 * len(joints), 0.96 * len(joints), num_mask_frames).astype(int))
    map1, map2 = calib.undistort_maps()
    images = {f: cv2.remap(im, map1, map2, cv2.INTER_LINEAR)
              for f, im in iter_video_frames(take.trimmed_mp4, mask_frames, calib.time_offset_s)}
    iou = human_silhouette_iou(calib, motion, list(images), images, device)

    drift = ba.world_offset - (ba.stride_gain - 1.0) * ((joints[:, 0] - joints[:, 0].mean(axis=0)) * [1.0, 0.0, 1.0])
    calib.diagnostics = dict(
        initialisation=name, num_keypoint_frames=int(len(np.unique(kps.frame))),
        num_person_rows_used=int(ba.kept.sum()), num_keypoints_used=int(used.sum()),
        reproj_median_px=float(np.median(err)), reproj_mean_px=float(err.mean()),
        reproj_p90_px=float(np.percentile(err, 90)),
        reproj_median_px_per_landmark={n: round(float(np.median(ba.errors_px[:, i][used[:, i]])), 2)
                                       for i, n in enumerate(LANDMARK_NAMES) if used[:, i].any()},
        reproj_median_px_raw_smpl_joints=float(np.median(raw_err)),
        reproj_median_px_static_camera_only=float(np.median(static_err)),
        human_mask_iou_mean=float(np.mean(list(iou.values()))) if iou else None,
        human_mask_iou_median=float(np.median(list(iou.values()))) if iou else None,
        human_mask_iou_per_frame={str(k): round(v, 3) for k, v in iou.items()},
        stride_gain=ba.stride_gain, drift_range_m=np.ptp(drift, axis=0).round(4).tolist(),
        camera_height_m=float(calib.camera_center[1]),
        pnp_multi_start=dict(focal=pnp["focal"], inliers=pnp["inliers"], total=pnp["total"]),
        scene_lines=None if scene is None else dict(
            focal=scene.focal, focal_sigma=scene.focal_sigma, k1=scene.k1, k1_sigma=scene.k1_sigma,
            num_lines=scene.num_lines, median_angle_err_deg=scene.angle_err_deg,
            gravity_cam=scene.gravity_cam.tolist()))
    return calib


# ---------------------------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------------------------

def shade_mesh(verts: torch.Tensor, faces: torch.Tensor, K: torch.Tensor, R_cw: torch.Tensor, t_cw: torch.Tensor,
               image_size: Tuple[int, int], color: Sequence[float], face_colors: Optional[torch.Tensor] = None):
    """Head-light shaded render of one mesh. Returns ``rgb [H, W, 3]`` in [0, 1] and ``depth [H, W]``."""
    depth, idx = rasterize_depth(verts[None], faces, K[None], R_cw[None], t_cw[None], image_size, return_faces=True)
    depth, idx = depth[0], idx[0]
    cam = verts @ R_cw.T + t_cw
    tri = cam[faces]
    n = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
    n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    light = torch.tensor([-0.35, -0.55, -0.76], device=verts.device)
    lambert = 0.38 + 0.62 * (n @ light).abs()
    base = torch.tensor(color, device=verts.device, dtype=torch.float32).expand(faces.shape[0], 3) \
        if face_colors is None else face_colors
    shaded = (base * lambert[:, None]).clamp(0.0, 1.0)
    rgb = torch.where((idx >= 0)[..., None], shaded[idx.clamp(min=0)], torch.zeros((), device=verts.device))
    return rgb, depth


def save_calibration_overlay(path: Path, calib: CameraCalibration, take: TakeEntry, motion: HumanMotion,
                             device: torch.device, frames: Optional[Sequence[int]] = None) -> None:
    """Projected SMPL-H mesh and skeleton on four undistorted frames spread over depth and time."""
    T = motion.num_frames
    if frames is None:
        frames = np.linspace(0.06 * T, 0.94 * T, 4).astype(int)
    map1, map2 = calib.undistort_maps()
    faces = torch.from_numpy(motion.faces).to(device)
    K = torch.from_numpy(calib.K).float().to(device)
    R = torch.from_numpy(calib.R_cw).float().to(device)
    tiles = []
    for f, image in iter_video_frames(take.trimmed_mp4, frames, calib.time_offset_s):
        image = cv2.remap(image, map1, map2, cv2.INTER_LINEAR)
        rgb, depth = shade_mesh(torch.from_numpy(motion.verts[f]).to(device), faces, K, R,
                                torch.from_numpy(calib.t_cw_frames[f]).float().to(device), (IMAGE_H, IMAGE_W),
                                (0.30, 0.58, 1.0))
        m = (depth > 0).cpu().numpy()[..., None]
        out = np.where(m, 0.45 * image + 0.55 * 255.0 * rgb.cpu().numpy(), image).astype(np.uint8)
        uv = np.rint(calib.project(motion.joints24[f], frame=f)).astype(int)
        for a, b in SKELETON_BONES:
            cv2.line(out, tuple(map(int, uv[a])), tuple(map(int, uv[b])), (255, 235, 59), 3, cv2.LINE_AA)
        for p in uv:
            cv2.circle(out, tuple(map(int, p)), 5, (229, 57, 53), -1, cv2.LINE_AA)
        cv2.putText(out, "%s  frame %d" % (take.seq_name, f), (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                    (255, 255, 255), 3, cv2.LINE_AA)
        tiles.append(cv2.resize(out, (960, 540), interpolation=cv2.INTER_AREA))
    sheet = np.concatenate([np.concatenate(tiles[:2], axis=1), np.concatenate(tiles[2:4], axis=1)], axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
