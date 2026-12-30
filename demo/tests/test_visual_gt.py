"""Tests of the IMU-free visual object pose pipeline in ``demo/visual_gt``.

Synthetic evidence is ray-cast with Open3D, which shares no code with the PyTorch3D rasterizer of the pipeline. Mistakes
in pixel centres, axes or the world offset ``w(t)`` therefore cannot cancel out between the data and the solver.
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

from visual_gt import camera_calib as cam
from visual_gt import inputs as vin
from visual_gt import run_visual_gt as cli
from visual_gt import visualize as vis
from visual_gt.object_masks_depth import KIND_HELD, KIND_REST, ObjectObservations, render_human_depth
from visual_gt.pose_optimizer import (PoseOptConfig, PoseTrajectory, close_string_bed, recover_object_pose,
                                      rest_phases_from_rotation)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MONITOR = vin.REPO_ROOT / "demo" / "profiles" / "meshes" / "monitor.obj"
BADMIN = vin.REPO_ROOT / "demo" / "profiles" / "meshes" / "badmin.obj"
needs_gpu = pytest.mark.skipif(DEVICE.type != "cuda", reason="renders and optimises on CUDA")
needs_body = pytest.mark.skipif(not vin.SMPLH_NEUTRAL_PATH.is_file(), reason="SMPL-H model is not installed")


# ---------------------------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------------------------

def look_at(eye: Sequence[float], target: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """OpenCV extrinsics ``(R_cw, t_cw)`` of a level camera in a Y-up world."""
    z = np.asarray(target, float) - np.asarray(eye, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return R, -R @ np.asarray(eye, float)


def angle_deg(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1.0) / 2.0, -1.0, 1.0))))


def cast_depth(verts: np.ndarray, faces: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray, size: Tuple[int, int],
               sub: int = 1) -> np.ndarray:
    """Ray-cast camera depth ``[H sub, W sub]``, zero without a hit. Pixel ``i`` has its centre at coordinate ``i``."""
    import open3d as o3d

    u, v = np.meshgrid((np.arange(size[1] * sub) + 0.5) / sub - 0.5, (np.arange(size[0] * sub) + 0.5) / sub - 0.5)
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1) @ R
    ray = np.concatenate([np.broadcast_to(-R.T @ t, ray.shape), ray], axis=-1).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(verts, np.float32)), o3d.core.Tensor(np.asarray(faces, np.uint32)))
    hit = scene.cast_rays(o3d.core.Tensor(ray))["t_hit"].numpy()       # ray directions have unit camera depth
    return np.where(np.isfinite(hit), hit, 0.0)


# ---------------------------------------------------------------------------------------------
# Synthetic body, object and observations
# ---------------------------------------------------------------------------------------------

def carrying_body(yaw_deg: np.ndarray, trans: np.ndarray) -> vin.HumanMotion:
    """Neutral SMPL-H body with bent elbows and forward palms, one row per frame."""
    from human_body_prior.body_model.body_model import BodyModel

    T = len(trans)
    pose = np.zeros((T, 52, 3), dtype=np.float32)
    pose[:, 0, 1] = np.radians(yaw_deg)
    pose[:, 16, 2], pose[:, 17, 2] = -np.radians(72.0), np.radians(72.0)
    pose[:, 18, 1], pose[:, 19, 1] = -np.radians(85.0), np.radians(85.0)
    model = BodyModel(bm_fname=str(vin.SMPLH_NEUTRAL_PATH), num_betas=16).to(DEVICE).eval()
    a, x = torch.from_numpy(pose).to(DEVICE), torch.from_numpy(np.asarray(trans, np.float32)).to(DEVICE)
    with torch.no_grad():
        out = model(root_orient=a[:, 0], pose_body=a[:, 1:22].reshape(T, 63), pose_hand=a[:, 22:].reshape(T, 90), trans=x)
    joints = out.Jtr[:, :52].cpu().numpy()
    parent = np.load(str(vin.SMPLH_NEUTRAL_PATH), allow_pickle=True)["kintree_table"][0].astype(np.int64)
    local = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(T, 52, 3, 3)
    world = local.copy()
    for j in range(1, 52):
        world[:, j] = world[:, parent[j]] @ local[:, j]
    palms = 0.5 * (joints[:, [20, 21]] + joints[:, [25, 40]])           # wrist to middle finger base
    return vin.HumanMotion(
        verts=out.v.cpu().numpy(), faces=model.f.cpu().numpy().astype(np.int64), joints52=joints,
        joints24=np.concatenate([joints[:, :22], palms], axis=1).astype(np.float32),
        rot24=np.concatenate([world[:, :22], world[:, [20, 21]]], axis=1).astype(np.float32))


def monitor_rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Object rotation in degrees. Zero stands the monitor on its foot (mesh +x points up)."""
    turn = [Rotation.from_euler(axis, angle, degrees=True) for axis, angle in (("y", yaw), ("x", pitch), ("z", roll + 90.0))]
    return (turn[0] * turn[1] * turn[2]).as_matrix()


def load_monitor() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mesh = trimesh.load(str(MONITOR), process=False, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    return verts, np.asarray(mesh.faces, dtype=np.int64), 0.5 * (verts.min(0) + verts.max(0))


def observe(motion: vin.HumanMotion, calib: cam.CameraCalibration, frames: np.ndarray, R: np.ndarray, t: np.ndarray,
            kind: Sequence[int], rest_id: Sequence[int], scale: float = 0.25, sub: int = 4,
            seed: int = 0) -> Tuple[ObjectObservations, np.ndarray]:
    """Stage 2 output for known object poses, plus the share of every silhouette that the body hides."""
    verts, faces, _ = load_monitor()
    size, K = (int(cam.IMAGE_H * scale), int(cam.IMAGE_W * scale)), cam.scale_intrinsics(calib.K, scale)
    mean = lambda x: x.reshape(size[0], sub, size[1], sub).mean((1, 3))
    rng = np.random.default_rng(seed)
    soft, person, depth, hidden = [], [], [], []
    for k, f in enumerate(frames):
        shift = calib.t_cw_frames[f]
        zo = cast_depth(verts @ R[k].T + t[k], faces, K, calib.R_cw, shift, size, sub)
        zh = cast_depth(motion.verts[f], motion.faces, K, calib.R_cw, shift, size, sub)
        front = (zh > 0) & ((zo == 0) | (zh < zo))
        seen = (zo > 0) & ~front
        soft.append(np.round(255.0 * mean(seen)).astype(np.uint8))
        person.append(mean(front) >= 0.5)
        # One centimetre of noise on the metric depth, with a flat wall behind the scene
        depth.append(mean(np.where(seen, zo, np.where(front, zh, 6.0))) + rng.normal(0.0, 0.01, size))
        hidden.append(1.0 - seen.sum() / float((zo > 0).sum()))
    palms = motion.joints24[frames][:, 22:24].astype(np.float64) @ calib.R_cw.T + calib.t_cw_frames[frames][:, None]
    obs = ObjectObservations(
        frames=np.asarray(frames), K_work=K, obj_soft=np.stack(soft), mask_conf=np.full(len(frames), 0.9, np.float32),
        kind=np.asarray(kind), rest_id=np.asarray(rest_id), person_mask=np.stack(person),
        human_depth_m=render_human_depth(motion, calib, np.asarray(frames), K, size, DEVICE),
        depth_m=np.stack(depth).astype(np.float32), palms_uv=palms[..., :2] / palms[..., 2:] * K[0, 0] + K[:2, 2],
        diagnostics=dict(depth_human_residual_median_m=0.02))
    return obs, np.array(hidden)


# ---------------------------------------------------------------------------------------------
# 1. Zero-IMU contract
# ---------------------------------------------------------------------------------------------

FORBIDDEN = ("obj_imu", "obj_imu_real", "obj_rot", "obj_rot_6d", "obj_trans", "obj_trans_init", "tb100_acc_smpl",
             "tb100_ori_smpl", "tb100_gyro_smpl", "calibration", "contact_init")


def _capture() -> Optional[Path]:
    try:
        path = vin.resolve_take("monitor_001").pt_path
    except (OSError, ValueError):
        return None
    return path if path.is_file() else None


def _overwrite_payload(path: Path, member: zipfile.ZipInfo) -> None:
    """Fill the stored bytes of an archive member with NaN and leave its checksum, so that reading it raises."""
    assert member.compress_type == zipfile.ZIP_STORED
    with open(str(path), "r+b") as handle:
        handle.seek(member.header_offset + 26)
        name, extra = struct.unpack("<HH", handle.read(4))
        handle.seek(member.header_offset + 30 + name + extra)
        handle.write((struct.pack("<f", float("nan")) * (member.file_size // 4 + 1))[:member.file_size])


def _assert_identical(a: Dict, b: Dict) -> None:
    assert set(a) == set(b) == set(vin.ALLOWED_KEYS)
    for key in vin.ALLOWED_TENSOR_KEYS:
        assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
        assert a[key].numpy().tobytes() == b[key].numpy().tobytes(), key
    assert all(a[key] == b[key] for key in vin.ALLOWED_META_KEYS)


@pytest.mark.skipif(_capture() is None, reason="capture monitor_001.pt is not available")
def test_strict_imu_free_loader(tmp_path, monkeypatch):
    clean, audit = vin.load_strict_visual_inputs_with_audit(_capture())
    assert set(audit.storages_read) == set(vin.ALLOWED_TENSOR_KEYS)
    assert set(FORBIDDEN) <= set(audit.skipped_keys)

    # The real archive with every other tensor payload destroyed. Any access to one of them fails its checksum.
    allowed = set(audit.storages_read.values())
    broken = tmp_path / "monitor_001.pt"
    shutil.copyfile(str(_capture()), str(broken))
    with zipfile.ZipFile(str(broken)) as archive:
        others = [m for m in archive.infolist() if "/data/" in m.filename and Path(m.filename).name not in allowed]
    for member in others:
        _overwrite_payload(broken, member)
    assert len(others) >= len(FORBIDDEN) - 2
    with zipfile.ZipFile(str(broken)) as archive:
        for member in others:
            with pytest.raises(zipfile.BadZipFile):
                archive.read(member.filename)

    opened = []
    original = zipfile.ZipFile.open

    def spy(self, name, *args, **kwargs):
        opened.append(Path(getattr(name, "filename", name)).name)
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", spy)
    human, broken_audit = vin.load_strict_visual_inputs_with_audit(broken)
    _assert_identical(clean, human)
    assert broken_audit.storages_read == audit.storages_read
    assert sorted(opened) == sorted(allowed | {"data.pkl"})

    # A readable archive whose other entries, including the calibration record, hold NaN and garbage.
    garbage: Dict = {key: torch.full((7, 3), float("nan")) for key in audit.skipped_keys}
    garbage["calibration"] = dict(psi=torch.full((4,), float("nan")), note="garbage")
    garbage["contact_init"] = torch.tensor([float("nan"), 1e9, -1e9])
    poisoned = tmp_path / "poisoned.pt"
    torch.save(dict(garbage, **clean), str(poisoned))
    human, poisoned_audit = vin.load_strict_visual_inputs_with_audit(poisoned)
    _assert_identical(clean, human)
    assert set(poisoned_audit.storages_read) == set(vin.ALLOWED_TENSOR_KEYS)
    assert poisoned_audit.skipped_keys == audit.skipped_keys

    # Inference outputs are refused by name, before the archive is opened.
    inference = tmp_path / "monitor_001_infer.pt"
    shutil.copyfile(str(poisoned), str(inference))
    opened.clear()
    with pytest.raises(vin.StrictInputError):
        vin.load_strict_visual_inputs_with_audit(inference)
    assert not opened
    incomplete = tmp_path / "incomplete.pt"
    torch.save({k: v for k, v in clean.items() if k != "trans"}, str(incomplete))
    with pytest.raises(vin.StrictInputError):
        vin.load_strict_visual_inputs(incomplete)


@pytest.mark.skipif(_capture() is None, reason="capture monitor_001.pt is not available")
def test_strict_loader_allow_tb100_rot_contract(tmp_path, monkeypatch):
    """Opt-in ``allow_tb100_rot`` reads ``obj_rot`` and leaves every translation/IMU/anchor payload unread."""
    clean, audit = vin.load_strict_visual_inputs_with_audit(_capture(), allow_tb100_rot=True)
    expected_tensors = set(vin.ALLOWED_TENSOR_KEYS) | {vin.TB100_ROT_KEY}
    assert set(audit.storages_read) == expected_tensors
    assert set(clean) == expected_tensors | set(vin.ALLOWED_META_KEYS)
    forbidden_trans = [k for k in FORBIDDEN if k != vin.TB100_ROT_KEY]
    assert set(forbidden_trans) <= set(audit.skipped_keys)

    allowed = set(audit.storages_read.values())
    broken = tmp_path / "monitor_001_tb100.pt"
    shutil.copyfile(str(_capture()), str(broken))
    with zipfile.ZipFile(str(broken)) as archive:
        others = [m for m in archive.infolist() if "/data/" in m.filename and Path(m.filename).name not in allowed]
    for member in others:
        _overwrite_payload(broken, member)

    opened = []
    original = zipfile.ZipFile.open

    def spy(self, name, *args, **kwargs):
        opened.append(Path(getattr(name, "filename", name)).name)
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", spy)
    loaded, broken_audit = vin.load_strict_visual_inputs_with_audit(broken, allow_tb100_rot=True)
    assert broken_audit.storages_read == audit.storages_read
    assert sorted(opened) == sorted(allowed | {"data.pkl"})
    assert loaded[vin.TB100_ROT_KEY].numpy().tobytes() == clean[vin.TB100_ROT_KEY].numpy().tobytes()

    # Non-SO(3) rotation matrices are rejected explicitly.
    bad_rot = dict(clean)
    bad_rot[vin.TB100_ROT_KEY] = clean[vin.TB100_ROT_KEY].clone()
    bad_rot[vin.TB100_ROT_KEY][0] = -torch.eye(3)
    bad_path = tmp_path / "bad_rot.pt"
    torch.save(bad_rot, str(bad_path))
    with pytest.raises(vin.StrictInputError):
        vin.load_strict_visual_inputs_with_audit(bad_path, allow_tb100_rot=True)

    # Inference outputs stay refused even with allow_tb100_rot=True.
    inference = tmp_path / "monitor_001_infer.pt"
    shutil.copyfile(str(bad_path), str(inference))
    with pytest.raises(vin.StrictInputError):
        vin.load_strict_visual_inputs_with_audit(inference, allow_tb100_rot=True)


# ---------------------------------------------------------------------------------------------
# 2. Camera conventions
# ---------------------------------------------------------------------------------------------

def test_opencv_pytorch3d_camera_parity():
    rng = np.random.default_rng(7)
    size = (540, 960)
    to = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float32))
    worst = 0.0
    for _ in range(12):
        K = np.array([[rng.uniform(500, 900), 0, rng.uniform(430, 530)], [0, rng.uniform(500, 900), rng.uniform(230, 310)], [0, 0, 1]])
        R, t = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix(), rng.uniform(-3.0, 3.0, 3)
        z = rng.uniform(0.8, 7.0, 500)
        pixel = rng.uniform([-100, -100], [size[1] + 100, size[0] + 100], (500, 2))
        points = np.concatenate([(pixel - K[:2, 2]) / K[[0, 1], [0, 1]] * z[:, None], z[:, None]], axis=1)
        world = (points - t) @ R
        expected = cv2.projectPoints(world, cv2.Rodrigues(R)[0], t, K, None)[0][:, 0]
        for centers, shift in ((False, 0.0), (True, 0.5)):
            cameras = cam.opencv_to_pytorch3d_cameras(to(K)[None], to(R)[None], to(t)[None], size, raster_pixel_centers=centers)
            screen = cameras.transform_points_screen(to(world)[None], image_size=(size,))[0].numpy()
            worst = max(worst, float(np.abs(screen[:, :2] - shift - expected).max()))
    assert worst < 0.5

    # A steep plane couples both conventions: half a pixel of misalignment changes its depth by centimetres.
    K, (R, t), size = np.array([[350.0, 0, 236.0], [0, 350.0, 138.0], [0, 0, 1.0]]), look_at([1.2, 1.6, 2.4], [0.1, 0.8, 0.0]), (270, 480)
    normal = Rotation.from_euler("yx", [58.0, 20.0], degrees=True).as_matrix() @ np.array([0.0, 0.0, -1.0])
    side = np.cross(normal, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    up, center = np.cross(side, normal), np.array([0.1, -0.05, 2.6])
    corner = np.stack([center + a * 0.7 * side + b * 0.45 * up for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    depth = cam.rasterize_depth(to((corner - t) @ R)[None].to(DEVICE), torch.tensor([[0, 1, 2], [0, 2, 3]], device=DEVICE),
                                to(K)[None].to(DEVICE), to(R)[None].to(DEVICE), to(t)[None].to(DEVICE), size)[0].cpu().numpy()
    v, u = np.where(depth > 0)
    plane = lambda x: (normal @ center) / (np.stack([(x - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))], 1) @ normal)
    assert len(u) > 5000
    assert np.abs(depth[v, u] - plane(u)).max() < 2e-3
    assert np.median(np.abs(depth[v, u] - plane(u + 0.5))) > 4e-3
    outline = (corner[:, :2] / corner[:, 2:] * 350.0 + K[:2, 2]).astype(np.float64)
    x, y, x1, y1 = outline[:, 0], outline[:, 1], np.roll(outline[:, 0], -1), np.roll(outline[:, 1], -1)
    cross = x * y1 - x1 * y
    centroid = np.array([((x + x1) * cross).sum(), ((y + y1) * cross).sum()]) / (3.0 * cross.sum())
    offset = np.abs([u.mean(), v.mean()] - centroid).max()
    assert offset < 0.5
    assert abs(len(u) - 0.5 * abs(cross.sum())) < 0.01 * len(u)

    # The CAD mesh against an independent ray caster.
    verts, faces, middle = load_monitor()
    world = (verts - middle) @ monitor_rotation(40.0, 15.0, 10.0).T + [0.1, 0.8, 0.0]
    raster = cam.rasterize_depth(to(world)[None].to(DEVICE), torch.from_numpy(faces).to(DEVICE), to(K)[None].to(DEVICE),
                                 to(R)[None].to(DEVICE), to(t)[None].to(DEVICE), size)[0].cpu().numpy()
    cast = cast_depth(world, faces, K, R, t, size)
    both, either = (raster > 0) & (cast > 0), (raster > 0) | (cast > 0)
    assert both.sum() / float(either.sum()) > 0.99
    error = np.abs(raster - cast)[both]
    assert np.percentile(error, 98) < 2e-3
    print("\nprojection error %.4f px, mask centroid offset %.3f px, plane depth error %.2f mm, mesh depth error %.3f mm (median)"
          % (worst, offset, 1e3 * np.abs(depth[v, u] - plane(u)).max(), 1e3 * np.median(error)))


# ---------------------------------------------------------------------------------------------
# 3. Camera solver
# ---------------------------------------------------------------------------------------------

_PARENT = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
_BONE = np.array([
    [0, 0, 0], [.07, -.09, 0], [-.07, -.09, 0], [0, .11, -.02], [.03, -.38, 0], [-.03, -.38, 0], [0, .13, .02], [-.01, -.40, -.04],
    [.01, -.40, -.04], [0, .05, .03], [.04, -.06, .12], [-.04, -.06, .12], [0, .21, -.03], [.08, .12, -.02], [-.08, .12, -.02],
    [0, .09, .05], [.09, .03, -.01], [-.09, .03, -.01], [.26, 0, -.02], [-.26, 0, -.02], [.25, 0, 0], [-.25, 0, 0], [.08, 0, 0],
    [-.08, 0, 0]])


def walking_skeleton(time_s: np.ndarray, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """SMPL-like joints ``[N, 24, 3]`` and global rotations of a smooth walk, defined at any time."""
    rng = np.random.default_rng(seed)
    s = np.asarray(time_s, float)[:, None, None]
    pose = 0.25 * np.sin(2 * np.pi * rng.uniform(0.2, 0.7, (1, 24, 3)) * s + rng.uniform(0.0, 2 * np.pi, (1, 24, 3)))
    pose[:, 16, 2] -= 1.1
    pose[:, 17, 2] += 1.1
    pose[:, 0] = 0.0
    pose[:, 0, 1] = 2 * np.pi * s[:, 0, 0] / 9.0
    local = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(-1, 24, 3, 3)
    s = s[:, 0, 0]
    root = np.stack([1.1 * np.sin(2 * np.pi * s / 13.0), 0.93 + 0.02 * np.sin(9.0 * s), 0.9 * np.cos(2 * np.pi * s / 8.0)], axis=1)
    rot, joints = local.copy(), np.empty((len(s), 24, 3))
    joints[:, 0] = root
    for j in range(1, 24):
        p = _PARENT[j]
        rot[:, j] = rot[:, p] @ local[:, j]
        joints[:, j] = joints[:, p] + rot[:, p] @ _BONE[j]
    return joints, rot


def test_synthetic_camera_calib_recovery():
    T, fps, lag, gain = 600, 30.0, 0.04, 1.03
    K, k1, k2 = np.array([[1385.0, 0, 960.6], [0, 1385.0, 539.5], [0, 0, 1]]), 0.055, -0.004
    R, t = look_at([0.5, 1.55, 3.9], [0.1, 0.9, 0.0])
    joints, rot = walking_skeleton(np.arange(T) / fps)
    level = np.array([1.0, 0.0, 1.0])
    mean = joints[:, 0].mean(0) * level

    def registration(time_s: np.ndarray, root: np.ndarray) -> np.ndarray:
        """True ``w(t)``: stride gain on the horizontal root path plus a slow drift without mean."""
        phase = 2 * np.pi * np.asarray(time_s) / (T / fps)
        return (gain - 1.0) * (root * level - mean) + 0.04 * np.stack([np.sin(phase), 0.0 * phase, np.cos(phase)], axis=1)

    # Keypoints of video frame f show the body ``lag`` seconds later in the capture. Some are missing or grossly wrong.
    rng = np.random.default_rng(1)
    frames = cam.spread_frames(joints, 110)
    frames = frames[(frames > 3) & (frames < T - 3)]
    body, turn = walking_skeleton(frames / fps + lag)
    X = cam.landmark_positions(body, turn, cam.COCO_LANDMARK_OFFSETS) + registration(frames / fps, body[:, 0])[:, None]
    uv = cam._pinhole(X @ R.T + t, K[0, 0], K[:2, 2], k1, k2)
    reference = cv2.projectPoints(X.reshape(-1, 3), cv2.Rodrigues(R)[0], t, K, np.array([k1, k2, 0.0, 0.0, 0.0]))[0]
    assert np.abs(reference.reshape(uv.shape) - uv).max() < 1e-6
    uv = uv + rng.normal(0.0, 0.5, uv.shape)
    valid = rng.random(uv.shape[:2]) > 0.15
    uv[rng.random(uv.shape[:2]) < 0.02] += 60.0
    passer = rng.choice(len(frames), 12, replace=False)                 # a second person in some pictures
    kps = cam.KeypointSet(np.concatenate([frames, frames[passer]]), np.concatenate([uv, uv[passer] + [420.0, -60.0]]),
                          np.concatenate([valid, valid[passer]]))

    pooled = cam.landmark_positions(joints[kps.frame], rot[kps.frame], cam.COCO_LANDMARK_OFFSETS)[kps.valid]
    scene = cam.SceneGeometry(focal=1386.0, focal_sigma=2.0, k1=0.055, k1_sigma=0.001, gravity_cam=R @ np.array([0.0, -1.0, 0.0]),
                              num_lines=80, angle_err_deg=0.1)
    pnp = cam.multi_start_pnp(pooled, kps.uv[kps.valid], (800, 1000, 1200, 1400, 1600, 1800))
    sweep = cam.heading_sweep(pooled, kps.uv[kps.valid], scene.focal, np.array([960.0, 540.0]), scene.gravity_cam)
    truth = registration(np.arange(T) / fps, joints[:, 0]) @ R.T + t
    failed = []
    print()
    for name, start, focal, lines in (("PnP, no room lines", pnp, pnp["focal"], None), ("PnP", pnp, pnp["focal"], scene),
                                      ("heading sweep", sweep, scene.focal, scene)):
        ba = cam.bundle_adjust(joints, rot, kps, start["R"], start["t"], focal, lines)
        solved = cam.CameraCalibration(K=ba.K, dist=ba.dist, R_cw=ba.R_cw, t_cw=ba.t_cw, world_offset=ba.world_offset,
                                       time_offset_s=-ba.body_minus_video_s)
        used = kps.valid & ba.kept[:, None]
        reproj = float(np.median(ba.errors_px[used]))
        R_err, t_err = angle_deg(ba.R_cw, R), 100.0 * float(np.linalg.norm(ba.t_cw - t))
        path_err = 100.0 * np.linalg.norm(solved.t_cw_frames - truth, axis=1)
        print("%-20s R %.3f deg, t %.2f cm, reprojection %.2f px, focal %+.1f px, registration %.2f cm (worst frame %.2f cm)"
              % (name, R_err, t_err, reproj, ba.K[0, 0] - K[0, 0], np.median(path_err), path_err.max()))
        checks = dict(rotation=R_err < 0.5, position=t_err < 2.0, reprojection=reproj < 1.0, focal=abs(ba.K[0, 0] / K[0, 0] - 1.0) < 0.01,
                      lag=abs(ba.body_minus_video_s - lag) < 0.01, registration=np.median(path_err) < 2.0,
                      worst_registration=path_err.max() < 3.0, passer=not ba.kept[len(frames):].any(),
                      zero_mean_drift=np.abs(ba.world_offset.mean(axis=0)).max() < 1e-9)
        failed += ["%s: %s" % (name, key) for key, ok in checks.items() if not ok]
    assert not failed, failed                                          # every start is solved and printed before this line


# ---------------------------------------------------------------------------------------------
# 4. Object pose recovery
# ---------------------------------------------------------------------------------------------

@needs_gpu
@needs_body
def test_synthetic_6dof_pose_recovery():
    # Four unrelated poses, five seconds apart. The motion prior is loose over such gaps, so each pose has to be found
    # from one silhouette and one depth map.
    frames, T = np.array([0, 150, 300, 450]), 451
    yaw = np.array([200.0, 25.0, 135.0, -60.0])
    body = carrying_body(yaw, np.array([[-0.55, 1.163, 0.15], [0.0, 1.163, 0.0], [0.1, 1.163, 0.1], [-0.2, 1.163, -0.3]]))
    nearest = np.searchsorted(frames, np.arange(T), side="right") - 1
    motion = vin.HumanMotion(verts=body.verts[nearest], faces=body.faces, joints52=body.joints52[nearest],
                             joints24=body.joints24[nearest], rot24=body.rot24[nearest])
    R_cw, t_cw = look_at([0.45, 1.5, 3.5], [0.0, 0.85, 0.0])
    s = np.linspace(0.0, 1.0, T)
    calib = cam.CameraCalibration(
        K=np.array([[1400.0, 0, 962.0], [0, 1400.0, 537.0], [0, 0, 1]]), dist=np.zeros(5), R_cw=R_cw, t_cw=t_cw,
        world_offset=np.stack([0.08 * np.sin(3 * s), 0.02 * s, -0.06 * s], axis=1), time_offset_s=0.0)

    verts, _, center = load_monitor()
    assert np.linalg.norm(center) > 0.05                                # {O} is the TB100 mount, not the mesh centre
    R_gt = np.stack([monitor_rotation(*e) for e in ((35, 0, 0), (-150, 12, 15), (335, -15, -12), (60, 35, 70))])
    facing = np.stack([np.sin(np.radians(yaw)), np.zeros(4), np.cos(np.radians(yaw))], axis=1)
    middle = body.joints24[:, 22:24].mean(1) + 0.10 * facing
    middle[0] = [0.35, -((verts - center) @ R_gt[0].T)[:, 1].min(), 0.1]        # stands on the floor
    t_gt = middle - R_gt @ center
    obs, hidden = observe(motion, calib, frames, R_gt, t_gt, [KIND_REST, KIND_HELD, KIND_HELD, KIND_HELD], [0, -1, -1, -1])
    assert 0.2 < hidden[2] < 0.45                                       # the body covers a third of the monitor

    traj = recover_object_pose(MONITOR, 1.0, obs, calib, motion, DEVICE)
    assert traj.obj_rot.shape == (T, 3, 3) and traj.obj_trans.shape == (T, 3) and traj.obj_rot_6d.shape == (T, 6)
    assert np.isfinite(traj.obj_trans).all()
    assert np.abs(traj.obj_rot @ traj.obj_rot.transpose(0, 2, 1) - np.eye(3)).max() < 1e-4
    assert np.abs(traj.obj_rot[:, :2].reshape(T, 6) - traj.obj_rot_6d).max() < 1e-5
    print()
    rot_err = [angle_deg(traj.obj_rot[f].astype(float), R_gt[k]) for k, f in enumerate(frames)]
    pos_err = [100.0 * float(np.linalg.norm(traj.obj_trans[f] - t_gt[k])) for k, f in enumerate(frames)]
    for k, f in enumerate(frames):
        print("pose %d: hidden %4.1f %%  rotation %.2f deg  position %.2f cm  visible IoU %.3f"
              % (k + 1, 100.0 * hidden[k], rot_err[k], pos_err[k], traj.per_frame_iou[f]))
    assert max(rot_err) < 8.0
    assert max(pos_err) < 3.0
    assert traj.per_frame_iou[frames].min() > 0.9


@needs_gpu
@needs_body
def test_physics_decides_where_silhouettes_mislead():
    """Reach of the hands and static stability, each on evidence that a physically impossible pose explains better.

    Keyframe 0 rests with its foot lost in a dark background, so the outline of the screen fits both ways up. Keyframe 1 is
    held, but mask and depth show a monitor one metre behind the hands. The others follow a subject who turns away from
    the camera and hides the monitor completely in between (``mask_conf == 0``).
    """
    frames = np.array([0, 300, 600, 603, 606, 609, 612, 615, 618])
    yaw, T, K = np.array([200.0, 150.0, 135.0, 150.0, 165.0, 180.0, 195.0, 210.0, 225.0]), 619, len(frames)
    root = np.tile([0.0, 1.163, 0.0], (K, 1))
    root[0], root[2:, 0] = [0.75, 1.163, 0.1], np.linspace(-0.1, 0.1, K - 2)
    body = carrying_body(yaw, root)
    nearest = np.searchsorted(frames, np.arange(T), side="right") - 1
    motion = vin.HumanMotion(verts=body.verts[nearest], faces=body.faces, joints52=body.joints52[nearest],
                             joints24=body.joints24[nearest], rot24=body.rot24[nearest])
    R_cw, t_cw = look_at([-0.3, 1.4, 3.9], [0.0, 0.85, 0.0])
    s = np.linspace(0.0, 1.0, T)
    calib = cam.CameraCalibration(
        K=np.array([[1400.0, 0, 962.0], [0, 1400.0, 537.0], [0, 0, 1]]), dist=np.zeros(5), R_cw=R_cw, t_cw=t_cw,
        world_offset=np.stack([0.08 * np.sin(3 * s), 0.02 * s, -0.06 * s], axis=1), time_offset_s=0.0)

    verts, faces, center = load_monitor()
    R_gt = np.stack([monitor_rotation(160.0, 0.0, 0.0)] + [monitor_rotation(y + 180.0, -10.0, 0.0) for y in yaw[1:]])
    facing = np.stack([np.sin(np.radians(yaw)), np.zeros(K), np.cos(np.radians(yaw))], axis=1)
    middle = body.joints24[:, 22:24].mean(1) + 0.06 * facing
    middle[0] = [-0.35, 0.46 - ((verts - center) @ R_gt[0].T)[:, 1].min(), 0.0]                # on a table
    shown = middle.copy()
    ray = middle[1] - calib.camera_center + calib.world_offset[frames[1]]
    shown[1] += ray / np.linalg.norm(ray)
    obs, _ = observe(motion, calib, frames, R_gt, shown - R_gt @ center, [KIND_REST] + [KIND_HELD] * (K - 1), [0] + [-1] * (K - 1), sub=2)
    obs.diagnostics["depth_human_residual_median_m"] = 0.12                                    # as in real takes
    screen = faces[(verts[faces][:, :, 0] - center[0]).max(1) > -0.145]
    lit = cast_depth(verts @ R_gt[0].T + shown[0] - R_gt[0] @ center, screen, obs.K_work, R_cw, calib.t_cw_frames[0], obs.image_size)
    obs.obj_soft[0][lit == 0] = 0
    hidden = (yaw >= 165.0) & (yaw <= 210.0) & (frames > 0) & (frames >= 600)
    obs.obj_soft[hidden], obs.mask_conf[hidden] = 0, 0.0

    traj = recover_object_pose(MONITOR, 1.0, obs, calib, motion, DEVICE,
                               PoseOptConfig(refine_steps=30, polish_rounds=8, track_steps=12, joint_steps=60))
    R, t = traj.obj_rot[frames].astype(float), traj.obj_trans[frames].astype(float)
    surface = np.einsum("kij,pj->kpi", R, verts[::4]) + t[:, None]
    gap = np.linalg.norm(surface[:, :, None] - body.joints24[:, None, 22:24], axis=-1).min((1, 2))
    rot_err = np.array([angle_deg(R[k], R_gt[k]) for k in range(K)])
    pos_err = np.linalg.norm(np.einsum("kij,j->ki", R, center) + t - middle, axis=1)
    print("\nresting monitor: foot-to-head axis %+.2f along gravity (upright +1)" % R[0, 1, 0])
    print("evidence 1 m behind the hands: palm to surface %.2f m" % gap[1])
    for k in range(2, K):
        print("turning %3.0f deg, %s: rotation %.1f deg, centre %.1f cm, palm to surface %.2f m"
              % (yaw[k], "hidden " if hidden[k] else "visible", rot_err[k], 100.0 * pos_err[k], gap[k]))
    assert R[0, 1, 0] > 0.9
    assert gap[1:].max() < 0.20
    assert rot_err[2:].max() < 8.0 and pos_err[2:].max() < 0.05
    # Half a metre from the hands is never the cheaper choice, whatever evidence and motion say in the decoding.
    cfg = PoseOptConfig()
    assert cfg.w_reach * (0.5 - cfg.reach_free) ** 2 > 30.0 + 2.0 * cfg.w_motion * cfg.pair_cap


def test_rest_phases_follow_the_known_rotation():
    """Distractors leave, a pick-up is cut off, and every still run of the object becomes one phase with clean evidence."""
    T, stride = 300, 3
    frames = np.arange(0, T, stride)
    K = len(frames)
    yaw = np.zeros(T)                                        # still 0-90, turning 90-180, still 180-300
    yaw[90:180] = np.cumsum(np.full(90, 2.0))
    yaw[180:] = yaw[179]
    R = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
    soft = np.zeros((K, 24, 32), np.uint8)
    soft[:, 8:16, 8:16] = 255                                # the object of the second still run
    soft[70:75, 8:16, 8:16], soft[70:75, 2:8, 20:30] = 0, 255   # five masks of it show something else
    kind, rest_id = np.full(K, KIND_HELD), np.full(K, -1)
    kind[10:36], rest_id[10:36] = KIND_REST, 0               # Stage 2: frames 30-105 at rest, includes the pick-up
    kind[40:56], rest_id[40:56] = KIND_REST, 1               # Stage 2: frames 120-165 "at rest" while the object turns
    obs = ObjectObservations(
        frames=frames, K_work=np.eye(3), obj_soft=soft, mask_conf=np.full(K, 0.9, np.float32), kind=kind, rest_id=rest_id,
        person_mask=np.zeros((K, 24, 32), bool), human_depth_m=np.zeros((K, 24, 32), np.float32),
        depth_m=np.ones((K, 24, 32), np.float32), palms_uv=np.zeros((K, 2, 2), np.float32))
    new, notes = rest_phases_from_rotation(obs, R, PoseOptConfig(rest_rot_max_deg=20.0))
    assert set(notes["rejected_rest_phases"]) == {1} and notes["trimmed_rest_keyframes"] == {0: 5}
    assert len(notes["still_runs"]) == 2
    assert (new.kind[:30] == KIND_REST).all() and (new.rest_id[:30] == 0).all()      # the first run joins the Stage 2 phase
    assert (new.mask_conf[:10] == 0).all() and (new.mask_conf[10:30] > 0).all()      # which alone provides its evidence
    assert (new.kind[31:60] == KIND_HELD).all() and (new.mask_conf[40:56] == 0).all()
    assert (new.kind[61:] == KIND_REST).all() and len(set(new.rest_id[61:].tolist())) == 1
    assert (new.mask_conf[70:75] == 0).all() and (new.mask_conf[75:] > 0).all()      # the odd masks are not used
    again, _ = rest_phases_from_rotation(new, R, PoseOptConfig(rest_rot_max_deg=20.0))
    assert (again.kind == new.kind).all() and (again.rest_id == new.rest_id).all() and (again.mask_conf == new.mask_conf).all()


@needs_gpu
@needs_body
def test_synthetic_fixed_rot_3dof_recovery(tmp_path):
    """Fixed TB100 rotation recovers exact 3DoF translation across held, resting, occluded and bridged frames."""
    T, stride = 45, 3
    frames = np.arange(0, T, stride)
    K = len(frames)
    s = np.linspace(0.0, 1.0, T)
    yaw = 20.0 + 140.0 * s
    motion = carrying_body(yaw, np.stack([0.6 * s - 0.3, np.full(T, 1.163), 0.25 * np.sin(np.pi * s)], axis=1))
    R_cw, t_cw = look_at([0.35, 1.48, 3.6], [0.0, 0.85, 0.0])
    calib = cam.CameraCalibration(
        K=np.array([[1380.0, 0.0, 960.0], [0.0, 1380.0, 540.0], [0.0, 0.0, 1.0]]), dist=np.zeros(5), R_cw=R_cw, t_cw=t_cw,
        world_offset=np.stack([0.04 * np.sin(2.0 * s), np.zeros(T), -0.03 * s], axis=1), time_offset_s=0.0)

    verts, faces, center = load_monitor()
    facing = np.stack([np.sin(np.radians(yaw)), np.zeros(T), np.cos(np.radians(yaw))], axis=1)
    R_gt = np.stack([monitor_rotation(y + 185.0, -10.0, 5.0 * np.sin(np.pi * u)) for y, u in zip(yaw, s)])
    # First 5 keyframes rest stationary on a table; remainder held with a 2-keyframe total-occlusion gap.
    rest_mask_full = np.arange(T) < frames[5]
    R_gt[rest_mask_full] = monitor_rotation(165.0, 0.0, 0.0)
    middle = motion.joints24[:, 22:24].mean(1) + 0.08 * facing
    rest_mid = np.array([-0.42, 0.50 - ((verts - center) @ R_gt[0].T)[:, 1].min(), 0.05])
    middle[rest_mask_full] = rest_mid
    t_gt = middle - np.einsum("tij,j->ti", R_gt, center)

    kind = np.where(np.arange(K) < 5, KIND_REST, KIND_HELD)
    rest_id = np.where(np.arange(K) < 5, 0, -1)
    obs, _ = observe(motion, calib, frames, R_gt[frames], t_gt[frames], kind, rest_id, sub=2, seed=11)
    # Hide keyframes 9 and 10 completely so bridge() must carry the object with the hands.
    obs.obj_soft[9:11] = 0
    obs.mask_conf[9:11] = 0.0

    traj = recover_object_pose(MONITOR, 1.0, obs, calib, motion, DEVICE,
                               PoseOptConfig(refine_steps=30, joint_steps=60), fixed_rot=R_gt)
    assert traj.diagnostics["fixed_rot_mode"] is True
    assert traj.diagnostics["num_bridged"] == 2
    assert float(np.abs(traj.obj_rot - R_gt).max()) < 1e-5

    pred_mid = np.einsum("tij,j->ti", traj.obj_rot.astype(float), center) + traj.obj_trans.astype(float)
    pos_err_kf = np.linalg.norm(pred_mid[frames] - middle[frames], axis=1)
    vis_idx = obs.mask_conf > 0
    print("\nfixed-rot 3DoF: visible median %.2f cm, max %.2f cm, bridged max %.2f cm, mean IoU %.3f"
          % (100.0 * np.median(pos_err_kf[vis_idx]), 100.0 * pos_err_kf[vis_idx].max(),
             100.0 * pos_err_kf[~vis_idx].max(), float(np.nanmean(traj.diagnostics["keyframe_iou"]))))
    assert np.median(pos_err_kf[vis_idx]) < 0.015
    assert pos_err_kf[vis_idx].max() < 0.035
    assert pos_err_kf[~vis_idx].max() < 0.06
    assert float(np.nanmean(traj.diagnostics["keyframe_iou"])) > 0.93

    # Export metadata marks fixed-rot mode honestly while keeping strict_translation_free=True.
    take = vin.TakeEntry("synthetic_001", "20260101_000000_abcdef12", "monitor", T,
                         tmp_path / "synthetic_001.pt", tmp_path / "v.mp4", tmp_path / "v.mp4", 0.0, 1.5)
    entries = dict(obj_name="monitor", obj_mesh_path="demo/profiles/meshes/monitor.obj", obj_mesh_scale=1.0,
                   num_frames=T, fps=30.0, seq_name="synthetic_001")
    audit = vin.StrictLoadAudit("synthetic_001.pt",
                                {k: str(i) for i, k in enumerate(vin.ALLOWED_TENSOR_KEYS + (vin.TB100_ROT_KEY,))},
                                ["obj_trans", "obj_trans_init", "obj_imu"])
    written = vis.save_visual_gt_outputs(tmp_path, take, entries, audit, calib, obs, traj, tag="_tb100rot")
    assert written["pt"].name.endswith("_tb100rot_visual_gt.pt")
    saved = torch.load(str(written["pt"]))
    summary = json.loads(written["summary"].read_text(encoding="utf-8"))
    assert saved["strict_imu_free"] is False and saved["strict_translation_free"] is True
    assert saved["pose_mode"] == "fixed_tb100_rot" and saved["rotation_source"] == "tb100_obj_rot"
    assert summary["strict_imu_free"] is False and summary["strict_translation_free"] is True
    assert summary["pose_mode"] == "fixed_tb100_rot"

    # close_string_bed leaves non-racket meshes untouched and closes a racket string bed into a solid sheet.
    mv, mf, _ = load_monitor()
    mv2, mf2 = close_string_bed(mv, mf)
    assert len(mv2) == len(mv) and len(mf2) == len(mf)
    if BADMIN.is_file():
        bmesh = trimesh.load(str(BADMIN), process=False, force="mesh")
        bv, bf = np.asarray(bmesh.vertices, float), np.asarray(bmesh.faces, np.int64)
        bv2, bf2 = close_string_bed(bv, bf)
        assert len(bf2) < len(bf)


# ---------------------------------------------------------------------------------------------
# 5. Export and drawings
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """A carried monitor over 48 capture frames with video, observations and the true trajectory as result."""
    if DEVICE.type != "cuda" or not vin.SMPLH_NEUTRAL_PATH.is_file():
        pytest.skip("needs CUDA and the SMPL-H model")
    folder = tmp_path_factory.mktemp("clip")
    T, lag = 48, 3                                                      # the video runs 3 frames (50 ms) late
    s = np.linspace(0.0, 1.0, T)
    yaw = 20.0 + 120.0 * s
    motion = carrying_body(yaw, np.stack([0.5 * s - 0.2, np.full(T, 1.163), 0.2 * s], axis=1))
    R_cw, t_cw = look_at([0.45, 1.5, 3.7], [0.0, 0.85, 0.0])
    calib = cam.CameraCalibration(
        K=np.array([[1400.0, 0, 962.0], [0, 1400.0, 537.0], [0, 0, 1]]), dist=np.zeros(5), R_cw=R_cw, t_cw=t_cw,
        world_offset=np.stack([0.05 * np.sin(3 * s), 0.01 * s, -0.04 * s], axis=1), time_offset_s=lag / vin.VIDEO_FPS,
        diagnostics=dict(reproj_median_px=5.0, reproj_p90_px=11.0, human_mask_iou_mean=0.86))
    verts, faces, center = load_monitor()
    facing = np.stack([np.sin(np.radians(yaw)), 0.0 * s, np.cos(np.radians(yaw))], axis=1)
    R = np.stack([monitor_rotation(y + 200.0, -12.0, 0.0) for y in yaw])
    t = motion.joints24[:, 22:24].mean(1) + 0.10 * facing - R @ center
    frames = np.arange(0, T, 4)
    kind = np.where(frames < 32, KIND_HELD, KIND_REST)
    obs, hidden = observe(motion, calib, frames, R, t, kind, np.where(frames < 32, -1, 0), sub=2)
    traj = PoseTrajectory(
        obj_rot=R.astype(np.float32), obj_trans=t.astype(np.float32), obj_rot_6d=R[:, :2].reshape(T, 6).astype(np.float32),
        per_frame_iou=np.full(T, 0.95, np.float32), per_frame_depth_err_m=np.full(T, 0.02, np.float32), keyframe_indices=frames,
        diagnostics=dict(num_anchors=2, seconds=dict(total=1.5), keyframe_iou=np.where(frames == 8, np.nan, 0.95),
                         keyframe_depth_err_m=np.full(len(frames), 0.02)))

    # The picture of capture frame f appears at the video frames 2 f + lag and the one before.
    to = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float32)).to(DEVICE)
    video = folder / "clip.mp4"
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "60", "-i", "-",
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", str(video)], stdin=subprocess.PIPE)
    room = torch.full((1080, 1920, 3), 0.72, device=DEVICE)
    room[::120] = room[:, ::120] = 0.4
    for f in range(T):
        view = (to(calib.K), to(R_cw), to(calib.t_cw_frames[f]), (1080, 1920))
        body, zh = cam.shade_mesh(to(motion.verts[f]), to(motion.faces).long(), *view, (0.8, 0.62, 0.52))
        item, zo = cam.shade_mesh(to(verts @ R[f].T + t[f]), to(faces).long(), *view, (0.25, 0.26, 0.30))
        image = torch.where((zh > 0)[..., None], body, room)
        image = torch.where(((zo > 0) & ((zh == 0) | (zo < zh)))[..., None], item, image)
        encoder.stdin.write((image * 255).byte().cpu().numpy().tobytes() * (lag + 1 if f == 0 else 2))
    encoder.stdin.close()
    assert encoder.wait() == 0
    take = vin.TakeEntry("synthetic_001", "20260101_000000_abcdef12", "monitor", T, folder / "synthetic_001.pt", video, video, 0.0, 1.6)
    entries = dict(obj_name="monitor", obj_mesh_path="demo/profiles/meshes/monitor.obj", obj_mesh_scale=1.0, num_frames=T, fps=30.0,
                   seq_name="synthetic_001")
    audit = vin.StrictLoadAudit("synthetic_001.pt", {k: str(i) for i, k in enumerate(vin.ALLOWED_TENSOR_KEYS)}, ["obj_imu"])
    return SimpleNamespace(take=take, inputs=entries, audit=audit, motion=motion, calib=calib, obs=obs, traj=traj, hidden=hidden,
                           stages=(MONITOR, 1.0, motion, calib, obs, traj, DEVICE))


def _is_jpeg(path: Path) -> np.ndarray:
    assert path.is_file() and path.stat().st_size > 20000
    assert path.read_bytes()[:3] == b"\xff\xd8\xff"
    return cv2.imread(str(path))[..., ::-1]


def test_visualize_and_export_contract(clip, tmp_path, monkeypatch):
    T, K = clip.motion.num_frames, len(clip.obs.frames)
    written = vis.save_visual_gt_outputs(tmp_path, clip.take, clip.inputs, clip.audit, clip.calib, clip.obs, clip.traj,
                                         runtime_s=dict(stage3_pose=1.5))
    stem = tmp_path / "monitor" / "synthetic_001__20260101_000000_abcdef12"
    assert written == dict(pt=Path(str(stem) + "_visual_gt.pt"), summary=Path(str(stem) + "_summary.json"))

    data = torch.load(str(written["pt"]))
    shapes = dict(obj_rot=(T, 3, 3), obj_trans=(T, 3), obj_rot_6d=(T, 6), camera_K=(3, 3), camera_R_cw=(3, 3), camera_t_cw=(3,),
                  camera_dist=(5,), camera_world_offset=(T, 3), per_frame_iou=(T,), per_frame_depth_err_m=(T,), mask_conf=(K,))
    for key, shape in shapes.items():
        assert tuple(data[key].shape) == shape and data[key].dtype == torch.float32, key
    for key in ("keyframe_indices", "kind", "rest_id"):
        assert tuple(data[key].shape) == (K,) and data[key].dtype == torch.int64, key
    assert data["strict_imu_free"] is True
    assert isinstance(data["camera_time_offset_s"], float) and isinstance(data["strict_load_audit"], dict)
    assert set(data["strict_load_audit"]["storages_read"]) == set(vin.ALLOWED_TENSOR_KEYS)
    assert (data["seq_name"], data["take_id"], data["obj_name"]) == ("synthetic_001", "20260101_000000_abcdef12", "monitor")
    assert (data["num_frames"], data["fps"], data["obj_mesh_scale"]) == (T, 30.0, 1.0)
    assert data["obj_mesh_path"] == clip.inputs["obj_mesh_path"] and data["pipeline_version"]
    assert not [k for k in data if k.startswith(("obj_imu", "tb100", "contact_init", "calibration", "obj_trans_init"))]

    # The file alone reproduces the projection: native mesh origin, world pose, registration and camera.
    f = 30
    points = np.concatenate([np.zeros((1, 3)), load_monitor()[0][::500]])
    world = points @ data["obj_rot"][f].numpy().T + data["obj_trans"][f].numpy()
    camera = (world + data["camera_world_offset"][f].numpy()) @ data["camera_R_cw"].numpy().T + data["camera_t_cw"].numpy()
    pixel = camera[:, :2] / camera[:, 2:] * data["camera_K"].numpy()[[0, 1], [0, 1]] + data["camera_K"].numpy()[:2, 2]
    assert np.abs(pixel - clip.calib.project(points @ clip.traj.obj_rot[f].T + clip.traj.obj_trans[f], frame=f)).max() < 0.01

    def no_constants(token):
        raise AssertionError("%s is not valid JSON" % token)

    summary = json.loads(written["summary"].read_text(encoding="utf-8"), parse_constant=no_constants)
    assert {"seq_name", "take_id", "keyframes", "stage1_camera", "stage2_masks_depth", "stage3_pose", "runtime_s", "outputs",
            "strict_load_audit", "strict_imu_free", "pipeline_version"} <= set(summary)
    assert summary["strict_imu_free"] is True and set(summary["outputs"]) == {"pt", "summary"}
    assert summary["stage1_camera"]["reproj_median_px"] == 5.0 and summary["runtime_s"]["stage3_pose"] == 1.5
    pose = summary["stage3_pose"]
    assert pose["visible_iou_mean"] == pose["visible_iou_median"] == pytest.approx(0.95)      # the unobserved keyframe is skipped
    assert pose["depth_err_median_m"] == pytest.approx(0.02) and pose["anchor_count"] == 2

    broken = PoseTrajectory(**dict(vars(clip.traj), obj_trans=np.full((T, 3), np.nan, np.float32)))
    with pytest.raises(ValueError):
        vis.save_visual_gt_outputs(tmp_path / "bad", clip.take, clip.inputs, clip.audit, clip.calib, clip.obs, broken)
    assert not (tmp_path / "bad").exists()

    # Six rows that show both phases, three columns
    chosen = vis.select_audit_keyframes(clip.obs)
    assert len(chosen) == 6 and {int(clip.obs.kind[k]) for k in chosen} == {KIND_HELD, KIND_REST}
    sheet = _is_jpeg(vis.render_visual_audit_sheet(Path(str(stem) + "_visual_audit.jpg"), clip.take, *clip.stages))
    assert sheet.shape[0] > 6 * 400 and sheet.shape[1] > 3 * 600
    left = sheet[150:, :sheet.shape[1] // 3].astype(int)
    assert ((left[..., 0] > 180) & (left[..., 2] < 110)).sum() > 5000                          # orange object
    assert ((left[..., 2] - left[..., 0]) > 25).sum() > 50000                                  # blue body


def test_overlay_depth_order_and_video(clip, tmp_path, monkeypatch):
    """Surfaces are drawn in depth order, and the calibration sheet and the video have the documented format."""
    f, size, full = 40, (540, 960), (0, 0, cam.IMAGE_W, cam.IMAGE_H)
    scene = vis.SceneRenderer(clip.motion, MONITOR, 1.0, clip.traj.obj_rot, clip.traj.obj_trans, DEVICE)
    view = vis.crop_view(clip.calib, f, full, size)
    picture = scene.overlay([np.zeros(size + (3,), np.uint8)], [f], [view])[0].astype(int)
    verts, faces, _ = load_monitor()
    zo = cast_depth(verts @ clip.traj.obj_rot[f].T + clip.traj.obj_trans[f], faces, view.K, view.R_cw, view.t_cw, size)
    zh = cast_depth(clip.motion.verts[f], clip.motion.faces, view.K, view.R_cw, view.t_cw, size)
    core = lambda mask: cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0          # away from drawn outlines
    arm = core((zo > 0) & (zh > 0) & (zh < zo))
    item = core((zo > 0) & ((zh == 0) | (zo < zh)))
    torso = core((zh > 0) & (zo == 0))
    assert arm.sum() > 60 and item.sum() > 300 and torso.sum() > 3000
    red, blue = picture[..., 0], picture[..., 2]
    assert (blue > red)[arm].mean() > 0.98 and (blue > red)[torso].mean() > 0.98
    assert (red > blue)[item].mean() > 0.98
    assert picture[core((zo == 0) & (zh == 0))].max() == 0

    # Detections with a known residual of (3, 4) px replace the two detector networks.
    def detected(images, device):
        out = []
        for g in np.unique(np.linspace(0.06 * clip.motion.num_frames, 0.94 * clip.motion.num_frames, 4).astype(int)):
            X = cam.landmark_positions(clip.motion.joints24[[g]].astype(float), clip.motion.rot24[[g]].astype(float),
                                       cam.COCO_LANDMARK_OFFSETS)[0]
            out.append([(clip.calib.project(X, frame=g) + [3.0, 4.0], np.ones(12, bool))])
        return out

    captions = []
    caption = vis._caption
    monkeypatch.setattr(vis, "_caption", lambda tile, text: captions.append(text) or caption(tile, text))
    monkeypatch.setattr(vis, "_detect_landmarks", detected)
    monkeypatch.setattr(vis, "human_silhouette_iou", lambda calib, motion, frames, images, device: {int(g): 0.9 for g in frames})
    _is_jpeg(vis.render_calib_audit_sheet(tmp_path / "calib_audit.jpg", clip.take, clip.motion, clip.calib, DEVICE))
    assert len(captions) == 4 and all("reprojection 5.0 px (12/12)" in c and "IoU 0.90" in c for c in captions)

    path = vis.render_overlay_video(tmp_path / "overlay.mp4", clip.take, *clip.stages)
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]))["streams"]
    assert len(probe) == 1
    stream = probe[0]
    assert (stream["codec_name"], stream["pix_fmt"], stream["avg_frame_rate"]) == ("h264", "yuv420p", "30/1")
    assert int(stream["nb_frames"]) == clip.motion.num_frames
    raw = path.read_bytes()
    assert 0 < raw.index(b"moov") < raw.index(b"mdat")                                          # faststart
    assert [p.name for p in tmp_path.glob(".*")] == []


# ---------------------------------------------------------------------------------------------
# 6. Command line and caches
# ---------------------------------------------------------------------------------------------

def test_cli_reuses_cached_stages(clip, tmp_path, monkeypatch):
    """Stages 1 and 2 run once per setting, ``--force`` repeats them, and a partial run leaves full results alone."""
    calls = dict(camera=0, observe=0, pose=0)

    def counted(name, result):
        def run(*args, **kwargs):
            calls[name] += 1
            return result(*args, **kwargs)
        return run

    def observations(take, motion, calib, frames, *args):
        obs, _ = observe(motion, calib, frames, clip.traj.obj_rot[frames].astype(float), clip.traj.obj_trans[frames].astype(float),
                         [KIND_HELD] * len(frames), [-1] * len(frames), sub=1)
        return obs

    def trajectory(mesh_path, mesh_scale, obs, calib, motion, device, fixed_rot=None):
        assert mesh_path == MONITOR and mesh_scale == 1.0
        diag = dict(num_anchors=1, fixed_rot_mode=fixed_rot is not None)
        return PoseTrajectory(**dict(vars(clip.traj), keyframe_indices=obs.frames, diagnostics=diag))

    def sheet(path, *args):
        path.write_bytes(b"sheet")
        return path

    def lookup(query):
        if query not in (clip.take.seq_name, clip.take.take_id):
            raise ValueError(query)
        return clip.take

    def load_inputs(path, allow_tb100_rot=False):
        entries = dict(clip.inputs)
        audit = vin.StrictLoadAudit(clip.audit.pt_path, dict(clip.audit.storages_read), list(clip.audit.skipped_keys))
        if allow_tb100_rot:
            entries[vin.TB100_ROT_KEY] = torch.from_numpy(clip.traj.obj_rot.copy())
            audit.storages_read[vin.TB100_ROT_KEY] = "99"
        return entries, audit

    monkeypatch.setattr(cli, "resolve_take", lookup)
    monkeypatch.setattr(cli, "load_strict_visual_inputs_with_audit", load_inputs)
    monkeypatch.setattr(cli, "build_human_motion", lambda inputs, device: clip.motion)
    monkeypatch.setattr(cli, "calibrate_take", counted("camera", lambda *args: clip.calib))
    monkeypatch.setattr(cli, "observe_object", counted("observe", observations))
    monkeypatch.setattr(cli, "recover_object_pose", counted("pose", trajectory))
    monkeypatch.setattr(cli, "render_calib_audit_sheet", sheet)
    monkeypatch.setattr(cli, "render_visual_audit_sheet", sheet)
    counts = lambda: (calls["camera"], calls["observe"], calls["pose"])
    base = ["--take", "synthetic_001", "--out-dir", str(tmp_path), "--device", str(DEVICE)]
    cache = tmp_path / ".cache" / clip.take.stem
    result = tmp_path / "monitor" / (clip.take.stem + "_visual_gt.pt")

    assert cli.main(base) == 0 and counts() == (1, 1, 1)
    assert sorted(p.name for p in cache.iterdir()) == ["camera_calib.json", "obs_stride3.npz"]
    summary = json.loads((tmp_path / "monitor" / (clip.take.stem + "_summary.json")).read_text(encoding="utf-8"))
    assert summary["runtime_s"]["from_cache"] == [] and set(summary["outputs"]) == {"pt", "summary", "calib_audit", "visual_audit"}
    assert cli.main(base) == 0 and counts() == (1, 1, 2)
    summary = json.loads((tmp_path / "monitor" / (clip.take.stem + "_summary.json")).read_text(encoding="utf-8"))
    assert summary["runtime_s"]["from_cache"] == ["stage1_camera", "stage2_masks_depth"]
    assert cli.main(base + ["--stride", "6"]) == 0 and counts() == (1, 2, 3)
    assert cli.main(base + ["--work-scale", "0.5"]) == 0 and counts() == (1, 3, 4)               # same file name, other setting
    assert cli.main(base + ["--force"]) == 0 and counts() == (2, 4, 5)

    before = result.read_bytes()
    assert cli.main(base + ["--start-frame", "6", "--end-frame", "30"]) == 0 and counts() == (2, 5, 6)
    partial = torch.load(str(tmp_path / "monitor" / (clip.take.stem + "_f00006-00030_visual_gt.pt")))
    assert partial["keyframe_indices"].tolist() == list(range(6, 30, 3)) and partial["num_frames"] == clip.motion.num_frames
    assert result.read_bytes() == before
    assert cli.main(base) == 0 and counts() == (2, 5, 7)                                          # the full cache survived

    # --fix-tb100-rot reuses Stage 1 and Stage 2 caches and writes separate *_tb100rot_* outputs.
    assert cli.main(base + ["--fix-tb100-rot"]) == 0 and counts() == (2, 5, 8)
    tb_pt = tmp_path / "monitor" / (clip.take.stem + "_tb100rot_visual_gt.pt")
    tb_sum = json.loads((tmp_path / "monitor" / (clip.take.stem + "_tb100rot_summary.json")).read_text(encoding="utf-8"))
    assert tb_pt.is_file() and result.read_bytes() == before
    assert tb_sum["strict_imu_free"] is False and tb_sum["strict_translation_free"] is True
    assert tb_sum["runtime_s"]["from_cache"] == ["stage1_camera", "stage2_masks_depth"]

    assert cli.main(base + ["--start-frame", "999"]) == 1
    with pytest.raises(ValueError):
        cli.main(["--take", "unknown_take", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        cli.main(["--out-dir", str(tmp_path)])
