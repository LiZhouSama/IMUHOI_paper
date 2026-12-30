from __future__ import annotations

import json
import os
import re
import tempfile
from collections import deque
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from ..config import HUMAN_LEVER_ARMS_M
from .rotations import (
    XSENS_ZUP_TO_SMPL as C, average_so3, euler_xyz_deg_to_rotmat, geodesic_angle_deg,
    get_tb_world_conv_matrix, project_so3, quat_wxyz_to_rotmat, rotation_y,
    rotmat_to_euler_xyz_deg, rotmat_to_quat_xyzw, rotmat_to_rotvec,
)
from .smplh_retarget import RealtimeSmplhRetargeter


SENSOR_IDS = (1, 21, 17, 7, 14, 10)
GRAVITY = 9.794
GENERIC = "generic_point_triad"
UP = np.array([0.0, 1.0, 0.0])


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return value


def _vec(value, shape=(3,)):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Expected finite values of shape %s" % (shape,))
    return a


def _rotation(r, shape=(3, 3)):
    a = _vec(r, shape)
    if (not np.allclose(a.swapaxes(-1, -2) @ a, np.eye(3), atol=1e-4)
            or np.any(np.linalg.det(a) < 0.999)):
        raise ValueError("Expected proper rotations")
    return a


@dataclass
class ObjectMountingProfile:
    profile_id: str = GENERIC
    name: str = "Generic point + triad"
    R_sensor_from_obj: np.ndarray = field(default_factory=lambda: np.eye(3))
    r_O_to_S: np.ndarray = field(default_factory=lambda: np.zeros(3))
    mesh_path: str = ""
    mesh_scale: float = 1.0
    dock_position: object = None
    notes: str = ""
    lever_arm_sensor_m: object = None
    default_touch_offset_obj_m: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        self.R_sensor_from_obj = _rotation(self.R_sensor_from_obj)
        self.r_O_to_S = _vec(self.r_O_to_S)
        if self.lever_arm_sensor_m is not None:
            self.r_O_to_S = self.R_sensor_from_obj.T @ _vec(self.lever_arm_sensor_m)
        self.lever_arm_sensor_m = self.R_sensor_from_obj @ self.r_O_to_S
        self.default_touch_offset_obj_m = _vec(self.default_touch_offset_obj_m)
        if self.dock_position is not None:
            self.dock_position = _vec(self.dock_position)
        if not np.isfinite(self.mesh_scale) or self.mesh_scale <= 0:
            raise ValueError("Mesh scale must be positive")

    def to_dict(self):
        d = asdict(self)
        d["euler_deg"] = rotmat_to_euler_xyz_deg(self.R_sensor_from_obj)
        return jsonable(d)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if not data.get("profile_id"):
            data["profile_id"] = data.get("id") or GENERIC
        if data.get("R_sensor_from_obj") is None and data.get("euler_deg") is not None:
            data["R_sensor_from_obj"] = euler_xyz_deg_to_rotmat(data["euler_deg"])
        if data.get("r_O_to_S") is None and data.get("lever_arm_m") is not None:
            data["r_O_to_S"] = data["lever_arm_m"]
        nullable = {"mesh_path", "dock_position", "lever_arm_sensor_m"}
        kwargs = {}
        for f in fields(cls):
            if f.name in data and (data[f.name] is not None or f.name in nullable):
                kwargs[f.name] = data[f.name]
        return cls(**kwargs)


class ProfileStore:
    def __init__(self, profiles_dir):
        self.directory = Path(profiles_dir)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, profile_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", profile_id):
            raise ValueError("Invalid profile identifier")
        return self.directory / (profile_id + ".json")

    def get(self, profile_id=GENERIC):
        path = self._path(profile_id)
        if profile_id == GENERIC and not path.exists():
            return ObjectMountingProfile()
        return ObjectMountingProfile.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list(self):
        names = {p.stem for p in self.directory.glob("*.json")}
        return [self.get(k).to_dict() for k in [GENERIC] + sorted(names - {GENERIC})]

    def save(self, profile):
        if isinstance(profile, dict):
            profile = ObjectMountingProfile.from_dict(profile)
        path = self._path(profile.profile_id)
        data = json.dumps(profile.to_dict(), ensure_ascii=False, allow_nan=False, indent=2)
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as out:
            tmp = Path(out.name)
            try:
                out.write(data.encode("utf-8"))
                out.flush()
                os.fsync(out.fileno())
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
        try:
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return profile

    def delete(self, profile_id):
        if profile_id == GENERIC:
            raise ValueError("The default profile cannot be deleted")
        path = self._path(profile_id)
        if not path.exists():
            return False
        path.unlink()
        return True

    load = get
    upsert = save
    list_profiles = list
    save_profile = save
    delete_profile = delete

    def get_profile(self, profile_id):
        try:
            return self.get(profile_id)
        except FileNotFoundError:
            return None


@dataclass
class SessionCalibration:
    R_SB: np.ndarray = field(default_factory=lambda: np.tile(np.eye(3), (6, 1, 1)))
    floor_shift_y: float = 0.0
    world_yaw_rad: float = 0.0
    tb_world_conv: str = "Rx-90"
    sync_dt: float = 0.0  # x(t) ~= A @ y(t + sync_dt)
    R_sensor_from_obj: np.ndarray = field(default_factory=lambda: np.eye(3))
    r_O_to_S: np.ndarray = field(default_factory=lambda: np.zeros(3))
    apply_lever_arm: bool = False  # object sensor only
    human_lever_arms_m: np.ndarray = field(default_factory=lambda: np.array(HUMAN_LEVER_ARMS_M))
    gyro_bias_tb: np.ndarray = field(default_factory=lambda: np.zeros(3))
    obj_trans_init: object = None
    obj_vel_init: np.ndarray = field(default_factory=lambda: np.zeros(3))
    contact_init: np.ndarray = field(default_factory=lambda: np.zeros(3))
    profile_id: str = GENERIC
    dock_position: object = None
    obj_init_mode: str = ""
    human_mode: str = ""
    world_method: str = ""
    human_errors_deg: object = None
    gyro_corr: object = None
    wahba_tilt_deg: object = None
    obj_init_confirmed: bool = False
    obj_extrinsic_calibrated: bool = False
    verify_approved: bool = False
    mesh_path: object = None
    mesh_scale: float = 1.0
    lever_arm_sensor_m: object = None
    default_touch_offset_obj_m: np.ndarray = field(default_factory=lambda: np.zeros(3))
    human_calibrated: bool = False
    world_calibrated: bool = False
    human_metrics: dict = field(default_factory=dict)
    world_metrics: dict = field(default_factory=dict)
    object_metrics: dict = field(default_factory=dict)

    def __post_init__(self):
        self.R_SB = _rotation(self.R_SB, (6, 3, 3))
        self.R_sensor_from_obj = _rotation(self.R_sensor_from_obj)
        self.human_lever_arms_m = _vec(self.human_lever_arms_m, (6, 3))
        for name in ("r_O_to_S", "obj_trans_init", "obj_vel_init", "contact_init",
                     "gyro_bias_tb", "dock_position", "default_touch_offset_obj_m"):
            if getattr(self, name) is not None:
                setattr(self, name, _vec(getattr(self, name)))
        if self.lever_arm_sensor_m is not None:
            self.lever_arm_sensor_m = _vec(self.lever_arm_sensor_m)
            self.r_O_to_S = self.R_sensor_from_obj.T @ self.lever_arm_sensor_m
        if not np.isfinite(self.mesh_scale) or self.mesh_scale <= 0:
            raise ValueError("Mesh scale must be positive")
        get_tb_world_conv_matrix(self.tb_world_conv)
        _vec([self.world_yaw_rad, self.sync_dt, self.floor_shift_y])
        object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name, value):
        if getattr(self, "_initialized", False):
            if name == "r_O_to_S" and value is not None:
                vec = _vec(value)
                object.__setattr__(self, "r_O_to_S", vec)
                object.__setattr__(self, "lever_arm_sensor_m", None)
                return
            if name == "lever_arm_sensor_m":
                if value is None:
                    object.__setattr__(self, "lever_arm_sensor_m", None)
                else:
                    vec = _vec(value)
                    object.__setattr__(self, "lever_arm_sensor_m", vec)
                    object.__setattr__(self, "r_O_to_S", _rotation(self.R_sensor_from_obj).T @ vec)
                return
            if name == "gyro_bias_tb":
                vec = np.zeros(3, dtype=np.float64) if value is None else _vec(value)
                object.__setattr__(self, "gyro_bias_tb", vec)
                return
        object.__setattr__(self, name, value)

    @property
    def R_S_from_B(self):
        return self.R_SB

    @R_S_from_B.setter
    def R_S_from_B(self, value):
        self.R_SB = _rotation(value, (6, 3, 3))

    @property
    def sync_dt_tb_to_xsens_s(self):
        return self.sync_dt

    @sync_dt_tb_to_xsens_s.setter
    def sync_dt_tb_to_xsens_s(self, value):
        self.sync_dt = float(value)

    @property
    def sync_dt_s(self):
        return self.sync_dt

    @sync_dt_s.setter
    def sync_dt_s(self, value):
        self.sync_dt = float(value)

    @property
    def psi_rad(self):
        return self.world_yaw_rad

    @psi_rad.setter
    def psi_rad(self, value):
        self.world_yaw_rad = float(value)

    @property
    def yaw_rad(self):
        return self.world_yaw_rad

    @yaw_rad.setter
    def yaw_rad(self, value):
        self.world_yaw_rad = float(value)

    @property
    def dock_pos(self):
        return self.dock_position

    @dock_pos.setter
    def dock_pos(self, value):
        self.dock_position = None if value is None else _vec(value)

    @property
    def gyro_corr_mean(self):
        return self.gyro_corr

    @gyro_corr_mean.setter
    def gyro_corr_mean(self, value):
        self.gyro_corr = None if value is None else float(value)

    @property
    def residual_tilt_deg(self):
        return self.wahba_tilt_deg

    @residual_tilt_deg.setter
    def residual_tilt_deg(self, value):
        self.wahba_tilt_deg = None if value is None else float(value)

    @property
    def approved(self):
        return self.verify_approved

    @approved.setter
    def approved(self, value):
        self.verify_approved = bool(value)

    @property
    def R_smpl_from_tb_world(self):
        return rotation_y(self.world_yaw_rad) @ get_tb_world_conv_matrix(self.tb_world_conv)

    @R_smpl_from_tb_world.setter
    def R_smpl_from_tb_world(self, matrix):
        # The server sets yaw first, then the composed matrix.
        m = _rotation(matrix)
        basis = rotation_y(-self.world_yaw_rad) @ m
        for conv in ("Rx-90", "C"):
            if np.allclose(basis, get_tb_world_conv_matrix(conv), atol=1e-5):
                self.tb_world_conv = conv
                return
        # Also allow setting R_smpl_from_tb_world before world_yaw_rad.
        ry = m @ get_tb_world_conv_matrix(self.tb_world_conv).T
        if np.allclose(ry[1], UP, atol=1e-4) and np.allclose(ry[:, 1], UP, atol=1e-4):
            self.world_yaw_rad = float(np.arctan2(ry[0, 2], ry[0, 0]))
            return
        raise ValueError("World transform is inconsistent with calibrated yaw")

    def object_lever_arm(self):
        if self.lever_arm_sensor_m is not None:
            return _rotation(self.R_sensor_from_obj).T @ _vec(self.lever_arm_sensor_m)
        return _vec(self.r_O_to_S)

    def to_dict(self):
        d = asdict(self)
        r_obj = self.object_lever_arm()
        lever_s = _rotation(self.R_sensor_from_obj) @ r_obj
        d.update(
            R_S_from_B=self.R_SB,
            sync_dt_tb_to_xsens_s=self.sync_dt,
            sync_dt_ms=round(float(self.sync_dt) * 1000.0, 2),
            world_yaw_deg=round(float(np.degrees(self.world_yaw_rad)), 2),
            r_O_to_S=r_obj,
            lever_arm_sensor_m=lever_s,
            euler_deg=rotmat_to_euler_xyz_deg(self.R_sensor_from_obj),
            R_smpl_from_tb_world=self.R_smpl_from_tb_world,
            dock_pos=self.dock_position,
            gyro_corr_mean=self.gyro_corr,
            residual_tilt_deg=self.wahba_tilt_deg,
            approved=self.verify_approved,
        )
        return jsonable(d)

    @classmethod
    def from_dict(cls, data):
        d = dict(data)
        for key, alias in (("sync_dt", "sync_dt_tb_to_xsens_s"), ("R_SB", "R_S_from_B"),
                           ("dock_position", "dock_pos"), ("gyro_corr", "gyro_corr_mean"),
                           ("wahba_tilt_deg", "wahba_tilt_residual_deg"),
                           ("wahba_tilt_deg", "residual_tilt_deg"),
                           ("verify_approved", "approved")):
            if d.get(key) is None and alias in d and d[alias] is not None:
                d[key] = d[alias]
        for key, alias in (("sync_dt", "sync_dt_s"), ("R_SB", "R_sensor_from_bone"),
                           ("r_O_to_S", "lever_arm_m"), ("world_yaw_rad", "yaw_rad"),
                           ("world_yaw_rad", "psi_rad")):
            if d.get(key) is None and alias in d and d[alias] is not None:
                d[key] = d[alias]
        if d.get("R_sensor_from_obj") is None and d.get("euler_deg") is not None:
            d["R_sensor_from_obj"] = euler_xyz_deg_to_rotmat(d["euler_deg"])
        # Files written before 2026-12-25 hold zeros that were never measured. Use the default offsets.
        if d.get("human_lever_arms_m") is not None and not np.any(d["human_lever_arms_m"]):
            del d["human_lever_arms_m"]
        nullable = {
            "obj_trans_init", "dock_position", "human_errors_deg", "gyro_corr",
            "wahba_tilt_deg", "mesh_path", "lever_arm_sensor_m",
        }
        kwargs = {}
        for f in fields(cls):
            if f.name in d and (d[f.name] is not None or f.name in nullable):
                kwargs[f.name] = d[f.name]
        return cls(**kwargs)


def default_calibration():
    return SessionCalibration()


def _unwrapped(ticks, name):
    a = np.asarray(ticks, dtype=np.int64).reshape(-1)
    if not len(a) or np.any(a < 0):
        raise ValueError("Missing or invalid " + name)
    diff = np.diff(a)
    wrap = (diff < -(1 << 31)) & (a[:-1] >= 0xf0000000) & (a[1:] < 0x10000000)
    bad = np.flatnonzero((diff < 0) & ~wrap)
    if bad.size:
        raise ValueError("%s reset or reordering at frame %d. Split the recording." % (name, bad[0] + 1))
    return a + np.r_[0, np.cumsum(wrap)] * (1 << 32), int(wrap.sum())


def _envelope(host_ts, hw, nominal_slope):
    """Fit host = intercept + slope * elapsed_device. Clamp drift on very short clips."""
    host = np.asarray(host_ts, dtype=np.float64).reshape(-1)
    if len(host) != len(hw) or not np.isfinite(host).all() or not np.isfinite(hw).all():
        raise ValueError("Inconsistent hardware clock samples")
    if len(hw) > 1 and (hw[-1] <= 0 or np.any(np.diff(hw) < 0)):
        raise ValueError("Hardware clock did not advance")
    origin = host[0]
    wall = host - origin
    slope = nominal_slope
    bins = min(64, max(1, len(hw) // 8))
    edges = np.searchsorted(hw, np.linspace(0.0, hw[-1], bins + 1))
    edges[-1] = len(hw)
    keep = 0
    for _ in range(2):
        latency = wall - hw * slope
        idx = []
        for lo, hi in zip(edges, edges[1:]):
            if hi > lo:
                v = latency[lo:hi]
                idx.append(lo + np.argmin(np.abs(v - np.percentile(v, 5))))
        x, z = hw[idx], wall[idx]
        keep = len(x)
        if len(x) < 3 or x[-1] - x[0] < 0.35:
            break
        a, b = np.triu_indices(len(x), 1)
        estimate = np.median((z[b] - z[a]) / (x[b] - x[a]))
        residual = z - estimate * x
        deviations = np.abs(residual - np.median(residual))
        mask = deviations <= max(0.0005, 4.5 * np.median(deviations))
        keep = int(mask.sum())
        if keep < 3:
            break
        dx = x[mask] - x[mask].mean()
        fit = float(dx @ z[mask] / (dx @ dx))
        if abs(fit - nominal_slope) < 0.015:
            slope = fit
    offset = float(np.percentile(wall - hw * slope, 5))
    fitted = origin + offset + slope * hw
    residual = host - fitted
    return fitted, dict(intercept_s=float(origin + offset), slope=float(slope),
                        ppm=float((slope - 1) * 1e6), device_drift_ppm=float((1 / slope - 1) * 1e6),
                        inlier_bins=keep, median_latency_s=float(np.median(residual)),
                        p95_latency_s=float(np.percentile(residual, 95)), max_stall_s=float(residual.max()))


def fit_xsens_hardware_clock(host_ts, sample_counter, time_code_ms, nominal_fps=60.0):
    count, wraps = _unwrapped(sample_counter, "MVN counter")
    tc, tc_wraps = _unwrapped(time_code_ms, "MVN time code")
    if len(tc) != len(count) or nominal_fps <= 0:
        raise ValueError("Invalid MVN clock data")
    hw = (tc - tc[0]) * 1e-3
    source = "time_code_ms"
    if hw[-1] == 0:
        hw = (count - count[0]) / nominal_fps
        source = "sample_counter_fallback"
    else:
        # Dequantize integer ms only if perfectly consistent with nominal frame ticks.
        ticks = np.rint(hw * nominal_fps) / nominal_fps
        if np.max(np.abs(hw - ticks)) <= 0.00101 and np.all(np.diff(ticks) > 0):
            hw = ticks
    t, info = _envelope(host_ts, hw, 1.0)
    info.update(source=source, counter_wraps=wraps, time_code_wraps=tc_wraps,
                missing_samples=int(np.maximum(np.diff(count) - 1, 0).sum()))
    return t, info


def select_longest_tb100_epoch(tb_frames):
    """Select the longest contiguous TB100 reset_epoch run (tie-breaking to latest)."""
    if not tb_frames:
        return [], 0, 0
    epochs = np.array([int(fr.get("reset_epoch", 0)) for fr in tb_frames], dtype=np.int64)
    cuts = np.r_[0, np.flatnonzero(np.diff(epochs) != 0) + 1, len(epochs)]
    best_lo, best_hi = 0, 0
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if (hi - lo) >= (best_hi - best_lo):
            best_lo, best_hi = int(lo), int(hi)
    return list(tb_frames[best_lo:best_hi]), int(epochs[best_lo]), len(cuts) - 1


def fit_tb100_hardware_clock(host_ts, device_ts_unwrapped_us, nominal_drift_ppm=2864.0, reset_epochs=None):
    # The TB100 oscillator runs fast: +2864 ppm against the MVN clock (33 captures of 2026-12-22/23).
    if reset_epochs is not None:
        ep = np.asarray(reset_epochs, dtype=np.int64).reshape(-1)
        if len(ep) != len(host_ts):
            raise ValueError("Inconsistent TB100 reset_epoch length")
        if len(ep) > 1 and np.any(ep != ep[0]):
            raise ValueError(
                "TB100 hardware reset detected across epochs %s; cannot bridge clocks across a power-cycle reset."
                % sorted(set(ep.tolist()))
            )
    ticks, _ = _unwrapped(device_ts_unwrapped_us, "TB100 microsecond timestamp")
    if nominal_drift_ppm <= -1e6:
        raise ValueError("Invalid nominal drift")
    t, info = _envelope(host_ts, (ticks - ticks[0]) * 1e-6, 1 / (1 + nominal_drift_ppm * 1e-6))
    info.update(wraps=int((ticks[-1] >> 32) - (ticks[0] >> 32)),
                source="device_ts_unwrapped_us")
    if reset_epochs is not None and len(reset_epochs):
        info["reset_epoch"] = int(np.asarray(reset_epochs, dtype=np.int64).reshape(-1)[0])
    return t, info


def _key(f):
    return f.get("character_id", 0), f["sample_counter"]


def _standing_floor(frames):
    try:
        retargeter = RealtimeSmplhRetargeter()
    except FileNotFoundError:
        # Degraded mode if the licensed SMPL-H asset isn't installed yet.
        return -float(np.median([min(fr["segment_positions"][i][2] for i in (18, 19, 22, 23))
                                 for fr in frames])), "mvn_feet"
    return -float(np.median([retargeter.retarget_frame(fr)["foot_min_y"] for fr in frames])), "smplh"


def calibrate_human_6imu(mxtp23_frames, mxtp02_frames=None, mode="auto", known_heading_rad=0.0):
    poses = {_key(f): f for f in (mxtp02_frames or [])}
    primary = mode not in ("tpose", "t_pose", "static", "known_heading") and bool(poses)
    if not poses and mode not in ("auto", "tpose", "t_pose", "static", "known_heading"):
        raise ValueError("Synchronized MXTP02 frames required")
    frames = [fr for fr in mxtp23_frames if all(i in fr["trackers"] for i in SENSOR_IDS)
              and (not primary or _key(fr) in poses)]
    if not frames or len({f.get("character_id", 0) for f in frames}) != 1:
        raise ValueError("Need complete synchronous 6-tracker frames from a single character")
    r = quat_wxyz_to_rotmat([[f["trackers"][i]["quat_wxyz"] for i in SENSOR_IDS] for f in frames])
    floor, source = 0.0, "unobserved"
    if primary:
        paired = [poses[_key(f)] for f in frames]
        seg = quat_wxyz_to_rotmat([[p["segment_quats_wxyz"][i] for i in SENSOR_IDS] for p in paired])
        observations = r.swapaxes(-1, -2) @ seg @ C.T
        floor, source = _standing_floor(paired)
    else:
        observations = (C @ r).swapaxes(-1, -2) @ rotation_y(known_heading_rad)
    mounts = average_so3(observations)
    errors = np.sqrt(np.mean(geodesic_angle_deg(observations, mounts) ** 2, axis=0))
    warnings = []
    if not primary:
        warnings.append("Calibrated using T-pose fallback (no synchronized MXTP02 frames).")
    if np.any(errors > 5.0):
        warnings.append("High per-tracker alignment residual (> 5 deg); hold still during calibration.")
    return dict(mode="paired" if primary else "tpose", mode_used="mxtp02" if primary else "tpose",
                R_SB=mounts, R_S_from_B=mounts, R_sensor_from_bone=mounts,
                errors_deg=errors, floor_shift_y=floor, floor_source=source, num_frames=len(frames),
                warnings=warnings, human_calibrated=True)


def _valid_tb(frames):
    valid = [f for f in frames if f.get("crc_ok", True)]
    if not valid:
        raise ValueError("No valid TB100 frames")
    return valid


def clock_times(frames, tb=False, time_key="host_ts_s"):
    host = [fr[time_key] for fr in frames]
    if tb:
        ticks = [fr.get("device_ts_unwrapped_us", fr.get("device_ts_us")) for fr in frames]
        epochs = [int(fr.get("reset_epoch", 0)) for fr in frames]
        return fit_tb100_hardware_clock(host, ticks, reset_epochs=epochs)
    return fit_xsens_hardware_clock(host, [fr["sample_counter"] for fr in frames],
                                     [fr["time_code_ms"] for fr in frames])


def shared_time_key(*streams):
    # Only use monotonic ingress times when every stream provides them on a
    # common host. Some replay sources fill this field with a constant zero.
    for frames in streams:
        times = [frame.get("perf_ts_s") for frame in frames]
        if not times or None in times or not np.isfinite(times).all() or times[-1] <= times[0]:
            return "host_ts_s"
    return "perf_ts_s"


def _bias(omega):
    # A long static patch is required. Isolated slow samples in a rotation
    # reversal are not a stationary bias observation.
    slow = np.linalg.norm(omega, axis=1) < 0.12
    if len(slow) < 5:
        return np.zeros(3)
    idx = np.convolve(slow.astype(int), np.ones(5), mode="same") == 5
    return np.median(omega[idx], axis=0) if idx.sum() >= 3 else np.zeros(3)


def _corr(x, y):
    a, b = x - x.mean(), y - y.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip((a @ b) / den, -1, 1)) if den > 1e-10 else 0.0


def _yaw_solution(x, y):
    h = x.T @ y
    return float(np.arctan2(h[0, 2] - h[2, 0], h[0, 0] + h[2, 2]))


def _gyro_alignment(tx, x, ty, y):
    # Identical overlap at every candidate lag, with a disjoint validation tail.
    good = (tx >= ty[0] + 0.15) & (tx <= ty[-1] - 0.15)
    tx, x = tx[good], x[good]
    norm = np.linalg.norm(x, axis=1)
    active = np.flatnonzero(norm >= 0.5)
    if len(active) < 10:
        raise ValueError("Insufficient motion. Rotate the rigid grasp about several axes.")
    split = active[int(len(active) * 0.75)]
    train = active[active < split]
    test = active[active >= split]
    energy = float(np.sum(x[train][:, [0, 2]] ** 2) / np.sum(norm[train] ** 2))
    if energy < 0.05:
        raise ValueError("Insufficient horizontal rotation to observe heading")
    if np.std(norm[:split]) < 0.04:
        raise ValueError("Gyro speed is too constant for latency estimation")
    ynorm = np.linalg.norm(y, axis=1)
    grid = np.linspace(-0.15, 0.15, 301)
    scores = np.array([_corr(norm[:split], np.interp(tx[:split] + d, ty, ynorm)) for d in grid])
    peaks = np.flatnonzero((scores >= np.r_[-np.inf, scores[:-1]]) &
                           (scores >= np.r_[scores[1:], -np.inf]))
    peaks = peaks[np.argsort(-scores[peaks])]
    if scores[peaks[0]] < 0.4:
        raise ValueError("Weak gyro agreement. Check timestamps and grip.")

    def sample(times):
        return np.stack([np.interp(times, ty, axis) for axis in y.T], axis=-1)

    def solve(dt):
        a, b = x[train], sample(tx[train] + dt)
        psi = _yaw_solution(a, b)
        for _ in range(3):
            residual = np.linalg.norm(a - b @ rotation_y(psi).T, axis=1)
            weight = np.minimum(1.0, 0.25 / np.maximum(residual, 1e-10))
            psi = _yaw_solution(a * weight[:, None], b)
        aligned = b @ rotation_y(psi).T
        d = np.linalg.norm(a - aligned, axis=1)
        return float(np.mean(np.where(d <= 0.25, d ** 2, 0.5 * d - 0.0625))), psi

    candidates = []
    for idx in peaks[:4]:
        d = grid[idx]
        opt = minimize_scalar(lambda delta: solve(delta)[0], method="bounded",
                              bounds=(max(-0.15, d - 0.025), min(0.15, d + 0.025)),
                              options={"xatol": 1e-6})
        candidates.append((opt.fun, float(opt.x)))
    loss, dt = min(candidates)
    if any(abs(d - dt) > 0.04 and v < loss * 1.1 + 1e-5 for v, d in candidates):
        raise ValueError("Ambiguous gyro lag. Use irregular rotational pulses.")
    _, psi = solve(dt)
    b = sample(tx + dt)
    aligned = b @ rotation_y(psi).T
    wahba = project_so3(x[train].T @ b[train])
    tilt = float(np.degrees(np.arccos(np.clip(wahba[1, 1], -1, 1))))
    xyz = [_corr(a, v) for a, v in zip(x[train].T, aligned[train].T)]
    corr = _corr(norm[:split], np.linalg.norm(aligned[:split], axis=-1))
    error = np.linalg.norm(x - aligned, axis=1)
    hold = float(np.sqrt(np.mean(error[test] ** 2)))
    relative = float(hold / np.sqrt(np.mean(norm[test] ** 2)))
    return dict(world_yaw_rad=psi, yaw_rad=psi, psi_rad=psi,
                world_yaw_deg=float(np.degrees(psi)), sync_dt=dt, dt_s=dt,
                sync_dt_tb_to_xsens_s=dt, gyro_corr_xyz=xyz, gyro_corr_mean=corr, gyro_corr=corr,
                wahba_tilt_residual_deg=tilt, wahba_tilt_deg=tilt,
                horizontal_energy=energy, holdout_rmse_rads=hold,
                holdout_relative_error=relative, holdout_frames=len(test),
                train_rmse_rads=float(np.sqrt(np.mean(error[train] ** 2))),
                active_frames=len(active), lag_at_limit=bool(abs(dt) > 0.1495))


def calibrate_world_gyro_yaw(mxtp23_frames, mxtp02_frames, tb100_frames, hand="auto",
                             tb_world_conv="Rx-90"):
    if hand not in ("auto", "right", "left"):
        raise ValueError("Hand must be auto, left or right")
    tb_valid = _valid_tb(tb100_frames)
    tb, tb_epoch, tb_runs = select_longest_tb100_epoch(tb_valid)
    if len(tb) < 10:
        raise ValueError("TB100 hardware reset split the capture; no continuous epoch has enough frames")
    conv = get_tb_world_conv_matrix(tb_world_conv)
    omega = np.array([f["gyro_rads"] for f in tb], dtype=np.float64)
    bias = _bias(omega)
    ts = quat_wxyz_to_rotmat([f["quat_wxyz"] for f in tb])
    y = np.einsum("tij,tj->ti", conv @ ts, omega - bias)
    sides = ("right", "left") if hand == "auto" else (hand,)
    errors = []
    for source in ("mxtp23_hand", "mxtp02_hand", "mxtp23_forearm"):
        candidates = []
        for side in sides:
            seg = 11 if side == "right" else 15
            if source == "mxtp23_forearm":
                seg -= 1
            pose = source == "mxtp02_hand"
            frames = [fr for fr in ((mxtp02_frames if pose else mxtp23_frames) or [])
                      if seg in fr["segment_quats_wxyz" if pose else "trackers"]]
            if len(frames) < 10:
                continue
            key = shared_time_key(frames, tb)
            tx, _ = clock_times(frames, time_key=key)
            ty, _ = clock_times(tb, tb=True, time_key=key)
            xb = np.zeros(3)
            if pose:
                r = C @ quat_wxyz_to_rotmat([fr["segment_quats_wxyz"][seg] for fr in frames])
                diff = np.diff(tx)
                ok = (diff > 0) & (diff < 0.05)
                x = rotmat_to_rotvec(r[1:] @ r[:-1].swapaxes(-1, -2))[ok] / diff[ok, None]
                tx = ((tx[1:] + tx[:-1]) * 0.5)[ok]
            else:
                trackers = [fr["trackers"][seg] for fr in frames]
                r = C @ quat_wxyz_to_rotmat([t["quat_wxyz"] for t in trackers])
                raw = np.asarray([t["ang_vel"] for t in trackers], dtype=np.float64)
                xb = _bias(raw)
                x = np.einsum("tij,tj->ti", r, raw - xb)
            try:
                fit = _gyro_alignment(tx, x, ty, y)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            fit.update(source=source, hand=side, hand_used=side, segment_id=seg,
                       tb_world_conv=tb_world_conv, gyro_bias_tb=bias, gyro_bias_x=xb,
                       R_smpl_from_tb_world=rotation_y(fit["world_yaw_rad"]) @ conv,
                       world_method="gyro_yaw", world_calibrated=True,
                       tb100_epoch_used=tb_epoch, tb100_reset_detected=bool(tb_runs > 1))
            candidates.append(fit)
        if candidates:
            return max(candidates, key=lambda c: c["gyro_corr"])
    raise ValueError(errors[0] if errors else "No usable hand or forearm data")


def _heading(v):
    if np.hypot(v[0], v[2]) < 1e-5:
        raise ValueError("Heading is undefined for a vertical forward axis")
    return np.arctan2(v[0], v[2])


def _axis(axis):
    text = str(axis).upper().strip()
    if not re.fullmatch(r"[+-]?[XYZ]", text):
        raise ValueError("Expected a signed axis, e.g. +Y")
    return np.eye(3)["XYZ".index(text[-1])] * (-1 if text.startswith("-") else 1)


def _mean_tb(tb_frames):
    tb, _, _ = select_longest_tb100_epoch(_valid_tb(tb_frames))
    return average_so3(quat_wxyz_to_rotmat([f["quat_wxyz"] for f in tb]))


def calibrate_world_static_heading(mxtp02_frame, tb100_frames, R_sensor_from_obj,
                                   desired_facing="pelvis", tb_world_conv="Rx-90"):
    conv = get_tb_world_conv_matrix(tb_world_conv)
    base = conv @ _mean_tb(tb100_frames) @ _rotation(R_sensor_from_obj)
    if desired_facing == "pelvis":
        if mxtp02_frame is None:
            raise ValueError("Pelvis heading requires MXTP02")
        facing = (C @ quat_wxyz_to_rotmat(mxtp02_frame["segment_quats_wxyz"][1]) @ C.T)[:, 2]
    else:
        facing = _axis(desired_facing)
    delta = _heading(facing) - _heading(base[:, 2])
    yaw = float(np.arctan2(np.sin(delta), np.cos(delta)))
    return dict(world_yaw_rad=yaw, psi_rad=yaw, yaw_rad=yaw, tb_world_conv=tb_world_conv,
                R_smpl_from_tb_world=rotation_y(yaw) @ conv, world_method="static_facing",
                world_calibrated=True, latency_observed=False)


def _basis(first, second):
    a = first / np.linalg.norm(first)
    b = second - np.dot(a, second) * a
    if np.linalg.norm(b) < 0.1:
        raise ValueError("Gravity poses are collinear or nearly collinear")
    b /= np.linalg.norm(b)
    return np.column_stack((a, b, np.cross(a, b)))


def calibrate_object_2pose_gravity(pose1_tb_frames, pose2_tb_frames, pose1_axis="+Y", pose2_axis="-Z"):
    def up(frames):
        tb, _, _ = select_longest_tb100_epoch(_valid_tb(frames))
        g = -np.asarray([fr["acc_g"] for fr in tb], dtype=np.float64)
        mean = g.mean(axis=0)
        if not 0.85 < np.linalg.norm(mean) < 1.15 or np.linalg.norm(g.std(axis=0)) > 0.12:
            raise ValueError("Hold the jig stationary for both gravity poses")
        return mean / np.linalg.norm(mean)

    a, b = up(pose1_tb_frames), up(pose2_tb_frames)
    R = _basis(a, b) @ _basis(_axis(pose1_axis), _axis(pose2_axis)).T
    return dict(R_sensor_from_obj=R, pose1_axis=pose1_axis, pose2_axis=pose2_axis,
                separation_deg=float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))))


def calibrate_object_level_on_table(tb_frames, world_yaw_rad=0.0, tb_world_conv="Rx-90"):
    ws = rotation_y(world_yaw_rad) @ get_tb_world_conv_matrix(tb_world_conv) @ _mean_tb(tb_frames)
    # Level only. Keep the horizontal projection of the sensor's forward
    # axis, falling back to its X axis when sensor Z is vertical.
    if np.linalg.norm(ws[[0, 2], 2]) > 0.1:
        yaw = _heading(ws[:, 2])
    else:
        yaw = _heading(ws[:, 0]) - np.pi / 2
    return dict(R_sensor_from_obj=ws.T @ rotation_y(yaw), heading_rad=float(yaw))


def probe_dock_position(smpl_frame, anchor_joint="right_palm", hand_offset_m=(0.0, 0.0, 0.0)):
    from .smplh_template import JOINT_NAMES

    names = JOINT_NAMES[:22] + ["left_palm", "right_palm"]
    if anchor_joint in names:
        i = names.index(anchor_joint)
    else:
        i = int(anchor_joint)
        i = {25: 22, 40: 23}.get(i, i)
    if not 0 <= i < 24 or smpl_frame is None:
        raise ValueError("Expected a live SMPL-24 anchor")
    point = _vec(smpl_frame["joints_24"][i])
    offset = _vec(hand_offset_m)
    if offset.any():
        if i in (20, 21, 22, 23) and "hand_rotmats" in smpl_frame:
            rot = smpl_frame["hand_rotmats"]["left" if i in (20, 22) else "right"]
        else:
            rot = smpl_frame["global_rotmats_24"][i]
        point = point + _rotation(rot) @ offset
    return dict(dock_pos=point.copy(), dock_position=point.copy(), anchor_joint=names[i])


def compute_object_init_pose(mode, smpl_frame, tb_frame, cal: SessionCalibration, params: dict,
                             mesh_resolver=None):
    params = params or {}
    if tb_frame is None:
        raise ValueError("A TB100 frame is required to confirm object orientation")
    wo = compute_live_calibrated_tb100(tb_frame, cal)["R_WO"]
    if mode == "dock":
        pos = params.get("dock_pos", params.get("dock_position", cal.dock_position))
        if pos is None:
            raise ValueError("Probe the dock before initializing the object")
    elif mode == "manual":
        pos = params.get("manual_pos", params.get("obj_trans_init", params.get("position")))
    elif mode == "palm_touch":
        touch = probe_dock_position(smpl_frame, params.get("anchor_joint", "right_palm"),
                                    params.get("hand_offset_m", [0, 0, 0]))["dock_pos"]
        d = params.get(
            "obj_offset_m",
            params.get("obj_touch_offset_m", params.get("obj_touch_offset_obj_m", cal.default_touch_offset_obj_m)),
        )
        pos = touch - wo @ _vec(d)
    elif mode == "bimanual_clamp":
        if smpl_frame is None:
            raise ValueError("Bimanual clamp requires a live SMPL frame")
        pos = np.asarray(smpl_frame["joints_24"])[22:24].mean(axis=0)
    else:
        raise ValueError("Unknown object initialization mode")
    pos = _vec(pos).copy()
    if params.get("snap_plane_y") is not None:
        vertices = params.get("vertices", params.get("mesh_vertices"))
        if vertices is None and cal.mesh_path:
            if mesh_resolver is None:
                from ..config import resolve_mesh_file as _default_resolver
                resolver = _default_resolver
            else:
                resolver = mesh_resolver
            resolved_mesh = resolver(str(cal.mesh_path))
            if resolved_mesh is None:
                raise ValueError(
                    "Object mesh path is not found or outside allowed mesh roots: %r" % (cal.mesh_path,)
                )
            import trimesh
            mesh = trimesh.load(str(resolved_mesh), force="mesh", process=False)
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
            vertices = getattr(mesh, "vertices", None)
        lowest = 0.0
        if vertices is not None and len(vertices) > 0:
            lowest = float(np.min(np.asarray(vertices, dtype=np.float64) @ wo[1])) * cal.mesh_scale
        pos[1] = float(params["snap_plane_y"]) - lowest
    contact = params.get("contact_init")
    contact = np.zeros(3) if contact is None else _vec(contact)
    if np.any((contact < 0) | (contact > 1)):
        raise ValueError("Contact values must be in [0,1]")
    return dict(obj_trans_init=_vec(pos), contact_init=contact, R_WO=wo,
                obj_quat_xyzw=rotmat_to_quat_xyzw(wo), obj_init_mode=mode, obj_init_confirmed=True)


def _world_6imu(mxtp23_frame, cal):
    trackers = mxtp23_frame["trackers"]
    mask = np.array([k in trackers for k in SENSOR_IDS])
    acc = np.zeros((6, 3))
    ori = np.tile(np.eye(3), (6, 1, 1))
    gyro = np.zeros((6, 3))
    if mask.any():
        rows = [trackers[i] for i in SENSOR_IDS if i in trackers]
        raw = C @ quat_wxyz_to_rotmat([t["quat_wxyz"] for t in rows])
        ori[mask] = raw @ np.asarray(cal.R_SB)[mask]
        acc[mask] = np.asarray([t["free_acc"] for t in rows]) @ C.T
        gyro[mask] = np.einsum("tij,tj->ti", raw, [t["ang_vel"] for t in rows])
    return mask, acc, ori, gyro


def compute_live_calibrated_6imu(mxtp23_frame, cal, prev_frame=None):
    """Calibrated body IMUs of one tracker frame in the SMPL world.

    ``acc_smpl`` is the acceleration at the training points (see HUMAN_LEVER_ARMS_M), averaged over the
    interval since ``prev_frame``, the tracker frame received just before this one. ``acc_sensor_smpl``,
    ``acc_norms`` and ``static_rms`` are the plain sensor readings.
    """
    mask, sensor_acc, ori, gyro = _world_6imu(mxtp23_frame, cal)
    # Velocity of the sensor relative to its training point. The time derivative of this term is the
    # whole rigid-body correction alpha x r + omega x (omega x r).
    arm = np.einsum("nij,nj->ni", ori, cal.human_lever_arms_m)
    spin = np.cross(gyro, arm)
    acc = sensor_acc - np.cross(gyro, spin)  # without a previous frame: no angular acceleration
    if prev_frame is not None:
        dt = (mxtp23_frame["time_code_ms"] - prev_frame["time_code_ms"]) * 1e-3
        if 1e-3 < dt < 0.12:
            prev_mask, prev_acc, prev_ori, prev_gyro = _world_6imu(prev_frame, cal)
            prev_spin = np.cross(prev_gyro, np.einsum("nij,nj->ni", prev_ori, cal.human_lever_arms_m))
            both = mask & prev_mask
            acc[both] = (0.5 * (sensor_acc + prev_acc) - (spin - prev_spin) / dt)[both]
    norms = np.linalg.norm(sensor_acc, axis=1)
    rms = float(np.sqrt(np.mean(norms ** 2))) if mask.all() else None
    return dict(acc=acc, ori=ori, acc_smpl=acc, ori_smpl=ori, acc_sensor_smpl=sensor_acc, omega_world=gyro,
                present_mask=mask, acc_norms=norms, static_rms=rms,
                host_ts_s=mxtp23_frame.get("host_ts_s"))


def transport_acceleration(acc, omega, alpha, r_world):
    return acc - np.cross(alpha, r_world) - np.cross(omega, np.cross(omega, r_world))


def compute_live_calibrated_tb100(tb_frame, cal, prev_state=None):
    if not tb_frame.get("crc_ok", True):
        raise ValueError("Invalid TB100 CRC")
    ws = cal.R_smpl_from_tb_world @ quat_wxyz_to_rotmat(tb_frame["quat_wxyz"])
    wo = ws @ cal.R_sensor_from_obj
    acc_g = _vec(tb_frame["acc_g"])
    sensor_acc = GRAVITY * (-UP - ws @ acc_g)
    omega = ws @ (_vec(tb_frame["gyro_rads"]) - cal.gyro_bias_tb)
    epoch = int(tb_frame.get("reset_epoch", 0))
    time_s = (tb_frame["device_ts_unwrapped_us"] * 1e-6 / 1.002864
              if "device_ts_unwrapped_us" in tb_frame else tb_frame["host_ts_s"])
    previous = (prev_state or {}).get("state", prev_state)
    alpha = np.zeros(3)
    if previous is not None and int(previous.get("reset_epoch", 0)) == epoch:
        dt = time_s - previous["time_s"]
        if 1e-5 < dt < 0.12:
            blend = 1 - np.exp(-2 * np.pi * 12 * dt)
            alpha = ((1 - blend) * previous["alpha_world"]
                     + blend * (omega - previous["omega_world"]) / dt)
    obj_acc = sensor_acc
    if cal.apply_lever_arm:
        obj_acc = transport_acceleration(sensor_acc, omega, alpha, wo @ cal.object_lever_arm())
    state = dict(time_s=time_s, omega_world=omega, alpha_world=alpha, reset_epoch=epoch)
    return dict(R_WS=ws, R_WO=wo, quat_wo_xyzw=rotmat_to_quat_xyzw(wo),
                acc_world_sensor=sensor_acc, acc_world_obj=obj_acc, omega_world=omega,
                alpha_world=alpha, gravity_mag_g=float(np.linalg.norm(acc_g)),
                static_acc_residual=float(np.linalg.norm(sensor_acc)), state=state,
                host_ts_s=tb_frame.get("host_ts_s"))


class VerificationGate:
    def __init__(self):
        self.reset()

    def reset(self):
        self.G0 = None
        self.hand = "right"
        self._static = deque(maxlen=15)
        self._last = None

    def lock_grasp_reference(self, R_WH, R_WO, hand="right"):
        if hand not in ("left", "right"):
            raise ValueError("Select left or right hand")
        self.reset()
        self.G0 = _rotation(R_WH).T @ _rotation(R_WO)
        self.hand = hand
        return dict(G0=self.G0.copy(), hand=hand, locked=True)

    def evaluate(self, R_WH, R_WO, tb_live, imu6_live, cal):
        pred = grasp = None
        if self.G0 is not None and R_WH is not None and R_WO is not None:
            pred = R_WH @ self.G0
            grasp = float(geodesic_angle_deg(R_WO, pred))
        tb, human = tb_live or {}, imu6_live or {}
        gravity = rms = None
        complete = bool(np.all(human.get("present_mask", False)))
        if (complete and tb.get("acc_world_sensor") is not None
                and human.get("static_rms") is not None
                and np.linalg.norm(tb["omega_world"]) < 0.15
                and np.linalg.norm(human.get("omega_world", np.zeros((6, 3))), axis=-1).max() < 0.25):
            stamp = tb.get("host_ts_s"), human.get("host_ts_s")
            if stamp != self._last or stamp == (None, None):
                self._static.append((np.linalg.norm(tb["acc_world_sensor"]), human["static_rms"]))
                self._last = stamp
            gravity, rms = np.sqrt(np.mean(np.square(self._static), axis=0)).tolist()
        else:
            self._static.clear()
            self._last = None

        checks = []

        def check(key, label, value, limit, higher=False):
            threshold = (">= " if higher else "< ") + str(limit)
            if value is None:
                status, shown = "warn", "pending"
            else:
                passed = value >= limit if higher else value < limit
                status, shown = ("pass" if passed else "fail"), round(float(value), 4)
            checks.append(dict(id=key, label=label, status=status, value=shown, threshold=threshold))

        check("grasp", "Rigid grasp (deg)", grasp, 5.0)
        check("gravity", "Static object (m/s²)", gravity, 0.15)
        check("human", "Six tracker RMS (m/s²)", rms, 0.3)
        check("static_window", "Settled samples", len(self._static), 5, True)
        if cal.world_method == "static_facing":
            checks.append(dict(id="heading", label="Static heading only", status="warn",
                               value="No gyro validation", threshold="Dynamic check"))
        else:
            check("gyro_corr", "Gyro correlation", cal.gyro_corr, 0.85, True)
            check("tilt", "Wahba tilt (deg)", cal.wahba_tilt_deg, 5.0)
        return dict(locked=self.G0 is not None, hand=self.hand, grasp_err_deg=grasp,
                    R_WO_pred=pred, pred_quat_xyzw=None if pred is None else rotmat_to_quat_xyzw(pred),
                    gravity_err_mps2=gravity, human_static_rms=rms, checks=checks,
                    all_pass=bool(cal.human_calibrated and cal.world_calibrated
                                  and all(c["status"] == "pass" for c in checks)))
