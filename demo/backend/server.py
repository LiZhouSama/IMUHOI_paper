"""HTTP (Flask) + WebSocket (websockets) server for IMUHOI Capture Studio."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import math
import os
import re
import shutil
import signal
import sys
import threading
import time
import urllib.parse
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple, Union

import numpy as np
from flask import Flask, Response, jsonify, request, send_file, send_from_directory
from scipy.spatial.transform import Rotation
from werkzeug.serving import make_server
from werkzeug.utils import secure_filename
import websockets

from .config import (
    CAPTURES_DIR,
    DEMO_ROOT,
    FRONTEND_DIST_DIR,
    HTTP_HOST,
    HTTP_PORT,
    PROFILES_DIR,
    RELAY_TCP_PORT,
    REPO_ROOT,
    SMPL24_SENSOR_POS_INDICES,
    SMPL24_SENSOR_ROT_INDICES,
    SMPLH_NEUTRAL_PATH,
    TARGET_FPS,
    UPLOADED_MESHES_DIR,
    UPLOADED_MESH_EXTS,
    WS_HOST,
    WS_PORT,
    XSENS_UDP_PORT,
    discover_object_meshes,
    ensure_runtime_dirs,
    get_wsl_eth0_ip,
    resolve_mesh_file,
)
from .inference.imuhoi_runner import (
    InferenceManager,
    LiveOnlineInferenceEngine,
    build_p_init_from_global_rotmats,
)
from .kinematics.calibration import (
    ObjectMountingProfile,
    ProfileStore,
    SessionCalibration,
    VerificationGate,
    calibrate_human_6imu,
    calibrate_object_2pose_gravity,
    calibrate_object_level_on_table,
    calibrate_world_gyro_yaw,
    calibrate_world_static_heading,
    compute_live_calibrated_6imu,
    compute_live_calibrated_tb100,
    compute_object_init_pose,
    default_calibration,
    probe_dock_position,
)
from .kinematics.rotations import XSENS_ZUP_TO_SMPL, quat_wxyz_to_rotmat
from .kinematics.smplh_retarget import RealtimeSmplhRetargeter
from .kinematics.smplh_template import load_smplh_template
from .recording.cropper import (
    crop_exported_take,
    inspect_crop_start,
    load_playback_bundle,
)
from .recording.exporter import export_take_to_imuhoi
from .recording.recorder import META_LOCK, SessionRecorder, atomic_json
from .sensors.hub import SensorHub

logger = logging.getLogger("imuhoi.demo.server")

REST_QUATS_52_FLAT: List[float] = [0.0, 0.0, 0.0, 1.0] * 52
IDENTITY_QUAT_XYZW: List[float] = [0.0, 0.0, 0.0, 1.0]
STREAM_FRESHNESS_MS: float = 2500.0
LOOPBACK_HOSTS: Tuple[str, ...] = ("127.0.0.1", "localhost", "::1")


def _is_loopback_origin(origin: Optional[str]) -> bool:
    """Return True if Origin header is absent or strictly a localhost/loopback origin."""
    if not origin:
        return True
    try:
        parsed = urllib.parse.urlparse(origin.strip())
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in LOOPBACK_HOSTS


def _slerp_rotmats(r0: np.ndarray, r1: np.ndarray, alpha: float) -> np.ndarray:
    """Geodesic SO(3) SLERP between two 3x3 rotation matrices for alpha in [0, 1]."""
    a = max(0.0, min(1.0, float(alpha)))
    if a <= 1e-9:
        return np.asarray(r0, dtype=np.float64)
    if a >= 1.0 - 1e-9:
        return np.asarray(r1, dtype=np.float64)
    r_rel = np.asarray(r0, dtype=np.float64).T @ np.asarray(r1, dtype=np.float64)
    rv = Rotation.from_matrix(r_rel).as_rotvec()
    return np.asarray(r0, dtype=np.float64) @ Rotation.from_rotvec(rv * a).as_matrix()


def _frame_age_ms(
    frame: Optional[Dict[str, Any]],
    health_entry: Optional[Dict[str, Any]] = None,
) -> float:
    """Compute stream arrival age in milliseconds (inf if missing).

    Prefers SensorHub's local WSL arrival age (`health_entry["age_ms"]`), which is
    immune to cross-OS QPC-vs-WSL2 CLOCK_MONOTONIC drift on relayed streams, falling
    back to frame `perf_ts_s` / `host_ts_s` only when health age is unavailable.
    """
    if frame is None:
        return float("inf")
    if isinstance(health_entry, dict) and health_entry.get("age_ms") is not None:
        try:
            ha = float(health_entry["age_ms"])
            if math.isfinite(ha):
                return max(0.0, ha)
        except (TypeError, ValueError):
            pass
    perf_ts = frame.get("perf_ts_s")
    if perf_ts is not None:
        try:
            p = float(perf_ts)
            if math.isfinite(p):
                return max(0.0, (time.perf_counter() - p) * 1000.0)
        except (TypeError, ValueError):
            pass
    host_ts = frame.get("host_ts_s")
    if host_ts is not None:
        try:
            h = float(host_ts)
            if math.isfinite(h):
                return max(0.0, (time.time() - h) * 1000.0)
        except (TypeError, ValueError):
            pass
    return float("inf")


def _resolve_mock_source_dir(captures_dir: Path, raw_source_dir: Any) -> Optional[str]:
    """Confine mock replay source_dir strictly within captures_dir (blocks traversal/symlinks)."""
    if raw_source_dir is None:
        return None
    raw_s = str(raw_source_dir).strip()
    if not raw_s:
        return None
    base = captures_dir.resolve()
    cand_raw = Path(raw_s)
    if not cand_raw.is_absolute():
        if ".." in cand_raw.parts:
            raise ValueError(f"Invalid mock source_dir: {raw_s!r}")
        cand_raw = base / cand_raw
    cand = cand_raw.resolve()
    try:
        cand.relative_to(base)
    except ValueError as exc:
        raise ValueError(
            f"Mock source_dir must reside inside captures directory: {raw_s!r}"
        ) from exc
    if not cand.is_dir():
        raise ValueError(f"Mock source_dir does not exist: {raw_s!r}")
    return str(cand)


def _resolve_allowed_mesh_path(
    raw_path: Any, uploaded_meshes_dir: Path
) -> Optional[Path]:
    """Resolve a mesh path strictly inside allowed mesh roots + extension allowlist."""
    if raw_path is None:
        return None
    text = str(raw_path).strip()
    if not text:
        return None
    resolved = resolve_mesh_file(text)
    if resolved is not None and resolved.is_file() and resolved.suffix.lower() in UPLOADED_MESH_EXTS:
        return resolved
    # Also support isolated StudioState custom uploaded_meshes_dir (e.g. unit test tmp_path)
    try:
        up_base = uploaded_meshes_dir.resolve()
        raw_p = Path(text)
        cand = raw_p.resolve() if raw_p.is_absolute() else (REPO_ROOT / raw_p).resolve()
        cand.relative_to(up_base)
        if cand.is_file() and cand.suffix.lower() in UPLOADED_MESH_EXTS:
            return cand
    except Exception:
        pass
    return None


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy/PyTorch/Path objects to strict browser-safe JSON values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if hasattr(obj, "detach") and hasattr(obj, "cpu") and hasattr(obj, "numpy"):
        return _to_jsonable(obj.detach().cpu().numpy())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_jsonable(obj.to_dict())
    return str(obj)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _safe_vec3(val: Any, default: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> List[float]:
    if val is None:
        return [float(default[0]), float(default[1]), float(default[2])]
    try:
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
        if arr.size >= 3:
            return [_safe_float(arr[0], default[0]), _safe_float(arr[1], default[1]), _safe_float(arr[2], default[2])]
    except Exception:
        pass
    return [float(default[0]), float(default[1]), float(default[2])]


def _safe_quat_xyzw(val: Any) -> List[float]:
    if val is None:
        return list(IDENTITY_QUAT_XYZW)
    try:
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
        if arr.size >= 4:
            q = arr[:4]
            n = float(np.linalg.norm(q))
            if math.isfinite(n) and n > 1e-8:
                q = q / n
                return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]
    except Exception:
        pass
    return list(IDENTITY_QUAT_XYZW)


def _project_so3(mat_like: Any) -> np.ndarray:
    arr = np.asarray(mat_like, dtype=np.float64).reshape(3, 3)
    u, _, vt = np.linalg.svd(arr)
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _rotmat_to_euler_deg(mat_like: Any) -> List[float]:
    try:
        r = _project_so3(mat_like)
        eul = Rotation.from_matrix(r).as_euler("xyz", degrees=True)
        return [round(float(eul[0]), 3), round(float(eul[1]), 3), round(float(eul[2]), 3)]
    except Exception:
        return [0.0, 0.0, 0.0]


def _set_cal_attr(cal: Any, names: Tuple[str, ...], value: Any) -> None:
    """Set matching attribute(s) on SessionCalibration safely."""
    for name in names:
        if hasattr(cal, name):
            setattr(cal, name, value)


def _get_cal_attr(cal: Any, names: Tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        if hasattr(cal, name):
            val = getattr(cal, name)
            if val is not None:
                return val
    return default


def _sanitize_seq_name(raw_name: Optional[str]) -> str:
    base = (raw_name or "").strip()
    if not base:
        return f"take_{time.strftime('%Y%m%d_%H%M%S')}"
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", base).strip("_")
    return cleaned or f"take_{time.strftime('%Y%m%d_%H%M%S')}"


def _resolve_take_dir(captures_dir: Path, take_id: str) -> Path:
    if not take_id or "/" in take_id or "\\" in take_id or ".." in take_id:
        raise ValueError(f"Invalid take_id: {take_id!r}")
    base = captures_dir.resolve()
    cand = (base / take_id).resolve()
    try:
        cand.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"take_id escapes captures directory: {take_id!r}") from exc
    if not cand.is_dir():
        raise FileNotFoundError(f"Take not found: {take_id}")
    return cand


def _resolve_export_pt(take_dir: Path, filename: str) -> Path:
    if (
        not filename
        or filename.startswith(".")
        or "/" in filename
        or "\\" in filename
        or ".." in filename
    ):
        raise ValueError(f"Invalid pt filename: {filename!r}")
    exports_dir = (take_dir / "exports").resolve()
    cand = (exports_dir / filename).resolve()
    try:
        cand.relative_to(exports_dir)
    except ValueError as exc:
        raise ValueError(f"Invalid export file path: {filename!r}") from exc
    if cand.suffix.lower() != ".pt":
        raise ValueError(f"Expected a .pt export file, got: {filename!r}")
    if not cand.is_file():
        raise FileNotFoundError(f"Export file not found: {filename}")
    return cand


class StudioState:
    """Central thread-safe state coordinating sensors, kinematics, calibration, recording, and inference."""

    def __init__(
        self,
        http_port: int = HTTP_PORT,
        ws_port: int = WS_PORT,
        udp_port: int = XSENS_UDP_PORT,
        relay_port: int = RELAY_TCP_PORT,
        captures_dir: Path = CAPTURES_DIR,
        profiles_dir: Path = PROFILES_DIR,
        uploaded_meshes_dir: Path = UPLOADED_MESHES_DIR,
        smplh_path: Path = SMPLH_NEUTRAL_PATH,
        auto_mock: bool = False,
        mock_scenario: str = "studio_demo",
    ) -> None:
        ensure_runtime_dirs()
        captures_dir.mkdir(parents=True, exist_ok=True)
        profiles_dir.mkdir(parents=True, exist_ok=True)
        uploaded_meshes_dir.mkdir(parents=True, exist_ok=True)

        self.http_port = int(http_port)
        self.ws_port = int(ws_port)
        self.udp_port = int(udp_port)
        self.relay_port = int(relay_port)
        self.captures_dir = Path(captures_dir)
        self.profiles_dir = Path(profiles_dir)
        self.uploaded_meshes_dir = Path(uploaded_meshes_dir)
        self.smplh_path = Path(smplh_path)

        self._state_lock = threading.RLock()
        self._rec_lock = threading.Lock()
        self._cal_job_lock = threading.Lock()
        self._cal_capture_lock = threading.Lock()

        self._recording_active: bool = False
        self._record_export_opts: Dict[str, Any] = {
            "human_imu_source": "real",
            "acc_filter_mode": "imuhoi_7_5hz",
            "apply_lever_arm": False,
            "seq_name": None,
        }
        self._cal_capture: Optional[Dict[str, List[Dict[str, Any]]]] = None
        self._cal_job: Dict[str, Any] = {
            "active": False,
            "kind": None,
            "progress": 0.0,
            "message": "",
        }
        self._two_pose_cache: Dict[str, Any] = {
            "pose1": None,
            "pose2": None,
            "axis1": "+Y",
            "axis2": "-Z",
        }

        # Kinematics template & retargeter (non-fatal if SMPL-H model absent)
        self._smplh_template_cache: Optional[Dict[str, Any]] = None
        self._smplh_error: Optional[str] = None
        self.retargeter: Optional[RealtimeSmplhRetargeter] = None
        try:
            if self.smplh_path.is_file():
                self.retargeter = RealtimeSmplhRetargeter(str(self.smplh_path))
                self._smplh_template_cache = _to_jsonable(
                    load_smplh_template(str(self.smplh_path))
                )
            else:
                self._smplh_error = f"SMPL-H model not found at {self.smplh_path}"
                logger.warning(self._smplh_error)
        except Exception as exc:
            self._smplh_error = f"Failed to load SMPL-H model: {exc}"
            logger.exception(self._smplh_error)

        # Profiles, calibration, verification gate, recorder, inference manager
        self.profile_store = ProfileStore(str(self.profiles_dir))
        self.calibration: SessionCalibration = default_calibration()
        self._cal_extras: Dict[str, Any] = {}
        self._cal_gen: int = 0
        self._verify_approved: bool = False
        self._anchor_quat_xyzw: Optional[List[float]] = None
        self.verify_gate = VerificationGate()
        self.recorder = SessionRecorder(str(self.captures_dir))
        self.inference_mgr = InferenceManager(smplh_path=self.smplh_path)
        self.live_infer = LiveOnlineInferenceEngine(self.inference_mgr)
        self._live_infer_standalone: bool = False
        self._synth_pos_hist: Deque[np.ndarray] = deque(maxlen=3)
        self._last_live_infer_push_mono: float = 0.0

        # Live processed state caches
        self._tb_live_prev_state: Any = None
        self._latest_smpl_frame: Optional[Dict[str, Any]] = None
        self._latest_imu6_live: Optional[Dict[str, Any]] = None
        self._latest_tb_live: Optional[Dict[str, Any]] = None
        self._latest_verify_state: Dict[str, Any] = self._default_verify_dict()
        self._last_mxtp02_ts: float = -1.0
        self._last_mxtp23_ts: float = -1.0
        self._last_tb100_ts: float = -1.0
        self._cached_human_block: Optional[Dict[str, Any]] = None
        self._cached_human_block_key: Tuple[float, float] = (-1.0, 0.0)
        self._cached_health: Optional[Dict[str, Any]] = None
        self._cached_health_mono: float = -1e9
        self._cached_health_presence: Tuple[bool, bool, bool] = (False, False, False)
        self._last_verify_eval_mono: float = -1e9
        self._last_verify_eval_cal_gen: int = -1
        self._stream_fresh: Dict[str, bool] = {
            "mxtp02": False,
            "mxtp23": False,
            "tb100": False,
        }

        # Sensor hub (always starts cleanly with 0 sensors!)
        self.hub = SensorHub(udp_port=self.udp_port, relay_port=self.relay_port)
        self.hub.subscribe_mxtp02(self._on_mxtp02)
        self.hub.subscribe_mxtp23(self._on_mxtp23)
        self.hub.subscribe_tb100(self._on_tb100)
        self.hub.start()

        if auto_mock:
            try:
                self.hub.set_mock_mode(True, scenario=mock_scenario)
                logger.info("Auto-enabled simulator mode (%s)", mock_scenario)
            except Exception:
                logger.exception("Failed to auto-enable simulator mode")

    def shutdown(self) -> None:
        try:
            with self._rec_lock:
                if self._recording_active:
                    self._recording_active = False
                    try:
                        self.recorder.stop_take()
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            self.live_infer.stop()
        except Exception:
            pass
        try:
            self.hub.stop()
        except Exception:
            pass

    @staticmethod
    def _default_verify_dict() -> Dict[str, Any]:
        return {
            "locked": False,
            "hand": "right",
            "pred_quat_xyzw": None,
            "grasp_err_deg": None,
            "gravity_err_mps2": None,
            "human_static_rms": None,
            "checks": [],
            "all_pass": False,
        }

    # --- Sensor callbacks (called from SensorHub worker threads) ---

    def _on_mxtp02(self, frame: Dict[str, Any]) -> None:
        with self._rec_lock:
            if self._recording_active:
                try:
                    self.recorder.on_mxtp02(frame)
                except Exception:
                    logger.debug("recorder.on_mxtp02 error", exc_info=True)
        with self._cal_capture_lock:
            if self._cal_capture is not None:
                self._cal_capture["mxtp02"].append(frame)

    def _on_mxtp23(self, frame: Dict[str, Any]) -> None:
        with self._rec_lock:
            if self._recording_active:
                try:
                    self.recorder.on_mxtp23(frame)
                except Exception:
                    logger.debug("recorder.on_mxtp23 error", exc_info=True)
        with self._cal_capture_lock:
            if self._cal_capture is not None:
                self._cal_capture["mxtp23"].append(frame)

    def _on_tb100(self, frame: Dict[str, Any]) -> None:
        with self._rec_lock:
            if self._recording_active:
                try:
                    self.recorder.on_tb100(frame)
                except Exception:
                    logger.debug("recorder.on_tb100 error", exc_info=True)
        with self._cal_capture_lock:
            if self._cal_capture is not None:
                self._cal_capture["tb100"].append(frame)

    # --- Calibration window collector (smooth live countdown on /ws/live) ---

    def collect_sensor_window(
        self,
        kind: str,
        duration_s: float,
        message: str,
    ) -> Dict[str, List[Dict[str, Any]]]:
        dur = max(0.2, min(25.0, float(duration_s)))
        if not self._cal_job_lock.acquire(blocking=False):
            raise RuntimeError("Another calibration capture is already in progress.")
        capture: Dict[str, List[Dict[str, Any]]] = {
            "mxtp02": [],
            "mxtp23": [],
            "tb100": [],
        }
        try:
            with self._cal_capture_lock:
                self._cal_capture = capture
            with self._state_lock:
                self._cal_job = {
                    "active": True,
                    "kind": str(kind),
                    "progress": 0.0,
                    "message": str(message),
                }
            t0 = time.monotonic()
            while True:
                elapsed = time.monotonic() - t0
                prog = min(1.0, elapsed / dur)
                with self._state_lock:
                    self._cal_job["progress"] = round(prog, 3)
                if elapsed >= dur:
                    break
                time.sleep(min(0.035, max(0.005, dur - elapsed)))
            return capture
        finally:
            with self._cal_capture_lock:
                self._cal_capture = None
            with self._state_lock:
                self._cal_job = {
                    "active": False,
                    "kind": None,
                    "progress": 0.0,
                    "message": "",
                }
            self._cal_job_lock.release()

    def get_cal_job(self) -> Dict[str, Any]:
        with self._state_lock:
            return dict(self._cal_job)

    # --- Calibration serialization & helpers ---

    def get_calibration_dict(self) -> Dict[str, Any]:
        with self._state_lock:
            cal = self.calibration
            raw = _to_jsonable(cal.to_dict()) if hasattr(cal, "to_dict") else {}
            if not isinstance(raw, dict):
                raw = {}
            out: Dict[str, Any] = dict(raw)

            # Merge non-conflicting extras & friendly UI aliases (protocol.ts)
            for k, v in self._cal_extras.items():
                if k not in out or out[k] is None:
                    out[k] = _to_jsonable(v)

            yaw_rad = out.get("world_yaw_rad")
            if yaw_rad is None:
                yaw_rad = out.get("yaw_rad")
            if yaw_rad is not None and out.get("world_yaw_deg") is None:
                out["world_yaw_deg"] = round(math.degrees(_safe_float(yaw_rad)), 2)

            dt_s = out.get("sync_dt_tb_to_xsens_s")
            if dt_s is not None and out.get("sync_dt_ms") is None:
                out["sync_dt_ms"] = round(_safe_float(dt_s) * 1000.0, 2)

            if out.get("gyro_corr") is None and out.get("gyro_corr_mean") is not None:
                out["gyro_corr"] = out["gyro_corr_mean"]
            if out.get("gyro_corr_mean") is None and out.get("gyro_corr") is not None:
                out["gyro_corr_mean"] = out["gyro_corr"]

            if out.get("wahba_tilt_deg") is None and out.get("residual_tilt_deg") is not None:
                out["wahba_tilt_deg"] = out["residual_tilt_deg"]
            if out.get("residual_tilt_deg") is None and out.get("wahba_tilt_deg") is not None:
                out["residual_tilt_deg"] = out["wahba_tilt_deg"]

            r_so = out.get("R_sensor_from_obj")
            if r_so is not None and out.get("euler_deg") is None:
                out["euler_deg"] = _rotmat_to_euler_deg(r_so)

            dock = out.get("dock_pos") if out.get("dock_pos") is not None else out.get("dock_position")
            if dock is not None:
                out["dock_pos"] = dock
                out["dock_position"] = dock

            out["verify_approved"] = bool(self._verify_approved)
            out["approved"] = bool(self._verify_approved)
            return out

    def get_cal_gen(self) -> int:
        with self._state_lock:
            return int(self._cal_gen)

    def _invalidate_downstream_locked(
        self,
        clear_dock: bool = False,
        clear_init: bool = True,
        clear_grasp: bool = True,
    ) -> None:
        cal = self.calibration
        self._verify_approved = False
        _set_cal_attr(cal, ("verify_approved", "approved"), False)
        if clear_grasp:
            self.verify_gate.reset()
        if clear_init:
            _set_cal_attr(cal, ("obj_init_confirmed",), False)
            _set_cal_attr(cal, ("obj_init_mode",), None)
            _set_cal_attr(cal, ("obj_trans_init",), None)
            self._cal_extras["obj_init_confirmed"] = False
            self._cal_extras["obj_init_mode"] = None
            self._cal_extras["obj_trans_init"] = None
            self._anchor_quat_xyzw = None
        if clear_dock:
            _set_cal_attr(cal, ("dock_pos", "dock_position"), None)
            self._cal_extras["dock_pos"] = None
            self._cal_extras["dock_position"] = None

    def invalidate_on_source_switch(self) -> None:
        """Invalidate stream-dependent calibration, grasp & approval when switching sensor source."""
        with self._state_lock:
            self._cal_gen += 1
            cal = self.calibration
            _set_cal_attr(cal, ("human_calibrated",), False)
            _set_cal_attr(cal, ("world_calibrated",), False)
            _set_cal_attr(cal, ("world_yaw_rad", "psi_rad"), 0.0)
            _set_cal_attr(cal, ("sync_dt", "sync_dt_tb_to_xsens_s", "sync_dt_s"), 0.0)
            _set_cal_attr(cal, ("gyro_bias_tb",), np.zeros(3, dtype=np.float64))
            _set_cal_attr(cal, ("gyro_corr", "gyro_corr_mean"), None)
            _set_cal_attr(cal, ("wahba_tilt_deg", "residual_tilt_deg"), None)
            for k in (
                "human_calibrated",
                "human_errors_deg",
                "world_calibrated",
                "world_yaw_rad",
                "world_yaw_deg",
                "sync_dt_tb_to_xsens_s",
                "sync_dt_ms",
                "gyro_corr",
                "gyro_corr_mean",
                "wahba_tilt_deg",
                "residual_tilt_deg",
                "gyro_bias_tb",
            ):
                self._cal_extras.pop(k, None)
            self._invalidate_downstream_locked(
                clear_dock=True, clear_init=True, clear_grasp=True
            )
            self._two_pose_cache = {
                "pose1": None,
                "pose2": None,
                "axis1": "+Y",
                "axis2": "-Z",
            }
            self._tb_live_prev_state = None
            self._latest_smpl_frame = None
            self._latest_imu6_live = None
            self._latest_tb_live = None
            self._last_mxtp02_ts = -1.0
            self._last_mxtp23_ts = -1.0
            self._last_tb100_ts = -1.0
            self._cached_human_block = None
            self._cached_human_block_key = (-1.0, 0.0)
            self._cached_health = None
            self._cached_health_mono = -1e9
            self._last_verify_eval_mono = -1e9
            self._stream_fresh = {"mxtp02": False, "mxtp23": False, "tb100": False}
            if self.live_infer.is_active():
                self.live_infer.stop()
            self._live_infer_standalone = False
            self._synth_pos_hist.clear()
            self._last_live_infer_push_mono = 0.0

    def reset_calibration(self) -> Dict[str, Any]:
        with self._state_lock:
            self._cal_gen += 1
            self.calibration = default_calibration()
            self._cal_extras.clear()
            self._verify_approved = False
            self._anchor_quat_xyzw = None
            self._tb_live_prev_state = None
            self._two_pose_cache = {
                "pose1": None,
                "pose2": None,
                "axis1": "+Y",
                "axis2": "-Z",
            }
            self.verify_gate.reset()
            if self.live_infer.is_active():
                self.live_infer.stop()
            self._live_infer_standalone = False
            self._synth_pos_hist.clear()
            self._last_live_infer_push_mono = 0.0
            return self.get_calibration_dict()

    def get_smplh_template_json(self) -> Dict[str, Any]:
        if self._smplh_template_cache is not None:
            return self._smplh_template_cache
        if not self.smplh_path.is_file():
            raise FileNotFoundError(f"SMPL-H model not found at {self.smplh_path}")
        self._smplh_template_cache = _to_jsonable(
            load_smplh_template(str(self.smplh_path))
        )
        return self._smplh_template_cache

    def get_recording_status(self) -> Dict[str, Any]:
        try:
            raw = self.recorder.get_status()
        except Exception:
            raw = {}
        pending_save = bool(
            raw.get("pending_save", False) or getattr(self.recorder, "_retry", False)
        )
        return {
            "active": bool(raw.get("active", self._recording_active)),
            "pending_save": pending_save,
            "take_id": raw.get("take_id"),
            "seq_name": raw.get("seq_name"),
            "elapsed_s": round(_safe_float(raw.get("elapsed_s", 0.0)), 3),
            "mxtp02_frames": int(raw.get("mxtp02_frames", 0)),
            "mxtp23_frames": int(raw.get("mxtp23_frames", 0)),
            "tb100_frames": int(raw.get("tb100_frames", 0)),
            "drops": int(raw.get("drops", 0)),
        }

    def _get_time_aligned_hand_and_obj_rot_locked(
        self, hand: str
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Interpolate hand (MXTP02) and object (TB100) rotations to a common sync_dt-aligned time."""
        cal = self.calibration
        smpl_f = self._latest_smpl_frame
        tb_l = self._latest_tb_live

        fallback_wh = None
        if smpl_f is not None:
            hm = smpl_f.get("hand_rotmats") or {}
            fallback_wh = hm.get(hand)
            if fallback_wh is not None:
                fallback_wh = np.asarray(fallback_wh, dtype=np.float64)
        fallback_wo = (
            np.asarray(tb_l["R_WO"], dtype=np.float64)
            if isinstance(tb_l, dict) and tb_l.get("R_WO") is not None
            else None
        )
        if fallback_wh is None or fallback_wo is None:
            return fallback_wh, fallback_wo

        sync_dt = _safe_float(
            _get_cal_attr(cal, ("sync_dt", "sync_dt_tb_to_xsens_s"), 0.0), 0.0
        )
        if abs(sync_dt) < 1e-4:
            return fallback_wh, fallback_wo

        seg_id = 11 if hand == "right" else 15
        try:
            rings = self.hub.get_ring_buffers(duration_s=1.0, streams=("mxtp02", "tb100"))
            x_frames = [
                f
                for f in (rings.get("mxtp02") or [])
                if seg_id in (f.get("segment_quats_wxyz") or {})
            ]
            y_frames = [
                f
                for f in (rings.get("tb100") or [])
                if f.get("crc_ok", True) and f.get("quat_wxyz") is not None
            ]
            if len(x_frames) < 2 or len(y_frames) < 2:
                return fallback_wh, fallback_wo

            use_perf = all(
                f.get("perf_ts_s") is not None and math.isfinite(float(f["perf_ts_s"]))
                for f in (x_frames[0], x_frames[-1], y_frames[0], y_frames[-1])
            )
            tkey = "perf_ts_s" if use_perf else "host_ts_s"
            tx = np.asarray([float(f[tkey]) for f in x_frames], dtype=np.float64)
            ty = np.asarray([float(f[tkey]) for f in y_frames], dtype=np.float64)

            # x(t_x) aligns with y(t_x + sync_dt)
            t_lo = max(float(tx[0]), float(ty[0]) - sync_dt)
            t_hi = min(float(tx[-1]), float(ty[-1]) - sync_dt)
            if not math.isfinite(t_lo) or not math.isfinite(t_hi) or t_hi < t_lo:
                return fallback_wh, fallback_wo

            t_x = t_hi
            t_y = t_x + sync_dt
            # Stay strictly within the same clock domain (avoid subtracting QPC-mapped t_x from local WSL perf_counter)
            if (float(tx[-1]) - t_x) * 1000.0 > STREAM_FRESHNESS_MS:
                return None, None

            # SLERP hand rotation at t_x
            ix = int(np.searchsorted(tx, t_x, side="right")) - 1
            ix = max(0, min(len(x_frames) - 2, ix))
            dx = tx[ix + 1] - tx[ix]
            ax = (t_x - tx[ix]) / dx if dx > 1e-9 else 0.0
            rx0 = XSENS_ZUP_TO_SMPL @ quat_wxyz_to_rotmat(x_frames[ix]["segment_quats_wxyz"][seg_id]) @ XSENS_ZUP_TO_SMPL.T
            rx1 = XSENS_ZUP_TO_SMPL @ quat_wxyz_to_rotmat(x_frames[ix + 1]["segment_quats_wxyz"][seg_id]) @ XSENS_ZUP_TO_SMPL.T
            r_wh = _slerp_rotmats(rx0, rx1, ax)

            # SLERP TB100 rotation at t_y = t_x + sync_dt
            iy = int(np.searchsorted(ty, t_y, side="right")) - 1
            iy = max(0, min(len(y_frames) - 2, iy))
            dy = ty[iy + 1] - ty[iy]
            ay = (t_y - ty[iy]) / dy if dy > 1e-9 else 0.0
            ry0 = quat_wxyz_to_rotmat(y_frames[iy]["quat_wxyz"])
            ry1 = quat_wxyz_to_rotmat(y_frames[iy + 1]["quat_wxyz"])
            r_s = _slerp_rotmats(ry0, ry1, ay)
            r_wo = (
                np.asarray(cal.R_smpl_from_tb_world, dtype=np.float64)
                @ r_s
                @ np.asarray(cal.R_sensor_from_obj, dtype=np.float64)
            )
            return r_wh, r_wo
        except Exception:
            logger.debug("sync_dt SLERP alignment fell back to latest frames", exc_info=True)
            return fallback_wh, fallback_wo

    def _build_live_infer_init_spec_locked(
        self,
        use_object: bool,
        force_zero_contact: bool = False,
    ) -> Dict[str, Any]:
        """Build t=0 initial state dict for LiveOnlineInferenceEngine from fresh live pose & anchor."""
        smpl_f = self._latest_smpl_frame if self._stream_fresh.get("mxtp02") else None
        if smpl_f is None:
            raise ValueError("Fresh Xsens pose (MXTP02) is required.")

        p_init = build_p_init_from_global_rotmats(smpl_f["global_rotmats_24"])
        trans_init = np.asarray(smpl_f["root_trans"], dtype=np.float32).reshape(3)
        v_init = np.zeros((6, 3), dtype=np.float32)
        obj_vel_init = np.zeros(3, dtype=np.float32)
        hand_vel_glb_init = np.zeros((2, 3), dtype=np.float32)

        cal = self.calibration
        if use_object:
            obj_confirmed = bool(_get_cal_attr(cal, ("obj_init_confirmed",), False))
            raw_obj_init = _get_cal_attr(cal, ("obj_trans_init",), None)
            if not obj_confirmed or raw_obj_init is None:
                raise ValueError(
                    "Confirmed object initial position (Stage 4.1 obj_trans_init) is required when use_object=True."
                )
            obj_trans_init = np.asarray(raw_obj_init, dtype=np.float32).reshape(3)
            if force_zero_contact:
                contact_init = np.zeros(3, dtype=np.float32)
            else:
                raw_contact = _get_cal_attr(cal, ("contact_init",), None)
                if raw_contact is None:
                    raw_contact = self._cal_extras.get("contact_init")
                if raw_contact is not None:
                    c_arr = np.asarray(raw_contact, dtype=np.float32).reshape(-1)
                    if c_arr.size >= 3 and np.isfinite(c_arr[:3]).all():
                        contact_init = np.clip(c_arr[:3], 0.0, 1.0).astype(np.float32)
                    else:
                        contact_init = np.zeros(3, dtype=np.float32)
                else:
                    contact_init = np.zeros(3, dtype=np.float32)
        else:
            obj_trans_init = np.zeros(3, dtype=np.float32)
            contact_init = np.zeros(3, dtype=np.float32)

        return {
            "p_init": p_init,
            "v_init": v_init,
            "trans_init": trans_init,
            "obj_trans_init": obj_trans_init,
            "obj_vel_init": obj_vel_init,
            "hand_vel_glb_init": hand_vel_glb_init,
            "contact_init": contact_init,
        }

    def _push_live_infer_tick_locked(
        self,
        human_block: Dict[str, Any],
        force: bool = False,
    ) -> None:
        """Rate-limited (~30 Hz) non-blocking feed into LiveOnlineInferenceEngine."""
        if not self.live_infer.is_active():
            return
        if not self._recording_active and not self._live_infer_standalone:
            return

        now_mono = time.monotonic()
        min_dt = (1.0 / float(TARGET_FPS)) * 0.75
        if (
            not force
            and self._last_live_infer_push_mono > 0.0
            and (now_mono - self._last_live_infer_push_mono) < min_dt
        ):
            return

        smpl_f = self._latest_smpl_frame if self._stream_fresh.get("mxtp02") else None
        if smpl_f is None or not human_block.get("present"):
            return

        cfg = self.live_infer.get_config()
        use_object = bool(cfg.get("use_object", True))
        human_src = str(cfg.get("human_imu_source", "real"))

        if human_src == "real":
            imu6_l = self._latest_imu6_live if self._stream_fresh.get("mxtp23") else None
            if not isinstance(imu6_l, dict) or not bool(
                np.all(imu6_l.get("present_mask", False))
            ):
                return
            acc_h = np.asarray(imu6_l["acc_smpl"], dtype=np.float64).reshape(6, 3)
            ori_h = np.asarray(imu6_l["ori_smpl"], dtype=np.float64).reshape(6, 3, 3)
        else:
            joints_24 = np.asarray(smpl_f["joints_24"], dtype=np.float64)
            g_rot_24 = np.asarray(smpl_f["global_rotmats_24"], dtype=np.float64)
            pos6 = joints_24[list(SMPL24_SENSOR_POS_INDICES)]
            ori_h = g_rot_24[list(SMPL24_SENSOR_ROT_INDICES)]
            self._synth_pos_hist.append(pos6.copy())
            if len(self._synth_pos_hist) >= 3:
                p0, p1, p2 = (
                    self._synth_pos_hist[0],
                    self._synth_pos_hist[1],
                    self._synth_pos_hist[2],
                )
                acc_h = (p2 - 2.0 * p1 + p0) * (float(TARGET_FPS) ** 2)
            else:
                acc_h = np.zeros((6, 3), dtype=np.float64)

        acc_o: Optional[np.ndarray] = None
        ori_o: Optional[np.ndarray] = None
        obj_quat_xyzw: Optional[List[float]] = None
        if use_object:
            tb_l = self._latest_tb_live if self._stream_fresh.get("tb100") else None
            if not isinstance(tb_l, dict) or tb_l.get("R_WO") is None:
                return
            raw_acc_o = (
                tb_l.get("acc_world_obj")
                if tb_l.get("acc_world_obj") is not None
                else tb_l.get("acc_world_sensor")
            )
            if raw_acc_o is None:
                return
            acc_o = np.asarray(raw_acc_o, dtype=np.float64).reshape(3)
            ori_o = np.asarray(tb_l["R_WO"], dtype=np.float64).reshape(3, 3)
            obj_quat_xyzw = _safe_quat_xyzw(tb_l.get("quat_wo_xyzw"))

        gt_human = {
            "root_trans": list(human_block["root_trans"]),
            "local_quats_xyzw": list(human_block["local_quats_xyzw"]),
        }
        self._last_live_infer_push_mono = now_mono
        self.live_infer.push_frame(
            acc_human_world=acc_h,
            ori_human_world=ori_h,
            acc_obj_world=acc_o,
            ori_obj_world=ori_o,
            gt_human=gt_human,
            obj_quat_xyzw=obj_quat_xyzw,
        )

    # --- Live 30 Hz processing & honest object position-source state machine ---

    def _frame_before(self, mxtp23: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Tracker frame received just before ``mxtp23``; this loop may skip frames, the ring buffer does not."""
        recent = self.hub.get_ring_buffers(1.0, streams=("mxtp23",))["mxtp23"]
        for prev, cur in zip(reversed(recent[:-1]), reversed(recent)):
            if cur is mxtp23:
                return prev
        return None

    def step_live_state(self, force_live_infer_push: bool = False) -> Dict[str, Any]:
        """Process latest sensor frames through retargeting, calibration & verification gate."""
        latest = self.hub.get_latest()
        mxtp02 = latest.get("mxtp02")
        mxtp23 = latest.get("mxtp23")
        tb100 = latest.get("tb100")

        # Refresh hub.get_health() at ~12.5 Hz (or immediately on presence change / forced tick)
        # instead of 60 Hz; hub.get_health() already returns pure JSON primitives.
        now_mono = time.monotonic()
        presence = (mxtp02 is not None, mxtp23 is not None, tb100 is not None)
        if (
            force_live_infer_push
            or self._cached_health is None
            or presence != self._cached_health_presence
            or (now_mono - self._cached_health_mono) >= 0.08
        ):
            health = self.hub.get_health()
            self._cached_health = health
            self._cached_health_mono = now_mono
            self._cached_health_presence = presence
        else:
            health = self._cached_health

        age_02 = _frame_age_ms(mxtp02, health.get("xsens_pose"))
        age_23 = _frame_age_ms(mxtp23, health.get("xsens_trackers"))
        age_tb = _frame_age_ms(tb100, health.get("tb100"))
        fresh_02 = age_02 <= STREAM_FRESHNESS_MS
        fresh_23 = age_23 <= STREAM_FRESHNESS_MS
        fresh_tb = age_tb <= STREAM_FRESHNESS_MS

        with self._state_lock:
            self._stream_fresh = {
                "mxtp02": fresh_02,
                "mxtp23": fresh_23,
                "tb100": fresh_tb,
            }
            cal = self.calibration
            floor_shift_y = _safe_float(
                _get_cal_attr(cal, ("floor_shift_y",), 0.0), 0.0
            )

            # 1) Retarget fresh Xsens MXTP02 -> SMPL-H 52-joint frame
            if fresh_02 and mxtp02 is not None and self.retargeter is not None:
                ts02 = _safe_float(mxtp02.get("perf_ts_s", mxtp02.get("host_ts_s", 0.0)))
                if ts02 != self._last_mxtp02_ts or self._latest_smpl_frame is None:
                    try:
                        self._latest_smpl_frame = self.retargeter.retarget_frame(
                            mxtp02, floor_shift_y=floor_shift_y
                        )
                        self._last_mxtp02_ts = ts02
                    except Exception:
                        logger.debug("retarget_frame failed", exc_info=True)
            else:
                self._latest_smpl_frame = None
                self._last_mxtp02_ts = -1.0

            # 2) Calibrated 6-IMU live readouts from fresh MXTP23
            if fresh_23 and mxtp23 is not None:
                ts23 = _safe_float(mxtp23.get("perf_ts_s", mxtp23.get("host_ts_s", 0.0)))
                if ts23 != self._last_mxtp23_ts or self._latest_imu6_live is None:
                    try:
                        self._latest_imu6_live = compute_live_calibrated_6imu(
                            mxtp23, cal, prev_frame=self._frame_before(mxtp23)
                        )
                        self._last_mxtp23_ts = ts23
                    except Exception:
                        logger.debug("compute_live_calibrated_6imu failed", exc_info=True)
            else:
                self._latest_imu6_live = None
                self._last_mxtp23_ts = -1.0

            # 3) Calibrated TB100 live orientation, acc, omega from fresh TB100
            if fresh_tb and tb100 is not None:
                ts_tb = _safe_float(tb100.get("perf_ts_s", tb100.get("host_ts_s", 0.0)))
                if ts_tb != self._last_tb100_ts or self._latest_tb_live is None:
                    try:
                        tb_live = compute_live_calibrated_tb100(
                            tb100, cal, prev_state=self._tb_live_prev_state
                        )
                        if isinstance(tb_live, tuple) and len(tb_live) == 2:
                            self._latest_tb_live, self._tb_live_prev_state = tb_live
                        else:
                            self._latest_tb_live = tb_live
                            if isinstance(tb_live, dict) and "state" in tb_live:
                                self._tb_live_prev_state = tb_live["state"]
                            else:
                                self._tb_live_prev_state = tb_live
                        self._last_tb100_ts = ts_tb
                    except Exception:
                        logger.debug("compute_live_calibrated_tb100 failed", exc_info=True)
            else:
                self._latest_tb_live = None
                self._tb_live_prev_state = None
                self._last_tb100_ts = -1.0

            # 4) Verification gate evaluation (reset on stream timeout; align by sync_dt ONLY when locked!)
            verify_locked = getattr(self.verify_gate, "G0", None) is not None
            if (not fresh_02 or not fresh_tb) and verify_locked:
                self.verify_gate.reset()
                verify_locked = False

            need_verify_eval = (
                verify_locked
                or force_live_infer_push
                or self._last_verify_eval_cal_gen != self._cal_gen
                or (now_mono - self._last_verify_eval_mono) >= 0.1
            )
            if need_verify_eval:
                tb_l = self._latest_tb_live if fresh_tb else None
                imu6_l = self._latest_imu6_live if fresh_23 else None

                verify_hand = str(getattr(self.verify_gate, "hand", "right") or "right")
                r_wh: Optional[np.ndarray] = None
                r_wo: Optional[np.ndarray] = None
                if verify_locked and fresh_02 and fresh_tb:
                    r_wh, r_wo = self._get_time_aligned_hand_and_obj_rot_locked(verify_hand)

                try:
                    v_raw = self.verify_gate.evaluate(r_wh, r_wo, tb_l, imu6_l, cal)
                    if isinstance(v_raw, dict):
                        v_clean = {k: v for k, v in v_raw.items() if k != "R_WO_pred"}
                        self._latest_verify_state = _to_jsonable(v_clean)
                    else:
                        self._latest_verify_state = self._default_verify_dict()
                except Exception:
                    logger.debug("verify_gate.evaluate failed", exc_info=True)
                    self._latest_verify_state = self._default_verify_dict()
                self._last_verify_eval_mono = now_mono
                self._last_verify_eval_cal_gen = self._cal_gen

            return self._assemble_live_frame_locked(
                health=health,
                force_live_infer_push=force_live_infer_push,
            )

    def _assemble_live_frame_locked(
        self,
        health: Optional[Dict[str, Any]] = None,
        force_live_infer_push: bool = False,
    ) -> Dict[str, Any]:
        if health is None:
            health = self.hub.get_health()
        recording = self.get_recording_status()
        cal_job = dict(self._cal_job)
        cal = self.calibration
        floor_shift_y = _safe_float(_get_cal_attr(cal, ("floor_shift_y",), 0.0), 0.0)

        # --- Human block (strictly gated on <= 1000 ms stream freshness, cached per MXTP02 frame) ---
        smpl_f = self._latest_smpl_frame if self._stream_fresh.get("mxtp02") else None
        if smpl_f is not None:
            h_key = (self._last_mxtp02_ts, floor_shift_y)
            if self._cached_human_block is not None and self._cached_human_block_key == h_key:
                human_block = self._cached_human_block
            else:
                lquats = np.asarray(smpl_f["local_quats_xyzw"], dtype=np.float32).reshape(-1)
                local_quats_flat = [round(x, 5) for x in lquats.tolist()]
                root_trans = _safe_vec3(smpl_f.get("root_trans"))
                joints_24_arr = np.asarray(smpl_f.get("joints_24", np.zeros((24, 3))), dtype=np.float32)
                joints_24 = [
                    [round(p[0], 4), round(p[1], 4), round(p[2], 4)]
                    for p in joints_24_arr[:24].tolist()
                ]
                hq = smpl_f.get("hand_quats_xyzw") or {}
                human_block = {
                    "present": True,
                    "root_trans": root_trans,
                    "local_quats_xyzw": local_quats_flat,
                    "joints_24": joints_24,
                    "hand_quats_xyzw": {
                        "left": _safe_quat_xyzw(hq.get("left")),
                        "right": _safe_quat_xyzw(hq.get("right")),
                    },
                }
                self._cached_human_block = human_block
                self._cached_human_block_key = h_key
        else:
            self._cached_human_block = None
            human_block = {
                "present": False,
                "root_trans": [0.0, 0.0, 0.0],
                "local_quats_xyzw": REST_QUATS_52_FLAT,
                "joints_24": [[0.0, 0.0, 0.0]] * 24,
                "hand_quats_xyzw": {
                    "left": list(IDENTITY_QUAT_XYZW),
                    "right": list(IDENTITY_QUAT_XYZW),
                },
            }

        # --- Verify block ---
        verify = dict(self._latest_verify_state)
        verify.setdefault("locked", False)
        verify.setdefault("hand", "right")
        verify.setdefault("pred_quat_xyzw", None)
        verify.setdefault("grasp_err_deg", None)
        verify.setdefault("gravity_err_mps2", None)
        verify.setdefault("human_static_rms", None)
        verify.setdefault("checks", [])
        verify.setdefault("all_pass", False)

        # --- Honest Live Object Position Source State Machine (direct attr read, no 60 Hz SVD/to_dict!) ---
        tb_l = self._latest_tb_live if self._stream_fresh.get("tb100") else None
        tb_present = tb_l is not None
        obj_init_confirmed = bool(
            _get_cal_attr(cal, ("obj_init_confirmed",), self._cal_extras.get("obj_init_confirmed", False))
        )
        raw_obj_init = _get_cal_attr(cal, ("obj_trans_init",), self._cal_extras.get("obj_trans_init"))
        obj_init_pos = _safe_vec3(raw_obj_init) if raw_obj_init is not None else None
        cal_mesh_path = _get_cal_attr(cal, ("mesh_path",), self._cal_extras.get("mesh_path"))
        cal_mesh_scale = _safe_float(
            _get_cal_attr(cal, ("mesh_scale",), self._cal_extras.get("mesh_scale", 1.0)),
            1.0,
        )
        rec_active = bool(recording.get("active", False))
        verify_locked = bool(verify.get("locked", False))
        verify_hand = str(verify.get("hand", "right") or "right")

        pos_source: str = "unknown"
        obj_pos: Optional[List[float]] = None
        anchor_pos: Optional[List[float]] = None
        anchor_quat: Optional[List[float]] = None

        if obj_init_confirmed and rec_active and obj_init_pos is not None:
            pos_source = "ghost_anchor"
            obj_pos = obj_init_pos
            anchor_pos = obj_init_pos
            anchor_quat = (
                list(self._anchor_quat_xyzw)
                if self._anchor_quat_xyzw is not None
                else None
            )
        elif verify_locked and smpl_f is not None:
            palm_idx = 23 if verify_hand == "right" else 22
            joints_arr = np.asarray(smpl_f["joints_24"], dtype=np.float64)
            pos_source = "rigid_grip"
            obj_pos = _safe_vec3(joints_arr[palm_idx])
            if obj_init_confirmed and obj_init_pos is not None:
                anchor_pos = obj_init_pos
                anchor_quat = (
                    list(self._anchor_quat_xyzw)
                    if self._anchor_quat_xyzw is not None
                    else None
                )
        elif obj_init_confirmed and obj_init_pos is not None:
            pos_source = "confirmed_init"
            obj_pos = obj_init_pos
            anchor_pos = obj_init_pos
            anchor_quat = (
                list(self._anchor_quat_xyzw)
                if self._anchor_quat_xyzw is not None
                else None
            )
        else:
            pos_source = "unknown"
            obj_pos = None
            anchor_pos = None
            anchor_quat = None

        if isinstance(tb_l, dict):
            quat_xyzw = _safe_quat_xyzw(tb_l.get("quat_wo_xyzw"))
            acc_world = _safe_vec3(
                tb_l.get("acc_world_obj")
                if tb_l.get("acc_world_obj") is not None
                else tb_l.get("acc_world_sensor")
            )
            omega_world = _safe_vec3(tb_l.get("omega_world"))
            gravity_g = round(_safe_float(tb_l.get("gravity_mag_g", 1.0), 1.0), 4)
        else:
            quat_xyzw = list(IDENTITY_QUAT_XYZW)
            acc_world = [0.0, 0.0, 0.0]
            omega_world = [0.0, 0.0, 0.0]
            gravity_g = 1.0

        object_block: Dict[str, Any] = {
            "present": bool(tb_present or obj_init_confirmed),
            "pos_source": pos_source,
            "pos": obj_pos,
            "quat_xyzw": quat_xyzw,
            "anchor_pos": anchor_pos,
            "anchor_quat_xyzw": anchor_quat,
            "acc_world": acc_world,
            "omega_world": omega_world,
            "gravity_g": gravity_g,
            "mesh_path": cal_mesh_path,
            "mesh_scale": cal_mesh_scale,
        }

        # --- 6-IMU + full 17-tracker live readout ---
        mxtp23_fresh = bool(self._stream_fresh.get("mxtp23"))
        xt_health = health.get("xsens_trackers") if isinstance(health, dict) else None
        raw_full17 = (
            xt_health.get("full17_present")
            if mxtp23_fresh and isinstance(xt_health, dict) and xt_health.get("connected", False)
            else None
        )
        if isinstance(raw_full17, (list, tuple)):
            full17_present = [bool(x) for x in raw_full17[:17]]
            while len(full17_present) < 17:
                full17_present.append(False)
        else:
            full17_present = [False] * 17

        imu6_l = self._latest_imu6_live if mxtp23_fresh else None
        if isinstance(imu6_l, dict):
            mask = [bool(x) for x in np.asarray(imu6_l.get("present_mask", [False] * 6)).reshape(-1)[:6]]
            while len(mask) < 6:
                mask.append(False)
            norms = [round(_safe_float(x, 0.0), 3) for x in np.asarray(imu6_l.get("acc_norms", [0.0] * 6)).reshape(-1)[:6]]
            while len(norms) < 6:
                norms.append(0.0)
            s_rms = imu6_l.get("static_rms")
            imu6_block: Dict[str, Any] = {
                "present_mask": mask,
                "acc_norms": norms,
                "static_rms": round(_safe_float(s_rms), 4) if s_rms is not None else None,
                "full17_present": full17_present,
            }
        else:
            imu6_block = {
                "present_mask": [False] * 6,
                "acc_norms": [0.0] * 6,
                "static_rms": None,
                "full17_present": [False] * 17,
            }

        # Feed live streaming IMUHOI++ inference asynchronously (~30 Hz, never blocks sensors)
        self._push_live_infer_tick_locked(human_block, force=force_live_infer_push)

        frame_out: Dict[str, Any] = {
            "type": "live_frame",
            "ts": time.time(),
            "health": health,
            "recording": recording,
            "cal_job": cal_job,
            "human": human_block,
            "object": object_block,
            "verify": verify,
            "imu6": imu6_block,
        }
        if self.live_infer.has_ever_started():
            frame_out["live_infer"] = self.live_infer.get_snapshot()
        return frame_out

    # --- Sessions enumeration ---

    def list_sessions(self) -> List[Dict[str, Any]]:
        if not self.captures_dir.is_dir():
            return []
        entries: List[Tuple[float, Dict[str, Any]]] = []
        for child in self.captures_dir.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            meta_path = child / "session_meta.json"
            raw_dir = child / "raw"
            exports_dir = child / "exports"
            if not (meta_path.is_file() or raw_dir.is_dir() or exports_dir.is_dir()):
                continue

            meta: Dict[str, Any] = {}
            if meta_path.is_file():
                try:
                    with open(meta_path, "r", encoding="utf-8") as fh:
                        loaded = json.load(fh)
                    if isinstance(loaded, dict):
                        meta = loaded
                except Exception:
                    pass

            cal_meta: Dict[str, Any] = {}
            cal_path = child / "calibration.json"
            if cal_path.is_file():
                try:
                    with open(cal_path, "r", encoding="utf-8") as fh:
                        loaded_cal = json.load(fh)
                    if isinstance(loaded_cal, dict):
                        cal_meta = loaded_cal
                except Exception:
                    pass

            # Index metadata per export file if recorded in session_meta.json
            export_meta_map: Dict[str, Dict[str, Any]] = {}
            raw_exports_meta = meta.get("exports")
            if isinstance(raw_exports_meta, list):
                for item in raw_exports_meta:
                    if isinstance(item, dict):
                        fname = item.get("filename") or (
                            Path(item["path"]).name if item.get("path") else None
                        )
                        if fname:
                            export_meta_map[str(fname)] = item
            elif isinstance(raw_exports_meta, dict):
                for fname, item in raw_exports_meta.items():
                    if isinstance(item, dict):
                        export_meta_map[str(fname)] = item

            infer_files: List[str] = []
            export_entries: List[Dict[str, Any]] = []
            if exports_dir.is_dir():
                pt_files = sorted(
                    [
                        p
                        for p in exports_dir.iterdir()
                        if p.is_file()
                        and not p.name.startswith(".")
                        and p.suffix == ".pt"
                    ],
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                infer_set: Set[str] = set()
                for p in pt_files:
                    if p.stem.endswith("_infer"):
                        infer_files.append(p.name)
                        infer_set.add(p.name)

                for p in pt_files:
                    if p.name in infer_set:
                        continue
                    expected_infer = f"{p.stem}_infer.pt"
                    has_infer = expected_infer in infer_set
                    em = export_meta_map.get(p.name, {})
                    try:
                        rel_p = p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
                    except ValueError:
                        rel_p = p.as_posix()
                    try:
                        ctime_iso = time.strftime(
                            "%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime)
                        )
                    except OSError:
                        ctime_iso = ""
                    num_frames = em.get("num_frames")
                    duration_s = em.get("duration_s")
                    if duration_s is None and num_frames is not None:
                        duration_s = round(float(num_frames) / float(TARGET_FPS), 2)
                    em_warnings = em.get("warnings")
                    inf_ready = bool(em.get("inference_ready", True))
                    inf_warn = (
                        em.get("inference_warning")
                        or em.get("inference_ready_reason")
                        or em.get("warning")
                        or (
                            str(em_warnings[-1])
                            if isinstance(em_warnings, list) and em_warnings and not inf_ready
                            else None
                        )
                    )
                    export_entries.append(
                        {
                            "filename": p.name,
                            "path": str(p),
                            "rel_path": rel_p,
                            "is_crop": bool("_crop_" in p.stem or em.get("is_crop", False)),
                            "num_frames": int(num_frames) if num_frames is not None else None,
                            "duration_s": _safe_float(duration_s) if duration_s is not None else None,
                            "infer_file": expected_infer if has_infer else None,
                            "has_infer": has_infer,
                            "inference_ready": inf_ready,
                            "inference_warning": inf_warn,
                            "created_at": str(em.get("created_at") or ctime_iso),
                            "human_imu_source": em.get("human_imu_source"),
                            "acc_filter_mode": em.get("acc_filter_mode"),
                        }
                    )

            try:
                mtime = child.stat().st_mtime
                default_created = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(mtime))
            except OSError:
                mtime = 0.0
                default_created = ""

            has_raw = raw_dir.is_dir() and any(raw_dir.glob("*.npz"))
            primary_frames = meta.get("num_frames")
            if primary_frames is None and export_entries:
                primary_frames = export_entries[0].get("num_frames")

            session_item: Dict[str, Any] = {
                "take_id": child.name,
                "seq_name": str(meta.get("seq_name") or child.name),
                "created_at": str(meta.get("created_at") or default_created),
                "duration_s": _safe_float(meta.get("duration_s", 0.0)),
                "num_frames": int(primary_frames) if primary_frames is not None else None,
                "mxtp02_frames": int(meta.get("mxtp02_frames", 0)),
                "mxtp23_frames": int(meta.get("mxtp23_frames", 0)),
                "tb100_frames": int(meta.get("tb100_frames", 0)),
                "has_raw": has_raw,
                "mesh_path": meta.get("mesh_path") or cal_meta.get("mesh_path"),
                "exports": export_entries,
                "infer_files": infer_files,
            }
            entries.append((mtime, session_item))

        entries.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in entries]


class StudioWebSocketServer:
    """Async websockets 13.1 server running in a dedicated daemon thread."""

    def __init__(
        self,
        state: StudioState,
        host: str = WS_HOST,
        port: int = WS_PORT,
        live_hz: float = 30.0,
        allow_remote: bool = False,
    ) -> None:
        self.state = state
        self.host = host
        self.port = int(port)
        self.live_hz = float(live_hz)
        self.allow_remote = bool(allow_remote)

        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_future: Optional[asyncio.Future] = None
        self._ready_event = threading.Event()
        self._startup_error: Optional[BaseException] = None

        self._live_clients: Set[Any] = set()
        self._ingest_clients: int = 0

    def start(self) -> None:
        self._ready_event.clear()
        self._startup_error = None
        self._thread = threading.Thread(
            target=self._run_loop, name="imuhoi-ws-server", daemon=True
        )
        self._thread.start()
        self._ready_event.wait(timeout=5.0)
        if self._startup_error is not None:
            logger.error("WebSocket server startup error: %s", self._startup_error)

    def stop(self) -> None:
        loop = self._loop
        stop_fut = self._stop_future
        if loop is not None and stop_fut is not None and not loop.is_closed():
            def _trigger() -> None:
                if not stop_fut.done():
                    stop_fut.set_result(True)
            try:
                loop.call_soon_threadsafe(_trigger)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._serve_forever())
        except Exception as exc:
            self._startup_error = exc
            self._ready_event.set()
            logger.exception("WebSocket loop exited unexpectedly")
        finally:
            try:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
            except Exception:
                pass
            loop.close()

    async def _process_ws_request(self, _path: str, request_headers: Any) -> Any:
        if self.allow_remote:
            return None
        origin = None
        if hasattr(request_headers, "get"):
            origin = request_headers.get("Origin") or request_headers.get("origin")
        if origin and not _is_loopback_origin(str(origin)):
            return (403, [("Content-Type", "text/plain")], b"Forbidden Origin\n")
        return None

    async def _serve_forever(self) -> None:
        self._stop_future = asyncio.get_event_loop().create_future()
        broadcast_task: Optional[asyncio.Task] = None
        try:
            async with websockets.serve(
                self._dispatch_ws,
                self.host,
                self.port,
                process_request=self._process_ws_request,
                ping_interval=20,
                ping_timeout=20,
                max_size=4 * 1024 * 1024,
            ):
                logger.info(
                    "WebSocket server listening on ws://%s:%d (/ws/live, /ws/ingest/tb100)",
                    self.host,
                    self.port,
                )
                broadcast_task = asyncio.create_task(self._broadcast_live_loop())
                self._ready_event.set()
                await self._stop_future
        except Exception as exc:
            self._startup_error = exc
            self._ready_event.set()
            raise
        finally:
            if broadcast_task is not None:
                broadcast_task.cancel()
                try:
                    await broadcast_task
                except asyncio.CancelledError:
                    pass
            # Close connected clients cleanly
            for ws in list(self._live_clients):
                try:
                    await ws.close()
                except Exception:
                    pass
            self._live_clients.clear()

    @staticmethod
    def _extract_ws_path(websocket: Any, path: Optional[str]) -> str:
        raw = path
        if raw is None:
            raw = getattr(websocket, "path", None)
        if raw is None:
            req = getattr(websocket, "request", None)
            raw = getattr(req, "path", "/") if req is not None else "/"
        clean = str(raw).split("?", 1)[0].rstrip("/")
        return clean or "/"

    async def _dispatch_ws(self, websocket: Any, path: Optional[str] = None) -> None:
        clean_path = self._extract_ws_path(websocket, path)
        if clean_path == "/ws/live":
            await self._handle_live_client(websocket)
        elif clean_path == "/ws/ingest/tb100":
            await self._handle_tb100_ingest(websocket)
        else:
            await websocket.close(code=1008, reason=f"Unknown WebSocket path: {clean_path}")

    async def _handle_live_client(self, websocket: Any) -> None:
        self._live_clients.add(websocket)
        try:
            # Push immediate snapshot on connect so UI hydrates without waiting a tick
            try:
                frame = self.state.step_live_state()
                await asyncio.wait_for(
                    websocket.send(json.dumps(frame, separators=(",", ":"))),
                    timeout=0.5,
                )
            except Exception:
                pass

            async for raw_msg in websocket:
                if isinstance(raw_msg, str):
                    try:
                        msg = json.loads(raw_msg)
                        if isinstance(msg, dict) and msg.get("type") == "ping":
                            await websocket.send(
                                json.dumps(
                                    {
                                        "type": "pong",
                                        "t0_ms": msg.get("t0_ms"),
                                        "server_ts_s": time.time(),
                                    }
                                )
                            )
                    except Exception:
                        pass
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self._live_clients.discard(websocket)

    async def _handle_tb100_ingest(self, websocket: Any) -> None:
        self._ingest_clients += 1
        last_offset_s: Optional[float] = None
        last_rtt_ms: Optional[float] = None
        self.state.hub.set_web_serial_status(connected=True)
        try:
            async for raw_msg in websocket:
                recv_ts_s = time.time()
                if isinstance(raw_msg, bytes):
                    self.state.hub.ingest_web_serial_chunk(
                        raw_bytes=raw_msg,
                        browser_perf_ms=recv_ts_s * 1000.0,
                        server_recv_ts_s=recv_ts_s,
                        clock_offset_s=last_offset_s or 0.0,
                    )
                    continue

                try:
                    msg = json.loads(raw_msg)
                except Exception:
                    continue
                if not isinstance(msg, dict):
                    continue

                mtype = msg.get("type")
                if mtype == "ping":
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "pong",
                                "t0_ms": msg.get("t0_ms"),
                                "server_ts_s": recv_ts_s,
                            }
                        )
                    )
                    if msg.get("rtt_ms") is not None:
                        last_rtt_ms = _safe_float(msg.get("rtt_ms"))
                    self.state.hub.set_web_serial_status(
                        connected=True,
                        rtt_ms=last_rtt_ms,
                        clock_offset_s=last_offset_s,
                    )
                elif mtype == "chunk":
                    data_b64 = msg.get("data_b64")
                    if not isinstance(data_b64, str) or not data_b64:
                        continue
                    try:
                        raw_bytes = base64.b64decode(data_b64)
                    except Exception:
                        continue
                    browser_perf_ms = _safe_float(
                        msg.get("browser_perf_ms"), recv_ts_s * 1000.0
                    )
                    clock_offset_s = _safe_float(
                        msg.get("clock_offset_s"),
                        last_offset_s if last_offset_s is not None else 0.0,
                    )
                    last_offset_s = clock_offset_s
                    if msg.get("rtt_ms") is not None:
                        last_rtt_ms = _safe_float(msg.get("rtt_ms"))
                    self.state.hub.set_web_serial_status(
                        connected=True,
                        rtt_ms=last_rtt_ms,
                        clock_offset_s=last_offset_s,
                    )
                    self.state.hub.ingest_web_serial_chunk(
                        raw_bytes=raw_bytes,
                        browser_perf_ms=browser_perf_ms,
                        server_recv_ts_s=recv_ts_s,
                        clock_offset_s=clock_offset_s,
                    )
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self._ingest_clients = max(0, self._ingest_clients - 1)
            if self._ingest_clients == 0:
                self.state.hub.set_web_serial_status(connected=False)

    async def _send_with_timeout(self, websocket: Any, payload: str) -> None:
        try:
            await asyncio.wait_for(websocket.send(payload), timeout=0.25)
        except Exception:
            self._live_clients.discard(websocket)
            try:
                await asyncio.wait_for(
                    websocket.close(code=1011, reason="Live stream send timeout"),
                    timeout=0.5,
                )
            except Exception:
                pass

    async def _broadcast_live_loop(self) -> None:
        period = 1.0 / max(1.0, self.live_hz)
        while True:
            t0 = time.monotonic()
            try:
                frame = self.state.step_live_state()
                if self._live_clients:
                    payload = json.dumps(frame, separators=(",", ":"))
                    clients = list(self._live_clients)
                    await asyncio.gather(
                        *[self._send_with_timeout(ws, payload) for ws in clients],
                        return_exceptions=True,
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Live broadcast tick error", exc_info=True)
            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(0.002, period - elapsed))


def _json_error(message: str, status_code: int = 400, **extra: Any) -> Tuple[Response, int]:
    body: Dict[str, Any] = {"ok": False, "error": str(message)}
    if extra:
        body.update(_to_jsonable(extra))
    return jsonify(body), status_code


def _read_json_body() -> Dict[str, Any]:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def create_app(
    state: StudioState,
    allow_remote: bool = False,
    on_shutdown: Optional[Callable[[], None]] = None,
) -> Flask:
    """Create and configure the Flask 3.0.3 REST + SPA frontend application."""
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024  # 256 MB mesh uploads
    shutdown_lock = threading.Lock()
    shutdown_scheduled = {"flag": False}

    @app.before_request
    def _validate_origin() -> Any:
        if allow_remote:
            return None
        if request.path.startswith("/api/"):
            origin = request.headers.get("Origin")
            if origin and not _is_loopback_origin(origin):
                return _json_error(f"Origin not allowed: {origin}", 403)
        return None

    @app.after_request
    def _add_cors_headers(resp: Response) -> Response:
        origin = request.headers.get("Origin")
        if allow_remote:
            resp.headers["Access-Control-Allow-Origin"] = origin or "*"
        elif origin and _is_loopback_origin(origin):
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Vary"] = "Origin"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
        return resp

    @app.route("/api/<path:_subpath>", methods=["OPTIONS"])
    def _api_preflight(_subpath: str) -> Tuple[str, int]:
        return "", 204

    # ---------------- Core Status & SMPL-H Template ----------------

    @app.route("/api/status", methods=["GET"])
    def api_status() -> Response:
        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    "wsl_eth0_ip": get_wsl_eth0_ip(),
                    "http_port": state.http_port,
                    "ws_port": state.ws_port,
                    "udp_port": state.udp_port,
                    "relay_port": state.relay_port,
                    "health": state.hub.get_health(),
                    "recording": state.get_recording_status(),
                    "calibration": state.get_calibration_dict(),
                    "inference": state.inference_mgr.is_available(),
                    "smplh_error": state._smplh_error,
                }
            )
        )

    @app.route("/api/smplh_template", methods=["GET"])
    def api_smplh_template() -> Any:
        try:
            return jsonify(state.get_smplh_template_json())
        except Exception as exc:
            return _json_error(f"SMPL-H template unavailable: {exc}", 500)

    # ---------------- Meshes & Mounting Profiles ----------------

    @app.route("/api/meshes", methods=["GET"])
    def api_meshes() -> Response:
        meshes = discover_object_meshes()
        return jsonify(_to_jsonable({"ok": True, "meshes": meshes}))

    @app.route("/api/meshes/file", methods=["GET"])
    def api_meshes_file() -> Any:
        raw_path = (request.args.get("path") or "").strip()
        if not raw_path:
            return _json_error("Missing required 'path' query parameter.", 400)

        candidate_ref = raw_path
        for entry in discover_object_meshes():
            if raw_path in (
                entry.get("id"),
                entry.get("path"),
                entry.get("abs_path"),
                entry.get("name"),
            ):
                candidate_ref = str(entry.get("abs_path") or entry.get("path") or raw_path)
                break

        # Always route every mesh read through resolve_mesh_file() / root-confined validator (#13)
        resolved = _resolve_allowed_mesh_path(candidate_ref, state.uploaded_meshes_dir)
        if (
            resolved is None
            or not resolved.is_file()
            or resolved.suffix.lower() not in UPLOADED_MESH_EXTS
        ):
            return _json_error(f"Mesh file not found or not permitted: {raw_path}", 404)

        return send_file(str(resolved))

    @app.route("/api/meshes/upload", methods=["POST"])
    def api_meshes_upload() -> Any:
        if "file" not in request.files:
            return _json_error("Missing multipart 'file' upload.", 400)
        up = request.files["file"]
        if not up or not up.filename:
            return _json_error("Empty filename in upload.", 400)

        safe_name = secure_filename(up.filename)
        if not safe_name:
            safe_name = f"mesh_{uuid.uuid4().hex[:8]}.obj"
        ext = Path(safe_name).suffix.lower()
        if ext not in UPLOADED_MESH_EXTS:
            return _json_error(
                f"Unsupported mesh extension '{ext}'. Allowed: {', '.join(UPLOADED_MESH_EXTS)}",
                400,
            )

        state.uploaded_meshes_dir.mkdir(parents=True, exist_ok=True)
        dest = state.uploaded_meshes_dir / safe_name
        if dest.exists():
            dest = state.uploaded_meshes_dir / f"{dest.stem}_{uuid.uuid4().hex[:6]}{ext}"
        up.save(str(dest))

        try:
            rel_id = dest.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            rel_id = dest.as_posix()

        mesh_info = {
            "id": rel_id,
            "name": dest.stem,
            "category": "uploaded",
            "path": rel_id,
            "abs_path": str(dest.resolve()),
            "ext": ext,
            "size_bytes": int(dest.stat().st_size),
        }
        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    "mesh": mesh_info,
                    "path": rel_id,
                    "name": dest.stem,
                }
            )
        )

    @app.route("/api/profiles", methods=["GET"])
    def api_profiles_list() -> Response:
        profiles = state.profile_store.list_profiles()
        return jsonify(_to_jsonable({"ok": True, "profiles": profiles}))

    @app.route("/api/profiles", methods=["POST"])
    def api_profiles_save() -> Any:
        body = _read_json_body()
        if not body:
            return _json_error("Expected JSON profile payload.", 400)
        try:
            data = dict(body)
            if data.get("mesh_path"):
                if _resolve_allowed_mesh_path(data["mesh_path"], state.uploaded_meshes_dir) is None:
                    return _json_error(
                        f"Disallowed or missing mesh_path: {data['mesh_path']!r}", 400
                    )
            if not data.get("profile_id"):
                slug = _sanitize_seq_name(str(data.get("name") or "object"))[:24]
                data["profile_id"] = f"{slug}_{uuid.uuid4().hex[:6]}"
            if not data.get("name"):
                data["name"] = str(data["profile_id"])
            if "euler_deg" in data and "R_sensor_from_obj" not in data:
                eul = _safe_vec3(data["euler_deg"])
                data["R_sensor_from_obj"] = (
                    Rotation.from_euler("xyz", eul, degrees=True).as_matrix().tolist()
                )
            profile = ObjectMountingProfile.from_dict(data)
            saved = state.profile_store.save_profile(profile)
            out_profile = saved if saved is not None else profile
            return jsonify(_to_jsonable({"ok": True, "profile": out_profile}))
        except Exception as exc:
            logger.exception("Failed to save object mounting profile")
            return _json_error(f"Failed to save profile: {exc}", 400)

    @app.route("/api/profiles/<profile_id>", methods=["DELETE"])
    def api_profiles_delete(profile_id: str) -> Any:
        try:
            deleted = state.profile_store.delete_profile(profile_id)
            if deleted is False:
                return _json_error(f"Profile not found: {profile_id}", 404)
            return jsonify({"ok": True, "deleted": profile_id})
        except Exception as exc:
            return _json_error(f"Failed to delete profile: {exc}", 400)

    # ---------------- Calibration Endpoints ----------------

    @app.route("/api/calibration", methods=["GET"])
    def api_calibration_get() -> Response:
        return jsonify({"ok": True, "calibration": state.get_calibration_dict()})

    @app.route("/api/calibration/reset", methods=["POST"])
    def api_calibration_reset() -> Response:
        cal_dict = state.reset_calibration()
        return jsonify({"ok": True, "calibration": cal_dict})

    @app.route("/api/calibration/human", methods=["POST"])
    def api_calibration_human() -> Any:
        body = _read_json_body()
        duration_s = _safe_float(body.get("duration_s", 2.0), 2.0)
        mode = str(body.get("mode", "auto") or "auto")
        known_heading_rad = _safe_float(body.get("known_heading_rad", 0.0), 0.0)
        cal_gen = state.get_cal_gen()
        try:
            win = state.collect_sensor_window(
                kind="human",
                duration_s=duration_s,
                message="Hold calm straight-arm N/T-pose...",
            )
        except RuntimeError as exc:
            return _json_error(str(exc), 409)

        mxtp23 = win["mxtp23"]
        mxtp02 = win["mxtp02"]
        if not mxtp23:
            return _json_error(
                "No Xsens MXTP23 tracker frames received during calibration window. "
                "Enable 'Motion Tracker Kinematics' in Xsens MVN or activate Simulator Mode.",
                400,
            )
        try:
            res = calibrate_human_6imu(
                mxtp23,
                mxtp02_frames=mxtp02 if mxtp02 else None,
                mode=mode,
                known_heading_rad=known_heading_rad,
            )
        except Exception as exc:
            logger.exception("Human 6-IMU calibration failed")
            return _json_error(f"Human 6-IMU calibration failed: {exc}", 400)

        with state._state_lock:
            if state._cal_gen != cal_gen:
                return _json_error(
                    "Calibration was reset or source changed during capture; discarded stale human calibration.",
                    409,
                )
            cal = state.calibration
            if "R_S_from_B" in res and res["R_S_from_B"] is not None:
                _set_cal_attr(
                    cal,
                    ("R_S_from_B", "human_R_S_from_B"),
                    np.asarray(res["R_S_from_B"], dtype=np.float64),
                )
            if "floor_shift_y" in res and res["floor_shift_y"] is not None:
                _set_cal_attr(cal, ("floor_shift_y",), _safe_float(res["floor_shift_y"]))
            _set_cal_attr(cal, ("human_calibrated",), True)
            _set_cal_attr(
                cal, ("human_mode", "human_cal_mode"), str(res.get("mode_used", mode))
            )
            if "errors_deg" in res:
                _set_cal_attr(cal, ("human_errors_deg",), _to_jsonable(res["errors_deg"]))
                state._cal_extras["human_errors_deg"] = _to_jsonable(res["errors_deg"])
            state._cal_extras["human_mode"] = str(res.get("mode_used", mode))
            state._cal_extras["human_calibrated"] = True
            state._invalidate_downstream_locked(
                clear_dock=True, clear_init=True, clear_grasp=True
            )

        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    "result": res,
                    "calibration": state.get_calibration_dict(),
                }
            )
        )

    @app.route("/api/calibration/world_gyro", methods=["POST"])
    def api_calibration_world_gyro() -> Any:
        body = _read_json_body()
        duration_s = _safe_float(body.get("duration_s", 4.0), 4.0)
        hand = str(body.get("hand", "auto") or "auto")
        tb_world_conv = str(
            body.get(
                "tb_world_conv",
                _get_cal_attr(state.calibration, ("tb_world_conv",), "Rx-90"),
            )
            or "Rx-90"
        )
        cal_gen = state.get_cal_gen()
        try:
            win = state.collect_sensor_window(
                kind="world_gyro",
                duration_s=duration_s,
                message="Hold object rigidly and rotate in 3D figure-8 with short pauses...",
            )
        except RuntimeError as exc:
            return _json_error(str(exc), 409)

        if not win["tb100"]:
            return _json_error(
                "No TB100 frames received during gyro calibration window. "
                "Connect TB100 (Relay / Web Serial) or enable Simulator Mode.",
                400,
            )
        if not win["mxtp23"] and not win["mxtp02"]:
            return _json_error(
                "No Xsens frames received during gyro calibration window.", 400
            )
        try:
            res = calibrate_world_gyro_yaw(
                win["mxtp23"],
                win["mxtp02"],
                win["tb100"],
                hand=hand,
                tb_world_conv=tb_world_conv,
            )
        except Exception as exc:
            logger.exception("World gyro-yaw calibration failed")
            return _json_error(f"World gyro-yaw calibration failed: {exc}", 400)

        with state._state_lock:
            if state._cal_gen != cal_gen:
                return _json_error(
                    "Calibration was reset or source changed during capture; discarded stale world gyro calibration.",
                    409,
                )
            cal = state.calibration
            yaw_rad = res.get("world_yaw_rad")
            if yaw_rad is None:
                yaw_rad = res.get("psi_rad", res.get("yaw_rad"))
            if yaw_rad is not None:
                _set_cal_attr(cal, ("world_yaw_rad", "psi_rad"), _safe_float(yaw_rad))
                state._cal_extras["world_yaw_rad"] = _safe_float(yaw_rad)
                state._cal_extras["world_yaw_deg"] = round(
                    math.degrees(_safe_float(yaw_rad)), 2
                )
            if res.get("R_smpl_from_tb_world") is not None:
                _set_cal_attr(
                    cal,
                    ("R_smpl_from_tb_world",),
                    np.asarray(res["R_smpl_from_tb_world"], dtype=np.float64),
                )
            dt_s = res.get("sync_dt_tb_to_xsens_s")
            if dt_s is None:
                dt_s = res.get("dt_s", res.get("sync_dt"))
            if dt_s is not None:
                _set_cal_attr(
                    cal,
                    ("sync_dt", "sync_dt_tb_to_xsens_s", "sync_dt_s"),
                    _safe_float(dt_s),
                )
                state._cal_extras["sync_dt_tb_to_xsens_s"] = _safe_float(dt_s)
                state._cal_extras["sync_dt_ms"] = round(_safe_float(dt_s) * 1000.0, 2)

            if res.get("gyro_bias_tb") is not None:
                gb = np.asarray(_safe_vec3(res["gyro_bias_tb"]), dtype=np.float64)
                _set_cal_attr(cal, ("gyro_bias_tb",), gb)
                state._cal_extras["gyro_bias_tb"] = gb.tolist()

            corr = res.get("gyro_corr_mean", res.get("corr_mean", res.get("gyro_corr")))
            if corr is not None:
                _set_cal_attr(
                    cal, ("gyro_corr", "gyro_corr_mean"), _safe_float(corr)
                )
                state._cal_extras["gyro_corr"] = round(_safe_float(corr), 4)
                state._cal_extras["gyro_corr_mean"] = round(_safe_float(corr), 4)

            tilt = res.get("wahba_tilt_deg", res.get("residual_tilt_deg"))
            if tilt is not None:
                _set_cal_attr(
                    cal, ("wahba_tilt_deg", "residual_tilt_deg"), _safe_float(tilt)
                )
                state._cal_extras["wahba_tilt_deg"] = round(_safe_float(tilt), 3)
                state._cal_extras["residual_tilt_deg"] = round(_safe_float(tilt), 3)

            _set_cal_attr(cal, ("world_calibrated",), True)
            _set_cal_attr(cal, ("world_method",), "gyro_yaw")
            state._cal_extras["world_calibrated"] = True
            state._cal_extras["world_method"] = "gyro_yaw"
            state._invalidate_downstream_locked(
                clear_dock=False, clear_init=True, clear_grasp=True
            )

        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    "result": res,
                    "calibration": state.get_calibration_dict(),
                }
            )
        )

    @app.route("/api/calibration/world_static", methods=["POST"])
    def api_calibration_world_static() -> Any:
        body = _read_json_body()
        desired_facing = str(body.get("desired_facing", "pelvis") or "pelvis")
        duration_s = _safe_float(body.get("duration_s", 0.8), 0.8)
        tb_world_conv = str(
            body.get(
                "tb_world_conv",
                _get_cal_attr(state.calibration, ("tb_world_conv",), "Rx-90"),
            )
            or "Rx-90"
        )
        cal_gen = state.get_cal_gen()
        try:
            win = state.collect_sensor_window(
                kind="world_static",
                duration_s=duration_s,
                message="Hold object facing forward for static world alignment...",
            )
        except RuntimeError as exc:
            return _json_error(str(exc), 409)

        latest = state.hub.get_latest()
        cur_health = state.hub.get_health() or {}
        mxtp02_frame = win["mxtp02"][-1] if win["mxtp02"] else latest.get("mxtp02")
        tb_frames = win["tb100"]
        if not tb_frames and latest.get("tb100") is not None:
            if _frame_age_ms(latest.get("tb100"), cur_health.get("tb100")) <= STREAM_FRESHNESS_MS:
                tb_frames = [latest["tb100"]]
        if not tb_frames:
            return _json_error("No TB100 frames available for static heading alignment.", 400)
        if desired_facing == "pelvis" and (
            mxtp02_frame is None
            or (
                not win["mxtp02"]
                and _frame_age_ms(mxtp02_frame, cur_health.get("xsens_pose")) > STREAM_FRESHNESS_MS
            )
        ):
            return _json_error(
                "No fresh Xsens MXTP02 pose available for pelvis-facing alignment.", 400
            )

        r_so = _get_cal_attr(
            state.calibration, ("R_sensor_from_obj",), np.eye(3, dtype=np.float64)
        )
        try:
            res = calibrate_world_static_heading(
                mxtp02_frame,
                tb_frames,
                np.asarray(r_so, dtype=np.float64),
                desired_facing=desired_facing,
                tb_world_conv=tb_world_conv,
            )
        except Exception as exc:
            logger.exception("Static world heading calibration failed")
            return _json_error(f"Static world heading calibration failed: {exc}", 400)

        with state._state_lock:
            if state._cal_gen != cal_gen:
                return _json_error(
                    "Calibration was reset or source changed during capture; discarded stale static world calibration.",
                    409,
                )
            cal = state.calibration
            yaw_rad = res.get("world_yaw_rad", res.get("psi_rad", res.get("yaw_rad")))
            if yaw_rad is not None:
                _set_cal_attr(cal, ("world_yaw_rad", "psi_rad"), _safe_float(yaw_rad))
                state._cal_extras["world_yaw_rad"] = _safe_float(yaw_rad)
                state._cal_extras["world_yaw_deg"] = round(
                    math.degrees(_safe_float(yaw_rad)), 2
                )
            if res.get("R_smpl_from_tb_world") is not None:
                _set_cal_attr(
                    cal,
                    ("R_smpl_from_tb_world",),
                    np.asarray(res["R_smpl_from_tb_world"], dtype=np.float64),
                )
            _set_cal_attr(cal, ("world_calibrated",), True)
            _set_cal_attr(cal, ("world_method",), "static_facing")
            state._cal_extras["world_calibrated"] = True
            state._cal_extras["world_method"] = "static_facing"
            state._invalidate_downstream_locked(
                clear_dock=False, clear_init=True, clear_grasp=True
            )

        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    "result": res,
                    "calibration": state.get_calibration_dict(),
                }
            )
        )

    @app.route("/api/calibration/object_2pose", methods=["POST"])
    def api_calibration_object_2pose() -> Any:
        body = _read_json_body()
        step = str(body.get("step", "") or "").lower()
        duration_s = _safe_float(body.get("duration_s", 1.5), 1.5)
        axis1 = str(body.get("axis1", state._two_pose_cache.get("axis1", "+Y")) or "+Y")
        axis2 = str(body.get("axis2", state._two_pose_cache.get("axis2", "-Z")) or "-Z")

        if step in ("pose1", "pose2"):
            axis_label = axis1 if step == "pose1" else axis2
            cal_gen = state.get_cal_gen()
            try:
                win = state.collect_sensor_window(
                    kind=f"object_2pose_{step}",
                    duration_s=duration_s,
                    message=f"Keep object still in {step.upper()} ({axis_label} up)...",
                )
            except RuntimeError as exc:
                return _json_error(str(exc), 409)
            if not win["tb100"]:
                return _json_error(
                    f"No TB100 frames captured during 2-pose {step}.", 400
                )
            with state._state_lock:
                if state._cal_gen != cal_gen:
                    return _json_error(
                        "Calibration was reset or source changed during capture; discarded stale 2-pose capture.",
                        409,
                    )
                state._two_pose_cache[step] = win["tb100"]
                if step == "pose1":
                    state._two_pose_cache["axis1"] = axis1
                else:
                    state._two_pose_cache["axis2"] = axis2
                accs = np.asarray(
                    [f["acc_g"] for f in win["tb100"]], dtype=np.float64
                )
                mean_g = float(np.linalg.norm(accs.mean(axis=0)))
            return jsonify(
                _to_jsonable(
                    {
                        "ok": True,
                        "step": step,
                        "frames": len(win["tb100"]),
                        "axis": axis_label,
                        "mean_gravity_g": round(mean_g, 4),
                        "ready_to_solve": bool(
                            state._two_pose_cache["pose1"]
                            and state._two_pose_cache["pose2"]
                        ),
                    }
                )
            )

        if step == "solve":
            with state._state_lock:
                cal_gen = state._cal_gen
                p1 = state._two_pose_cache.get("pose1")
                p2 = state._two_pose_cache.get("pose2")
                a1 = str(body.get("axis1") or state._two_pose_cache.get("axis1") or "+Y")
                a2 = str(body.get("axis2") or state._two_pose_cache.get("axis2") or "-Z")
            if not p1 or not p2:
                return _json_error(
                    "Capture both Pose 1 and Pose 2 before solving 2-pose gravity extrinsic.",
                    400,
                )
            try:
                res = calibrate_object_2pose_gravity(
                    p1, p2, pose1_axis=a1, pose2_axis=a2
                )
            except Exception as exc:
                logger.exception("2-pose gravity extrinsic solve failed")
                return _json_error(f"2-pose gravity solve failed: {exc}", 400)

            with state._state_lock:
                if state._cal_gen != cal_gen:
                    return _json_error(
                        "Calibration was reset or source changed during solve; discarded stale result.",
                        409,
                    )
                cal = state.calibration
                r_so = res.get("R_sensor_from_obj")
                if r_so is not None:
                    r_mat = _project_so3(r_so)
                    _set_cal_attr(cal, ("R_sensor_from_obj",), r_mat)
                    state._cal_extras["euler_deg"] = _rotmat_to_euler_deg(r_mat)
                _set_cal_attr(cal, ("obj_extrinsic_calibrated",), True)
                state._cal_extras["obj_extrinsic_calibrated"] = True
                state._invalidate_downstream_locked(
                    clear_dock=False, clear_init=True, clear_grasp=True
                )

            return jsonify(
                _to_jsonable(
                    {
                        "ok": True,
                        "step": "solve",
                        "result": res,
                        "calibration": state.get_calibration_dict(),
                    }
                )
            )

        return _json_error(
            f"Invalid 'step'={step!r}; expected 'pose1', 'pose2', or 'solve'.", 400
        )

    @app.route("/api/calibration/object_level", methods=["POST"])
    def api_calibration_object_level() -> Any:
        body = _read_json_body()
        duration_s = _safe_float(body.get("duration_s", 1.5), 1.5)
        cal_gen = state.get_cal_gen()
        try:
            win = state.collect_sensor_window(
                kind="object_level",
                duration_s=duration_s,
                message="Rest object level on table/floor...",
            )
        except RuntimeError as exc:
            return _json_error(str(exc), 409)

        if not win["tb100"]:
            return _json_error(
                "No TB100 frames received while leveling object.", 400
            )
        cal = state.calibration
        yaw_rad = _safe_float(_get_cal_attr(cal, ("world_yaw_rad", "psi_rad"), 0.0), 0.0)
        tb_world_conv = str(_get_cal_attr(cal, ("tb_world_conv",), "Rx-90") or "Rx-90")
        try:
            res = calibrate_object_level_on_table(
                win["tb100"],
                world_yaw_rad=yaw_rad,
                tb_world_conv=tb_world_conv,
            )
        except Exception as exc:
            logger.exception("Level-on-table calibration failed")
            return _json_error(f"Level-on-table calibration failed: {exc}", 400)

        with state._state_lock:
            if state._cal_gen != cal_gen:
                return _json_error(
                    "Calibration was reset or source changed during capture; discarded stale level calibration.",
                    409,
                )
            r_so = res.get("R_sensor_from_obj")
            if r_so is not None:
                r_mat = _project_so3(r_so)
                _set_cal_attr(cal, ("R_sensor_from_obj",), r_mat)
                state._cal_extras["euler_deg"] = _rotmat_to_euler_deg(r_mat)
            _set_cal_attr(cal, ("obj_extrinsic_calibrated",), True)
            state._cal_extras["obj_extrinsic_calibrated"] = True
            state._invalidate_downstream_locked(
                clear_dock=False, clear_init=True, clear_grasp=True
            )

        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    "result": res,
                    "calibration": state.get_calibration_dict(),
                }
            )
        )

    @app.route("/api/calibration/object_extrinsic", methods=["POST"])
    def api_calibration_object_extrinsic() -> Any:
        body = _read_json_body()
        # Validate explicit mesh_path before mutating calibration state (#13)
        if "mesh_path" in body and body["mesh_path"]:
            if (
                _resolve_allowed_mesh_path(body["mesh_path"], state.uploaded_meshes_dir)
                is None
            ):
                return _json_error(
                    f"Disallowed or missing mesh_path: {body['mesh_path']!r}", 400
                )

        with state._state_lock:
            cal = state.calibration
            geometry_or_ori_changed = False
            # If profile_id provided, load profile defaults first
            profile_id = body.get("profile_id")
            if profile_id is not None:
                _set_cal_attr(cal, ("profile_id",), profile_id)
                state._cal_extras["profile_id"] = profile_id
                if isinstance(profile_id, str) and profile_id.strip():
                    prof = state.profile_store.get_profile(profile_id.strip())
                    if prof is not None:
                        pdict = prof.to_dict() if hasattr(prof, "to_dict") else dict(prof)
                        if "mesh_path" not in body and pdict.get("mesh_path"):
                            if (
                                _resolve_allowed_mesh_path(
                                    pdict["mesh_path"], state.uploaded_meshes_dir
                                )
                                is not None
                            ):
                                _set_cal_attr(cal, ("mesh_path",), pdict["mesh_path"])
                                state._cal_extras["mesh_path"] = pdict["mesh_path"]
                        elif "mesh_path" not in body and pdict.get("mesh_path") is not None:
                            _set_cal_attr(cal, ("mesh_path",), None)
                            state._cal_extras["mesh_path"] = None
                        if "mesh_scale" not in body and pdict.get("mesh_scale") is not None:
                            _set_cal_attr(cal, ("mesh_scale",), _safe_float(pdict["mesh_scale"], 1.0))
                        if (
                            "R_sensor_from_obj" not in body
                            and "euler_deg" not in body
                            and pdict.get("R_sensor_from_obj") is not None
                        ):
                            r_mat = _project_so3(pdict["R_sensor_from_obj"])
                            _set_cal_attr(cal, ("R_sensor_from_obj",), r_mat)
                            state._cal_extras["euler_deg"] = _rotmat_to_euler_deg(r_mat)
                        if "lever_arm_sensor_m" not in body and pdict.get("lever_arm_sensor_m") is not None:
                            _set_cal_attr(
                                cal,
                                ("lever_arm_sensor_m",),
                                np.asarray(pdict["lever_arm_sensor_m"], dtype=np.float64),
                            )
                        if (
                            "default_touch_offset_obj_m" not in body
                            and pdict.get("default_touch_offset_obj_m") is not None
                        ):
                            _set_cal_attr(
                                cal,
                                ("default_touch_offset_obj_m",),
                                np.asarray(pdict["default_touch_offset_obj_m"], dtype=np.float64),
                            )
                        _set_cal_attr(cal, ("obj_extrinsic_calibrated",), True)
                        state._cal_extras["obj_extrinsic_calibrated"] = True
                        geometry_or_ori_changed = True

            if "mesh_path" in body:
                mp = body["mesh_path"]
                _set_cal_attr(cal, ("mesh_path",), mp if mp else None)
                state._cal_extras["mesh_path"] = mp if mp else None
                geometry_or_ori_changed = True

            if "mesh_scale" in body and body["mesh_scale"] is not None:
                sc = max(1e-4, _safe_float(body["mesh_scale"], 1.0))
                _set_cal_attr(cal, ("mesh_scale",), sc)
                state._cal_extras["mesh_scale"] = sc
                geometry_or_ori_changed = True

            if "R_sensor_from_obj" in body and body["R_sensor_from_obj"] is not None:
                try:
                    r_mat = _project_so3(body["R_sensor_from_obj"])
                except Exception as exc:
                    return _json_error(f"Invalid R_sensor_from_obj: {exc}", 400)
                _set_cal_attr(cal, ("R_sensor_from_obj",), r_mat)
                state._cal_extras["euler_deg"] = _rotmat_to_euler_deg(r_mat)
                _set_cal_attr(cal, ("obj_extrinsic_calibrated",), True)
                state._cal_extras["obj_extrinsic_calibrated"] = True
                geometry_or_ori_changed = True
            elif "euler_deg" in body and body["euler_deg"] is not None:
                eul = _safe_vec3(body["euler_deg"])
                r_mat = Rotation.from_euler("xyz", eul, degrees=True).as_matrix()
                _set_cal_attr(cal, ("R_sensor_from_obj",), r_mat)
                state._cal_extras["euler_deg"] = eul
                _set_cal_attr(cal, ("obj_extrinsic_calibrated",), True)
                state._cal_extras["obj_extrinsic_calibrated"] = True
                geometry_or_ori_changed = True

            if "lever_arm_sensor_m" in body and body["lever_arm_sensor_m"] is not None:
                la = np.asarray(_safe_vec3(body["lever_arm_sensor_m"]), dtype=np.float64)
                _set_cal_attr(cal, ("lever_arm_sensor_m",), la)
                state._cal_extras["lever_arm_sensor_m"] = la.tolist()

            if (
                "default_touch_offset_obj_m" in body
                and body["default_touch_offset_obj_m"] is not None
            ):
                to = np.asarray(
                    _safe_vec3(body["default_touch_offset_obj_m"]), dtype=np.float64
                )
                _set_cal_attr(cal, ("default_touch_offset_obj_m",), to)
                state._cal_extras["default_touch_offset_obj_m"] = to.tolist()

            if geometry_or_ori_changed:
                state._invalidate_downstream_locked(
                    clear_dock=False, clear_init=True, clear_grasp=True
                )
            else:
                state._verify_approved = False
                _set_cal_attr(cal, ("verify_approved", "approved"), False)

        return jsonify({"ok": True, "calibration": state.get_calibration_dict()})

    @app.route("/api/calibration/dock_probe", methods=["POST"])
    def api_calibration_dock_probe() -> Any:
        body = _read_json_body()
        anchor_joint = str(body.get("anchor_joint", "right_palm") or "right_palm")
        hand_offset_m = tuple(_safe_vec3(body.get("hand_offset_m", (0.0, 0.0, 0.0))))

        state.step_live_state()
        if not state._stream_fresh.get("mxtp02") or state._latest_smpl_frame is None:
            return _json_error(
                "No fresh Xsens human pose (<= 1000 ms) available to probe dock position.",
                400,
            )
        smpl_frame = state._latest_smpl_frame
        try:
            res = probe_dock_position(
                smpl_frame,
                anchor_joint=anchor_joint,
                hand_offset_m=hand_offset_m,
            )
        except Exception as exc:
            logger.exception("Dock probe failed")
            return _json_error(f"Dock probe failed: {exc}", 400)

        dock_pos = res.get("dock_pos", res.get("dock_position", res.get("position")))
        with state._state_lock:
            if dock_pos is not None:
                dp_arr = np.asarray(_safe_vec3(dock_pos), dtype=np.float64)
                _set_cal_attr(state.calibration, ("dock_pos", "dock_position"), dp_arr)
                state._cal_extras["dock_pos"] = dp_arr.tolist()
                state._cal_extras["dock_position"] = dp_arr.tolist()

        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    "result": res,
                    "calibration": state.get_calibration_dict(),
                }
            )
        )

    @app.route("/api/calibration/object_init", methods=["POST"])
    def api_calibration_object_init() -> Any:
        body = _read_json_body()
        mode = str(body.get("mode", "palm_touch") or "palm_touch")

        state.step_live_state()
        latest = state.hub.get_latest()
        smpl_frame = state._latest_smpl_frame if state._stream_fresh.get("mxtp02") else None
        tb_frame = latest.get("tb100") if state._stream_fresh.get("tb100") else None

        if tb_frame is None:
            return _json_error(
                "No fresh TB100 frame (<= 1000 ms) available to confirm object initial pose.",
                400,
            )
        if mode in ("palm_touch", "bimanual_clamp") and smpl_frame is None:
            return _json_error(
                f"Mode '{mode}' requires a fresh live Xsens human pose (<= 1000 ms).", 400
            )

        # Validate active mesh_path strictly before snap_plane_y triggers trimesh.load (#13)
        active_mesh = _get_cal_attr(state.calibration, ("mesh_path",), None)
        if body.get("snap_plane_y") is not None and active_mesh:
            if _resolve_allowed_mesh_path(active_mesh, state.uploaded_meshes_dir) is None:
                return _json_error(
                    f"Disallowed or missing mesh_path on calibration: {active_mesh!r}",
                    400,
                )

        params: Dict[str, Any] = {
            "anchor_joint": body.get("anchor_joint", "right_palm"),
            "hand_offset_m": _safe_vec3(body.get("hand_offset_m", (0.0, 0.0, 0.0))),
            "obj_offset_m": _safe_vec3(body.get("obj_offset_m", (0.0, 0.0, 0.0))),
            "snap_plane_y": body.get("snap_plane_y"),
            "manual_pos": body.get("manual_pos"),
            "contact_init": body.get("contact_init"),
        }
        try:
            res = compute_object_init_pose(
                mode, smpl_frame, tb_frame, state.calibration, params
            )
        except Exception as exc:
            logger.exception("Object init pose computation failed")
            return _json_error(f"Object init failed: {exc}", 400)

        with state._state_lock:
            cal = state.calibration
            pos = res.get("obj_trans_init", res.get("pos", res.get("position")))
            if pos is not None:
                p_arr = np.asarray(_safe_vec3(pos), dtype=np.float64)
                _set_cal_attr(cal, ("obj_trans_init",), p_arr)
                state._cal_extras["obj_trans_init"] = p_arr.tolist()

            c_init = res.get("contact_init", body.get("contact_init"))
            if c_init is not None:
                c_arr = np.asarray(_safe_vec3(c_init), dtype=np.float64)
                _set_cal_attr(cal, ("contact_init",), c_arr)
                state._cal_extras["contact_init"] = c_arr.tolist()

            _set_cal_attr(cal, ("obj_init_confirmed",), True)
            _set_cal_attr(cal, ("obj_init_mode",), mode)
            state._cal_extras["obj_init_confirmed"] = True
            state._cal_extras["obj_init_mode"] = mode
            # Release any temporary rigid-grasp preview lock so the newly confirmed
            # anchor renders immediately as confirmed_init (preserve verify_approved).
            state.verify_gate.reset()
            state._latest_verify_state["locked"] = False
            state._latest_verify_state["pred_quat_xyzw"] = None

            # Capture anchor orientation at confirmation for ghost anchor rendering
            if res.get("obj_quat_xyzw") is not None:
                state._anchor_quat_xyzw = _safe_quat_xyzw(res.get("obj_quat_xyzw"))
            elif isinstance(state._latest_tb_live, dict):
                state._anchor_quat_xyzw = _safe_quat_xyzw(
                    state._latest_tb_live.get("quat_wo_xyzw")
                )
            else:
                state._anchor_quat_xyzw = list(IDENTITY_QUAT_XYZW)

        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    "result": res,
                    "calibration": state.get_calibration_dict(),
                }
            )
        )

    # ---------------- Verification Gate Endpoints ----------------

    @app.route("/api/verify/lock_grasp", methods=["POST"])
    def api_verify_lock_grasp() -> Any:
        body = _read_json_body()
        hand = str(body.get("hand", "right") or "right").lower()
        if hand not in ("right", "left"):
            return _json_error("hand must be 'right' or 'left'.", 400)

        state.step_live_state()
        if not state._stream_fresh.get("mxtp02") or state._latest_smpl_frame is None:
            return _json_error(
                "No fresh live Xsens human pose (<= 1000 ms) available to lock grasp.", 400
            )
        if not state._stream_fresh.get("tb100") or not isinstance(state._latest_tb_live, dict):
            return _json_error(
                "No fresh live TB100 orientation (<= 1000 ms) available to lock grasp.", 400
            )

        try:
            with state._state_lock:
                r_wh, r_wo = state._get_time_aligned_hand_and_obj_rot_locked(hand)
                if r_wh is None or r_wo is None:
                    return _json_error(
                        f"Time-aligned hand/object rotations unavailable for '{hand}'.", 400
                    )
                res = state.verify_gate.lock_grasp_reference(r_wh, r_wo, hand=hand)
        except Exception as exc:
            return _json_error(f"Failed to lock grasp reference: {exc}", 400)

        return jsonify(_to_jsonable({"ok": True, "hand": hand, "result": res}))

    @app.route("/api/verify/reset_grasp", methods=["POST"])
    def api_verify_reset_grasp() -> Response:
        with state._state_lock:
            state.verify_gate.reset()
        return jsonify({"ok": True})

    @app.route("/api/verify/approve", methods=["POST"])
    def api_verify_approve() -> Response:
        body = _read_json_body()
        approved = bool(body.get("approved", True))
        with state._state_lock:
            if approved:
                last_err = (state._latest_verify_state or {}).get("grasp_err_deg")
                if last_err is not None:
                    state._cal_extras["verify_grasp_err_deg"] = round(
                        _safe_float(last_err), 3
                    )
                state.verify_gate.reset()
                state._latest_verify_state["locked"] = False
                state._latest_verify_state["pred_quat_xyzw"] = None
            state._verify_approved = approved
            _set_cal_attr(state.calibration, ("verify_approved", "approved"), approved)
        return jsonify(
            {
                "ok": True,
                "approved": approved,
                "calibration": state.get_calibration_dict(),
            }
        )

    # ---------------- Sensor Control Endpoints ----------------

    @app.route("/api/sensors/mock", methods=["POST"])
    def api_sensors_mock() -> Any:
        body = _read_json_body()
        results: Dict[str, Any] = {}
        try:
            if "enabled" in body:
                enabled = bool(body["enabled"])
                cur_health = state.hub.get_health() or {}
                cur_mock = cur_health.get("mock") or {}
                already_enabled = bool(cur_mock.get("enabled", False))
                cur_scenario = str(cur_mock.get("scenario") or "studio_demo")
                req_scenario = (
                    str(body["scenario"])
                    if "scenario" in body and body.get("scenario")
                    else cur_scenario
                )
                # Strictly confine mock replay source_dir inside captures_dir (#1 P0)
                try:
                    source_dir = _resolve_mock_source_dir(
                        state.captures_dir, body.get("source_dir")
                    )
                except ValueError as exc:
                    return _json_error(str(exc), 400)

                need_reconfigure = (
                    (enabled != already_enabled)
                    or (enabled and req_scenario != cur_scenario)
                    or (enabled and source_dir is not None)
                )
                if need_reconfigure:
                    # Reject source switching during active recording or calibration (#11)
                    rec_st = state.get_recording_status()
                    if rec_st.get("active") or rec_st.get("pending_save") or state.get_cal_job().get("active"):
                        return _json_error(
                            "Cannot switch simulator/hardware source while recording or calibrating.",
                            409,
                        )
                    m_res = state.hub.set_mock_mode(
                        enabled, scenario=req_scenario, source_dir=source_dir
                    )
                    if isinstance(m_res, dict) and m_res.get("ok") is False:
                        return _json_error(
                            str(m_res.get("error") or "Failed to configure mock mode"),
                            400,
                            mock=m_res,
                            health=state.hub.get_health(),
                        )
                    state.invalidate_on_source_switch()
                    results["mock"] = m_res
                else:
                    results["mock"] = {
                        "ok": True,
                        "enabled": already_enabled,
                        "scenario": cur_scenario,
                        "unchanged": True,
                    }
            if body.get("action"):
                act_res = state.hub.trigger_mock_action(str(body["action"]))
                if isinstance(act_res, dict) and act_res.get("ok") is False:
                    return _json_error(
                        str(act_res.get("error") or f"Invalid mock action: {body['action']}"),
                        400,
                        action=act_res,
                        health=state.hub.get_health(),
                    )
                results["action"] = act_res
        except Exception as exc:
            logger.exception("Mock sensor control failed")
            return _json_error(f"Mock control failed: {exc}", 400)

        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    **results,
                    "health": state.hub.get_health(),
                }
            )
        )

    @app.route("/api/sensors/serial", methods=["POST"])
    def api_sensors_serial() -> Any:
        body = _read_json_body()
        action = str(body.get("action", "") or "").lower()
        if action not in ("connect", "disconnect"):
            return _json_error(
                f"Invalid serial action {action!r}; expected 'connect' or 'disconnect'.",
                400,
            )

        rec_st = state.get_recording_status()
        if rec_st.get("active") or rec_st.get("pending_save") or state.get_cal_job().get("active"):
            return _json_error(
                "Cannot change direct serial connection while recording or calibrating.",
                409,
            )

        try:
            if action == "connect":
                port = str(body.get("port") or "").strip()
                if not port:
                    return _json_error("Missing serial 'port' (e.g. /dev/ttyUSB0).", 400)
                baud = int(body.get("baud") or 115200)
                res = state.hub.connect_direct_serial(port, baud=baud)
            else:
                res = state.hub.disconnect_direct_serial()
        except Exception as exc:
            return _json_error(f"Serial control failed: {exc}", 400)

        if isinstance(res, dict) and res.get("ok") is False:
            return _json_error(
                str(res.get("error") or f"Serial {action} failed"),
                400,
                result=res,
                health=state.hub.get_health(),
            )

        state.invalidate_on_source_switch()
        return jsonify(
            _to_jsonable({"ok": True, "result": res, "health": state.hub.get_health()})
        )

    # ---------------- Recording & Auto-Export Endpoints ----------------

    @app.route("/api/record/start", methods=["POST"])
    def api_record_start() -> Any:
        body = _read_json_body()
        seq_name = _sanitize_seq_name(body.get("seq_name"))
        human_imu_source = str(body.get("human_imu_source", "real") or "real")
        acc_filter_mode = str(body.get("acc_filter_mode", "imuhoi_7_5hz") or "imuhoi_7_5hz")
        apply_lever_arm = bool(body.get("apply_lever_arm", False))
        enable_live_infer = bool(body.get("enable_live_infer", False))

        cal_dict = state.get_calibration_dict()
        profile_dict: Optional[Dict[str, Any]] = None
        pid = cal_dict.get("profile_id")
        if isinstance(pid, str) and pid.strip():
            prof = state.profile_store.get_profile(pid.strip())
            if prof is not None:
                profile_dict = _to_jsonable(prof)

        meta_dict = {
            "seq_name": seq_name,
            "human_imu_source": human_imu_source,
            "acc_filter_mode": acc_filter_mode,
            "apply_lever_arm": apply_lever_arm,
            "mesh_path": cal_dict.get("mesh_path"),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        with state._rec_lock:
            rec_st = state.get_recording_status()
            if state._recording_active or rec_st.get("active"):
                return _json_error("A recording take is already active.", 409)
            if rec_st.get("pending_save"):
                return _json_error(
                    "Previous recording has a pending unsaved take; retry /api/record/stop first.",
                    409,
                )
            try:
                start_res = state.recorder.start_take(
                    seq_name, cal_dict, profile_dict or {}, meta_dict
                )
                state._recording_active = True
                state._record_export_opts = {
                    "seq_name": seq_name,
                    "human_imu_source": human_imu_source,
                    "acc_filter_mode": acc_filter_mode,
                    "apply_lever_arm": apply_lever_arm,
                    "mesh_path": cal_dict.get("mesh_path"),
                }
            except Exception as exc:
                state._recording_active = False
                logger.exception("Failed to start recording")
                return _json_error(f"Failed to start recording: {exc}", 500)

        live_infer_snap: Optional[Dict[str, Any]] = None
        live_infer_warning: Optional[str] = None
        if enable_live_infer:
            try:
                avail = state.inference_mgr.is_available()
                if not avail.get("available", False):
                    live_infer_warning = (
                        f"IMUHOI++ model unavailable: {avail.get('missing') or avail.get('error')}"
                    )
                else:
                    # Capture exact t=0 live SMPL-H & sensor frame of this newly started take
                    t0_live_frame = state.step_live_state()
                    with state._state_lock:
                        if not state._stream_fresh.get("mxtp02") or state._latest_smpl_frame is None:
                            live_infer_warning = (
                                "No fresh Xsens pose (MXTP02) at t=0; skipped live inference for this take."
                            )
                        else:
                            eff_src = human_imu_source if human_imu_source in ("real", "synth") else "real"
                            if eff_src == "real":
                                imu6_l = (
                                    state._latest_imu6_live
                                    if state._stream_fresh.get("mxtp23")
                                    else None
                                )
                                if not isinstance(imu6_l, dict) or not bool(
                                    np.all(imu6_l.get("present_mask", False))
                                ):
                                    eff_src = "synth"
                                    live_infer_warning = (
                                        "Incomplete MXTP23 6-IMU at t=0; fell back to synthetic 6-IMU for live inference."
                                    )
                            cal = state.calibration
                            has_obj_anchor = bool(
                                _get_cal_attr(cal, ("obj_init_confirmed",), False)
                            ) and (_get_cal_attr(cal, ("obj_trans_init",), None) is not None)
                            has_fresh_tb = bool(
                                state._stream_fresh.get("tb100")
                                and state._latest_tb_live is not None
                            )
                            use_object = bool(has_obj_anchor and has_fresh_tb)
                            if not use_object and live_infer_warning is None:
                                live_infer_warning = (
                                    "Object anchor or TB100 unavailable at t=0; running human-only live inference."
                                )
                            init_spec = state._build_live_infer_init_spec_locked(
                                use_object=use_object,
                                force_zero_contact=False,
                            )
                            state._live_infer_standalone = False
                            state._synth_pos_hist.clear()
                            state._last_live_infer_push_mono = 0.0
                            live_infer_snap = state.live_infer.start(
                                init_spec=init_spec,
                                human_imu_source=eff_src,
                                use_object=use_object,
                            )
                            # Seed exact t=0 frame immediately when GPU weights are already warm
                            if live_infer_snap.get("status") == "warming_up":
                                state._push_live_infer_tick_locked(
                                    t0_live_frame["human"], force=True
                                )
            except Exception as exc:
                logger.exception("Failed to start live inference on record/start (recording continues)")
                live_infer_warning = f"Live inference startup skipped: {exc}"
        else:
            with state._state_lock:
                state._live_infer_standalone = False
                if state.live_infer.is_active():
                    state._synth_pos_hist.clear()
                    state._last_live_infer_push_mono = 0.0
                    state.live_infer.stop(keep_armed=True)

        if live_infer_snap is None:
            live_infer_snap = state.live_infer.get_snapshot()

        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    "take": start_res,
                    "recording": state.get_recording_status(),
                    "live_infer": live_infer_snap,
                    "live_infer_warning": live_infer_warning,
                }
            )
        )

    @app.route("/api/record/stop", methods=["POST"])
    def api_record_stop() -> Any:
        # Keep STOP retryable when recorder.pending_save is True, and run disk IO outside _rec_lock (#2, #26)
        with state._rec_lock:
            rec_st = state.get_recording_status()
            can_stop = (
                state._recording_active
                or bool(rec_st.get("active", False))
                or bool(rec_st.get("pending_save", False))
            )
            if not can_stop:
                return _json_error("No active recording or pending save to stop.", 400)
            state._recording_active = False
            export_opts = dict(state._record_export_opts)

        # Immediately stop recording-coupled live inference (returns to 'armed' standby if loaded)
        with state._state_lock:
            state._live_infer_standalone = False
            state._synth_pos_hist.clear()
            state._last_live_infer_push_mono = 0.0
            if state.live_infer.is_active():
                state.live_infer.stop(keep_armed=True)
            live_infer_after_stop = state.live_infer.get_snapshot()

        try:
            stop_res = state.recorder.stop_take()
        except Exception as exc:
            logger.exception("Failed to finalize recording take (retryable via STOP)")
            return _json_error(
                f"Failed to save recording (retry Stop): {exc}",
                500,
                recording=state.get_recording_status(),
            )

        take_dir = stop_res.get("take_dir") if isinstance(stop_res, dict) else None
        if not take_dir and isinstance(stop_res, dict) and stop_res.get("take_id"):
            take_dir = str(state.captures_dir / str(stop_res["take_id"]))

        export_res: Optional[Dict[str, Any]] = None
        export_error: Optional[str] = None
        if take_dir:
            try:
                export_res = export_take_to_imuhoi(
                    take_dir=str(take_dir),
                    model_path=str(state.smplh_path),
                    human_imu_source=str(export_opts.get("human_imu_source", "real")),
                    acc_filter_mode=str(export_opts.get("acc_filter_mode", "imuhoi_7_5hz")),
                    apply_lever_arm=bool(export_opts.get("apply_lever_arm", False)),
                    obj_mesh_path=export_opts.get("mesh_path"),
                    seq_name=export_opts.get("seq_name"),
                )
            except Exception as exc:
                export_error = str(exc)
                logger.exception("Auto-export to IMUHOI .pt failed after stop")

        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    "take": stop_res,
                    "export": export_res,
                    "export_error": export_error,
                    "recording": state.get_recording_status(),
                    "live_infer": live_infer_after_stop,
                }
            )
        )

    # ---------------- Sessions, Playback, Cropping, Re-Export & Inference ----------------

    @app.route("/api/sessions", methods=["GET"])
    def api_sessions_list() -> Response:
        sessions = state.list_sessions()
        return jsonify(_to_jsonable({"ok": True, "sessions": sessions}))

    @app.route("/api/sessions/<take_id>", methods=["DELETE"])
    def api_session_delete(take_id: str) -> Any:
        try:
            take_dir = _resolve_take_dir(state.captures_dir, take_id)
        except ValueError as exc:
            return _json_error(str(exc), 400)
        except FileNotFoundError as exc:
            return _json_error(str(exc), 404)

        with state._rec_lock:
            rec_st = state.get_recording_status()
            active_take_id = rec_st.get("take_id")
            if (
                state._recording_active
                or rec_st.get("active")
                or rec_st.get("pending_save")
            ) and (active_take_id is None or active_take_id == take_id):
                return _json_error(
                    f"Cannot delete take '{take_id}' while recording or pending save is active.",
                    409,
                )

        if state.inference_mgr.has_active_job_for(take_id):
            return _json_error(
                f"Cannot delete take '{take_id}' while an inference job is active for it.",
                409,
            )

        try:
            with META_LOCK:
                if not take_dir.is_dir():
                    return _json_error(f"Take not found: {take_id}", 404)
                shutil.rmtree(str(take_dir))
        except Exception as exc:
            logger.exception("Failed to delete take %s", take_id)
            return _json_error(f"Failed to delete take '{take_id}': {exc}", 500)

        return jsonify(_to_jsonable({"ok": True, "deleted_take_id": take_id}))

    @app.route("/api/sessions/<take_id>/exports/<filename>", methods=["DELETE"])
    def api_session_export_delete(take_id: str, filename: str) -> Any:
        try:
            take_dir = _resolve_take_dir(state.captures_dir, take_id)
            pt_path = _resolve_export_pt(take_dir, filename)
        except ValueError as exc:
            return _json_error(str(exc), 400)
        except FileNotFoundError as exc:
            return _json_error(str(exc), 404)

        with state._rec_lock:
            rec_st = state.get_recording_status()
            active_take_id = rec_st.get("take_id")
            if (
                state._recording_active
                or rec_st.get("active")
                or rec_st.get("pending_save")
            ) and (active_take_id is None or active_take_id == take_id):
                return _json_error(
                    f"Cannot delete export from active take '{take_id}'.",
                    409,
                )

        if state.inference_mgr.has_active_job_for(take_id, pt_path.name):
            return _json_error(
                f"Cannot delete '{pt_path.name}' while an inference job is active for it.",
                409,
            )

        deleted_infer: Optional[str] = None
        try:
            with META_LOCK:
                if not pt_path.is_file():
                    return _json_error(f"Export file not found: {filename}", 404)
                pt_path.unlink()

                if not pt_path.stem.endswith("_infer"):
                    cand_infer = pt_path.with_name(f"{pt_path.stem}_infer.pt")
                    if cand_infer.is_file():
                        cand_infer.unlink()
                        deleted_infer = cand_infer.name

                # Strip deleted entries from session_meta.json atomically
                meta_path = take_dir / "session_meta.json"
                if meta_path.is_file():
                    try:
                        with open(meta_path, "r", encoding="utf-8") as fh:
                            meta = json.load(fh)
                    except Exception:
                        meta = None
                    if isinstance(meta, dict):
                        removed = {pt_path.name}
                        if deleted_infer:
                            removed.add(deleted_infer)
                        raw_exports = meta.get("exports")
                        if isinstance(raw_exports, list):
                            new_exports = []
                            for item in raw_exports:
                                if isinstance(item, str):
                                    if item not in removed:
                                        new_exports.append(item)
                                elif isinstance(item, dict):
                                    fname = item.get("filename") or (
                                        Path(item["path"]).name if item.get("path") else None
                                    )
                                    if fname not in removed:
                                        new_exports.append(item)
                                else:
                                    new_exports.append(item)
                            meta["exports"] = new_exports
                        elif isinstance(raw_exports, dict):
                            for rem in removed:
                                raw_exports.pop(rem, None)
                            meta["exports"] = raw_exports
                        if isinstance(meta.get("infer_files"), list):
                            meta["infer_files"] = [
                                f for f in meta["infer_files"] if f not in removed
                            ]
                        atomic_json(meta_path, meta)
        except Exception as exc:
            logger.exception("Failed to delete export %s/%s", take_id, filename)
            return _json_error(f"Failed to delete export '{filename}': {exc}", 500)

        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    "deleted_file": pt_path.name,
                    "deleted_infer": deleted_infer,
                }
            )
        )

    @app.route("/api/sessions/<take_id>/playback", methods=["GET"])
    def api_session_playback(take_id: str) -> Any:
        try:
            take_dir = _resolve_take_dir(state.captures_dir, take_id)
        except ValueError as exc:
            return _json_error(str(exc), 400)
        except FileNotFoundError as exc:
            return _json_error(str(exc), 404)

        pt_arg = (request.args.get("pt") or "").strip() or None
        infer_arg = (request.args.get("infer") or "").strip() or None

        # Auto-discover matching *_infer.pt (ignoring hidden/dot files, #30)
        resolved_pt = pt_arg
        if resolved_pt is None:
            exports_dir = take_dir / "exports"
            if exports_dir.is_dir():
                cands = sorted(
                    [
                        p.name
                        for p in exports_dir.glob("*.pt")
                        if not p.name.startswith(".") and not p.stem.endswith("_infer")
                    ]
                )
                if cands:
                    resolved_pt = cands[0]

        resolved_infer = infer_arg
        if resolved_infer == "none":
            resolved_infer = None
        elif resolved_infer is None and resolved_pt is not None:
            auto_inf = take_dir / "exports" / f"{Path(resolved_pt).stem}_infer.pt"
            if auto_inf.is_file():
                resolved_infer = auto_inf.name

        try:
            bundle = load_playback_bundle(
                str(take_dir), pt_file=resolved_pt, infer_file=resolved_infer
            )
        except Exception as exc:
            logger.exception("Failed to load playback bundle for %s", take_id)
            return _json_error(f"Failed to load playback bundle: {exc}", 400)

        out = _to_jsonable(bundle)
        if isinstance(out, dict):
            out.setdefault("take_id", take_id)
            out.setdefault("pt_file", resolved_pt)
            out.setdefault("infer_file", resolved_infer)
            b_meta = out.get("meta") if isinstance(out.get("meta"), dict) else {}
            inf_ready = bool(
                out.get("inference_ready", b_meta.get("inference_ready", True))
            )
            out["inference_ready"] = inf_ready
            if "inference_warning" not in out or out["inference_warning"] is None:
                b_warns = b_meta.get("warnings")
                out["inference_warning"] = (
                    b_meta.get("inference_warning")
                    or (
                        str(b_warns[-1])
                        if isinstance(b_warns, list) and b_warns and not inf_ready
                        else None
                    )
                )
        return jsonify(out)

    @app.route("/api/sessions/<take_id>/crop_check", methods=["GET"])
    def api_session_crop_check(take_id: str) -> Any:
        pt_name = (request.args.get("pt") or "").strip()
        start_raw = request.args.get("start", "0")
        try:
            take_dir = _resolve_take_dir(state.captures_dir, take_id)
            pt_path = _resolve_export_pt(take_dir, pt_name)
            start_frame = max(0, int(start_raw))
        except ValueError as exc:
            return _json_error(str(exc), 400)
        except FileNotFoundError as exc:
            return _json_error(str(exc), 404)

        try:
            res = inspect_crop_start(str(pt_path), start_frame)
            return jsonify(_to_jsonable(res))
        except Exception as exc:
            return _json_error(f"crop_check failed: {exc}", 400)

    @app.route("/api/sessions/<take_id>/crop", methods=["POST"])
    def api_session_crop(take_id: str) -> Any:
        body = _read_json_body()
        source_pt = str(body.get("source_pt") or "").strip()
        try:
            take_dir = _resolve_take_dir(state.captures_dir, take_id)
            source_pt_path = _resolve_export_pt(take_dir, source_pt)
            start_frame = int(body.get("start_frame", 0))
            end_frame = int(body.get("end_frame", 0))
        except (ValueError, TypeError) as exc:
            return _json_error(str(exc), 400)
        except FileNotFoundError as exc:
            return _json_error(str(exc), 404)

        reanchor_mode = str(body.get("reanchor_mode", "auto") or "auto")
        obj_override = body.get("obj_trans_init_override")
        contact_override = body.get("contact_init_override")

        try:
            res = crop_exported_take(
                str(take_dir),
                str(source_pt_path),
                start_frame,
                end_frame,
                reanchor_mode=reanchor_mode,
                obj_trans_init_override=obj_override,
                contact_init_override=contact_override,
            )
        except Exception as exc:
            logger.exception("Cropping take %s failed", take_id)
            return _json_error(f"Crop failed: {exc}", 400)

        return jsonify(_to_jsonable({"ok": True, "crop": res}))

    @app.route("/api/sessions/<take_id>/export", methods=["POST"])
    def api_session_reexport(take_id: str) -> Any:
        body = _read_json_body()
        try:
            take_dir = _resolve_take_dir(state.captures_dir, take_id)
        except ValueError as exc:
            return _json_error(str(exc), 400)
        except FileNotFoundError as exc:
            return _json_error(str(exc), 404)

        human_imu_source = str(body.get("human_imu_source", "real") or "real")
        acc_filter_mode = str(body.get("acc_filter_mode", "imuhoi_7_5hz") or "imuhoi_7_5hz")
        apply_lever_arm = bool(body.get("apply_lever_arm", False))
        enable_live_infer = bool(body.get("enable_live_infer", False))
        obj_mesh_path = body.get("obj_mesh_path")
        seq_name = body.get("seq_name")

        try:
            res = export_take_to_imuhoi(
                take_dir=str(take_dir),
                model_path=str(state.smplh_path),
                human_imu_source=human_imu_source,
                acc_filter_mode=acc_filter_mode,
                apply_lever_arm=apply_lever_arm,
                obj_mesh_path=obj_mesh_path,
                seq_name=seq_name,
            )
        except Exception as exc:
            logger.exception("Re-export take %s failed", take_id)
            return _json_error(f"Re-export failed: {exc}", 400)

        return jsonify(_to_jsonable({"ok": True, "export": res}))

    @app.route("/api/sessions/<take_id>/infer", methods=["POST"])
    def api_session_infer(take_id: str) -> Any:
        body = _read_json_body()
        try:
            take_dir = _resolve_take_dir(state.captures_dir, take_id)
        except ValueError as exc:
            return _json_error(str(exc), 400)
        except FileNotFoundError as exc:
            return _json_error(str(exc), 404)

        pt_file = str(body.get("pt_file") or "").strip()
        if not pt_file:
            exports_dir = take_dir / "exports"
            cands = (
                sorted(
                    [
                        p.name
                        for p in exports_dir.glob("*.pt")
                        if not p.name.startswith(".") and not p.stem.endswith("_infer")
                    ]
                )
                if exports_dir.is_dir()
                else []
            )
            if not cands:
                return _json_error(
                    f"No exported .pt file found in take '{take_id}'.", 404
                )
            pt_file = cands[0]

        try:
            pt_path = _resolve_export_pt(take_dir, pt_file)
            job = state.inference_mgr.start_job(str(take_dir), pt_path.name)
        except FileNotFoundError as exc:
            return _json_error(str(exc), 404)
        except ValueError as exc:
            return _json_error(str(exc), 400)
        except RuntimeError as exc:
            return _json_error(str(exc), 429)
        except Exception as exc:
            logger.exception("Failed to launch IMU-HOI++ inference job")
            return _json_error(f"Failed to start inference: {exc}", 500)

        return jsonify(_to_jsonable({"ok": True, **job}))

    @app.route("/api/jobs/<job_id>", methods=["GET"])
    def api_job_status(job_id: str) -> Any:
        job = state.inference_mgr.get_job(job_id)
        if job is None:
            return _json_error(f"Unknown job_id: {job_id}", 404)
        return jsonify(_to_jsonable(job))

    # ---------------- Real-Time Streaming IMUHOI++ Inference ----------------

    @app.route("/api/live_infer/preload", methods=["POST"])
    def api_live_infer_preload() -> Any:
        avail = state.inference_mgr.is_available()
        if not avail.get("available", False):
            return _json_error(
                f"IMUHOI++ model is unavailable: {avail.get('missing') or avail.get('error')}",
                400,
                inference=avail,
            )
        snap = state.live_infer.preload()
        return jsonify(_to_jsonable({"ok": True, "live_infer": snap}))

    @app.route("/api/live_infer/start", methods=["POST"])
    def api_live_infer_start() -> Any:
        body = _read_json_body()
        allow_standalone = bool(body.get("allow_standalone", False))
        if not state._recording_active and not allow_standalone:
            return _json_error(
                "实时推理仅在录制期间运行，请开启录制时实时推理开关后点击开始录制",
                400,
            )
        human_imu_source = str(body.get("human_imu_source", "real") or "real").strip()
        if human_imu_source not in ("real", "synth"):
            return _json_error(
                f"Invalid human_imu_source: {human_imu_source!r} (expected 'real' or 'synth').",
                400,
            )
        use_object = (
            bool(body["use_object"])
            if "use_object" in body and body["use_object"] is not None
            else True
        )

        avail = state.inference_mgr.is_available()
        if not avail.get("available", False):
            return _json_error(
                f"IMUHOI++ model is unavailable: {avail.get('missing') or avail.get('error')}",
                400,
                inference=avail,
            )

        # Refresh live retargeter & sensor freshness caches before validating preconditions
        state.step_live_state()

        with state._state_lock:
            if not state._stream_fresh.get("mxtp02") or state._latest_smpl_frame is None:
                return _json_error(
                    "Fresh Xsens human pose (MXTP02) is required to start live inference.",
                    400,
                )
            if human_imu_source == "real":
                imu6_l = (
                    state._latest_imu6_live
                    if state._stream_fresh.get("mxtp23")
                    else None
                )
                if not isinstance(imu6_l, dict) or not bool(
                    np.all(imu6_l.get("present_mask", False))
                ):
                    return _json_error(
                        "All 6 fresh Xsens MXTP23 trackers are required for human_imu_source='real' (or switch to 'synth').",
                        400,
                    )
            if use_object:
                cal = state.calibration
                if (
                    not bool(_get_cal_attr(cal, ("obj_init_confirmed",), False))
                    or _get_cal_attr(cal, ("obj_trans_init",), None) is None
                ):
                    return _json_error(
                        "Confirmed object initial position (Stage 4.1 obj_trans_init) is required when use_object=True.",
                        400,
                    )
                if not state._stream_fresh.get("tb100") or state._latest_tb_live is None:
                    return _json_error(
                        "Fresh TB100 object IMU stream is required when use_object=True.",
                        400,
                    )

            try:
                init_spec = state._build_live_infer_init_spec_locked(
                    use_object=use_object,
                    force_zero_contact=False,
                )
            except Exception as exc:
                return _json_error(str(exc), 400)

            state._live_infer_standalone = bool(
                allow_standalone and not state._recording_active
            )
            state._synth_pos_hist.clear()
            state._last_live_infer_push_mono = 0.0
            snap = state.live_infer.start(
                init_spec=init_spec,
                human_imu_source=human_imu_source,
                use_object=use_object,
            )

        return jsonify(_to_jsonable({"ok": True, "live_infer": snap}))

    @app.route("/api/live_infer/stop", methods=["POST"])
    def api_live_infer_stop() -> Any:
        body = _read_json_body()
        keep_armed = bool(body.get("keep_armed", False))
        with state._state_lock:
            state._live_infer_standalone = False
            state._synth_pos_hist.clear()
            state._last_live_infer_push_mono = 0.0
            snap = state.live_infer.stop(keep_armed=keep_armed)
        return jsonify(_to_jsonable({"ok": True, "live_infer": snap}))

    @app.route("/api/live_infer/reset", methods=["POST"])
    def api_live_infer_reset() -> Any:
        state.step_live_state()
        with state._state_lock:
            if not state.live_infer.is_active():
                return _json_error("Live inference is not active.", 400)
            cfg = state.live_infer.get_config()
            use_object = bool(cfg.get("use_object", True))
            if not state._stream_fresh.get("mxtp02") or state._latest_smpl_frame is None:
                return _json_error(
                    "Fresh Xsens human pose (MXTP02) is required to reset live inference.",
                    400,
                )
            try:
                init_spec = state._build_live_infer_init_spec_locked(
                    use_object=use_object,
                    force_zero_contact=True,
                )
            except Exception as exc:
                return _json_error(str(exc), 400)

            state._synth_pos_hist.clear()
            state._last_live_infer_push_mono = 0.0
            try:
                snap = state.live_infer.reset(init_spec)
            except Exception as exc:
                return _json_error(str(exc), 400)

        return jsonify(_to_jsonable({"ok": True, "live_infer": snap}))

    @app.route("/api/live_infer/status", methods=["GET"])
    def api_live_infer_status() -> Any:
        return jsonify(
            _to_jsonable({"ok": True, "live_infer": state.live_infer.get_snapshot()})
        )

    # ---------------- Graceful Server & Relay Shutdown ----------------

    @app.route("/api/server/shutdown", methods=["POST"])
    def api_server_shutdown() -> Any:
        body = _read_json_body()
        force = bool(body.get("force", False))
        rec_st = state.get_recording_status()
        if (
            bool(rec_st.get("active", False))
            or bool(rec_st.get("pending_save", False))
            or state._recording_active
        ) and not force:
            return _json_error(
                "当前正在录制或等待落盘保存，请先停止录制后再关闭后端（或确认强制关闭）",
                409,
                recording=rec_st,
            )

        with shutdown_lock:
            already = shutdown_scheduled["flag"]
            shutdown_scheduled["flag"] = True

        if not already:
            def _do_shutdown() -> None:
                time.sleep(0.25)
                try:
                    state.live_infer.stop(keep_armed=False)
                except Exception:
                    logger.debug("live_infer.stop error during shutdown", exc_info=True)
                try:
                    relay = getattr(state.hub, "relay_server", None)
                    bcast = getattr(relay, "broadcast_shutdown", None)
                    if callable(bcast):
                        bcast()
                        time.sleep(0.1)
                except Exception:
                    logger.debug("relay broadcast_shutdown error", exc_info=True)
                if callable(on_shutdown):
                    try:
                        on_shutdown()
                    except Exception:
                        logger.exception("on_shutdown callback failed")
                else:
                    try:
                        state.shutdown()
                    except Exception:
                        logger.debug("state.shutdown error during shutdown", exc_info=True)

            threading.Thread(
                target=_do_shutdown,
                name="imuhoi-graceful-shutdown",
                daemon=True,
            ).start()

        return jsonify(
            _to_jsonable(
                {
                    "ok": True,
                    "shutting_down": True,
                    "message": "后端与传感器中继正在关闭",
                }
            )
        )

    # ---------------- Static Built Frontend (SPA Fallback) ----------------

    @app.route("/", defaults={"subpath": ""}, methods=["GET"])
    @app.route("/<path:subpath>", methods=["GET"])
    def serve_frontend(subpath: str) -> Any:
        if subpath.startswith("api/") or subpath == "api":
            return _json_error(f"Unknown API endpoint: /{subpath}", 404)

        dist_dir = FRONTEND_DIST_DIR
        if dist_dir.is_dir():
            if subpath:
                cand = (dist_dir / subpath).resolve()
                try:
                    cand.relative_to(dist_dir.resolve())
                    if cand.is_file():
                        return send_from_directory(str(dist_dir), subpath)
                except ValueError:
                    pass
            index_file = dist_dir / "index.html"
            if index_file.is_file():
                return send_from_directory(str(dist_dir), "index.html")

        html = (
            "<!doctype html><html><head><meta charset='utf-8'/>"
            "<title>IMUHOI Capture Studio Backend</title>"
            "<style>body{font-family:system-ui,sans-serif;background:#090c11;color:#e5e7eb;"
            "padding:40px;max-width:720px;margin:0 auto}code{background:#111827;"
            "padding:2px 6px;border-radius:4px;color:#22d3ee}</style></head><body>"
            "<h1>IMUHOI Capture Studio Backend Running</h1>"
            "<p>The REST API (<code>/api/status</code>) and WebSocket server "
            f"(<code>ws://127.0.0.1:{state.ws_port}/ws/live</code>) are active.</p>"
            "<p>Frontend build not found at <code>demo/frontend/dist/index.html</code>. "
            "Build it via <code>cd demo/frontend &amp;&amp; npm install &amp;&amp; npm run build</code> "
            "or start Vite dev server on port <code>5173</code>.</p></body></html>"
        )
        return Response(html, status=200, mimetype="text/html")

    return app


class StudioServer:
    """Coordinated HTTP + WebSocket studio server with clean start/stop lifecycle."""

    def __init__(
        self,
        http_host: str = HTTP_HOST,
        http_port: int = HTTP_PORT,
        ws_host: str = WS_HOST,
        ws_port: int = WS_PORT,
        udp_port: int = XSENS_UDP_PORT,
        relay_port: int = RELAY_TCP_PORT,
        auto_mock: bool = False,
        mock_scenario: str = "studio_demo",
        allow_remote: bool = False,
        exit_on_shutdown: bool = False,
        live_hz: float = 60.0,
    ) -> None:
        self.allow_remote = bool(allow_remote)
        self.exit_on_shutdown = bool(exit_on_shutdown)
        self.http_host = http_host
        self.http_port = int(http_port)
        self.ws_host = ws_host
        self.ws_port = int(ws_port)
        self.live_hz = max(10.0, min(120.0, float(live_hz)))
        self._shutdown_lock = threading.Lock()
        self._shutdown_done = False

        self.state = StudioState(
            http_port=self.http_port,
            ws_port=self.ws_port,
            udp_port=udp_port,
            relay_port=relay_port,
            auto_mock=auto_mock,
            mock_scenario=mock_scenario,
        )
        self.app = create_app(
            self.state,
            allow_remote=self.allow_remote,
            on_shutdown=self._handle_remote_shutdown,
        )
        self.ws_server = StudioWebSocketServer(
            self.state,
            host=self.ws_host,
            port=self.ws_port,
            live_hz=self.live_hz,
            allow_remote=self.allow_remote,
        )
        self._httpd = make_server(self.http_host, self.http_port, self.app, threaded=True)

    def _handle_remote_shutdown(self) -> None:
        logger.info("Remote shutdown requested via /api/server/shutdown — exiting cleanly.")
        self.shutdown(broadcast_relay=False)
        if self.exit_on_shutdown:
            os._exit(0)

    def serve_forever(self) -> None:
        self.ws_server.start()
        logger.info(
            "HTTP Studio Server listening on http://%s:%d (UI: http://127.0.0.1:%d)",
            self.http_host,
            self.http_port,
            self.http_port,
        )
        try:
            self._httpd.serve_forever()
        finally:
            self.shutdown()

    def shutdown(self, broadcast_relay: bool = True) -> None:
        with self._shutdown_lock:
            if self._shutdown_done:
                return
            self._shutdown_done = True
        if broadcast_relay:
            try:
                relay = getattr(self.state.hub, "relay_server", None)
                bcast = getattr(relay, "broadcast_shutdown", None)
                if callable(bcast):
                    bcast()
                    time.sleep(0.1)
            except Exception:
                pass
        try:
            self._httpd.shutdown()
        except Exception:
            pass
        self.ws_server.stop()
        self.state.shutdown()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IMUHOI Capture Studio — WSL SAGE HTTP + WebSocket Server"
    )
    parser.add_argument(
        "--http-host",
        default=None,
        help="HTTP bind address (defaults to 127.0.0.1, or 0.0.0.0 with --allow-remote)",
    )
    parser.add_argument(
        "--http-port", type=int, default=HTTP_PORT, help="HTTP/REST & static UI port"
    )
    parser.add_argument(
        "--ws-host",
        default=None,
        help="WebSocket bind address (defaults to 127.0.0.1, or 0.0.0.0 with --allow-remote)",
    )
    parser.add_argument(
        "--ws-port", type=int, default=WS_PORT, help="WebSocket live/ingest port"
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Bind 0.0.0.0 and allow non-loopback HTTP/WebSocket Origin headers (LAN access)",
    )
    parser.add_argument(
        "--udp-port", type=int, default=XSENS_UDP_PORT, help="Xsens MVN direct UDP port"
    )
    parser.add_argument(
        "--relay-port",
        type=int,
        default=RELAY_TCP_PORT,
        help="Windows .NET relay TCP port",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Auto-enable built-in 6+1 IMU deterministic simulator on startup",
    )
    parser.add_argument(
        "--mock-scenario",
        default="studio_demo",
        help="Initial mock simulator scenario name",
    )
    parser.add_argument(
        "--live-hz",
        type=float,
        default=60.0,
        help="WebSocket /ws/live broadcast rate in Hz (default 60.0 to match Xsens 60 Hz)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # Silence noisy per-request Werkzeug access logs unless DEBUG
    if args.log_level != "DEBUG":
        logging.getLogger("werkzeug").setLevel(logging.WARNING)

    allow_remote = bool(args.allow_remote)
    http_host = args.http_host if args.http_host is not None else ("0.0.0.0" if allow_remote else "127.0.0.1")
    ws_host = args.ws_host if args.ws_host is not None else ("0.0.0.0" if allow_remote else "127.0.0.1")

    server = StudioServer(
        http_host=http_host,
        http_port=args.http_port,
        ws_host=ws_host,
        ws_port=args.ws_port,
        udp_port=args.udp_port,
        relay_port=args.relay_port,
        auto_mock=bool(args.mock),
        mock_scenario=str(args.mock_scenario),
        allow_remote=allow_remote,
        exit_on_shutdown=True,
        live_hz=float(args.live_hz),
    )

    def _handle_sig(signum: int, _frame: Any) -> None:
        logger.info("Received signal %s — shutting down IMUHOI Studio...", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
