#!/usr/bin/env python3
"""Frame-accurate synchronization and trimming of third-person capture videos to IMUHOI .pt takes.

Matches VFR 1080p60 Android MP4 videos in `demo/captures/videos/capture/<obj_cls>/` against
30 Hz exported IMUHOI `.pt` takes listed in `demo/captures/online_inference_summary.json`.

Key design choices:
1. VFR-safe PTS decoding: Decodes video exclusively via `ffmpeg -vf fps=30,scale=160:90` piped
   streaming frame-by-frame (<50 MB RAM) so container PTS maps onto an exact uniform 30 Hz grid.
2. Exact Xsens MVN UTC hardware clock (`t_mvn_unix0`): Recovers each take's crystal-locked
   start timestamp from `raw/mxtp02_pose.npz["time_code_ms"]` plus the exact multi-stream
   export overlap offset, eliminating +/-2s WSL/NTP sawtooth jitter in `pt["host_ts_s"]`.
3. Auto-exposure & camera-creep robust multi-channel kinematic alignment:
   - AE-normalized DIS optical flow (`flow_vx`, `flow_vy`, `flow_cx`, `flow_mag`) with median
     global-flow subtraction (immune to static moved furniture, AE dips, and slow tripod creep).
   - Exact 2D QR multiple correlation on horizontal velocity (`flow_vx` vs 3D `(vx, vz)`) and
     moving-subject horizontal position (`flow_cx` vs 3D pelvis `(x, z)`), combined with
     perspective-damped motion speed (`flow_mag` vs 3D weighted joint speed) and vertical flow.
   - Video-level consensus clock offset via joint stacked correlation across all takes in the
     same video file, verified against every individual take's independent peak.
4. Frame-accurate two-stage ffmpeg trimming + 5-timestamp visual sync contact sheets rendered
   from the auto-solved matching camera yaw.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter1d

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_ROOT = REPO_ROOT / "demo"
for _p in (str(DEMO_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.kinematics.calibration import SessionCalibration
from backend.recording.exporter import (
    BODY_IDS,
    _clocks,
    _longest_epoch_mask,
    _read_raw,
    _rows,
    _unique,
)

TZ_LOCAL = timezone(timedelta(hours=8))
ALL_OBJ_CLASSES = ("box", "badmin", "bag", "chair", "mob", "monitor")
TARGET_FPS = 30
FLOW_W = 160
FLOW_H = 90

# Standard SMPL-24 kinematic chains for skeleton contact-sheet visualization
SMPL24_BONES = [
    # Torso / Spine / Head (gray-black)
    (0, 3, "torso"), (3, 6, "torso"), (6, 9, "torso"), (9, 12, "torso"), (12, 15, "torso"),
    # Left leg (blue)
    (0, 1, "left"), (1, 4, "left"), (4, 7, "left"), (7, 10, "left"),
    # Right leg (red)
    (0, 2, "right"), (2, 5, "right"), (5, 8, "right"), (8, 11, "right"),
    # Left arm (blue)
    (9, 13, "left"), (13, 16, "left"), (16, 18, "left"), (18, 20, "left"), (20, 22, "left"),
    # Right arm (red)
    (9, 14, "right"), (14, 17, "right"), (17, 19, "right"), (19, 21, "right"), (21, 23, "right"),
]

# Joint speed weights emphasizing limbs, hands, torso, and pelvis
JOINT_WEIGHTS_24 = np.array([
    1.2,  # 0 pelvis
    0.8, 0.8, 0.8,  # 1-3 hips, spine1
    1.0, 1.0, 0.8,  # 4-6 knees, spine2
    1.1, 1.1, 0.9,  # 7-9 ankles, spine3
    1.0, 1.0, 0.8,  # 10-12 feet, neck
    0.8, 0.8, 1.0,  # 13-15 collars, head
    1.1, 1.1,       # 16-17 shoulders
    1.3, 1.3,       # 18-19 elbows
    1.6, 1.6,       # 20-21 wrists
    1.5, 1.5,       # 22-23 hands
], dtype=np.float64)
JOINT_WEIGHTS_24 /= JOINT_WEIGHTS_24.sum()


def parse_filename_local_unix(vp: Path) -> Optional[float]:
    """Parse `video_YYYYMMDD_HHMMSS.mp4` as local UTC+8 Unix timestamp for metadata cross-check."""
    m = re.search(r"(\d{8})_(\d{6})", vp.stem)
    if not m:
        return None
    dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=TZ_LOCAL)
    return dt.timestamp()


def probe_video(vp: Path) -> Dict[str, Any]:
    """Read exact container metadata and video/audio stream details via ffprobe."""
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(vp)]
    )
    info = json.loads(out)
    fmt = info["format"]
    dur = float(fmt["duration"])
    ct_utc = fmt.get("tags", {}).get("creation_time", "")
    ct_unix = None
    t0_meta = None
    if ct_utc:
        ct_dt = datetime.fromisoformat(ct_utc.replace("Z", "+00:00"))
        ct_unix = ct_dt.timestamp()
        t0_meta = ct_unix - dur
    fn_unix = parse_filename_local_unix(vp)
    if t0_meta is None:
        t0_meta = fn_unix

    vstream = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    astream = next((s for s in info["streams"] if s.get("codec_type") == "audio"), None)
    if vstream is None:
        raise RuntimeError(f"No video stream in {vp}")

    return {
        "path": str(vp),
        "filename": vp.name,
        "duration_s": dur,
        "creation_time_utc": ct_utc,
        "creation_time_unix": ct_unix,
        "filename_local_unix": fn_unix,
        "t0_meta_unix": float(t0_meta),
        "meta_minus_filename_s": float(t0_meta - fn_unix) if (t0_meta and fn_unix) else None,
        "width": int(vstream["width"]),
        "height": int(vstream["height"]),
        "video_codec": str(vstream.get("codec_name", "")),
        "avg_frame_rate": str(vstream.get("avg_frame_rate", "")),
        "nb_frames": int(vstream["nb_frames"]) if vstream.get("nb_frames") else None,
        "video_start_time_s": float(vstream.get("start_time", 0.0)),
        "has_audio": astream is not None,
    }


def recover_take_mvn_unix0(take_dir: Path, pt_host_ts0: float) -> Tuple[float, float, str]:
    """Recover crystal-locked UTC Unix timestamp of exported `.pt` frame 0.

    Returns (t_mvn_unix0, export_start_offset_s, clock_source).
    Uses Xsens MVN `time_code_ms` (UTC seconds of day) plus the exact multi-stream overlap
    offset from `exporter._clocks` so per-take WSL/NTP jitter in `pt["host_ts_s"]` is eliminated.
    """
    raw_dir = take_dir / "raw"
    pose_p = raw_dir / "mxtp02_pose.npz"
    tr_p = raw_dir / "mxtp23_trackers.npz"
    tb_p = raw_dir / "tb100_imu.npz"
    cal_p = take_dir / "calibration.json"
    if not (pose_p.is_file() and tr_p.is_file() and tb_p.is_file() and cal_p.is_file()):
        return pt_host_ts0, 0.0, "pt_host_ts_fallback"

    pose = _read_raw(pose_p)
    tr = _read_raw(tr_p)
    tb = _read_raw(tb_p)
    cal = SessionCalibration.from_dict(json.loads(cal_p.read_text(encoding="utf-8")))

    cols = [pose["segment_ids"].tolist().index(i) for i in BODY_IDS]
    body_ok = (np.linalg.norm(pose["segment_quats_wxyz"][:, cols], axis=-1) > 1e-8).all(1)
    body_ok &= np.isfinite(pose["segment_positions"][:, cols[0]]).all(1)
    pose = _rows(pose, body_ok)
    tb = _rows(
        tb,
        tb["crc_ok"]
        & (np.linalg.norm(tb["quat_wxyz"], axis=1) > 1e-8)
        & np.isfinite(tb["acc_g"]).all(1)
        & np.isfinite(tb["gyro_rads"]).all(1),
    )
    if len(tb["host_ts_s"]) > 0 and "reset_epoch" in tb:
        ep_mask, _, _ = _longest_epoch_mask(tb["reset_epoch"])
        tb = _rows(tb, ep_mask)

    times, _wall, _ref, _info = _clocks(pose, tr, tb, cal, use_tr=True, has_tb=True)
    pose_u, tp = _unique(pose, times[0])
    _, tt = _unique(tb, times[2])
    _, tx = _unique(tr, times[1])
    start_off = float(max(tp[0], tx[0], tt[0]) - tp[0])

    # Xsens MVN `time_code_ms` is UTC milliseconds since UTC midnight (0..86400s).
    tc0_tod_s = float(pose_u["time_code_ms"][0]) * 1e-3 + start_off
    # Anchor to the nearest UTC midnight relative to `pt_host_ts0` (handles midnight rollover safely).
    day_base = math.floor(pt_host_ts0 / 86400.0) * 86400.0
    candidates = [day_base - 86400.0 + tc0_tod_s, day_base + tc0_tod_s, day_base + 86400.0 + tc0_tod_s]
    t_mvn_unix0 = min(candidates, key=lambda c: abs(c - pt_host_ts0))
    return float(t_mvn_unix0), start_off, "mvn_time_code_ms"


def interpolate_masked_series(vals: np.ndarray, valid: np.ndarray, default_val: float = 0.5) -> np.ndarray:
    """Linearly interpolate a 1D signal across frames where `valid` is False."""
    out = np.asarray(vals, dtype=np.float64).copy()
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        out[:] = default_val
        return out
    if len(idx) == len(out):
        return out
    all_x = np.arange(len(out), dtype=np.float64)
    return np.interp(all_x, idx.astype(np.float64), out[idx])


def extract_video_motion_streaming(
    vp: Path,
    cache_dir: Path,
    fps: int = TARGET_FPS,
    w: int = FLOW_W,
    h: int = FLOW_H,
) -> Dict[str, np.ndarray]:
    """Extract PTS-resampled 30 Hz AE-normalized DIS optical flow signals in constant RAM (<50 MB)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    st = vp.stat()
    cache_path = cache_dir / f"{vp.stem}_{fps}fps_{w}x{h}_{st.st_size}.npz"
    if cache_path.is_file():
        with np.load(cache_path) as d:
            return {k: d[k] for k in d.files}

    t0 = time.time()
    cmd = [
        "ffmpeg", "-v", "error", "-threads", "4", "-i", str(vp),
        "-vf", f"fps={fps},scale={w}:{h}",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 8)
    assert proc.stdout is not None
    fb = w * h
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    flow_vx: List[float] = []
    flow_vy: List[float] = []
    flow_cx: List[float] = []
    flow_cy: List[float] = []
    flow_cx_valid: List[bool] = []
    flow_mag_raw: List[float] = []
    flow_mag_p85: List[float] = []
    flow_mag_norm: List[float] = []

    prev_ae: Optional[np.ndarray] = None
    n = 0
    while True:
        buf = proc.stdout.read(fb)
        if len(buf) < fb:
            break
        cur = np.frombuffer(buf, dtype=np.uint8).reshape(h, w)
        # Global auto-exposure compensation: shift median luma to 128 so AE dips don't create false flow
        cur_f = cur.astype(np.float32)
        med = float(np.median(cur_f))
        cur_ae = np.clip(cur_f - med + 128.0, 0.0, 255.0).astype(np.uint8)

        if prev_ae is not None:
            flow = dis.calc(prev_ae, cur_ae, None)
            # Subtract global median flow to cancel slow tripod creep or minor bumps
            fx = flow[..., 0] - float(np.median(flow[..., 0]))
            fy = flow[..., 1] - float(np.median(flow[..., 1]))
            mag = np.hypot(fx, fy)
            active = mag > 0.32
            n_act = int(active.sum())
            if n_act >= 12:
                wm = mag[active]
                wsum = float(wm.sum()) + 1e-6
                area_frac = n_act / float(h * w)
                msum = wsum / float(h * w)
                flow_mag_raw.append(msum)
                flow_mag_p85.append(float(np.percentile(wm, 85)))
                # Perspective-damped speed: divides total flow flux by area^0.65
                flow_mag_norm.append(msum / ((area_frac + 0.015) ** 0.65))
                flow_vx.append(float(np.sum(fx[active] * wm) / wsum))
                flow_vy.append(float(np.sum(-fy[active] * wm) / wsum))
                # Moving-subject centroid (immune to static moved furniture!)
                cx = float(np.sum(xx[active] * wm) / wsum) / float(w)
                cy = float(np.sum(yy[active] * wm) / wsum) / float(h)
                flow_cx.append(cx)
                flow_cy.append(cy)
                flow_cx_valid.append(wsum > 12.0)
            else:
                flow_mag_raw.append(0.0)
                flow_mag_p85.append(0.0)
                flow_mag_norm.append(0.0)
                flow_vx.append(0.0)
                flow_vy.append(0.0)
                flow_cx.append(0.5)
                flow_cy.append(0.5)
                flow_cx_valid.append(False)
        else:
            flow_mag_raw.append(0.0)
            flow_mag_p85.append(0.0)
            flow_mag_norm.append(0.0)
            flow_vx.append(0.0)
            flow_vy.append(0.0)
            flow_cx.append(0.5)
            flow_cy.append(0.5)
            flow_cx_valid.append(False)

        prev_ae = cur_ae
        n += 1

    rc = proc.wait()
    if rc != 0 or n < 30:
        raise RuntimeError(f"ffmpeg decode failed for {vp} (rc={rc}, frames={n})")

    cx_valid_arr = np.asarray(flow_cx_valid, dtype=bool)
    res = {
        "flow_vx": np.asarray(flow_vx, dtype=np.float64),
        "flow_vy": np.asarray(flow_vy, dtype=np.float64),
        "flow_cx": interpolate_masked_series(np.asarray(flow_cx, dtype=np.float64), cx_valid_arr, 0.5),
        "flow_cy": interpolate_masked_series(np.asarray(flow_cy, dtype=np.float64), cx_valid_arr, 0.5),
        "flow_cx_valid": cx_valid_arr.astype(np.uint8),
        "flow_mag_raw": np.asarray(flow_mag_raw, dtype=np.float64),
        "flow_mag_p85": np.asarray(flow_mag_p85, dtype=np.float64),
        "flow_mag_norm": np.asarray(flow_mag_norm, dtype=np.float64),
    }

    # Atomic save to cache
    fd, tmp_npz = tempfile.mkstemp(prefix=".tmp_feat_", suffix=".npz", dir=str(cache_dir))
    os.close(fd)
    try:
        np.savez(tmp_npz, **res)
        os.replace(tmp_npz, str(cache_path))
    except Exception:
        if os.path.exists(tmp_npz):
            os.remove(tmp_npz)
        raise

    print(f"  [flow] {vp.name}: {n} frames ({n / fps:.2f}s) extracted in {time.time() - t0:.1f}s", flush=True)
    return res


def prepare_video_signals(feat: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Smooth and compress video kinematic signals identically to 3D Xsens signals."""
    return {
        "fvx": gaussian_filter1d(feat["flow_vx"], sigma=2.0),
        "fvy": gaussian_filter1d(feat["flow_vy"], sigma=2.0),
        "fcx": gaussian_filter1d(feat["flow_cx"], sigma=2.5),
        "fcy": gaussian_filter1d(-feat["flow_cy"], sigma=2.5),  # upward positive
        "fmag": gaussian_filter1d(
            0.55 * np.log1p(feat["flow_mag_norm"] * 4.0) + 0.45 * np.log1p(feat["flow_mag_p85"] * 1.5),
            sigma=2.0,
        ),
    }


def prepare_take_signals(pos_24: np.ndarray, fps: float = 30.0) -> Dict[str, np.ndarray]:
    """Build 30 Hz 3D body kinematic signals from `position_global_full_gt_world` (T, 24, 3)."""
    vel = np.diff(pos_24, axis=0, prepend=pos_24[:1]) * fps  # (T, 24, 3) m/s
    joint_spd = np.linalg.norm(vel, axis=-1)  # (T, 24)
    w_spd = joint_spd @ JOINT_WEIGHTS_24  # (T,)
    # Pelvis + upper body horizontal velocity & position
    v_xz = (vel[:, :, [0, 2]] * JOINT_WEIGHTS_24[None, :, None]).sum(axis=1)  # (T, 2)
    pelvis_xz = pos_24[:, 0, [0, 2]]  # (T, 2)
    vy_body = (vel[:, :, 1] * JOINT_WEIGHTS_24[None, :]).sum(axis=1)  # (T,)
    return {
        "v_xz": gaussian_filter1d(v_xz, sigma=2.0, axis=0),
        "pos_xz": gaussian_filter1d(pelvis_xz, sigma=2.5, axis=0),
        "vy": gaussian_filter1d(vy_body, sigma=2.0),
        "spd": gaussian_filter1d(np.log1p(w_spd * 2.5), sigma=2.0),
        "raw_spd": w_spd,
    }


def multivar_r_curve_valid(
    vid_1d: np.ndarray,
    take_2d: np.ndarray,
    start_indices: np.ndarray,
) -> np.ndarray:
    """Exact multiple correlation R in [0, 1] between `vid_1d[i0:i0+M]` and 2D `take_2d` for each `i0`."""
    X = take_2d - take_2d.mean(axis=0, keepdims=True)
    # Handle degenerate rank safely via SVD
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    keep = S > (S[0] * 1e-6 if len(S) and S[0] > 0 else 1e-12)
    Q = U[:, keep]  # (M, r), orthonormal columns
    N = len(vid_1d)
    M = len(take_2d)
    out = np.full(len(start_indices), np.nan, dtype=np.float64)
    if Q.shape[1] == 0 or M < 10:
        return out
    for k, i0 in enumerate(start_indices):
        i1 = i0 + M
        if i0 < 0 or i1 > N:
            continue
        y = vid_1d[i0:i1]
        yc = y - y.mean()
        yn = float(np.linalg.norm(yc))
        if yn < 1e-8:
            continue
        out[k] = float(np.linalg.norm(Q.T @ yc) / yn)
    return out


def corr_1d_curve_valid(
    vid_1d: np.ndarray,
    take_1d: np.ndarray,
    start_indices: np.ndarray,
) -> np.ndarray:
    """Exact signed Pearson r in [-1, 1] between `vid_1d[i0:i0+M]` and `take_1d` for each `i0`."""
    t = take_1d - take_1d.mean()
    tn = float(np.linalg.norm(t))
    N = len(vid_1d)
    M = len(t)
    out = np.full(len(start_indices), np.nan, dtype=np.float64)
    if tn < 1e-8 or M < 10:
        return out
    t_unit = t / tn
    for k, i0 in enumerate(start_indices):
        i1 = i0 + M
        if i0 < 0 or i1 > N:
            continue
        y = vid_1d[i0:i1]
        yc = y - y.mean()
        yn = float(np.linalg.norm(yc))
        if yn < 1e-8:
            continue
        out[k] = float(np.dot(yc, t_unit) / yn)
    return out


def compute_take_alignment_curves(
    vsig: Dict[str, np.ndarray],
    tsig: Dict[str, np.ndarray],
    t_prior_s: float,
    delta_grid_frames: np.ndarray,
    fps: int = TARGET_FPS,
) -> Dict[str, np.ndarray]:
    """Evaluate all alignment channels on a shared `delta_t = T_vid0_exact - T_vid0_meta` grid.

    Sign convention:
      t_vid_start = t_mvn_unix0 - T_vid0_exact
                  = (t_mvn_unix0 - T_vid0_meta) - delta_t
                  = t_prior_s - delta_t
    """
    prior_idx = int(round(t_prior_s * fps))
    start_indices = prior_idx - delta_grid_frames  # delta_t > 0 => earlier in video

    r_fvx = multivar_r_curve_valid(vsig["fvx"], tsig["v_xz"], start_indices)
    r_fcx = multivar_r_curve_valid(vsig["fcx"], tsig["pos_xz"], start_indices)
    r_mag = corr_1d_curve_valid(vsig["fmag"], tsig["spd"], start_indices)
    r_fvy = corr_1d_curve_valid(vsig["fvy"], tsig["vy"], start_indices)

    valid = np.isfinite(r_fvx) & np.isfinite(r_fcx) & np.isfinite(r_mag)
    # Combined score: velocity-dominant (sharp peak!) + position + speed + vertical
    comb = np.full_like(r_fvx, np.nan)
    comb[valid] = (
        0.40 * r_fvx[valid]
        + 0.25 * r_fcx[valid]
        + 0.25 * np.clip(r_mag[valid], -0.2, 1.0)
        + 0.10 * np.clip(np.nan_to_num(r_fvy[valid], nan=0.0), -0.2, 1.0)
    )
    return {
        "r_comb": comb,
        "r_fvx": r_fvx,
        "r_fcx": r_fcx,
        "r_mag": r_mag,
        "r_fvy": r_fvy,
        "start_indices": start_indices,
    }


def parabolic_peak_refine(grid: np.ndarray, vals: np.ndarray, idx: int) -> float:
    """Sub-frame 3-point parabolic refinement around discrete argmax `idx`."""
    if 0 < idx < len(vals) - 1:
        y0, y1, y2 = vals[idx - 1], vals[idx], vals[idx + 1]
        if np.isfinite(y0) and np.isfinite(y1) and np.isfinite(y2):
            denom = y0 - 2.0 * y1 + y2
            if denom < -1e-9:
                step = 0.5 * (y0 - y2) / denom
                step = float(np.clip(step, -0.5, 0.5))
                dt = float(grid[1] - grid[0])
                return float(grid[idx] + step * dt)
    return float(grid[idx])


def solve_camera_yaw_and_proj(
    vsig_seg_fvx: np.ndarray,
    vsig_seg_fcx: np.ndarray,
    tsig_vxz: np.ndarray,
    tsig_pxz: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Solve horizontal camera right-vector direction in SMPL XZ plane for visualization.

    Returns (cam_right_yaw_deg, proj_v_unit, proj_pos_unit).
    Camera right axis u_right = [cos(theta), 0, sin(theta)] maximizes positive correlation with
    both `flow_vx` (rightward pixel velocity) and `flow_cx` (rightward pixel position).
    """
    # Fit least-squares linear projection of (X, Z) -> flow_vx and flow_cx
    def _fit_dir(A: np.ndarray, y: np.ndarray) -> np.ndarray:
        Ac = A - A.mean(axis=0, keepdims=True)
        yc = y - y.mean()
        w, _, _, _ = np.linalg.lstsq(Ac, yc, rcond=None)
        n = float(np.linalg.norm(w))
        return w / n if n > 1e-8 else np.array([1.0, 0.0])

    w_v = _fit_dir(tsig_vxz, vsig_seg_fvx)
    w_p = _fit_dir(tsig_pxz, vsig_seg_fcx)
    # Combine velocity & position directions (prefer velocity if position is noisy)
    if float(np.dot(w_v, w_p)) > 0.3:
        w = 0.65 * w_v + 0.35 * w_p
        w /= float(np.linalg.norm(w)) + 1e-8
    else:
        w = w_v
    yaw_deg = float(math.degrees(math.atan2(w[1], w[0])))
    return yaw_deg, tsig_vxz @ w, tsig_pxz @ w


def trim_video_accurate(src: Path, dst: Path, t_start: float, dur: float) -> Dict[str, Any]:
    """Frame-accurate two-stage ffmpeg trim preserving 1080p quality and audio, writing atomically."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    t_start = max(0.0, float(t_start))
    t_pre = max(0.0, t_start - 3.0)
    t_fine = t_start - t_pre

    fd, tmp_str = tempfile.mkstemp(prefix=".tmp_trim_", suffix=".mp4", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_str)
    try:
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-threads", "4",
            "-ss", f"{t_pre:.6f}", "-i", str(src),
            "-ss", f"{t_fine:.6f}", "-t", f"{dur:.6f}",
            "-map", "0:v:0", "-map", "0:a:0?",
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(tmp_path),
        ]
        subprocess.check_call(cmd)
        os.replace(str(tmp_path), str(dst))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    # Probe trimmed result for verification
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(dst)]
    )
    info = json.loads(out)
    fmt = info["format"]
    vstream = next(s for s in info["streams"] if s["codec_type"] == "video")
    out_dur = float(fmt["duration"])
    return {
        "trimmed_duration_s": out_dur,
        "duration_err_s": out_dur - dur,
        "trimmed_width": int(vstream["width"]),
        "trimmed_height": int(vstream["height"]),
        "trimmed_codec": str(vstream["codec_name"]),
        "trimmed_nb_frames": int(vstream["nb_frames"]) if vstream.get("nb_frames") else None,
        "trimmed_avg_frame_rate": str(vstream.get("avg_frame_rate", "")),
    }


def grab_frame_pts(vp: Path, t_sec: float, width: int = 480) -> np.ndarray:
    """Extract a single RGB frame accurately by PTS using two-stage ffmpeg seek."""
    t_sec = max(0.0, float(t_sec))
    t_pre = max(0.0, t_sec - 2.0)
    t_fine = t_sec - t_pre
    cmd = [
        "ffmpeg", "-v", "error", "-threads", "2",
        "-ss", f"{t_pre:.6f}", "-i", str(vp),
        "-ss", f"{t_fine:.6f}", "-frames:v", "1",
        "-vf", f"scale={width}:-2",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    h = len(raw) // (width * 3)
    return np.frombuffer(raw[: h * width * 3], dtype=np.uint8).reshape(h, width, 3).copy()


def project_skeleton_camera_view(
    joints_3d: np.ndarray,
    cam_right_yaw_deg: float,
    elev_deg: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project SMPL Y-up 3D joints (24, 3) onto 2D camera plane matching video horizontal motion."""
    th = math.radians(cam_right_yaw_deg)
    # u_right matches video +x (rightward in image)
    u_right = np.array([math.cos(th), 0.0, math.sin(th)], dtype=np.float64)
    # Forward camera view direction (into the scene, away from camera)
    # Right-hand rule with Y-up: right x up = forward_into_scene?
    # Check: right=(1,0,0), up=(0,1,0) => right x up = (0,0,1). Camera looks toward +forward!
    u_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_fwd = np.cross(u_right, u_up)  # into scene

    pelvis = joints_3d[0]
    rel = joints_3d - pelvis[None, :]
    x_cam = rel @ u_right
    z_cam = rel @ u_fwd
    el = math.radians(elev_deg)
    # Mild elevation tilt so depth separates limbs slightly while keeping floor Y clear
    y_cam = joints_3d[:, 1] * math.cos(el) - z_cam * math.sin(el)
    return x_cam, y_cam


def render_verify_sheet(
    out_jpg: Path,
    frame_source_mp4: Path,
    frame_source_offset_s: float,
    take_meta: Dict[str, Any],
    pos_24: np.ndarray,
    cam_right_yaw_deg: float,
    delta_grid_s: np.ndarray,
    take_r_comb: np.ndarray,
    vid_r_joint: np.ndarray,
    vid_fvx_seg: np.ndarray,
    skel_vproj: np.ndarray,
    vid_fmag_seg: np.ndarray,
    skel_spd: np.ndarray,
) -> None:
    """Create a 5-row visual sync verification contact sheet (video | 3D skeleton | diagnostics)."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    T = len(pos_24)
    dur_s = T / float(TARGET_FPS)
    sample_times = [
        ("Start +0.2s", min(0.2, max(0.0, dur_s - 0.1))),
        ("25%", dur_s * 0.25),
        ("50%", dur_s * 0.50),
        ("75%", dur_s * 0.75),
        ("End -0.2s", max(0.0, dur_s - 0.2)),
    ]

    fig = plt.figure(figsize=(15.5, 13.5), dpi=110, facecolor="#141820")
    gs = fig.add_gridspec(
        nrows=6, ncols=3,
        height_ratios=[0.42, 1, 1, 1, 1, 1],
        width_ratios=[1.55, 1.0, 1.25],
        hspace=0.22, wspace=0.14,
        left=0.02, right=0.98, top=0.96, bottom=0.03,
    )

    # Header banner
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.axis("off")
    hdr_txt = (
        f"{take_meta['obj_cls'].upper()} | {take_meta['seq_name']} ({take_meta['take_id']})  |  "
        f"src={take_meta['source_video']} [{take_meta['t_vid_start_s']:.3f}s .. {take_meta['t_vid_end_s']:.3f}s] "
        f"(dur={dur_s:.2f}s, N={T})\n"
        f"consensus delta_t={take_meta['video_consensus_delta_t_s']:+.3f}s | "
        f"take_peak={take_meta['take_peak_delta_t_s']:+.3f}s (res={take_meta['residual_s']:+.3f}s) | "
        f"r_comb={take_meta['r_combined']:.3f} (fvx={take_meta['r_fvx']:.3f}, fcx={take_meta['r_fcx']:.3f}, "
        f"mag={take_meta['r_mag']:.3f}, fvy={take_meta['r_fvy']:.3f}) | cam_yaw={cam_right_yaw_deg:+.1f} deg"
    )
    ax_hdr.text(
        0.5, 0.5, hdr_txt, ha="center", va="center", color="#F2F6FC",
        fontsize=10.5, fontweight="bold", family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#1F2937", edgecolor="#38BDF8", lw=1.2),
    )

    # Global skeleton X/Y bounds for consistent scale across all 5 rows
    sample_indices = [int(np.clip(round(ts * TARGET_FPS), 0, T - 1)) for _, ts in sample_times]
    bone_colors = {"torso": "#E5E7EB", "left": "#38BDF8", "right": "#FB7185"}

    for row_i, ((label, t_loc), fidx) in enumerate(zip(sample_times, sample_indices), start=1):
        # Col 0: Exact video frame
        ax_vid = fig.add_subplot(gs[row_i, 0])
        rgb = grab_frame_pts(frame_source_mp4, frame_source_offset_s + t_loc, width=480)
        ax_vid.imshow(rgb)
        ax_vid.set_xticks([])
        ax_vid.set_yticks([])
        ax_vid.set_title(
            f"{label}  (t_clip={t_loc:.2f}s | t_src={take_meta['t_vid_start_s'] + t_loc:.2f}s | f={fidx})",
            color="#FDE047", fontsize=9.0, fontweight="bold", pad=3,
        )
        for sp in ax_vid.spines.values():
            sp.set_edgecolor("#475569")

        # Col 1: Matched-yaw Xsens GT 3D skeleton
        ax_sk = fig.add_subplot(gs[row_i, 1], facecolor="#0F172A")
        j3d = pos_24[fidx]
        xs, ys = project_skeleton_camera_view(j3d, cam_right_yaw_deg)
        # Floor line
        ax_sk.axhline(0.0, color="#334155", lw=1.0, ls="--")
        for a, b, grp in SMPL24_BONES:
            ax_sk.plot([xs[a], xs[b]], [ys[a], ys[b]], color=bone_colors[grp], lw=2.3, solid_capstyle="round")
        # Highlight head (15), wrists/hands (20,21,22,23), pelvis (0)
        ax_sk.scatter([xs[15]], [ys[15]], c="#FDE047", s=46, zorder=5)
        ax_sk.scatter([xs[20], xs[22]], [ys[20], ys[22]], c="#0EA5E9", s=34, zorder=5)
        ax_sk.scatter([xs[21], xs[23]], [ys[21], ys[23]], c="#F43F5E", s=34, zorder=5)
        ax_sk.scatter([xs[0]], [ys[0]], c="#22C55E", s=30, zorder=5)
        ax_sk.set_xlim(-0.95, 0.95)
        ax_sk.set_ylim(-0.15, 1.95)
        ax_sk.set_aspect("equal", adjustable="box")
        ax_sk.tick_params(colors="#94A3B8", labelsize=7)
        ax_sk.grid(color="#1E293B", lw=0.6)
        head_y = float(j3d[15, 1])
        pel_y = float(j3d[0, 1])
        spd_now = float(skel_spd[fidx])
        ax_sk.set_title(
            f"Xsens GT (L=blue R=red) | headY={head_y:.2f}m pelY={pel_y:.2f}m",
            color="#CBD5E1", fontsize=8.3, pad=3,
        )
        ax_sk.text(
            0.03, 0.05, f"spd={spd_now:.2f}", transform=ax_sk.transAxes,
            color="#94A3B8", fontsize=7.5, family="monospace",
        )

    # Col 2 (spanning rows 1..5): 3 diagnostic plots!
    gs_diag = gs[1:, 2].subgridspec(3, 1, hspace=0.35)

    # Diag 1: Cross-correlation curve (take vs video consensus)
    ax_c = fig.add_subplot(gs_diag[0, 0], facecolor="#0F172A")
    ax_c.plot(delta_grid_s, take_r_comb, color="#38BDF8", lw=1.3, label="take r_comb")
    if vid_r_joint is not None:
        ax_c.plot(delta_grid_s, vid_r_joint, color="#F59E0B", lw=1.2, alpha=0.85, label="video consensus")
    ax_c.axvline(take_meta["video_consensus_delta_t_s"], color="#22C55E", ls="-", lw=1.4, label="consensus")
    ax_c.axvline(take_meta["take_peak_delta_t_s"], color="#F43F5E", ls="--", lw=1.1, label="take peak")
    ax_c.set_title("Cross-Correlation vs delta_t (s)", color="#E2E8F0", fontsize=8.8, fontweight="bold")
    ax_c.set_xlabel("delta_t = T_vid0_exact - T_vid0_meta (s)", color="#94A3B8", fontsize=7.5)
    ax_c.set_ylabel("score", color="#94A3B8", fontsize=7.5)
    ax_c.tick_params(colors="#94A3B8", labelsize=7.5)
    ax_c.grid(color="#1E293B", lw=0.6)
    ax_c.legend(fontsize=7.0, facecolor="#1E293B", edgecolor="#334155", labelcolor="#E2E8F0", loc="upper right")

    # Diag 2: Aligned signed horizontal velocity (video flow_vx vs projected 3D Xsens velocity)
    t_axis = np.arange(T) / float(TARGET_FPS)
    def _z(a: np.ndarray) -> np.ndarray:
        return (a - np.mean(a)) / (np.std(a) + 1e-8)

    ax_v = fig.add_subplot(gs_diag[1, 0], facecolor="#0F172A")
    ax_v.plot(t_axis, _z(vid_fvx_seg), color="#38BDF8", lw=1.1, alpha=0.9, label="Video flow_vx (z)")
    ax_v.plot(t_axis, _z(skel_vproj), color="#FB7185", lw=1.1, alpha=0.85, label="Xsens 3D v_proj (z)")
    for _, t_loc in sample_times:
        ax_v.axvline(t_loc, color="#FDE047", ls=":", lw=0.9, alpha=0.75)
    ax_v.set_title(f"Aligned Horizontal Velocity (r={take_meta['r_fvx']:.3f})", color="#E2E8F0", fontsize=8.8, fontweight="bold")
    ax_v.set_xlabel("clip time (s)", color="#94A3B8", fontsize=7.5)
    ax_v.tick_params(colors="#94A3B8", labelsize=7.5)
    ax_v.grid(color="#1E293B", lw=0.6)
    ax_v.legend(fontsize=7.0, facecolor="#1E293B", edgecolor="#334155", labelcolor="#E2E8F0", loc="upper right")

    # Diag 3: Aligned motion speed (video flow_mag vs 3D weighted body speed)
    ax_m = fig.add_subplot(gs_diag[2, 0], facecolor="#0F172A")
    ax_m.plot(t_axis, _z(vid_fmag_seg), color="#34D399", lw=1.1, alpha=0.9, label="Video flow_mag (z)")
    ax_m.plot(t_axis, _z(skel_spd), color="#FBBF24", lw=1.1, alpha=0.85, label="Xsens 3D speed (z)")
    for _, t_loc in sample_times:
        ax_m.axvline(t_loc, color="#FDE047", ls=":", lw=0.9, alpha=0.75)
    ax_m.set_title(f"Aligned Motion Energy (r={take_meta['r_mag']:.3f})", color="#E2E8F0", fontsize=8.8, fontweight="bold")
    ax_m.set_xlabel("clip time (s)", color="#94A3B8", fontsize=7.5)
    ax_m.tick_params(colors="#94A3B8", labelsize=7.5)
    ax_m.grid(color="#1E293B", lw=0.6)
    ax_m.legend(fontsize=7.0, facecolor="#1E293B", edgecolor="#334155", labelcolor="#E2E8F0", loc="upper right")

    fd, tmp_jpg = tempfile.mkstemp(prefix=".tmp_sheet_", suffix=".jpg", dir=str(out_jpg.parent))
    os.close(fd)
    try:
        fig.savefig(tmp_jpg, format="jpeg", pil_kwargs={"quality": 88})
        os.replace(tmp_jpg, str(out_jpg))
    except Exception:
        if os.path.exists(tmp_jpg):
            os.remove(tmp_jpg)
        raise
    finally:
        plt.close(fig)


def process_object_class(
    obj_cls: str,
    summary_takes: List[Dict[str, Any]],
    raw_video_root: Path,
    out_dir: Path,
    verify_dir: Path,
    do_trim: bool = True,
) -> Dict[str, Any]:
    """Align, trim, and verify all takes belonging to `obj_cls`."""
    print(f"\n==================== CLASS: {obj_cls} ====================", flush=True)
    vid_dir = raw_video_root / obj_cls
    vid_paths = sorted(vid_dir.glob("*.mp4"))
    if not vid_paths:
        raise FileNotFoundError(f"No MP4 videos found in {vid_dir}")
    videos = [probe_video(vp) for vp in vid_paths]

    cls_rows = [r for r in summary_takes if r["obj_cls"] == obj_cls]
    if not cls_rows:
        raise RuntimeError(f"No takes found for obj_cls={obj_cls} in online_inference_summary.json")

    # Load all takes for this class and assign each to the covering source video
    loaded_takes: List[Dict[str, Any]] = []
    vid_to_takes: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(len(videos))}

    for row in cls_rows:
        take_dir = DEMO_ROOT / "captures" / row["take_id"]
        pt_path = take_dir / "exports" / row["pt_file"]
        pt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        pos_24 = pt["position_global_full_gt_world"].numpy().astype(np.float64)
        num_frames = int(pt["num_frames"])
        pt_dur_s = num_frames / float(TARGET_FPS)
        pt_host_ts0 = float(pt["host_ts_s"][0].item())
        t_mvn_unix0, start_off_s, clk_src = recover_take_mvn_unix0(take_dir, pt_host_ts0)

        # Pick video covering [t_mvn_unix0, t_mvn_unix0 + pt_dur_s] with largest overlap (plus 35s margin)
        best_vi = None
        best_score = -1e18
        for vi, v in enumerate(videos):
            v0 = v["t0_meta_unix"]
            v1 = v0 + v["duration_s"]
            ov_start = max(v0 - 35.0, t_mvn_unix0)
            ov_end = min(v1 + 35.0, t_mvn_unix0 + pt_dur_s)
            ov = ov_end - ov_start
            # Prefer strict containment inside [v0 - 15, v1 + 15]
            dist_penalty = 0.0
            if t_mvn_unix0 < v0 - 15.0:
                dist_penalty += (v0 - 15.0 - t_mvn_unix0) * 2.0
            if t_mvn_unix0 + pt_dur_s > v1 + 15.0:
                dist_penalty += (t_mvn_unix0 + pt_dur_s - (v1 + 15.0)) * 2.0
            score = ov - dist_penalty
            if score > best_score:
                best_score = score
                best_vi = vi

        assert best_vi is not None
        item = {
            "row": row,
            "pt_path": str(pt_path),
            "pos_24": pos_24,
            "num_frames": num_frames,
            "pt_duration_s": pt_dur_s,
            "pt_host_ts0": pt_host_ts0,
            "t_mvn_unix0": t_mvn_unix0,
            "export_start_offset_s": start_off_s,
            "clock_source": clk_src,
            "host_ts_bias_s": pt_host_ts0 - t_mvn_unix0,
            "tsig": prepare_take_signals(pos_24, fps=float(TARGET_FPS)),
        }
        loaded_takes.append(item)
        vid_to_takes[best_vi].append(item)

    cache_dir = out_dir / ".motion_cache"
    video_reports: List[Dict[str, Any]] = []
    take_reports: List[Dict[str, Any]] = []

    for vi, v in enumerate(videos):
        vtakes = vid_to_takes[vi]
        if not vtakes:
            print(f"  [warn] Video {v['filename']} has 0 assigned takes", flush=True)
            continue

        print(f"\n--- Video {v['filename']} (dur={v['duration_s']:.2f}s, {len(vtakes)} takes) ---", flush=True)
        feat = extract_video_motion_streaming(Path(v["path"]), cache_dir=cache_dir)
        vsig = prepare_video_signals(feat)
        N_vid = len(vsig["fvx"])

        # Search grid: delta_t = T_vid0_exact - T_vid0_meta in [-30s, +30s] at 1/30s resolution
        max_lag_frames = 30 * TARGET_FPS
        delta_grid_frames = np.arange(-max_lag_frames, max_lag_frames + 1, dtype=np.int64)
        delta_grid_s = delta_grid_frames / float(TARGET_FPS)

        per_take_curves: List[Dict[str, np.ndarray]] = []
        per_take_peaks: List[Tuple[float, float]] = []

        for item in vtakes:
            t_prior_s = item["t_mvn_unix0"] - v["t0_meta_unix"]
            curves = compute_take_alignment_curves(vsig, item["tsig"], t_prior_s, delta_grid_frames)
            valid = np.isfinite(curves["r_comb"])
            peak_r = float(np.nanmax(curves["r_comb"])) if np.any(valid) else -1.0

            # Fallback: expand search to full video if peak correlation < 0.35
            if peak_r < 0.35:
                print(
                    f"  [fallback] {item['row']['seq_name']} peak_r={peak_r:.3f} < 0.35 in [-30,+30]s; "
                    f"expanding to full video!",
                    flush=True,
                )
                lo_d = int(math.floor(t_prior_s * TARGET_FPS)) - (N_vid - item["num_frames"])
                hi_d = int(math.ceil(t_prior_s * TARGET_FPS))
                full_grid = np.arange(min(lo_d, -max_lag_frames), max(hi_d, max_lag_frames) + 1, dtype=np.int64)
                full_curves = compute_take_alignment_curves(vsig, item["tsig"], t_prior_s, full_grid)
                if np.any(np.isfinite(full_curves["r_comb"])):
                    fbi = int(np.nanargmax(full_curves["r_comb"]))
                    if float(full_curves["r_comb"][fbi]) > peak_r:
                        # Re-center search around full-video peak
                        center_d = int(full_grid[fbi])
                        delta_grid_frames = np.arange(
                            center_d - max_lag_frames, center_d + max_lag_frames + 1, dtype=np.int64
                        )
                        delta_grid_s = delta_grid_frames / float(TARGET_FPS)
                        curves = compute_take_alignment_curves(vsig, item["tsig"], t_prior_s, delta_grid_frames)
                        valid = np.isfinite(curves["r_comb"])
                        peak_r = float(np.nanmax(curves["r_comb"]))

            if not np.any(valid):
                raise RuntimeError(f"No valid lag overlap for {item['row']['seq_name']} in {v['filename']}")
            bi = int(np.nanargmax(curves["r_comb"]))
            peak_dt_s = parabolic_peak_refine(delta_grid_s, curves["r_comb"], bi)
            per_take_curves.append(curves)
            per_take_peaks.append((peak_dt_s, float(curves["r_comb"][bi])))

        # Compute video-level joint stacked consensus curve on exact MVN UTC clock!
        # Weight each take by duration * max(peak_r, 0.1) so active takes dominate cleanly.
        num_acc = np.zeros(len(delta_grid_frames), dtype=np.float64)
        den_acc = np.zeros(len(delta_grid_frames), dtype=np.float64)
        cnt_acc = np.zeros(len(delta_grid_frames), dtype=np.int64)
        for item, curves, (_, pk_r) in zip(vtakes, per_take_curves, per_take_peaks):
            w = float(item["num_frames"]) * max(pk_r, 0.1)
            ok = np.isfinite(curves["r_comb"])
            num_acc[ok] += w * curves["r_comb"][ok]
            den_acc[ok] += w
            cnt_acc[ok] += 1

        # Prefer lags covered by ALL takes in this video (or max available count if edge takes clip)
        max_cnt = int(cnt_acc.max())
        joint_curve = np.full(len(delta_grid_frames), np.nan, dtype=np.float64)
        use_mask = (cnt_acc == max_cnt) & (den_acc > 0)
        joint_curve[use_mask] = num_acc[use_mask] / den_acc[use_mask]
        jbi = int(np.nanargmax(joint_curve))
        delta_t_vid_s = parabolic_peak_refine(delta_grid_s, joint_curve, jbi)
        joint_peak_score = float(joint_curve[jbi])
        t_vid0_exact = v["t0_meta_unix"] + delta_t_vid_s

        # Verify residuals against video consensus
        residuals = [pk_dt - delta_t_vid_s for pk_dt, _ in per_take_peaks]
        max_abs_res = max(abs(r) for r in residuals)
        print(
            f"  [consensus] delta_t_vid={delta_t_vid_s:+.4f}s (T_vid0_exact={t_vid0_exact:.3f}, "
            f"joint_r={joint_peak_score:.4f}, max_|res|={max_abs_res:.4f}s)",
            flush=True,
        )

        # Check non-overlap between trimmed clips from this video
        clip_spans: List[Tuple[float, float, str]] = []
        vid_take_entries: List[Dict[str, Any]] = []

        for item, curves, (pk_dt_s, pk_r) in zip(vtakes, per_take_curves, per_take_peaks):
            row = item["row"]
            res_s = pk_dt_s - delta_t_vid_s
            # Use video-level consensus `t_vid0_exact` for exact crystal-locked trim time
            t_vid_start = item["t_mvn_unix0"] - t_vid0_exact
            t_vid_end = t_vid_start + item["pt_duration_s"]
            if t_vid_start < -0.05 or t_vid_end > v["duration_s"] + 0.15:
                raise RuntimeError(
                    f"Clip [{t_vid_start:.3f}, {t_vid_end:.3f}] out of bounds for {v['filename']} "
                    f"(dur={v['duration_s']:.3f}s)"
                )
            t_vid_start = max(0.0, t_vid_start)
            clip_spans.append((t_vid_start, t_vid_end, row["seq_name"]))

            # Extract metrics AT the consensus lag
            r_comb_c = float(curves["r_comb"][jbi]) if np.isfinite(curves["r_comb"][jbi]) else pk_r
            r_fvx_c = float(curves["r_fvx"][jbi]) if np.isfinite(curves["r_fvx"][jbi]) else float("nan")
            r_fcx_c = float(curves["r_fcx"][jbi]) if np.isfinite(curves["r_fcx"][jbi]) else float("nan")
            r_mag_c = float(curves["r_mag"][jbi]) if np.isfinite(curves["r_mag"][jbi]) else float("nan")
            r_fvy_c = float(curves["r_fvy"][jbi]) if np.isfinite(curves["r_fvy"][jbi]) else float("nan")

            # Slice aligned video signals for camera yaw fit & contact sheet
            i0 = int(np.clip(round(t_vid_start * TARGET_FPS), 0, max(0, N_vid - item["num_frames"])))
            i1 = i0 + item["num_frames"]
            seg_fvx = vsig["fvx"][i0:i1]
            seg_fcx = vsig["fcx"][i0:i1]
            seg_fmag = vsig["fmag"][i0:i1]
            # Pad cleanly if last 1-2 frames touch video EOF
            if len(seg_fvx) < item["num_frames"]:
                pad = item["num_frames"] - len(seg_fvx)
                seg_fvx = np.pad(seg_fvx, (0, pad), mode="edge")
                seg_fcx = np.pad(seg_fcx, (0, pad), mode="edge")
                seg_fmag = np.pad(seg_fmag, (0, pad), mode="edge")

            cam_yaw_deg, v_proj, _ = solve_camera_yaw_and_proj(
                seg_fvx, seg_fcx, item["tsig"]["v_xz"], item["tsig"]["pos_xz"]
            )

            trimmed_rel = Path(obj_cls) / f"{row['seq_name']}__{row['take_id']}.mp4"
            trimmed_path = out_dir / trimmed_rel
            sheet_name = f"{obj_cls}__{row['seq_name']}__{row['take_id']}_sync.jpg"
            sheet_path = verify_dir / sheet_name

            trim_info: Dict[str, Any] = {}
            if do_trim:
                t_tr0 = time.time()
                trim_info = trim_video_accurate(Path(v["path"]), trimmed_path, t_vid_start, item["pt_duration_s"])
                print(
                    f"  [trim] {row['seq_name']:11s}: [{t_vid_start:7.3f}..{t_vid_end:7.3f}s] "
                    f"out_dur={trim_info['trimmed_duration_s']:.3f}s (err={trim_info['duration_err_s']:+.3f}s) "
                    f"r={r_comb_c:.3f} (fvx={r_fvx_c:.3f}, fcx={r_fcx_c:.3f}, mag={r_mag_c:.3f}) "
                    f"res={res_s:+.3f}s ({time.time() - t_tr0:.1f}s)",
                    flush=True,
                )
            else:
                print(
                    f"  [dry ] {row['seq_name']:11s}: [{t_vid_start:7.3f}..{t_vid_end:7.3f}s] "
                    f"r={r_comb_c:.3f} (fvx={r_fvx_c:.3f}, fcx={r_fcx_c:.3f}, mag={r_mag_c:.3f}) "
                    f"res={res_s:+.3f}s",
                    flush=True,
                )

            take_entry = {
                "idx": int(row["idx"]),
                "take_id": row["take_id"],
                "seq_name": row["seq_name"],
                "obj_cls": obj_cls,
                "pt_file": row["pt_file"],
                "pt_path": str(Path(item["pt_path"]).relative_to(REPO_ROOT)),
                "source_video": v["filename"],
                "source_video_path": str(Path(v["path"]).relative_to(REPO_ROOT)),
                "trimmed_video": str(trimmed_path.relative_to(REPO_ROOT)),
                "verify_sheet": str(sheet_path.relative_to(REPO_ROOT)),
                "num_frames": item["num_frames"],
                "pt_duration_s": round(item["pt_duration_s"], 6),
                "clock_source": item["clock_source"],
                "export_start_offset_s": round(item["export_start_offset_s"], 6),
                "t_mvn_unix0": round(item["t_mvn_unix0"], 6),
                "pt_host_ts0": round(item["pt_host_ts0"], 6),
                "host_ts_bias_s": round(item["host_ts_bias_s"], 4),
                "t_vid_start_s": round(t_vid_start, 4),
                "t_vid_end_s": round(t_vid_end, 4),
                "take_peak_delta_t_s": round(pk_dt_s, 4),
                "video_consensus_delta_t_s": round(delta_t_vid_s, 4),
                "residual_s": round(res_s, 4),
                "r_combined": round(r_comb_c, 4),
                "r_fvx": round(r_fvx_c, 4),
                "r_fcx": round(r_fcx_c, 4),
                "r_mag": round(r_mag_c, 4),
                "r_fvy": round(r_fvy_c, 4),
                "solved_camera_yaw_deg": round(cam_yaw_deg, 2),
                **trim_info,
            }

            # Render visual sync contact sheet (extract frames directly from trimmed MP4 when trimmed!)
            frame_src = trimmed_path if (do_trim and trimmed_path.is_file()) else Path(v["path"])
            frame_off = 0.0 if (do_trim and trimmed_path.is_file()) else t_vid_start
            render_verify_sheet(
                out_jpg=sheet_path,
                frame_source_mp4=frame_src,
                frame_source_offset_s=frame_off,
                take_meta=take_entry,
                pos_24=item["pos_24"],
                cam_right_yaw_deg=cam_yaw_deg,
                delta_grid_s=delta_grid_s,
                take_r_comb=curves["r_comb"],
                vid_r_joint=joint_curve,
                vid_fvx_seg=seg_fvx,
                skel_vproj=v_proj,
                vid_fmag_seg=seg_fmag,
                skel_spd=item["tsig"]["spd"],
            )
            vid_take_entries.append(take_entry)

        # Verify zero temporal overlap between clips from the same video
        clip_spans.sort(key=lambda x: x[0])
        overlap_ok = True
        min_gap_s = None
        for a, b in zip(clip_spans[:-1], clip_spans[1:]):
            gap = b[0] - a[1]
            min_gap_s = gap if min_gap_s is None else min(min_gap_s, gap)
            if gap < 0.0:
                overlap_ok = False
                print(f"  [ERROR] Temporal overlap between {a[2]} and {b[2]}: gap={gap:.3f}s!", flush=True)

        for e in vid_take_entries:
            e["overlap_ok"] = overlap_ok
        take_reports.extend(vid_take_entries)

        video_reports.append({
            "filename": v["filename"],
            "source_video_path": str(Path(v["path"]).relative_to(REPO_ROOT)),
            "duration_s": round(v["duration_s"], 4),
            "creation_time_utc": v["creation_time_utc"],
            "T_vid0_meta_unix": round(v["t0_meta_unix"], 4),
            "T_vid0_exact_unix": round(t_vid0_exact, 4),
            "delta_t_vid_s": round(delta_t_vid_s, 4),
            "meta_minus_filename_s": round(v["meta_minus_filename_s"], 4) if v["meta_minus_filename_s"] is not None else None,
            "joint_peak_score": round(joint_peak_score, 4),
            "takes_count": len(vtakes),
            "max_abs_residual_s": round(max_abs_res, 4),
            "min_inter_take_gap_s": round(min_gap_s, 3) if min_gap_s is not None else None,
            "overlap_ok": overlap_ok,
        })

    take_reports.sort(key=lambda x: x["idx"])
    manifest = {
        "obj_cls": obj_cls,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "trimmed": bool(do_trim),
        "total_takes": len(take_reports),
        "videos": video_reports,
        "takes": take_reports,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / f"manifest_{obj_cls}.json"
    fd, tmp_json = tempfile.mkstemp(prefix=f".tmp_manifest_{obj_cls}_", suffix=".json", dir=str(out_dir))
    os.close(fd)
    try:
        with open(tmp_json, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        os.replace(tmp_json, str(manifest_path))
    except Exception:
        if os.path.exists(tmp_json):
            os.remove(tmp_json)
        raise

    print(f"\n[OK] Wrote {manifest_path.relative_to(REPO_ROOT)} ({len(take_reports)} takes)", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync and frame-accurately trim third-person capture videos to IMUHOI .pt takes."
    )
    parser.add_argument(
        "--obj",
        required=True,
        choices=list(ALL_OBJ_CLASSES) + ["all"],
        help="Object class slice to process (or 'all').",
    )
    parser.add_argument(
        "--summary-json",
        default="demo/captures/online_inference_summary.json",
        help="Path to online_inference_summary.json.",
    )
    parser.add_argument(
        "--raw-video-root",
        default="demo/captures/videos/capture",
        help="Root directory of raw capture MP4 videos.",
    )
    parser.add_argument(
        "--out-dir",
        default="demo/captures/videos/capture_trimmed",
        help="Output directory for trimmed MP4 clips and per-class manifests.",
    )
    parser.add_argument(
        "--verify-dir",
        default="demo/captures/videos/capture_trimmed/verify_sheets",
        help="Output directory for visual sync verification contact sheets.",
    )
    parser.add_argument(
        "--no-trim",
        action="store_true",
        help="Run alignment and render contact sheets from source videos without trimming MP4s.",
    )
    args = parser.parse_args()

    summary_path = (REPO_ROOT / args.summary_json) if not os.path.isabs(args.summary_json) else Path(args.summary_json)
    raw_root = (REPO_ROOT / args.raw_video_root) if not os.path.isabs(args.raw_video_root) else Path(args.raw_video_root)
    out_dir = (REPO_ROOT / args.out_dir) if not os.path.isabs(args.out_dir) else Path(args.out_dir)
    verify_dir = (REPO_ROOT / args.verify_dir) if not os.path.isabs(args.verify_dir) else Path(args.verify_dir)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    takes = summary["takes"]
    classes = list(ALL_OBJ_CLASSES) if args.obj == "all" else [args.obj]

    for cls in classes:
        process_object_class(
            obj_cls=cls,
            summary_takes=takes,
            raw_video_root=raw_root,
            out_dir=out_dir,
            verify_dir=verify_dir,
            do_trim=not args.no_trim,
        )


if __name__ == "__main__":
    main()
