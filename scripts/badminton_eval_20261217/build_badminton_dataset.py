#!/usr/bin/env python3
"""Build clean, lossless 60Hz->30Hz badminton evaluation sequences for IMU-HOI++.

Read-only with respect to D:\\a_WORK\\Projects\\PhD\\tasks\\badminton.
Outputs all artifacts under outputs/badminton_eval_20261217/{data,gt_sanity}/.

Key fixes over legacy output/imuhoi_realtime/*.pt:
1. Uses full 60.00 Hz Xsens MVN recordings (mvn_pose_segments.csv / cached
   xsens_mvn_udp_smplh.pt) instead of stale-dropped realtime.pt (~13-14 Hz).
2. Fixes inverted TB100 linear acceleration sign: TB100 outputs negative specific
   force (g - a_linear, resting at [0, -1g, 0]), so +a_linear = -(acc - g_med)*9.80665.
3. Unifies obj_rot and obj_imu[:, 3:9] to the consistent R_sensor world frame
   (matching the handle-centered racket_handle_centered.obj mesh).
4. Applies IMU-HOI canonical floor grounding on lowest foot joint [7, 8, 10, 11]
   so feet rest on y=0 and ankles stay above HumanPoseModule's 0.03 m floor clamp.
5. Cleans tactile contact (fills <0.8 s mid-swing false-negative dropouts, refines
   pickup/putdown edges to eliminate 5.5 Hz polling teleport jumps) and builds
   palm-anchored (obj_trans_gt_palm) and handle-butt (obj_trans_gt_butt) GT tracks.
6. Optional Plan A (--arm_1dof_elbow): anatomical 1-DOF Y-hinge elbow factorization
   on both arms (L: 16->18->20, R: 17->19->21) preserving exact 3D joint positions
   (< 1e-4 m) and exact world hand/wrist orientations (< 1e-5), with smoothstep
   blending over elbow flexion [5 deg, 20 deg] so bent elbows match IMU-HOI's
   1-DOF training convention while straight-to-bent transitions remain smooth.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

IMUHOI_ROOT = Path(__file__).resolve().parents[2]
BADMINTON_ROOT = IMUHOI_ROOT.parent / "badminton"
BODY_MODEL_PATH = IMUHOI_ROOT.parent.parent / "datasets/smpl_models/smplh/neutral/model.npz"

for _p in (str(IMUHOI_ROOT), str(BADMINTON_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from configs import FRAME_RATE, _SENSOR_POS_INDICES, _SENSOR_ROT_INDICES  # noqa: E402
from dataset.dataset_IMUHOI import _build_human_imu_root  # noqa: E402
from process.preprocess import (  # noqa: E402
    OBJ_MOVE_MIN_RUN_FRAMES,
    compute_object_movement_mask,
    remove_short_contact_runs,
)
from utils.human_pose import SMPLH_PALM_JOINT_INDICES  # noqa: E402
from utils.rotation_conversions import matrix_to_rotation_6d  # noqa: E402
from utils.utils import _smooth_acceleration  # noqa: E402

from bmcap.imuhoi.convert import (  # noqa: E402
    GRAVITY,
    OBJECT_GRAVITY_CALIBRATION_S,
    PRESSURE_THRESHOLD_G,
    PRESSURE_TIMEOUT_S,
    RACKET_INIT_TO_HUMAN,
    _global_rotations,
    _make_target_time,
    _pressure_active,
    _quat_wxyz_to_matrix,
    _resample_linear,
    _resample_matrix,
    _resample_rotvec,
    _right_palm_position,
    _sorted_unique_time,
)
from bmcap.paths import DEFAULT_RACKET_OBJ  # noqa: E402
from bmcap.racket_mesh import load_prepare_racket_mesh  # noqa: E402
from bmcap.smplh import (  # noqa: E402
    body_model_output_tensor,
    call_body_model,
    create_body_model,
)
from bmcap.xsens.retarget import (  # noqa: E402
    FINGER_SWING_POSITION_PAIRS,
    RetargetConfig,
    THUMB_SWING_POSITION_PAIRS,
    load_mvn_pose_sequence,
    retarget_sequence,
)

TARGET_FPS = float(FRAME_RATE)  # 30.0
BUTT_Z_OFFSET_M = 0.07
MAX_DROPOUT_FILL_S = 0.8
RIGHT_PALM_5J = [21, 37, 40, 43, 46]
SMPL_PARENTS_22 = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]

SEQUENCE_SPECS = [
    {
        "rec_name": "20260730_201248",
        "out_name": "20260730_201248_f2250_3200",
        "slice_inclusive": (2250, 3200),
    },
    {
        "rec_name": "20260730_202329",
        "out_name": "20260730_202329",
        "slice_inclusive": None,
    },
    {
        "rec_name": "20260730_202440",
        "out_name": "20260730_202440",
        "slice_inclusive": None,
    },
]


def export_canonical_racket_obj(out_path: Path) -> Dict[str, object]:
    """Export handle-centered, R_sensor-aligned Racket.obj in meters."""
    mesh = load_prepare_racket_mesh(
        obj_path=DEFAULT_RACKET_OBJ,
        face_budget=8000,
        align_roll=0.0,
        align_pitch=0.0,
        align_yaw=0.0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        fp.write("# Canonical badminton racket mesh in meters, R_sensor frame\n")
        fp.write("# Origin = handle_center (9 cm from butt cap); +Z = head->butt, XOZ = string bed\n")
        for v in mesh.vertices:
            fp.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for f in mesh.faces:
            fp.write(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}\n")
    vmin = mesh.vertices.min(axis=0).tolist()
    vmax = mesh.vertices.max(axis=0).tolist()
    print(
        f"[MESH] Saved {out_path} | verts={mesh.vertices.shape[0]} faces={mesh.faces.shape[0]} "
        f"bbox_min={[round(x, 4) for x in vmin]} bbox_max={[round(x, 4) for x in vmax]}"
    )
    return {
        "num_vertices": int(mesh.vertices.shape[0]),
        "num_faces": int(mesh.faces.shape[0]),
        "bbox_min_m": vmin,
        "bbox_max_m": vmax,
    }


def _sample_wall_times(pose_csv: Path) -> Dict[int, float]:
    """Read first host_wall_ts_s for every MVN sample_counter."""
    out: Dict[int, float] = {}
    with pose_csv.open("r", newline="", encoding="utf-8") as fp:
        reader = csv.reader(fp)
        header = next(reader)
        i_sample = header.index("sample_counter")
        i_wall = header.index("host_wall_ts_s")
        for row in reader:
            if not row:
                continue
            sample = int(float(row[i_sample]))
            if sample not in out:
                out[sample] = float(row[i_wall])
    return out


def _fit_lower_envelope_linear(
    hw_s: np.ndarray,
    wall_s: np.ndarray,
    n_bins: int = 25,
    q: float = 5.0,
) -> Tuple[np.ndarray, float, float, np.ndarray]:
    """Fit t_emit = slope * hw_s + intercept to the binned lower envelope of wall_s.

    Host receive timestamps satisfy wall_s = t_emit + latency (>= 0), so the lower
    envelope (q-th percentile per bin) rejects OS/serial/UDP stalls while fitting
    any hardware crystal clock drift (e.g. TB100 ~ -2720 ppm).
    """
    hw_s = np.asarray(hw_s, dtype=np.float64)
    wall_s = np.asarray(wall_s, dtype=np.float64)
    edges = np.linspace(hw_s[0], hw_s[-1], n_bins + 1)
    slope = 1.0
    intercept = float(np.percentile(wall_s - hw_s, q))
    for _ in range(3):
        bx: List[float] = []
        by: List[float] = []
        for k in range(n_bins):
            m = (hw_s >= edges[k]) & (hw_s <= edges[k + 1])
            if int(m.sum()) >= 5:
                resid = wall_s[m] - slope * hw_s[m]
                bx.append(float(np.median(hw_s[m])))
                by.append(float(np.percentile(resid, q)))
        bx_arr = np.asarray(bx, dtype=np.float64)
        by_arr = np.asarray(by, dtype=np.float64)
        A = np.column_stack([bx_arr, np.ones_like(bx_arr)])
        coef, _, _, _ = np.linalg.lstsq(A, by_arr, rcond=None)
        err = by_arr - (A @ coef)
        mad = max(1e-4, float(np.median(np.abs(err - np.median(err)))))
        keep = np.abs(err - np.median(err)) <= 3.0 * mad
        if int(keep.sum()) >= 4:
            coef, _, _, _ = np.linalg.lstsq(A[keep], by_arr[keep], rcond=None)
        slope = slope + float(coef[0])
        intercept = float(coef[1])
    t_fit = slope * hw_s + intercept
    lat = wall_s - t_fit
    return t_fit, slope, intercept, lat


def load_lossless_xsens_60hz(
    rec_dir: Path,
    cache_dir: Path,
    body_model_path: Path,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Load full 60Hz SMPL-H retarget using exact 60.000 Hz hardware sample_counter clock."""
    xsens_dir = rec_dir / "xsens_mvn_udp"
    pose_csv = xsens_dir / "mvn_pose_segments.csv"
    existing_full_pt = rec_dir / "xsens_mvn_udp_smplh.pt"
    local_cache_pt = cache_dir / f"{rec_dir.name}_xsens60_smplh.pt"

    if existing_full_pt.is_file():
        print(f"[XSENS60] Loading pre-cached {existing_full_pt}")
        data = torch.load(existing_full_pt, map_location="cpu")
        source_desc = str(existing_full_pt)
    elif local_cache_pt.is_file():
        print(f"[XSENS60] Loading local cache {local_cache_pt}")
        data = torch.load(local_cache_pt, map_location="cpu")
        source_desc = str(local_cache_pt)
    else:
        t0 = time.perf_counter()
        print(f"[XSENS60] Retargeting full 60 Hz MVN from {pose_csv} ...")
        mvn_seq = load_mvn_pose_sequence(mvn_dir=xsens_dir, frame_stride=1, max_frames=None)
        # Sanitize any single-frame degenerate zero-length MVN finger phalange (e.g. 202329 f2263 left_middle2).
        repaired = 0
        for fi, fr in enumerate(mvn_seq.frames):
            for side, attr in (("left", "left_finger"), ("right", "right_finger")):
                fdict = getattr(fr, attr)
                bad_frame = False
                for jname, (s_seg, e_seg) in FINGER_SWING_POSITION_PAIRS.items():
                    if jname.startswith(side) and s_seg in fdict and e_seg in fdict:
                        if float(np.linalg.norm(fdict[e_seg].pos_m - fdict[s_seg].pos_m)) < 1e-5:
                            bad_frame = True
                            break
                if not bad_frame:
                    for jname, (s_seg, e_seg, _) in THUMB_SWING_POSITION_PAIRS.items():
                        if jname.startswith(side) and s_seg in fdict and e_seg in fdict:
                            if float(np.linalg.norm(fdict[e_seg].pos_m - fdict[s_seg].pos_m)) < 1e-5:
                                bad_frame = True
                                break
                if bad_frame:
                    donor_idx = fi - 1 if fi > 0 else min(fi + 1, len(mvn_seq.frames) - 1)
                    setattr(fr, attr, dict(getattr(mvn_seq.frames[donor_idx], attr)))
                    repaired += 1
        if repaired:
            print(f"[XSENS60] Repaired {repaired} degenerate finger-segment frame(s) from neighbor frame")
        t1 = time.perf_counter()
        data = retarget_sequence(
            sequence=mvn_seq,
            body_model_path=body_model_path,
            num_betas=16,
            device=device,
            config=RetargetConfig(arm_correction="none", arm_twist_filter="none"),
        )
        t2 = time.perf_counter()
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Save compact retarget cache in IMUHOI outputs (read-only on badminton/).
        compact_cache = {
            k: data[k]
            for k in (
                "pose",
                "trans",
                "root_orient",
                "pose_body",
                "pose_hand",
                "betas",
                "fps",
                "sample_counter",
                "time_code_ms",
            )
            if k in data
        }
        torch.save(compact_cache, local_cache_pt)
        print(
            f"[XSENS60] Retargeted {data['pose'].shape[0]} frames "
            f"(csv={t1 - t0:.1f}s, retarget={t2 - t1:.1f}s) -> {local_cache_pt}"
        )
        source_desc = f"offline_retarget({pose_csv})"

    sample_wall = _sample_wall_times(pose_csv)
    samples = np.asarray(data["sample_counter"], dtype=np.int64)
    wall_raw = np.array([sample_wall.get(int(s), np.nan) for s in samples], dtype=np.float64)
    pose = np.asarray(data["pose"], dtype=np.float32)
    trans = np.asarray(data["trans"], dtype=np.float32)
    if pose.ndim != 2 or pose.shape[1] != 156:
        raise ValueError(f"Expected 156-dim SMPL-H pose, got {pose.shape}")

    # Sort/deduplicate by hardware sample_counter (NOT bursty host_wall_ts_s).
    order = np.argsort(samples, kind="stable")
    samples = samples[order]
    wall_raw = wall_raw[order]
    pose = pose[order]
    trans = trans[order]
    finite = np.isfinite(wall_raw)
    samples, wall_raw, pose, trans = samples[finite], wall_raw[finite], pose[finite], trans[finite]
    keep = np.concatenate(([True], np.diff(samples) > 0))
    samples, wall_raw, pose, trans = samples[keep], wall_raw[keep], pose[keep], trans[keep]

    # Exact 60.000 Hz hardware clock anchored via 5th-percentile lower envelope of host_wall_ts_s.
    hw_s = (samples - samples[0]).astype(np.float64) / 60.0
    offset_s = float(np.percentile(wall_raw - hw_s, 5.0))
    time_s = offset_s + hw_s
    lat = wall_raw - time_s
    dt = np.diff(time_s)
    eff_fps = float((time_s.size - 1) / (time_s[-1] - time_s[0])) if time_s.size > 1 else 0.0
    print(
        f"[XSENS60] {rec_dir.name}: N={time_s.size} samples (ds_uniq={sorted(set(np.diff(samples).tolist()))}), "
        f"dur={time_s[-1] - time_s[0]:.2f}s (exact {eff_fps:.3f} Hz), "
        f"wall_stall_max={lat.max():.3f}s, dt_hw=[{dt.min():.5f}, {dt.max():.5f}]s"
    )
    return {
        "time_s": time_s,
        "pose": pose,
        "trans": trans,
        "sample_counter": samples,
        "source_fps": eff_fps,
        "source_desc": source_desc,
        "wall_latency_stats_s": [round(float(x), 4) for x in np.percentile(lat, [1, 5, 50, 95, 100])],
    }


def load_object_imu_csv_with_stats(path: Path) -> Dict[str, object]:
    """Load dual_sensor/imu.csv filtering imu_crc_ok == 1 and reconstructing hardware device clock."""
    dev_us_list: List[int] = []
    wall_s_list: List[float] = []
    acc_g: List[List[float]] = []
    quat_wxyz: List[List[float]] = []
    total_rows = 0
    bad_crc_dropped = 0
    nonfinite_dropped = 0

    with path.open("r", newline="", encoding="utf-8-sig") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            total_rows += 1
            if row.get("imu_crc_ok", "1") not in ("", "1", "True", "true"):
                bad_crc_dropped += 1
                continue
            try:
                dev_us = int(row["imu_device_ts_us"])
                vals = [
                    float(row["imu_host_wall_ts_s"]),
                    float(row["imu_ax_g"]),
                    float(row["imu_ay_g"]),
                    float(row["imu_az_g"]),
                    float(row["imu_qw"]),
                    float(row["imu_qx"]),
                    float(row["imu_qy"]),
                    float(row["imu_qz"]),
                ]
            except (TypeError, ValueError):
                nonfinite_dropped += 1
                continue
            if not np.isfinite(vals).all():
                nonfinite_dropped += 1
                continue
            dev_us_list.append(dev_us)
            wall_s_list.append(vals[0])
            acc_g.append(vals[1:4])
            quat_wxyz.append(vals[4:8])

    dev_us_np = np.asarray(dev_us_list, dtype=np.int64)
    wall_s_np = np.asarray(wall_s_list, dtype=np.float64)
    acc_np = np.asarray(acc_g, dtype=np.float32)
    quat_np = np.asarray(quat_wxyz, dtype=np.float32)

    # Sort & deduplicate by hardware imu_device_ts_us (recovering dwall==0 buffered packets!).
    dwall0_recovered = int((np.diff(wall_s_np) == 0.0).sum())
    order = np.argsort(dev_us_np, kind="stable")
    dev_us_np, wall_s_np, acc_np, quat_np = dev_us_np[order], wall_s_np[order], acc_np[order], quat_np[order]
    keep = np.concatenate(([True], np.diff(dev_us_np) > 0))
    dev_us_np, wall_s_np, acc_np, quat_np = dev_us_np[keep], wall_s_np[keep], acc_np[keep], quat_np[keep]

    hw_s = (dev_us_np - dev_us_np[0]).astype(np.float64) * 1e-6
    time_np, slope, intercept, lat = _fit_lower_envelope_linear(hw_s, wall_s_np, n_bins=25, q=5.0)
    print(
        f"[TB100] {path.parent.parent.name}: N={time_np.size} (bad_crc={bad_crc_dropped}, "
        f"recovered_dwall0={dwall0_recovered}), clock_slope={slope:.7f} ({(slope - 1.0) * 1e6:+.1f} ppm), "
        f"wall_stall_max={lat.max():.3f}s"
    )
    return {
        "time_s": time_np,
        "acc_human_g": acc_np,
        "quat_wxyz": quat_np,
        "total_rows": total_rows,
        "bad_crc_dropped": bad_crc_dropped,
        "nonfinite_dropped": nonfinite_dropped,
        "dwall0_recovered": dwall0_recovered,
        "clock_slope": float(slope),
        "clock_drift_ppm": round(float((slope - 1.0) * 1e6), 2),
        "wall_latency_stats_s": [round(float(x), 4) for x in np.percentile(lat, [1, 5, 50, 95, 100])],
    }


def load_pressure_csv_with_stats(path: Path) -> Dict[str, object]:
    """Load dual_sensor/pressure.csv filtering checksum_ok == 1."""
    time_s: List[float] = []
    peak_g: List[float] = []
    total_rows = 0
    bad_checksum_dropped = 0
    with path.open("r", newline="", encoding="utf-8-sig") as fp:
        reader = csv.reader(fp)
        next(reader, None)
        for row in reader:
            total_rows += 1
            if len(row) < 259 or row[2] not in ("", "1", "True", "true"):
                bad_checksum_dropped += 1
                continue
            try:
                ts = float(row[1])
                vals = np.asarray([float(v) for v in row[3:259]], dtype=np.float32)
            except (TypeError, ValueError):
                bad_checksum_dropped += 1
                continue
            if not np.isfinite(ts) or not np.isfinite(vals).all():
                bad_checksum_dropped += 1
                continue
            time_s.append(ts)
            peak_g.append(float(vals.max()))
    time_np, peak_np = _sorted_unique_time(
        np.asarray(time_s, dtype=np.float64),
        np.asarray(peak_g, dtype=np.float32),
    )
    return {
        "time_s": time_np,
        "peak_g": peak_np,
        "total_rows": total_rows,
        "bad_checksum_dropped": bad_checksum_dropped,
    }


def calibrate_tb100_fixed_sign(
    time_s: np.ndarray,
    rotations_human: np.ndarray,
    acc_human_g: np.ndarray,
    gravity_calibration_s: float = OBJECT_GRAVITY_CALIBRATION_S,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Calibrate TB100 frame and extract POSITIVE world linear acceleration (+a_linear).

    TB100 outputs negative specific force: a_meas = g_world - a_linear, resting near
    [0, -1g, 0] in SMPL Y-up. Therefore:
        +a_linear = -(acc_calibrated_g - gravity_g) * 9.80665
    """
    frame_correction = np.matmul(RACKET_INIT_TO_HUMAN, rotations_human[0].T)
    rot_cal = np.matmul(frame_correction[None, :, :], rotations_human).astype(np.float32)
    acc_cal_g = np.einsum("ij,tj->ti", frame_correction, acc_human_g).astype(np.float32)

    cal_mask = time_s <= float(time_s[0]) + float(gravity_calibration_s)
    if not np.any(cal_mask):
        cal_mask = np.zeros(time_s.shape[0], dtype=bool)
        cal_mask[0] = True
    cal_acc = acc_cal_g[cal_mask]
    gravity_g = np.median(cal_acc, axis=0).astype(np.float32)
    g_norm = float(np.linalg.norm(gravity_g))
    if not (0.8 <= g_norm <= 1.2):
        raise ValueError(f"Implausible gravity calibration norm={g_norm:.4f}g vec={gravity_g.tolist()}")
    if gravity_g[1] > -0.8:
        raise ValueError(
            f"Expected negative-Y gravity_g (TB100 negative specific force), got {gravity_g.tolist()}"
        )

    # CRITICAL FIX: negate (acc_cal_g - gravity_g) to obtain +a_linear (m/s^2).
    linear_acc_mps2 = (-(acc_cal_g - gravity_g[None, :]) * GRAVITY).astype(np.float32)
    corr_deg = float(np.degrees(Rotation.from_matrix(frame_correction).magnitude()))
    cal_std_g = cal_acc.std(axis=0).astype(np.float32)
    return rot_cal, linear_acc_mps2, gravity_g, corr_deg, cal_std_g


def clean_tactile_and_build_object_gt(
    raw_contact: np.ndarray,
    rhand_palm_5j: np.ndarray,
    obj_rot: np.ndarray,
    obj_acc_mps2: np.ndarray,
    pressure_peak_at_frame: np.ndarray,
    fps: float = TARGET_FPS,
    max_gap_s: float = MAX_DROPOUT_FILL_S,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """Clean mid-swing dropouts, refine pickup/putdown edges, and build GT object tracks."""
    T = int(raw_contact.shape[0])
    cleaned = raw_contact.astype(bool).copy()
    max_gap_frames = int(round(max_gap_s * fps))

    # 1. Fill mid-sequence False gaps strictly shorter than max_gap_s (<24 frames).
    filled_gaps: List[Tuple[int, int]] = []
    if cleaned.any():
        idx = np.where(cleaned)[0]
        first_raw, last_raw = int(idx[0]), int(idx[-1])
        # Find False runs strictly inside [first_raw, last_raw]
        inv = ~cleaned
        inv[:first_raw] = False
        inv[last_raw + 1 :] = False
        diffs = np.diff(np.concatenate(([0], inv.astype(np.int8), [0])))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0] - 1
        for s, e in zip(starts, ends):
            if (e - s + 1) < max_gap_frames:
                cleaned[s : e + 1] = True
                filled_gaps.append((int(s), int(e)))

    # 2. Compute per-frame angular speed (rad/s) and linear acc norm (m/s^2).
    rel = np.einsum("tji,tjk->tik", obj_rot[:-1], obj_rot[1:])
    ang_spd = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)))
    w_rad_s = np.concatenate([np.radians(ang_spd) * fps, [0.0]]).astype(np.float32)
    a_norm = np.linalg.norm(obj_acc_mps2, axis=-1).astype(np.float32)

    # 2b. Estimate quiet-racket pressure baseline and trim stuck-baseline leading/trailing
    #     dead-still stretches (e.g. 201248 where a taxel sits at ~190-217 g while the
    #     racket lies flat & motionless on the floor before pickup / after putdown).
    dead_still = (w_rad_s < 0.08) & (a_norm < 0.40) & np.isfinite(pressure_peak_at_frame)
    pressure_baseline_g = float(np.median(pressure_peak_at_frame[dead_still])) if int(dead_still.sum()) >= 20 else 0.0
    excess_p = pressure_peak_at_frame - pressure_baseline_g
    trimmed_lead_frames = 0
    trimmed_tail_frames = 0

    if cleaned.any() and pressure_baseline_g > 50.0:
        # Stuck pressure mat baseline detected: a frame in a sustained leading/trailing
        # stretch is unheld if it has no excess pressure above baseline (<40 g) AND the
        # racket IMU is motionless (w < 0.25 rad/s, a < 1.2 m/s^2).
        min_quiet_run = int(round(0.5 * fps))  # >= 0.5 s dead-quiet stretch
        active_imu_or_p = (
            (w_rad_s >= 0.25)
            | (a_norm >= 1.20)
            | (np.isfinite(excess_p) & (excess_p >= 40.0))
        )
        # Leading stuck-baseline trim
        if cleaned[0]:
            # Find first sustained active frame (where >=3 of next 10 frames are active)
            t_lead_end = 0
            for t in range(T):
                if active_imu_or_p[t] and int(active_imu_or_p[t : min(T, t + 10)].sum()) >= 3:
                    t_lead_end = t
                    break
            if t_lead_end >= min_quiet_run:
                cleaned[:t_lead_end] = False
                trimmed_lead_frames = int(t_lead_end)
        # Trailing stuck-baseline trim
        if cleaned[-1]:
            t_tail_start = T
            for t in range(T - 1, -1, -1):
                if active_imu_or_p[t] and int(active_imu_or_p[max(0, t - 9) : t + 1].sum()) >= 3:
                    t_tail_start = t + 1
                    break
            if (T - t_tail_start) >= min_quiet_run:
                cleaned[t_tail_start:] = False
                trimmed_tail_frames = int(T - t_tail_start)

    # 3. Refine leading pickup edge & trailing putdown edge (up to 0.5 s) so 5.5 Hz
    #    pressure polling lag does not create a teleport jump at pickup/putdown.
    held_idx = np.where(cleaned)[0]
    first_raw_idx = int(held_idx[0]) if held_idx.size else None
    last_raw_idx = int(held_idx[-1]) if held_idx.size else None
    pickup_frame = first_raw_idx
    putdown_frame = last_raw_idx
    max_edge_frames = int(round(0.5 * fps))  # 15 frames

    if pickup_frame is not None and pickup_frame > 0 and trimmed_lead_frames == 0:
        # Look backward up to 0.5s for the earliest frame where the racket is already
        # actively moving (||w|| > 0.35 rad/s or ||a|| > 1.5 m/s^2) as part of pickup.
        win_start = max(0, pickup_frame - max_edge_frames)
        active_pre = (w_rad_s[win_start:pickup_frame] > 0.35) | (a_norm[win_start:pickup_frame] > 1.5)
        if active_pre.any():
            # Walk back from pickup_frame allowing at most 2 quiet frames in the pickup ramp
            cur = pickup_frame
            quiet_run = 0
            best = pickup_frame
            while cur > win_start:
                cur -= 1
                if active_pre[cur - win_start]:
                    best = cur
                    quiet_run = 0
                else:
                    quiet_run += 1
                    if quiet_run > 2:
                        break
            pickup_frame = best
            cleaned[pickup_frame:first_raw_idx] = True

    if putdown_frame is not None and putdown_frame < T - 1 and trimmed_tail_frames == 0:
        # Look forward up to 0.5s for remaining settling frames before racket rests completely.
        win_end = min(T, putdown_frame + 1 + max_edge_frames)
        active_post = (w_rad_s[putdown_frame + 1 : win_end] > 0.25) | (
            np.isfinite(pressure_peak_at_frame[putdown_frame + 1 : win_end])
            & (pressure_peak_at_frame[putdown_frame + 1 : win_end] > 25.0)
            & (w_rad_s[putdown_frame + 1 : win_end] > 0.10)
        )
        if active_post.any():
            cur = putdown_frame
            quiet_run = 0
            best = putdown_frame
            while cur + 1 < win_end:
                cur += 1
                if active_post[cur - (putdown_frame + 1)]:
                    best = cur
                    quiet_run = 0
                else:
                    quiet_run += 1
                    if quiet_run > 3:
                        break
            putdown_frame = best
            cleaned[last_raw_idx + 1 : putdown_frame + 1] = True

    # 4. Build GT handle-center trajectory (obj_trans_gt_palm) and handle-butt (+7 cm).
    obj_trans_gt_palm = np.empty((T, 3), dtype=np.float32)
    if pickup_frame is None:
        obj_trans_gt_palm[:] = rhand_palm_5j[0]
    else:
        # Stationary lead-in anchored at exact resting pickup palm position (zero jump!).
        obj_trans_gt_palm[:pickup_frame] = rhand_palm_5j[pickup_frame]
        last_pos = rhand_palm_5j[pickup_frame].copy()
        for t in range(pickup_frame, T):
            if cleaned[t]:
                last_pos = rhand_palm_5j[t]
            obj_trans_gt_palm[t] = last_pos

    # Handle butt = handle center + R_sensor @ [0, 0, +0.07] (since +Z points head->butt).
    obj_trans_gt_butt = (obj_trans_gt_palm + obj_rot[:, :, 2] * BUTT_Z_OFFSET_M).astype(np.float32)

    # Transition step diagnostics (verify zero teleport jump).
    step_norms = np.linalg.norm(np.diff(obj_trans_gt_palm, axis=0), axis=-1)
    pickup_step_m = float(step_norms[pickup_frame - 1]) if (pickup_frame is not None and pickup_frame > 0) else 0.0
    pickup_next_step_m = (
        float(step_norms[pickup_frame]) if (pickup_frame is not None and pickup_frame < T - 1) else 0.0
    )
    putdown_step_m = (
        float(step_norms[putdown_frame]) if (putdown_frame is not None and putdown_frame < T - 1) else 0.0
    )
    info = {
        "raw_held_frames": int(raw_contact.sum()),
        "cleaned_held_frames": int(cleaned.sum()),
        "pressure_baseline_g": round(pressure_baseline_g, 2),
        "trimmed_lead_frames": trimmed_lead_frames,
        "trimmed_tail_frames": trimmed_tail_frames,
        "raw_first_held": first_raw_idx,
        "raw_last_held": last_raw_idx,
        "pickup_frame": pickup_frame,
        "putdown_frame": putdown_frame,
        "filled_mid_gaps": filled_gaps,
        "pickup_step_m": pickup_step_m,
        "pickup_next_step_m": pickup_next_step_m,
        "putdown_step_m": putdown_step_m,
        "max_obj_step_m": float(step_norms.max()) if step_norms.size else 0.0,
    }
    return cleaned, obj_trans_gt_palm, obj_trans_gt_butt, info


def _min_arc_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal-angle SO(3) rotation R such that R @ a = b (zero twist around a)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    if s < 1e-10:
        if c > 0.0:
            return np.eye(3, dtype=np.float64)
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        return Rotation.from_rotvec(math.pi * axis).as_matrix()
    K = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / (s * s))


def _rot_y_mat(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _triad_from_pair(a: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
    x = a / np.linalg.norm(a)
    z = np.cross(x, b)
    zn = float(np.linalg.norm(z))
    if zn < 1e-10:
        return None
    z /= zn
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _elbow_1dof_error_deg(R_loc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Geodesic distance (deg) from R_loc [T,3,3] to nearest pure Rot_Y(theta), plus theta (deg)."""
    th = np.arctan2(R_loc[:, 0, 2] - R_loc[:, 2, 0], R_loc[:, 0, 0] + R_loc[:, 2, 2])
    c, s = np.cos(th), np.sin(th)
    Ry = np.zeros_like(R_loc)
    Ry[:, 0, 0] = c
    Ry[:, 0, 2] = s
    Ry[:, 1, 1] = 1.0
    Ry[:, 2, 0] = -s
    Ry[:, 2, 2] = c
    diff = np.einsum("tji,tjk->tik", Ry, R_loc)
    tr = np.clip((np.trace(diff, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(tr)), np.degrees(th)


def get_neutral_rest_joints_22(body_model, device: torch.device) -> np.ndarray:
    """Return neutral zero-beta zero-pose SMPL-H rest joint coordinates [22, 3] (float64)."""
    with torch.no_grad():
        out = call_body_model(
            body_model,
            pose_body=torch.zeros((1, 63), device=device, dtype=torch.float32),
            pose_hand=torch.zeros((1, 90), device=device, dtype=torch.float32),
            betas=torch.zeros((1, 16), device=device, dtype=torch.float32),
            root_orient=torch.zeros((1, 3), device=device, dtype=torch.float32),
            trans=torch.zeros((1, 3), device=device, dtype=torch.float32),
        )
        j = body_model_output_tensor(out, "Jtr", "joints")[0, :22].detach().cpu().numpy().astype(np.float64)
    return j


def apply_anatomical_1dof_elbow_factorization(
    pose_52_3: np.ndarray,
    global_rot_22: np.ndarray,
    rest_joints_22: np.ndarray,
    flex_ramp_deg: Tuple[float, float] = (5.0, 20.0),
) -> np.ndarray:
    """Plan A: factor Xsens arm rotations onto anatomical 1-DOF Y-hinge elbows (both L & R).

    For each arm (L: 16->18->20, parent 13; R: 17->19->21, parent 14):
    - Uses exact SMPL-H neutral rest bone directions e_ua, e_fa so that:
      * R_sh_new @ e_ua == u_meas  (preserves 3D elbow position identically)
      * R_el_new @ e_fa == f_meas  (preserves 3D wrist position identically)
      * R_wr_new == R_wr_meas      (preserves world hand/wrist orientation and all 30 finger joints)
    - Solves exact pure Y-hinge flexion angle theta_exact satisfying
      e_ua . (Rot_Y(theta_exact) @ e_fa) == u_meas . f_meas, and twists R_sh around u_meas
      with a C1 smoothstep blend weight w(flex_mag) over [flex_ramp_deg[0], flex_ramp_deg[1]]:
      * At |flex| >= 20 deg (w=1): R_loc_el_new == Rot_Y(theta_exact) exactly (1DOF_err == 0 deg).
      * Near straight elbow (< 20 deg): smoothly blends toward measured shoulder twist while
        still stripping forearm supination twist via R_loc_el = min_arc_rot(Rot_Y(theta*) e_fa -> f_in_sh) @ Rot_Y(theta*).
    - Absorbs forearm pronation/supination cleanly into local wrist rotation R_loc_wr = R_el_new^T @ R_wr_meas.
    """
    pose_out = np.asarray(pose_52_3, dtype=np.float32).copy()
    R_g = np.asarray(global_rot_22, dtype=np.float64)
    T = int(pose_out.shape[0])
    e0_deg, e1_deg = float(flex_ramp_deg[0]), float(flex_ramp_deg[1])

    for side, (sh, el, wr, parent, sgn) in (
        ("L", (16, 18, 20, 13, -1.0)),
        ("R", (17, 19, 21, 14, +1.0)),
    ):
        e_ua = rest_joints_22[el] - rest_joints_22[sh]
        e_ua = e_ua / np.linalg.norm(e_ua)
        e_fa = rest_joints_22[wr] - rest_joints_22[el]
        e_fa = e_fa / np.linalg.norm(e_fa)

        x1, y1, z1 = float(e_ua[0]), float(e_ua[1]), float(e_ua[2])
        x2, y2, z2 = float(e_fa[0]), float(e_fa[1]), float(e_fa[2])
        r1 = math.hypot(x1, z1)
        r2 = math.hypot(x2, z2)
        phi0 = math.atan2(x1 * z2 - z1 * x2, x1 * x2 + z1 * z2)

        R_loc_sh_new = np.empty((T, 3, 3), dtype=np.float64)
        R_loc_el_new = np.empty((T, 3, 3), dtype=np.float64)
        R_loc_wr_new = np.empty((T, 3, 3), dtype=np.float64)

        for t in range(T):
            R_par = R_g[t, parent]
            R_sh_m = R_g[t, sh]
            R_el_m = R_g[t, el]
            R_wr_m = R_g[t, wr]

            u = R_sh_m @ e_ua
            f = R_el_m @ e_fa
            dot_uf = float(np.clip(np.dot(u, f), -1.0, 1.0))
            cos_term = float(np.clip((dot_uf - y1 * y2) / (r1 * r2), -1.0, 1.0))
            theta_exact = phi0 + sgn * math.acos(cos_term)
            flex_mag_deg = math.degrees(sgn * theta_exact)

            u_ramp = float(np.clip((flex_mag_deg - e0_deg) / (e1_deg - e0_deg), 0.0, 1.0))
            w = u_ramp * u_ramp * (3.0 - 2.0 * u_ramp)

            dpsi = 0.0
            if w > 0.0:
                v2 = _rot_y_mat(theta_exact) @ e_fa
                B_world = _triad_from_pair(u, f)
                B_rest = _triad_from_pair(e_ua, v2)
                if B_world is not None and B_rest is not None:
                    R_sh_1dof = B_world @ B_rest.T
                    rv = Rotation.from_matrix(R_sh_1dof @ R_sh_m.T).as_rotvec()
                    dpsi = float(np.dot(rv, u))
                else:
                    w = 0.0

            R_sh = Rotation.from_rotvec((w * dpsi) * u).as_matrix() @ R_sh_m
            f_in_sh = R_sh.T @ f
            theta_star = math.atan2(
                z2 * float(f_in_sh[0]) - x2 * float(f_in_sh[2]),
                x2 * float(f_in_sh[0]) + z2 * float(f_in_sh[2]),
            )
            Ry = _rot_y_mat(theta_star)
            R_res = _min_arc_rotation(Ry @ e_fa, f_in_sh)
            R_loc_el = R_res @ Ry
            R_el = R_sh @ R_loc_el

            R_loc_sh_new[t] = R_par.T @ R_sh
            R_loc_el_new[t] = R_loc_el
            R_loc_wr_new[t] = R_el.T @ R_wr_m

        pose_out[:, sh] = Rotation.from_matrix(R_loc_sh_new).as_rotvec().astype(np.float32)
        pose_out[:, el] = Rotation.from_matrix(R_loc_el_new).as_rotvec().astype(np.float32)
        pose_out[:, wr] = Rotation.from_matrix(R_loc_wr_new).as_rotvec().astype(np.float32)

    return pose_out


def _max_p99_ang_vel_rad_s(R_seq: np.ndarray, fps: float = TARGET_FPS) -> Tuple[float, float]:
    rel = np.matmul(R_seq[1:], R_seq[:-1].transpose(0, 2, 1))
    w = np.linalg.norm(Rotation.from_matrix(rel).as_rotvec(), axis=-1) * fps
    return round(float(np.percentile(w, 99)), 4), round(float(w.max()), 4)


def forward_smplh_full(
    body_model,
    pose_52_3: np.ndarray,
    trans: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
    return_vertices: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Forward canonical neutral zero-beta SMPL-H; return (joints_52, local_rot_22, global_rot_22, verts?)."""
    T = int(pose_52_3.shape[0])
    pose_t = torch.from_numpy(pose_52_3).to(device=device, dtype=torch.float32)
    trans_t = torch.from_numpy(trans).to(device=device, dtype=torch.float32)
    betas_t = torch.zeros((T, 16), device=device, dtype=torch.float32)

    from pytorch3d.transforms import axis_angle_to_matrix

    local_rot_22 = axis_angle_to_matrix(pose_t[:, :22]).detach().cpu().numpy().astype(np.float32)
    global_rot_22 = _global_rotations(local_rot_22, SMPL_PARENTS_22)

    joints_chunks: List[np.ndarray] = []
    verts_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, T, batch_size):
            end = min(start + batch_size, T)
            out = call_body_model(
                body_model,
                pose_body=pose_t[start:end, 1:22].reshape(end - start, 63),
                pose_hand=pose_t[start:end, 22:].reshape(end - start, 90),
                betas=betas_t[start:end],
                root_orient=pose_t[start:end, 0],
                trans=trans_t[start:end],
            )
            joints_chunks.append(body_model_output_tensor(out, "Jtr", "joints").detach().cpu().numpy().astype(np.float32))
            if return_vertices:
                verts_chunks.append(
                    body_model_output_tensor(out, "v", "vertices").detach().cpu().numpy().astype(np.float32)
                )
    joints_52 = np.concatenate(joints_chunks, axis=0)
    verts = np.concatenate(verts_chunks, axis=0) if return_vertices else None
    return joints_52, local_rot_22, global_rot_22, verts


def compute_acc_diagnostics(
    obj_acc_mps2: np.ndarray,
    rhand_palm_5j: np.ndarray,
    obj_rot: np.ndarray,
    rhand_contact: np.ndarray,
    fps: float = TARGET_FPS,
) -> Dict[str, object]:
    """Verify +a_obj correlation and RMSE against kinematic palm / butt acceleration while held."""
    tri = np.array([1, 2, 3, 4, 3, 2, 1], dtype=np.float32)
    tri /= tri.sum()
    a_filt = np.column_stack([np.convolve(obj_acc_mps2[:, k], tri, mode="same") for k in range(3)])
    m = rhand_contact.astype(bool)
    out: Dict[str, object] = {}
    for label, z_off in (("palm", 0.0), ("butt_7cm", BUTT_Z_OFFSET_M)):
        p = rhand_palm_5j + obj_rot[:, :, 2] * z_off
        a_kin = _smooth_acceleration(torch.from_numpy(p), fps, smooth_n=4).numpy()
        if m.sum() >= 10:
            corr_raw = [round(float(np.corrcoef(obj_acc_mps2[m, k], a_kin[m, k])[0, 1]), 4) for k in range(3)]
            corr_filt = [round(float(np.corrcoef(a_filt[m, k], a_kin[m, k])[0, 1]), 4) for k in range(3)]
            rmse_raw = float(np.sqrt(np.mean((obj_acc_mps2[m] - a_kin[m]) ** 2)))
            rmse_filt = float(np.sqrt(np.mean((a_filt[m] - a_kin[m]) ** 2)))
        else:
            corr_raw = [float("nan")] * 3
            corr_filt = [float("nan")] * 3
            rmse_raw = float("nan")
            rmse_filt = float("nan")
        out[label] = {
            "corr_xyz_raw": corr_raw,
            "corr_mean_raw": round(float(np.mean(corr_raw)), 4),
            "rmse_raw_mps2": round(rmse_raw, 4),
            "corr_xyz_matched_filter": corr_filt,
            "corr_mean_matched_filter": round(float(np.mean(corr_filt)), 4),
            "rmse_matched_filter_mps2": round(rmse_filt, 4),
        }
    return out


def render_gt_sanity_png(
    seq_data: Dict[str, object],
    verts: np.ndarray,
    human_faces: np.ndarray,
    racket_obj_path: Path,
    out_png: Path,
    renderer,
) -> List[int]:
    """Render a 6-frame GT sanity contact sheet using badminton's aitviewer headless style."""
    from bmcap.racket_mesh import load_obj_mesh
    from bmcap.viz.imuhoi_figure import (
        FrameGeometry,
        FigureContent,
        HAND_CONTACT_RADIUS,
        Marker,
        RHAND_CONTACT_COLOR,
        add_figure_to_scene,
        content_points,
        crop_to_content,
        fit_camera,
        heading_yaw,
        _yaw_matrix,
    )

    T = int(seq_data["pose"].shape[0])
    fps = float(seq_data["frame_rate"])
    joints_22 = seq_data["position_global_full_gt_world"].numpy()
    palm5 = seq_data["rhand_palm_5j"].numpy()
    obj_trans = seq_data["obj_trans_gt_palm"].numpy()
    obj_rot = seq_data["obj_rot"].numpy()
    grip = seq_data["rhand_contact"].numpy().astype(bool)

    # Pick 6 informative frames: cover lead-in (if any), pickup, fast swing burst (3 frames), and late/tail.
    rel = np.einsum("tji,tjk->tik", obj_rot[:-1], obj_rot[1:])
    speed = np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)) * fps
    speed = np.concatenate([speed, speed[-1:]])
    smooth = np.convolve(speed, np.ones(5) / 5.0, mode="same")
    peak = int(np.argmax(np.where(grip, smooth, -np.inf))) if grip.any() else T // 2

    held_idx = np.where(grip)[0]
    first_h = int(held_idx[0]) if held_idx.size else 0
    last_h = int(held_idx[-1]) if held_idx.size else T - 1

    cand: List[int] = []
    if first_h >= 15:
        cand.append(first_h // 2)  # stationary lead-in
        cand.append(min(T - 1, first_h + 6))   # pickup
    else:
        cand.append(max(0, peak - 24))
        cand.append(max(0, peak - 12))
    # 3 frames around peak swing
    cand.extend([
        int(np.clip(peak - 8, 0, T - 1)),
        int(np.clip(peak, 0, T - 1)),
        int(np.clip(peak + 8, 0, T - 1)),
    ])
    if last_h < T - 20:
        cand.append(min(T - 1, last_h + 20))  # put-down tail
    else:
        cand.append(min(T - 1, max(peak + 20, T - 45)))
    frames = sorted(set(int(np.clip(f, 0, T - 1)) for f in cand))
    while len(frames) < 6:
        frames.append(min(T - 1, frames[-1] + 10))
        frames = sorted(set(frames))
    frames = frames[:6]

    rmesh = load_obj_mesh(racket_obj_path)
    r_local = rmesh.vertices.astype(np.float32)
    r_faces = rmesh.faces.astype(np.int64)

    yaw = math.radians(-20.0) - heading_yaw(seq_data["pose"][frames[min(2, len(frames) - 1)], :3].numpy())
    rot_cam = _yaw_matrix(yaw)

    placed: List[FrameGeometry] = []
    for t in frames:
        pelvis = joints_22[t, 0]
        shift = np.array([pelvis[0], 0.0, pelvis[2]], dtype=np.float32)

        def place(pts: np.ndarray) -> np.ndarray:
            return (np.asarray(pts, dtype=np.float32) - shift) @ rot_cam.T

        r_world = r_local @ obj_rot[t].T + obj_trans[t]
        markers = []
        if grip[t]:
            markers.append(Marker(place(palm5[t]), RHAND_CONTACT_COLOR, HAND_CONTACT_RADIUS, "RHandContact"))
        placed.append(
            FrameGeometry(
                frame=t,
                human=place(verts[t]),
                racket=place(r_world),
                gripped=bool(grip[t]),
                markers=markers,
            )
        )

    spacing = max(float(f.human[:, 0].max() - f.human[:, 0].min()) for f in placed) + 0.30
    for k, f in enumerate(placed):
        offset = np.array([k * spacing, 0.0, 0.0], dtype=np.float32)
        f.human = f.human + offset
        f.racket = f.racket + offset
        for m in f.markers:
            m.position = m.position + offset

    content = FigureContent(str(seq_data["seq_name"]), placed, human_faces, r_faces, float(spacing))
    width, height = renderer.window_size
    position, target = fit_camera(content_points(content), width, height, elevation_deg=12.0, azimuth_deg=0.0)
    nodes = add_figure_to_scene(renderer.scene, content, alpha_gradient=False)
    renderer.scene.camera.position = position
    renderer.scene.camera.target = target
    out_png.parent.mkdir(parents=True, exist_ok=True)
    renderer.save_frame(str(out_png))
    crop_to_content(out_png)
    for node in nodes:
        renderer.scene.remove(node)
    print(f"[SANITY_PNG] {out_png} | frames={frames}")
    return frames


def build_sequence(
    spec: Dict[str, object],
    data_dir: Path,
    sanity_dir: Path,
    cache_dir: Path,
    racket_obj_path: Path,
    body_model,
    device: torch.device,
    renderer,
    arm_1dof_elbow: bool = False,
    rest_joints_22: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    rec_name = str(spec["rec_name"])
    out_name = str(spec["out_name"])
    slice_inclusive = spec["slice_inclusive"]
    rec_dir = BADMINTON_ROOT / "output/realtime_timeline_sync" / rec_name

    print(
        f"\n==================== Building {out_name} (from {rec_name}, arm_1dof_elbow={arm_1dof_elbow}) ===================="
    )
    xsens = load_lossless_xsens_60hz(rec_dir, cache_dir, BODY_MODEL_PATH, device)
    imu_raw = load_object_imu_csv_with_stats(rec_dir / "dual_sensor/imu.csv")
    pressure_raw = load_pressure_csv_with_stats(rec_dir / "dual_sensor/pressure.csv")

    full_target_time = _make_target_time(xsens["time_s"], imu_raw["time_s"], TARGET_FPS)
    full_T = int(full_target_time.size)

    # Determine working padded window (avoids boundary artifacts in _smooth_acceleration(smooth_n=4)).
    if slice_inclusive is not None:
        s0, s1 = int(slice_inclusive[0]), int(slice_inclusive[1])
        pad = 8
        p0 = max(0, s0 - pad)
        p1 = min(full_T, s1 + 1 + pad)
        work_time = full_target_time[p0:p1]
        local_start = s0 - p0
        local_stop = s1 + 1 - p0
    else:
        s0, s1 = 0, full_T - 1
        p0, p1 = 0, full_T
        work_time = full_target_time
        local_start, local_stop = 0, full_T

    # Resample lossless 60Hz SMPL-H onto work_time @ 30 Hz.
    pose_src = xsens["pose"].reshape(-1, 52, 3)
    pose_work = _resample_rotvec(xsens["time_s"], pose_src, work_time)
    trans_work = _resample_linear(xsens["time_s"], xsens["trans"], work_time)

    sl = slice(local_start, local_stop)

    # Optional Plan A: anatomical 1-DOF elbow factorization on padded work_time (BEFORE IMU synthesis!).
    orig_work_diag: Optional[Dict[str, np.ndarray]] = None
    if arm_1dof_elbow:
        if rest_joints_22 is None:
            rest_joints_22 = get_neutral_rest_joints_22(body_model, device)
        joints_52_orig_w, local_rot_22_orig_w, global_rot_22_orig_w, _ = forward_smplh_full(
            body_model, pose_work, trans_work, device, batch_size=512, return_vertices=False
        )
        orig_work_diag = {
            "joints_52_sl": joints_52_orig_w[sl].copy(),
            "local_rot_22_sl": local_rot_22_orig_w[sl].copy(),
            "global_rot_22_sl": global_rot_22_orig_w[sl].copy(),
        }
        pose_work = apply_anatomical_1dof_elbow_factorization(
            pose_work, global_rot_22_orig_w, rest_joints_22, flex_ramp_deg=(5.0, 20.0)
        )

    # Forward SMPL-H on work_time to get exact 52 joints + rotations + vertices (for floor check & sanity PNG).
    joints_52_work, local_rot_22_work, global_rot_22_work, verts_work = forward_smplh_full(
        body_model, pose_work, trans_work, device, batch_size=512, return_vertices=True
    )

    # Slice final window first for floor stats (grounding is a constant Y shift, invariant for IMUs!).
    target_time = work_time[sl]
    T = int(target_time.size)
    pose_52_final = pose_work[sl]
    trans_final = trans_work[sl].copy()
    joints_52_final = joints_52_work[sl].copy()
    local_rot_22_final = local_rot_22_work[sl]
    global_rot_22_final = global_rot_22_work[sl]
    verts_final = verts_work[sl].copy()

    # Floor height diagnostics (pre-grounding).
    mesh_min_y_pre = verts_final[:, :, 1].min(axis=1)
    foot_joints_y_pre = joints_52_final[:, [7, 8, 10, 11], 1]
    ankles_y_pre = joints_52_final[:, [7, 8], 1]
    foot_floor_y_raw = float(foot_joints_y_pre.min())

    # Apply IMU-HOI canonical floor grounding on lowest foot joint [7, 8, 10, 11].
    trans_final[:, 1] -= foot_floor_y_raw
    joints_52_final[:, :, 1] -= foot_floor_y_raw
    verts_final[:, :, 1] -= foot_floor_y_raw
    joints_52_work[:, :, 1] -= foot_floor_y_raw

    mesh_min_y_post = verts_final[:, :, 1].min(axis=1)
    ankles_y_post = joints_52_final[:, [7, 8], 1]
    foot_joints_y_post = joints_52_final[:, [7, 8, 10, 11], 1]

    # Synthesize 6 body IMUs on padded work_time using IMUHOI's exact _build_human_imu_root, then slice!
    human_imu_work = _build_human_imu_root(
        torch.from_numpy(joints_52_work[:, :22]),
        torch.from_numpy(global_rot_22_work),
        list(_SENSOR_POS_INDICES),
        list(_SENSOR_ROT_INDICES),
        TARGET_FPS,
    ).cpu().float()
    human_imu = human_imu_work[sl].clone()

    # Build canonical 22-joint, 24-joint (22 body + native SMPL-H [25, 40] virtual palms), and 5-joint right palm.
    joints_22 = joints_52_final[:, :22].astype(np.float32)
    smpl24_palms = joints_52_final[:, list(SMPLH_PALM_JOINT_INDICES), :].astype(np.float32)  # [T, 2, 3]
    joints_24 = np.concatenate([joints_22, smpl24_palms], axis=1).astype(np.float32)
    rhand_palm_5j = _right_palm_position(joints_52_final)  # mean of [21, 37, 40, 43, 46]
    palm_5j_vs_smpl24 = np.linalg.norm(rhand_palm_5j - smpl24_palms[:, 1], axis=-1)

    # Calibrate TB100 object IMU with FIXED positive linear acceleration sign (+a_linear) & unified R_sensor frame.
    obj_rot_csv = _quat_wxyz_to_matrix(imu_raw["quat_wxyz"])
    obj_rot_src, obj_acc_src, gravity_g, frame_corr_deg, cal_std_g = calibrate_tb100_fixed_sign(
        imu_raw["time_s"], obj_rot_csv, imu_raw["acc_human_g"], OBJECT_GRAVITY_CALIBRATION_S
    )
    obj_rot = _resample_matrix(imu_raw["time_s"], obj_rot_src, target_time)  # [T, 3, 3] R_sensor world
    obj_acc = _resample_linear(imu_raw["time_s"], obj_acc_src, target_time).astype(np.float32)  # [T, 3] +a_linear m/s^2
    obj_rot6d = matrix_to_rotation_6d(torch.from_numpy(obj_rot)).cpu().numpy().astype(np.float32)
    obj_imu = np.concatenate([obj_acc, obj_rot6d], axis=-1).astype(np.float32)

    # Pressure contact (raw + cleaned) & GT object trajectories.
    rhand_contact_raw = _pressure_active(
        target_time,
        pressure_raw["time_s"],
        pressure_raw["peak_g"],
        PRESSURE_THRESHOLD_G,
        PRESSURE_TIMEOUT_S,
    )
    p_idx = np.searchsorted(pressure_raw["time_s"], target_time, side="right") - 1
    p_valid = (p_idx >= 0) & ((target_time - pressure_raw["time_s"][np.maximum(p_idx, 0)]) <= PRESSURE_TIMEOUT_S)
    pressure_peak_at_frame = np.where(p_valid, pressure_raw["peak_g"][np.maximum(p_idx, 0)], np.nan)

    rhand_contact, obj_trans_gt_palm, obj_trans_gt_butt, contact_info = clean_tactile_and_build_object_gt(
        raw_contact=rhand_contact_raw,
        rhand_palm_5j=rhand_palm_5j,
        obj_rot=obj_rot,
        obj_acc_mps2=obj_acc,
        pressure_peak_at_frame=pressure_peak_at_frame,
        fps=TARGET_FPS,
        max_gap_s=MAX_DROPOUT_FILL_S,
    )
    lhand_contact = np.zeros(T, dtype=bool)

    # Compute obj_move_gt using IMUHOI's exact jitter-robust windowed motion detector.
    obj_move_raw = compute_object_movement_mask(
        torch.from_numpy(obj_trans_gt_palm),
        torch.from_numpy(obj_rot),
        fps=TARGET_FPS,
    )
    obj_move_gt = remove_short_contact_runs(obj_move_raw, OBJ_MOVE_MIN_RUN_FRAMES).cpu().numpy().astype(bool)

    # Acceleration & world-frame angular velocity agreement diagnostics + lag check.
    acc_diag = compute_acc_diagnostics(obj_acc, rhand_palm_5j, obj_rot, rhand_contact, TARGET_FPS)
    rel_rw = np.matmul(global_rot_22_final[1:, 21], global_rot_22_final[:-1, 21].transpose(0, 2, 1))
    rel_ob = np.matmul(obj_rot[1:], obj_rot[:-1].transpose(0, 2, 1))
    w_rw = Rotation.from_matrix(rel_rw).as_rotvec() * TARGET_FPS
    w_ob = Rotation.from_matrix(rel_ob).as_rotvec() * TARGET_FPS
    hm = rhand_contact[:-1] & rhand_contact[1:]
    w_corr_xyz = (
        [round(float(np.corrcoef(w_ob[hm, k], w_rw[hm, k])[0, 1]), 4) for k in range(3)]
        if hm.sum() >= 10
        else [float("nan")] * 3
    )
    w_lag_means: Dict[str, float] = {}
    if hm.sum() >= 20:
        for lag in (-2, -1, 0, 1, 2):
            if lag >= 0:
                a_l, b_l, m_l = w_ob[lag:], w_rw[: len(w_ob) - lag], hm[lag:]
            else:
                a_l, b_l, m_l = w_ob[: len(w_ob) + lag], w_rw[-lag:], hm[: len(w_ob) + lag]
            w_lag_means[f"lag{lag:+d}"] = round(
                float(np.mean([np.corrcoef(a_l[m_l, k], b_l[m_l, k])[0, 1] for k in range(3)])), 4
            )
    # Human IMU root acceleration diagnostics (check no UDP-stall phantom spikes!).
    h_acc_norms = np.linalg.norm(human_imu[:, :, :3].numpy(), axis=-1)  # [T, 6]
    root_acc_p99 = round(float(np.percentile(h_acc_norms[:, 0], 99)), 4)
    root_acc_max = round(float(h_acc_norms[:, 0].max()), 4)

    # Plan A 1-DOF elbow diagnostics & strict geometric invariant assertions.
    elbow_1dof_meta: Dict[str, object] = {"applied": bool(arm_1dof_elbow), "flex_ramp_deg": [5.0, 20.0]}
    for side, el_idx in (("left", 18), ("right", 19)):
        err_post, th_post = _elbow_1dof_error_deg(local_rot_22_final[:, el_idx].astype(np.float64))
        m_held_bent = rhand_contact & (np.abs(th_post) >= 20.0)
        w_p99_post, w_max_post = _max_p99_ang_vel_rad_s(global_rot_22_final[:, el_idx].astype(np.float64), TARGET_FPS)
        side_info: Dict[str, object] = {
            "post_1dof_err_all_med_deg": round(float(np.median(err_post)), 5),
            "post_1dof_err_all_max_deg": round(float(err_post.max()), 5),
            "post_1dof_err_held_flex20_max_deg": round(
                float(err_post[m_held_bent].max()) if m_held_bent.any() else 0.0, 5
            ),
            "post_w_el_p99_rad_s": w_p99_post,
            "post_w_el_max_rad_s": w_max_post,
        }
        if orig_work_diag is not None:
            err_pre, _ = _elbow_1dof_error_deg(orig_work_diag["local_rot_22_sl"][:, el_idx].astype(np.float64))
            w_p99_pre, w_max_pre = _max_p99_ang_vel_rad_s(
                orig_work_diag["global_rot_22_sl"][:, el_idx].astype(np.float64), TARGET_FPS
            )
            side_info["pre_1dof_err_all_med_deg"] = round(float(np.median(err_pre)), 4)
            side_info["pre_1dof_err_held_flex20_med_deg"] = round(
                float(np.median(err_pre[m_held_bent])) if m_held_bent.any() else 0.0, 4
            )
            side_info["pre_w_el_p99_rad_s"] = w_p99_pre
            side_info["pre_w_el_max_rad_s"] = w_max_pre
            if m_held_bent.any() and float(err_post[m_held_bent].max()) >= 1.0:
                raise RuntimeError(
                    f"Plan A 1DOF_err >= 1 deg on {out_name} {side} held flex>=20: {err_post[m_held_bent].max():.4f}"
                )
        elbow_1dof_meta[side] = side_info

    if orig_work_diag is not None:
        j52_orig_g = orig_work_diag["joints_52_sl"].copy()
        j52_orig_g[:, :, 1] -= foot_floor_y_raw
        j24_orig_g = np.concatenate(
            [j52_orig_g[:, :22], j52_orig_g[:, list(SMPLH_PALM_JOINT_INDICES), :]], axis=1
        )
        max_j24_diff = float(np.linalg.norm(joints_24 - j24_orig_g, axis=-1).max())
        max_j52_diff = float(np.linalg.norm(joints_52_final - j52_orig_g, axis=-1).max())
        max_wr_l_diff = float(np.abs(global_rot_22_final[:, 20] - orig_work_diag["global_rot_22_sl"][:, 20]).max())
        max_wr_r_diff = float(np.abs(global_rot_22_final[:, 21] - orig_work_diag["global_rot_22_sl"][:, 21]).max())
        elbow_1dof_meta["max_joints24_diff_m"] = float(f"{max_j24_diff:.3e}")
        elbow_1dof_meta["max_joints52_diff_m"] = float(f"{max_j52_diff:.3e}")
        elbow_1dof_meta["max_rwrist_l_rot_diff"] = float(f"{max_wr_l_diff:.3e}")
        elbow_1dof_meta["max_rwrist_r_rot_diff"] = float(f"{max_wr_r_diff:.3e}")
        if max_j24_diff >= 1e-4 or max_wr_l_diff >= 1e-5 or max_wr_r_diff >= 1e-5:
            raise RuntimeError(
                f"Plan A invariant failed on {out_name}: max_j24_diff={max_j24_diff:.3e}, "
                f"max_wr_l={max_wr_l_diff:.3e}, max_wr_r={max_wr_r_diff:.3e}"
            )
        print(
            f"[PLAN_A] {out_name}: max||J24_diff||={max_j24_diff:.2e}m, max||J52_diff||={max_j52_diff:.2e}m, "
            f"max|R_wr_diff|=({max_wr_l_diff:.2e}, {max_wr_r_diff:.2e}) | "
            f"L_1DOF(held>=20)={elbow_1dof_meta['left']['post_1dof_err_held_flex20_max_deg']:.5f}deg "
            f"R_1DOF(held>=20)={elbow_1dof_meta['right']['post_1dof_err_held_flex20_max_deg']:.5f}deg"
        )

    # Build pose tensors.
    pose_body = pose_52_final[:, 1:22].reshape(T, 63)
    pose_hand = pose_52_final[:, 22:].reshape(T, 90).astype(np.float32)
    pose_66 = np.concatenate([pose_52_final[:, 0], pose_body], axis=1).astype(np.float32)
    rotation_local_6d = matrix_to_rotation_6d(torch.from_numpy(local_rot_22_final)).reshape(T, 132).float()

    meta = {
        "source_recording": rec_name,
        "source_xsens": xsens["source_desc"],
        "source_xsens_fps": round(float(xsens["source_fps"]), 3),
        "source_frame_range_30hz_inclusive": [int(s0), int(s1)],
        "full_30hz_frame_count": int(full_T),
        "host_wall_ts_range_s": [float(target_time[0]), float(target_time[-1])],
        "duration_s": round(float(T / TARGET_FPS), 3),
        "imu_total_rows": int(imu_raw["total_rows"]),
        "imu_bad_crc_dropped": int(imu_raw["bad_crc_dropped"]),
        "imu_nonfinite_dropped": int(imu_raw["nonfinite_dropped"]),
        "imu_dwall0_recovered": int(imu_raw["dwall0_recovered"]),
        "imu_clock_slope": float(imu_raw["clock_slope"]),
        "imu_clock_drift_ppm": float(imu_raw["clock_drift_ppm"]),
        "imu_wall_latency_stats_s": imu_raw["wall_latency_stats_s"],
        "xsens_clock_mode": "exact_60Hz_sample_counter_lower_envelope_p05",
        "xsens_wall_latency_stats_s": xsens["wall_latency_stats_s"],
        "human_imu_root_acc_p99_mps2": root_acc_p99,
        "human_imu_root_acc_max_mps2": root_acc_max,
        "pressure_total_rows": int(pressure_raw["total_rows"]),
        "pressure_bad_checksum_dropped": int(pressure_raw["bad_checksum_dropped"]),
        "obj_imu_gravity_g": [round(float(x), 6) for x in gravity_g],
        "obj_imu_gravity_std_g": [round(float(x), 6) for x in cal_std_g],
        "obj_imu_frame_correction_deg": float(frame_corr_deg),
        "obj_imu_acc_sign_fix": "negated -(acc_human_g - gravity_g)*9.80665 to +a_linear (m/s^2)",
        "obj_rot_frame": "R_sensor world (SMPL Y-up, matches racket_handle_centered.obj)",
        "butt_z_offset_m": float(BUTT_Z_OFFSET_M),
        "floor_grounding_applied": True,
        "foot_floor_y_raw_m": round(foot_floor_y_raw, 5),
        "floor_y_stats_pre_grounding_m": {
            "mesh_min_y": [round(float(mesh_min_y_pre.min()), 4), round(float(np.percentile(mesh_min_y_pre, 5)), 4), round(float(np.median(mesh_min_y_pre)), 4)],
            "foot_joints_min_y": [round(float(foot_joints_y_pre.min()), 4), round(float(np.percentile(foot_joints_y_pre.min(axis=1), 5)), 4), round(float(np.median(foot_joints_y_pre.min(axis=1))), 4)],
            "ankles_min_y": [round(float(ankles_y_pre.min()), 4), round(float(np.percentile(ankles_y_pre.min(axis=1), 5)), 4), round(float(np.median(ankles_y_pre.min(axis=1))), 4)],
        },
        "floor_y_stats_post_grounding_m": {
            "mesh_min_y": [round(float(mesh_min_y_post.min()), 4), round(float(np.percentile(mesh_min_y_post, 5)), 4), round(float(np.median(mesh_min_y_post)), 4)],
            "foot_joints_min_y": [round(float(foot_joints_y_post.min()), 4), round(float(np.percentile(foot_joints_y_post.min(axis=1), 5)), 4), round(float(np.median(foot_joints_y_post.min(axis=1))), 4)],
            "ankles_min_y": [round(float(ankles_y_post.min()), 4), round(float(np.percentile(ankles_y_post.min(axis=1), 5)), 4), round(float(np.median(ankles_y_post.min(axis=1))), 4)],
        },
        "contact_cleanup": contact_info,
        "obj_move_gt_frames": int(obj_move_gt.sum()),
        "obj_acc_vs_kinematic_acc_held": acc_diag,
        "w_obj_vs_w_rwrist_corr_xyz_held": w_corr_xyz,
        "w_obj_vs_w_rwrist_corr_mean_held": round(float(np.mean(w_corr_xyz)), 4),
        "w_obj_vs_w_rwrist_lag_sweep_mean": w_lag_means,
        "arm_1dof_elbow": elbow_1dof_meta,
        "rhand_palm_5j_vs_smpl24_rpalm_m": {
            "min": round(float(palm_5j_vs_smpl24.min()), 5),
            "median": round(float(np.median(palm_5j_vs_smpl24)), 5),
            "max": round(float(palm_5j_vs_smpl24.max()), 5),
        },
    }

    seq_data: Dict[str, object] = {
        "seq_name": out_name,
        "frame_rate": float(TARGET_FPS),
        "body_model_type": "smplh",
        "pose": torch.from_numpy(pose_66).float(),
        "pose_hand": torch.from_numpy(pose_hand).float(),
        "trans": torch.from_numpy(trans_final.astype(np.float32)).float(),
        "betas": torch.zeros(16, dtype=torch.float32),
        "position_global_full_gt_world": torch.from_numpy(joints_22).float(),
        "position_global_24_gt_world": torch.from_numpy(joints_24).float(),
        "rotation_global": torch.from_numpy(global_rot_22_final.astype(np.float32)).float(),
        "rotation_local_full_gt_list": rotation_local_6d.float(),
        "rhand_palm_5j": torch.from_numpy(rhand_palm_5j.astype(np.float32)).float(),
        "human_imu": human_imu.float(),
        "obj_imu": torch.from_numpy(obj_imu).float(),
        "obj_rot": torch.from_numpy(obj_rot.astype(np.float32)).float(),
        "obj_trans_gt_palm": torch.from_numpy(obj_trans_gt_palm).float(),
        "obj_trans_gt_butt": torch.from_numpy(obj_trans_gt_butt).float(),
        "rhand_contact": torch.from_numpy(rhand_contact).bool(),
        "rhand_contact_raw": torch.from_numpy(rhand_contact_raw).bool(),
        "lhand_contact": torch.from_numpy(lhand_contact).bool(),
        "obj_move_gt": torch.from_numpy(obj_move_gt).bool(),
        "racket_mesh_path": str(racket_obj_path.resolve()),
        "meta": meta,
    }

    # Numeric sanity assertions (0 NaNs / 0 Infs / orthonormal rotations).
    for k, v in seq_data.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            if not torch.isfinite(v).all():
                raise RuntimeError(f"{out_name}.{k} contains NaN or Inf!")
    ortho_h = float(np.abs(np.matmul(global_rot_22_final.transpose(0, 1, 3, 2), global_rot_22_final) - np.eye(3)).max())
    ortho_o = float(np.abs(np.matmul(obj_rot.transpose(0, 2, 1), obj_rot) - np.eye(3)).max())
    if ortho_h > 1e-4 or ortho_o > 1e-4:
        raise RuntimeError(f"Rotation orthogonality error too high: human={ortho_h}, obj={ortho_o}")

    out_pt = data_dir / f"{out_name}.pt"
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(seq_data, out_pt)

    # Render GT motion sanity contact-sheet PNG.
    human_faces = body_model.f.detach().cpu().numpy().astype(np.int64)
    out_png = sanity_dir / f"{out_name}_gt_sanity.png"
    sanity_frames = render_gt_sanity_png(seq_data, verts_final, human_faces, racket_obj_path, out_png, renderer)
    meta["gt_sanity_png"] = str(out_png.resolve())
    meta["gt_sanity_frames"] = sanity_frames
    torch.save(seq_data, out_pt)

    print(
        f"[DONE] {out_pt} | T={T} ({T/TARGET_FPS:.2f}s) | "
        f"held={int(rhand_contact.sum())}/{T} (raw={int(rhand_contact_raw.sum())}) | "
        f"obj_move={int(obj_move_gt.sum())}/{T} | "
        f"floor_shift={-foot_floor_y_raw*100:+.2f}cm (post ankle_min={ankles_y_post.min()*100:.2f}cm) | "
        f"+a_obj vs a_palm corr_filt={acc_diag['palm']['corr_xyz_matched_filter']} "
        f"(butt7={acc_diag['butt_7cm']['corr_xyz_matched_filter']}) | "
        f"w_corr={w_corr_xyz}"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out_dir",
        "--out-root",
        dest="out_dir",
        type=Path,
        default=IMUHOI_ROOT / "outputs/badminton_eval_20261217",
        help="Output root directory; writes <out_dir>/data/ and <out_dir>/gt_sanity/.",
    )
    parser.add_argument(
        "--xsens_cache_dir",
        type=Path,
        default=IMUHOI_ROOT / "outputs/badminton_eval_20261217/data/_xsens60_cache",
        help="Shared directory for lossless 60 Hz Xsens SMPL-H retarget caches.",
    )
    parser.add_argument(
        "--arm_1dof_elbow",
        action="store_true",
        default=False,
        help="Plan A: factor Xsens arm rotations onto anatomical 1-DOF Y-hinge elbows (both L & R).",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    data_dir = args.out_dir / "data"
    sanity_dir = args.out_dir / "gt_sanity"
    racket_obj_path = data_dir / "racket_handle_centered.obj"

    print(
        f"[INIT] device={device} | arm_1dof_elbow={args.arm_1dof_elbow} | "
        f"out_dir={args.out_dir} | cache_dir={args.xsens_cache_dir}"
    )
    mesh_info = export_canonical_racket_obj(racket_obj_path)
    body_model = create_body_model(BODY_MODEL_PATH, 16, device)
    rest_joints_22 = get_neutral_rest_joints_22(body_model, device) if args.arm_1dof_elbow else None

    from aitviewer.headless import HeadlessRenderer
    from bmcap.viz.imuhoi_figure import style_scene

    renderer = HeadlessRenderer(size=(2800, 1000))
    style_scene(renderer, shadows=False)

    summary = {"arm_1dof_elbow": bool(args.arm_1dof_elbow), "racket_mesh": mesh_info, "sequences": {}}
    for spec in SEQUENCE_SPECS:
        meta = build_sequence(
            spec,
            data_dir,
            sanity_dir,
            args.xsens_cache_dir,
            racket_obj_path,
            body_model,
            device,
            renderer,
            arm_1dof_elbow=args.arm_1dof_elbow,
            rest_joints_22=rest_joints_22,
        )
        summary["sequences"][str(spec["out_name"])] = meta

    summary_path = data_dir / "build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SUMMARY] Wrote {summary_path}")


if __name__ == "__main__":
    main()
