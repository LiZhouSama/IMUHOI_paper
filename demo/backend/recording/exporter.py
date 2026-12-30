from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.signal import butter, sosfiltfilt

from ..kinematics.calibration import (
    GRAVITY, SENSOR_IDS, UP, SessionCalibration, fit_tb100_hardware_clock,
    fit_xsens_hardware_clock, transport_acceleration,
)
from ..kinematics.rotations import (
    XSENS_ZUP_TO_SMPL as C, continuous_quats, quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz, rotmat_to_quat_xyzw, rotmat_to_rot6d, slerp_rotmats,
)
from ..kinematics.smplh_retarget import BODY_IDS, RealtimeSmplhRetargeter
from .recorder import META_LOCK, RAW_FILES, atomic_json


FPS = 30.0
SCHEMA = "imuhoi_demo_v1"
POS = [0, 7, 8, 15, 20, 21]
ROT = [0, 4, 5, 15, 18, 19]
REDUCED = [1, 2, 3, 6, 9, 12, 13, 14, 16, 17]


def _read_raw(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _rows(data, mask):
    return {key: a if key in ("segment_ids", "tracker_ids") else a[mask] for key, a in data.items()}


def _unique(data, t):
    if np.any(np.diff(t) < 0):
        raise ValueError("Recording clock ran backwards")
    keep = np.r_[np.diff(t) > 0, True]
    return _rows(data, keep), t[keep]


def _longest_epoch_mask(epochs):
    ep = np.asarray(epochs, dtype=np.int64).reshape(-1)
    n = len(ep)
    if n == 0:
        return np.zeros(0, dtype=bool), 0, 0
    cuts = np.r_[0, np.flatnonzero(np.diff(ep) != 0) + 1, n]
    best_lo, best_hi = 0, 0
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if (hi - lo) >= (best_hi - best_lo):
            best_lo, best_hi = int(lo), int(hi)
    mask = np.zeros(n, dtype=bool)
    mask[best_lo:best_hi] = True
    return mask, int(ep[best_lo]), len(cuts) - 1


def _clocks(pose, tr, tb, cal, use_tr=True, has_tb=True):
    active_streams = [pose]
    if use_tr and len(tr["host_ts_s"]):
        active_streams.append(tr)
    if has_tb and len(tb["host_ts_s"]):
        active_streams.append(tb)
    use_perf = all(
        len(s["perf_ts_s"]) > 1
        and np.isfinite(s["perf_ts_s"]).all()
        and s["perf_ts_s"][-1] > s["perf_ts_s"][0]
        for s in active_streams
    )
    key = "perf_ts_s" if use_perf else "host_ts_s"
    char_ids = set(pose["character_id"].tolist())
    if use_tr and len(tr["character_id"]):
        char_ids |= set(tr["character_id"].tolist())
    if len(char_ids) != 1:
        raise ValueError("A take must contain exactly one MVN character")
    tp, p_info = fit_xsens_hardware_clock(pose[key], pose["sample_counter"], pose["time_code_ms"])
    tt = np.empty(0, dtype=np.float64)
    t_info = {}
    if has_tb:
        tt, t_info = fit_tb100_hardware_clock(
            tb[key], tb["device_ts_unwrapped_us"], reset_epochs=tb.get("reset_epoch")
        )
        tt = tt - cal.sync_dt
    x_info = {}
    tx = np.empty(0, dtype=np.float64)
    if use_tr and len(tr[key]):
        tx, x_info = fit_xsens_hardware_clock(tr[key], tr["sample_counter"], tr["time_code_ms"])
        # Matched MVN datagrams refer to the same physical sample. Sort matches
        # chronologically by pose timestamp so uint32 counter wraparound never
        # breaks np.interp monotonicity.
        _, ip, ix = np.intersect1d(pose["sample_counter"], tr["sample_counter"], return_indices=True)
        if len(ip):
            order = np.argsort(tp[ip], kind="mergesort")
            ip, ix = ip[order], ix[order]
            if len(ip) > 1:
                keep = np.r_[True, np.diff(tp[ip]) > 0]
                ip, ix = ip[keep], ix[keep]
            if np.max(np.abs(tp[ip] - tx[ix])) > 0.2:
                raise ValueError("MVN pose and tracker counters belong to different epochs")
            tp = tp + np.interp(tp, tp[ip], tx[ix] - tp[ip])
    offset = float(np.median(pose["host_ts_s"] - pose[key]))
    reference = tp[0]
    local = [t - reference if len(t) else t for t in (tp, tx, tt)]
    return local, reference + offset, reference, dict(
        host_clock=key, mxtp02=p_info, mxtp23=x_info, tb100=t_info, sync_dt_s=float(cal.sync_dt)
    )


def _interp(t, values, target):
    if len(t) == 1:
        return np.broadcast_to(values[0], (len(target),) + values.shape[1:]).copy()
    return interp1d(t, values, axis=0, assume_sorted=True,
                    bounds_error=False, fill_value=(values[0], values[-1]))(target)


def _drop_mask(t, target, period):
    if len(t) <= 1:
        return np.abs(target - t[0]) > period * 0.6
    idx = np.searchsorted(t, target)
    gap = np.minimum(np.abs(t[np.maximum(0, idx - 1)] - target),
                     np.abs(t[np.minimum(idx, len(t) - 1)] - target))
    mask = gap > period * 0.8
    # Also mark a missed native packet falling between two output samples.
    lost = np.flatnonzero(np.diff(t) > 1.65 * period)
    if lost.size:
        at = np.rint(((t[lost] + t[lost + 1]) / 2 - target[0]) * FPS).astype(int)
        mask[at[(at >= 0) & (at < len(mask))]] = True
    return mask


def _lowpass(values, rate, cutoff):
    if len(values) < 4 or rate <= 2 * cutoff:
        return values
    sos = butter(4, cutoff, btype="lowpass", fs=rate, output="sos")
    return sosfiltfilt(sos, values, axis=0, padlen=min(15, len(values) - 1))


def _filter(t, acc, target, mode):
    if mode == "raw" or len(t) < 2:
        return _interp(t, acc, target)
    period = np.median(np.diff(t))
    if mode == "butter_12hz":
        regular = np.linspace(t[0], t[-1], max(2, int(round((t[-1] - t[0]) / period)) + 1))
        v = _lowpass(_interp(t, acc, regular), 1 / period, 12.0)
        return _interp(regular, v, target)
    # A centered position second difference of radius h is exactly a
    # triangular average of continuous acceleration. Integrate at both native
    # and output times, with a first spectral null at 30 / 4 Hz.
    h = 4.0 / FPS
    k = max(2, int(np.ceil(h / period)))
    taps = np.arange(-k, k + 1)
    weights = (k - np.abs(taps)) / float(k * k)
    out = np.zeros((len(target),) + acc.shape[1:])
    for j, weight in zip(taps, weights):
        if weight:
            out += weight * _interp(t, acc, target + j * (h / k))
    return out


def _transport(t, a, omega, r):
    if not np.any(r):
        return a
    if len(t) < 2:
        raise ValueError("At least two samples required to transport acceleration")
    gyro = _lowpass(omega, 1.0 / np.median(np.diff(t)), 12.0)
    return transport_acceleration(a, gyro, np.gradient(gyro, t, axis=0), r)


def _pose_frames(pose, t, target, host):
    ids = pose["segment_ids"].tolist()
    cols = [ids.index(k) for k in BODY_IDS]
    q = pose["segment_quats_wxyz"]
    p = pose["segment_positions"][:, ids.index(1)]
    body = slerp_rotmats(t, quat_wxyz_to_rotmat(q[:, cols]), target)
    q_out = rotmat_to_quat_wxyz(body)
    pelvis = _interp(t, p, target)
    fingers = None
    if pose["has_fingers"].any() and set(range(24, 64)).issubset(ids):
        fidx = [ids.index(k) for k in range(24, 64)]
        f = q[:, fidx]
        mask = pose["has_fingers"] & (np.linalg.norm(f, axis=-1) > 1e-8).all(1)
        if mask.any():
            fingers = rotmat_to_quat_wxyz(slerp_rotmats(t[mask], quat_wxyz_to_rotmat(f[mask]), target))
            absent = _drop_mask(t[mask], target, 1 / 60.0)
    frames = []
    for i, ts in enumerate(host):
        quats = dict(zip(BODY_IDS, q_out[i]))
        has = fingers is not None and not absent[i]
        if has:
            quats.update(zip(range(24, 64), fingers[i]))
        frames.append(dict(host_ts_s=ts, segment_positions={1: pelvis[i]},
                           segment_quats_wxyz=quats, has_fingers=has))
    return frames


def _features(acc, rot):
    root_inv = rot[:, :1].swapaxes(-1, -2)
    rel = acc.copy()
    rel[:, 1:] -= acc[:, :1]
    a = (root_inv @ rel[..., None])[..., 0]
    r = np.concatenate((rot[:, :1], root_inv @ rot[:, 1:]), axis=1)
    return np.concatenate((a, rotmat_to_rot6d(r)), axis=-1)


def _real_imu(tr, tx, target, cal, mode, lever, allow_partial=False):
    ids = tr["tracker_ids"].tolist()
    n_out = len(target)
    accs, filtered, rots, drops, valids = [], [], [], [], []
    for slot, seg in enumerate(SENSOR_IDS):
        if seg not in ids:
            if not allow_partial:
                raise ValueError("No valid MXTP23 frames for segment %d" % seg)
            accs.append(np.zeros((n_out, 3), dtype=np.float64))
            filtered.append(np.zeros((n_out, 3), dtype=np.float64))
            rots.append(np.tile(np.eye(3, dtype=np.float64), (n_out, 1, 1)))
            drops.append(np.ones(n_out, dtype=bool))
            valids.append(np.zeros(n_out, dtype=bool))
            continue
        col = ids.index(seg)
        q, a = tr["quat_wxyz"][:, col], tr["free_acc"][:, col]
        mask = tr["present_mask"][:, col] & (np.linalg.norm(q, axis=-1) > 1e-8) & np.isfinite(a).all(1)
        if not mask.any():
            if not allow_partial:
                raise ValueError("No valid MXTP23 frames for segment %d" % seg)
            accs.append(np.zeros((n_out, 3), dtype=np.float64))
            filtered.append(np.zeros((n_out, 3), dtype=np.float64))
            rots.append(np.tile(np.eye(3, dtype=np.float64), (n_out, 1, 1)))
            drops.append(np.ones(n_out, dtype=bool))
            valids.append(np.zeros(n_out, dtype=bool))
            continue
        t = tx[mask]
        ws = C @ quat_wxyz_to_rotmat(q[mask])
        wb = ws @ cal.R_SB[slot]
        world = a[mask] @ C.T
        accs.append(_interp(t, world, target))
        if lever and cal.human_lever_arms_m[slot].any():
            gyro = np.einsum("tij,tj->ti", ws, tr["ang_vel"][mask, col])
            world = _transport(t, world, gyro, wb @ cal.human_lever_arms_m[slot])
        filtered.append(_filter(t, world, target, mode))
        rots.append(slerp_rotmats(t, wb, target))
        slot_drop = _drop_mask(t, target, 1 / 60.0)
        slot_in_span = (target >= t[0] - 0.02) & (target <= t[-1] + 0.02)
        drops.append(slot_drop)
        valids.append(slot_in_span & (~slot_drop))
    r = np.stack(rots, axis=1)
    return dict(xsens_6imu_acc_smpl=np.stack(accs, axis=1), xsens_6imu_ori_smpl=r,
                human_imu_real=_features(np.stack(filtered, axis=1), r),
                xsens_drop_mask=np.stack(drops, axis=1),
                imu6_valid_mask=np.stack(valids, axis=1))


def _object_imu(tb, tt, target, cal, mode, lever):
    ws = cal.R_smpl_from_tb_world @ quat_wxyz_to_rotmat(tb["quat_wxyz"])
    wo = ws @ cal.R_sensor_from_obj
    acc = GRAVITY * (-UP - np.einsum("tij,tj->ti", ws, tb["acc_g"]))
    omega = np.einsum("tij,tj->ti", ws, tb["gyro_rads"] - cal.gyro_bias_tb)
    corrected = _transport(tt, acc, omega, wo @ cal.object_lever_arm()) if lever else acc
    rot = slerp_rotmats(tt, wo, target)
    obj = np.concatenate((_filter(tt, corrected, target, mode), rotmat_to_rot6d(rot)), axis=1)
    return dict(obj_imu_real=obj, obj_rot=rot, obj_rot_6d=obj[:, 3:],
                tb100_acc_smpl=_interp(tt, acc, target), tb100_ori_smpl=slerp_rotmats(tt, ws, target),
                tb100_gyro_smpl=_interp(tt, omega, target))


def _velocity(p):
    v = np.zeros_like(p)
    if len(p) > 1:
        v[1:-1] = (p[2:] - p[:-2]) * (FPS / 2)
        v[0] = (p[1] - p[0]) * FPS
        v[-1] = (p[-1] - p[-2]) * FPS
    return v


def _synth(p, rotation):
    # Match utils.utils.smooth_acceleration, including its boundary stencil.
    pos = p[:, POS]
    acc = np.zeros_like(pos)
    if len(pos) > 2:
        acc[1:-1] = (pos[:-2] + pos[2:] - 2 * pos[1:-1]) * FPS ** 2
    if len(pos) > 8:
        acc[4:-4] = (pos[:-8] + pos[8:] - 2 * pos[4:-4]) * (FPS ** 2 / 16)
    return _features(acc, rotation[:, ROT])


def _kinematic_features(p, r):
    # Dataset convention removes pelvis XZ before differentiation. Thus
    # root velocity in v_init retains only the vertical world component.
    v = _velocity(p[:, POS])
    rel = v.copy()
    rel[:, 1:] -= v[:, :1]
    rel[:, 0, [0, 2]] = 0
    return dict(root_vel=v[:, 0], sensor_vel_glb=v, sensor_vel_root=rel @ r[:, 0],
                ori_root_reduced=r[:, :1].swapaxes(-1, -2) @ r[:, REDUCED])


def _tensor(a):
    if isinstance(a, np.ndarray):
        if a.dtype.kind == "f":
            a = a.astype(np.float32, copy=False)
            if not np.isfinite(a).all():
                raise ValueError("Non-finite export feature")
        return torch.from_numpy(np.ascontiguousarray(a))
    return a


def set_initial_states(seq):
    """Use context-preserving derivatives at the first published frame."""
    seq["v_init"] = seq["sensor_vel_root"][0].clone()
    seq["p_init"] = seq["ori_root_reduced"][0, :, :2, :].reshape(-1, 6).clone()
    seq["trans_init"] = seq["trans"][0].clone()
    seq["hand_vel_glb_init"] = seq["sensor_vel_glb"][0, -2:].clone()
    seq["obj_trans_init"] = seq["obj_trans"][0].clone()
    seq["obj_vel_init"] = seq["obj_vel"][0].clone()
    for i, key in enumerate(("lhand_contact", "rhand_contact", "obj_contact")):
        seq[key][0] = seq["contact_init"][i] >= 0.5


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(value)).strip("_")[:100] or "take"


def save_export(take, seq, stem, is_crop=False):
    dest = Path(take) / "exports"
    dest.mkdir(exist_ok=True, parents=True)
    tmp = dest / ("." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("wb") as fh:
            torch.save(seq, fh)
            fh.flush()
            os.fsync(fh.fileno())
        with META_LOCK:
            stem = _safe_name(stem)
            if stem.endswith("_infer"):
                stem += "_capture"
            path = dest / (stem + ".pt")
            if path.exists():
                path = dest / (stem + "_" + uuid.uuid4().hex[:8] + ".pt")
            os.replace(tmp, path)
            summary = dict(filename=path.name, pt_file=path.name, pt_path=str(path), path=str(path),
                           num_frames=seq["num_frames"], duration_s=seq["num_frames"] / FPS, fps=FPS,
                           schema_version=SCHEMA, is_crop=is_crop, created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                           human_imu_source=seq["human_imu_source"], acc_filter_mode=seq["acc_filter_mode"],
                           obj_trans_source=seq["obj_trans_source"],
                           inference_ready=seq["inference_ready"], warnings=seq["warnings"],
                           drop_frames=int(seq["drop_mask"].sum()))
            meta_file = Path(take) / "session_meta.json"
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
            meta.setdefault("exports", []).append(summary)
            if not is_crop:
                meta["num_frames"] = seq["num_frames"]
                meta["duration_s"] = summary["duration_s"]
            atomic_json(meta_file, meta)
            return summary
    finally:
        tmp.unlink(missing_ok=True)


def export_take_to_imuhoi(take_dir, model_path, human_imu_source="real",
                          acc_filter_mode="imuhoi_7_5hz", apply_lever_arm=False,
                          obj_mesh_path=None, seq_name=None, human_lever_arm=True) -> dict:
    """Reconstruct the common 30 Hz interval without zeroing object heading.

    ``human_lever_arm`` moves the body accelerations from the straps to the points used in training
    (HUMAN_LEVER_ARMS_M). ``apply_lever_arm`` is the same step for the object sensor.
    """
    if human_imu_source not in ("real", "synth"):
        raise ValueError("Select real or synth human IMUs")
    if acc_filter_mode == "standard_12hz":
        acc_filter_mode = "butter_12hz"
    if acc_filter_mode not in ("imuhoi_7_5hz", "butter_12hz", "raw"):
        raise ValueError("Unknown acceleration filter")
    take = Path(take_dir)
    meta = json.loads((take / "session_meta.json").read_text(encoding="utf-8"))
    cal = SessionCalibration.from_dict(json.loads((take / "calibration.json").read_text(encoding="utf-8")))
    name = seq_name or meta.get("seq_name") or take.name
    pose, tr, tb = [_read_raw(take / "raw" / RAW_FILES[key]) for key in ("mxtp02", "mxtp23", "tb100")]
    missing = sorted(set(BODY_IDS) - set(pose["segment_ids"]))
    if missing:
        raise ValueError("Missing MVN body segments: %s" % missing)
    cols = [pose["segment_ids"].tolist().index(i) for i in BODY_IDS]
    body_ok = (np.linalg.norm(pose["segment_quats_wxyz"][:, cols], axis=-1) > 1e-8).all(1)
    body_ok &= np.isfinite(pose["segment_positions"][:, cols[0]]).all(1)
    pose = _rows(pose, body_ok)
    tb = _rows(tb, tb["crc_ok"] & (np.linalg.norm(tb["quat_wxyz"], axis=1) > 1e-8)
               & np.isfinite(tb["acc_g"]).all(1) & np.isfinite(tb["gyro_rads"]).all(1))
    warnings = []
    if len(pose["host_ts_s"]) < 2:
        raise ValueError("Export requires at least two valid MXTP02 frames")
    tb_raw_count = len(tb["host_ts_s"])
    if tb_raw_count > 0 and "reset_epoch" in tb:
        ep_mask, best_epoch, ep_runs = _longest_epoch_mask(tb["reset_epoch"])
        if ep_runs > 1:
            tb = _rows(tb, ep_mask)
            warnings.append(
                "TB100 hardware reset detected (%d epochs); exported only the longest continuous epoch %d (%d/%d frames)."
                % (ep_runs, best_epoch, len(tb["host_ts_s"]), tb_raw_count)
            )
    has_tb = len(tb["host_ts_s"]) >= 2
    if not has_tb and tb_raw_count > 0:
        raise ValueError(
            "TB100 hardware reset or corruption left fewer than two continuous valid TB100 frames"
        )
    if not has_tb and human_imu_source == "real":
        raise ValueError("Export requires at least two valid MXTP02 and TB100 frames")
    have_real = set(SENSOR_IDS).issubset(tr["tracker_ids"]) and len(tr["host_ts_s"]) >= 2
    missing_real = sorted(set(SENSOR_IDS) - set(tr["tracker_ids"]))
    if have_real:
        tr_ids = tr["tracker_ids"].tolist()
        for seg in SENSOR_IDS:
            col = tr_ids.index(seg)
            q = tr["quat_wxyz"][:, col]
            a = tr["free_acc"][:, col]
            valid_slot = tr["present_mask"][:, col] & (np.linalg.norm(q, axis=-1) > 1e-8) & np.isfinite(a).all(1)
            if not valid_slot.any():
                missing_real.append(seg)
        if missing_real:
            have_real = False
    if not have_real and human_imu_source == "real":
        raise ValueError("Missing required MXTP23 trackers: %s" % sorted(set(missing_real)))
    use_tr_for_interval = (human_imu_source == "real")
    times, wall, reference, info = _clocks(pose, tr, tb, cal, use_tr=use_tr_for_interval, has_tb=has_tb)
    pose, tp = _unique(pose, times[0])
    axes = [tp]
    if has_tb:
        tb, tt = _unique(tb, times[2])
        axes.append(tt)
    else:
        tt = np.empty(0, dtype=np.float64)
        warnings.append("No TB100 frames recorded; exported human-only sequence.")
    if use_tr_for_interval:
        tr, tx = _unique(tr, times[1])
        axes.append(tx)
    else:
        tx = np.empty(0, dtype=np.float64)
    start, end = max(t[0] for t in axes), min(t[-1] for t in axes)
    n = int(np.floor((end - start) * FPS + 1e-5)) + 1
    if n < 1:
        raise ValueError("No overlapping sensor timestamps. Check host clocks and calibration.")
    if n > 10 * max(map(len, axes)) or any(np.any(np.diff(t) > 2.0) for t in axes):
        raise ValueError("Discontinuous recording. Split at large hardware gaps before export.")
    target = start + np.arange(n) / FPS
    host = wall + target
    frames = _pose_frames(pose, tp, target, host)
    body = RealtimeSmplhRetargeter(model_path).retarget_batch(frames)
    pos, rot = body["position_global_full_gt_world"], body["rotation_global"]
    shift = body["floor_shift_y"]
    synth = _synth(pos, rot)
    arrays = dict(body, human_imu_synth=synth, **_kinematic_features(pos, rot))
    arrays.pop("host_ts_s")
    drops = _drop_mask(tp, target, 1 / 60.0)
    if has_tb:
        drops |= _drop_mask(tt, target, np.median(np.diff(tt)))
    if use_tr_for_interval:
        arrays.update(_real_imu(tr, tx, target, cal, acc_filter_mode, human_lever_arm, allow_partial=False))
        drops |= arrays["xsens_drop_mask"].any(axis=1)
    else:
        # When human_imu_source=="synth", attach MXTP23 real features separately
        # with an explicit per-frame availability mask without shrinking or
        # blocking the MXTP02 (+TB100) interval.
        attached_real = False
        if len(tr["host_ts_s"]) >= 2 and len(tr["tracker_ids"]) > 0:
            try:
                tr_key = info["host_clock"]
                if tr_key == "perf_ts_s" and not (
                    len(tr["perf_ts_s"]) > 1
                    and np.isfinite(tr["perf_ts_s"]).all()
                    and tr["perf_ts_s"][-1] > tr["perf_ts_s"][0]
                ):
                    tx_raw, x_info = fit_xsens_hardware_clock(
                        tr["host_ts_s"], tr["sample_counter"], tr["time_code_ms"]
                    )
                    tx_local = tx_raw - wall
                else:
                    tx_raw, x_info = fit_xsens_hardware_clock(
                        tr[tr_key], tr["sample_counter"], tr["time_code_ms"]
                    )
                    tx_local = tx_raw - reference
                tr_u, tx_u = _unique(tr, tx_local)
                info["mxtp23"] = x_info
                arrays.update(
                    _real_imu(tr_u, tx_u, target, cal, acc_filter_mode, human_lever_arm, allow_partial=True)
                )
                attached_real = True
            except ValueError:
                attached_real = False
        if not attached_real:
            arrays["imu6_valid_mask"] = np.zeros((n, 6), dtype=bool)
            warnings.append("MXTP23 incomplete or unavailable. Only synthetic human IMUs available.")
        elif not have_real:
            warnings.append("MXTP23 incomplete. Partial tracker availability marked in imu6_valid_mask.")
    if drops.any():
        warnings.append("Interpolated sensor gaps are marked in drop_mask.")
    if has_tb:
        arrays.update(_object_imu(tb, tt, target, cal, acc_filter_mode, apply_lever_arm))
    else:
        ident_rot = np.tile(np.eye(3, dtype=np.float64), (n, 1, 1))
        ident_6d = rotmat_to_rot6d(ident_rot)
        arrays.update(
            obj_imu_real=np.concatenate((np.zeros((n, 3), dtype=np.float64), ident_6d), axis=1),
            obj_rot=ident_rot,
            obj_rot_6d=ident_6d,
            tb100_acc_smpl=np.zeros((n, 3), dtype=np.float64),
            tb100_ori_smpl=ident_rot,
            tb100_gyro_smpl=np.zeros((n, 3), dtype=np.float64),
        )

    anchored = bool(has_tb and cal.obj_trans_init is not None)
    # Coordinate transfer between live standing-floor calibration and the
    # sequence-wide canonical floor. A ghost is never a measured trajectory.
    anchor = cal.obj_trans_init.copy() if anchored else np.zeros(3)
    if anchored:
        anchor[1] += shift - cal.floor_shift_y
    elif has_tb:
        warnings.append("Uninitialized object position. Re-anchor before inference.")
    if not cal.human_calibrated and human_imu_source == "real":
        warnings.append("Human mounting calibration has not been confirmed.")
    if has_tb and not cal.world_calibrated:
        warnings.append("TB100 world alignment has not been confirmed.")
    obj_vel = np.zeros((n, 3))
    obj_vel[0] = cal.obj_vel_init if has_tb else np.zeros(3)
    mesh = str(obj_mesh_path or cal.mesh_path or "")
    arrays.update(obj_trans=np.tile(anchor, (n, 1)), obj_trans_valid=(np.arange(n) == 0) & anchored,
                  obj_vel=obj_vel, contact_init=cal.contact_init if has_tb else np.zeros(3),
                  obj_scale=np.full(n, cal.mesh_scale), drop_mask=drops,
                  betas=np.zeros(16, dtype=np.float32), time_s=np.arange(n) / FPS)
    for key in ("lfoot_contact", "rfoot_contact", "lhand_contact", "rhand_contact", "obj_contact"):
        arrays[key] = np.zeros(n, dtype=bool)
    for side, ids in (("l", [7, 10]), ("r", [8, 11])):
        foot = pos[:, ids]
        arrays[side + "foot_contact"] = ((foot[..., 1] < 0.07)
                                         & (np.linalg.norm(_velocity(foot), axis=-1) < 0.24)).any(axis=1)
    seq = {k: _tensor(v) for k, v in arrays.items()}
    seq.update(schema_version=SCHEMA, dataset="imuhoi_demo_capture", seq_name=str(name),
               num_frames=n, fps=FPS, frame_rate=FPS,
               host_ts_s=torch.from_numpy(host.copy()), human_imu_source=human_imu_source,
               human_imu=seq["human_imu_" + human_imu_source], obj_imu=seq["obj_imu_real"],
               body_model_type="smplh", canonical_body_model_gender="neutral",
               canonical_betas="zero", gender="neutral", canonical_skeleton_version=1,
               acc_filter_mode=acc_filter_mode, apply_lever_arm=bool(apply_lever_arm),
               human_lever_arm=bool(human_lever_arm),
               has_object=bool(has_tb), obj_name=Path(mesh).stem if mesh else cal.profile_id,
               obj_mesh_path=mesh or None, obj_mesh_scale=cal.mesh_scale,
               obj_trans_source="ghost_anchor" if anchored else "unknown",
               object_ground_truth=False, contact_ground_truth=False,
               human_pose_source="MVN_retarget", clock_fit=info,
               calibration=cal.to_dict(), warnings=warnings,
               inference_ready=bool(anchored or not has_tb))
    set_initial_states(seq)
    return save_export(take, seq, name)


def _export_path(take, file=None):
    folder = (Path(take) / "exports").resolve()
    if not file:
        paths = [
            p for p in folder.glob("*.pt")
            if not p.name.startswith(".") and not p.stem.endswith("_infer")
        ]
        if not paths:
            raise FileNotFoundError("No exported sequences in " + str(folder))
        file = max(paths, key=lambda p: p.stat().st_mtime_ns)
    file = Path(file)
    path = (folder / file if file.parent == Path(".") else file).resolve()
    if path.parent != folder or path.name.startswith(".") or path.suffix != ".pt" or not path.is_file():
        raise ValueError("Expected an existing .pt file in the take's exports directory")
    return path


def load_pt(path):
    return torch.load(str(path), map_location="cpu")


def _to_np(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def load_playback_bundle(take_dir, pt_file=None, infer_file=None) -> dict:
    path = _export_path(take_dir, pt_file)
    seq = load_pt(path)
    n = seq["num_frames"]
    speed = torch.linalg.vector_norm(seq["sensor_vel_glb"][:, -2:], dim=-1).amax(dim=1)
    waves = dict(hand_speed=speed.numpy(), obj_acc=torch.linalg.vector_norm(seq["obj_imu"][:, :3], dim=-1).numpy(),
                 imu6_norm=torch.linalg.vector_norm(seq.get("xsens_6imu_acc_smpl",
                                                            seq["human_imu"][..., :3]), dim=-1).mean(1).numpy(),
                 drop_frames=torch.where(seq["drop_mask"])[0].tolist())
    pred_human = pred_obj = pred_contact = None
    if infer_file and infer_file != "none":
        pred = load_pt(_export_path(take_dir, infer_file))
        if pred.get("source_pt", path.name) != path.name:
            raise ValueError("Prediction belongs to a different capture")
        if pred.get("T_input", n) != n:
            raise ValueError("Prediction length does not match capture")
        if pred.get("local_quats_xyzw") is not None and pred.get("root_trans") is not None:
            pred_human = {key: _to_np(pred[key]) for key in ("local_quats_xyzw", "root_trans")}
        if pred.get("pred_obj_trans") is not None:
            pred_obj = _to_np(pred["pred_obj_trans"])
        if pred.get("pred_contact") is not None:
            pred_contact = _to_np(pred["pred_contact"])
    keys = ("schema_version", "dataset", "seq_name", "frame_rate", "warnings", "inference_ready",
            "floor_shift_y", "human_imu_source", "acc_filter_mode", "crop", "object_ground_truth")
    return dict(take_id=Path(take_dir).name, pt_file=path.name, infer_file=infer_file,
                meta={k: seq[k] for k in keys if k in seq}, fps=FPS, num_frames=n,
                local_quats_xyzw=seq["local_quats_xyzw"].numpy(), root_trans=seq["trans"].numpy(),
                joints_24=seq["position_global_full_gt_world"].numpy(),
                obj_rot_xyzw=continuous_quats(rotmat_to_quat_xyzw(seq["obj_rot"].numpy())).astype(np.float32),
                obj_trans=seq["obj_trans"].numpy(), obj_trans_source=seq["obj_trans_source"],
                obj_mesh_path=seq["obj_mesh_path"], obj_mesh_scale=seq["obj_mesh_scale"],
                pred_human=pred_human, pred_obj_trans=pred_obj, pred_contact=pred_contact, waveforms=waves)
