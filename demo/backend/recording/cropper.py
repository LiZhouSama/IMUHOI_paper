from __future__ import annotations

from pathlib import Path

import torch

from ..kinematics.rotations import geodesic_angle_deg
from ..kinematics.smplh_retarget import FEET
from .exporter import (
    FPS, SCHEMA, _export_path, load_playback_bundle, load_pt, save_export, set_initial_states,
)


# Never infer temporality from shape. T can coincide with 3, 6, 10, 52 or
# even the number of canonical object surface samples.
# Note: `betas` is a 1D canonical zero vector [16] (non-temporal); legacy [T, 16]
# tensors are normalized on crop read.
TEMPORAL_KEYS = frozenset({
    "host_ts_s", "time_s", "pose", "pose_hand", "trans",
    "position_global_full_gt_world", "rotation_global", "rotation_local_full_gt_list",
    "local_quats_xyzw", "root_vel", "sensor_vel_root", "sensor_vel_glb", "ori_root_reduced",
    "xsens_6imu_acc_smpl", "xsens_6imu_ori_smpl", "human_imu", "human_imu_real", "human_imu_synth",
    "tb100_acc_smpl", "tb100_ori_smpl", "tb100_gyro_smpl", "obj_imu", "obj_imu_real",
    "obj_rot", "obj_rot_6d", "obj_scale", "obj_trans", "obj_trans_valid", "obj_vel",
    "lfoot_contact", "rfoot_contact", "lhand_contact", "rhand_contact", "obj_contact",
    "contact_endpoint", "contact_endpoint_gauss", "lhand_obj_direction", "rhand_obj_direction",
    "lhand_lb", "rhand_lb", "drop_mask", "xsens_drop_mask", "imu6_valid_mask",
})


def _inspect(seq, start):
    n = len(seq["pose"])
    if not 0 <= start < n:
        raise ValueError("Crop start is outside the capture")
    window = slice(max(0, start - 3), min(n, start + 4))
    hand = float(seq["sensor_vel_glb"][window, -2:].norm(dim=-1).max())
    root = float(seq["root_vel"][window].norm(dim=-1).max())
    acc = float(seq["obj_imu"][window, :3].norm(dim=-1).max())
    omega = float(seq["tb100_gyro_smpl"][window].norm(dim=-1).max())
    gaps = bool(seq["drop_mask"][window].any())
    quiet = acc < 0.25 and omega < 0.2 and not gaps
    stationary = hand < 0.15 and root < 0.1 and quiet
    warning = None
    if gaps:
        warning = "A sensor gap overlaps the new start."
    elif not stationary:
        warning = "Start is moving. Use parent predictions or a measured initial state."
    elif start and not _unchanged_anchor(seq, start):
        warning = "Stationarity alone cannot recover an object's new position."
    return dict(start_frame=start, is_stationary=stationary, object_quiet=quiet,
                hand_speed_mps=hand, root_speed_mps=root, obj_acc_mps2=acc,
                obj_gyro_rads=omega, has_gap=gaps, warning=warning)


def _unchanged_anchor(seq, start):
    # Heuristic only, conditioned on the original settled start. Do not reuse
    # the ghost after the object moved or rotated and came to rest somewhere else.
    if not bool(seq.get("inference_ready", True)):
        return False
    if not bool(seq["obj_trans_valid"][0]):
        return False
    contact_init = seq.get("contact_init")
    if contact_init is not None and len(contact_init) >= 3 and float(contact_init[2]) >= 0.5:
        return False
    prefix = slice(0, start + 1)
    if bool(seq["drop_mask"][prefix].any()):
        return False
    if float(seq["obj_vel_init"].norm()) >= 0.01:
        return False
    if float(seq["tb100_acc_smpl"][prefix].norm(dim=1).max()) >= 0.25:
        return False
    if float(seq["tb100_gyro_smpl"][prefix].norm(dim=1).max()) >= 0.2:
        return False
    obj_rot = seq.get("obj_rot")
    if obj_rot is not None and len(obj_rot) > start:
        r0 = obj_rot[0].detach().cpu().numpy()
        rp = obj_rot[prefix].detach().cpu().numpy()
        if float(geodesic_angle_deg(r0, rp).max()) >= 3.0:
            return False
    return True


def inspect_crop_start(pt_path, start_frame) -> dict:
    return _inspect(load_pt(Path(pt_path)), int(start_frame))


def _vec3(value, label):
    v = torch.as_tensor(value, dtype=torch.float32).clone()
    if v.shape != (3,) or not torch.isfinite(v).all():
        raise ValueError(label + " must have exactly three finite values")
    return v


def _prediction(take, path, seq, start):
    sidecar = path.with_name(path.stem + "_infer.pt")
    if not sidecar.exists():
        return None
    data = load_pt(_export_path(take, sidecar))
    if (data.get("source_pt", path.name) != path.name
            or data.get("T_input", len(seq["pose"])) != len(seq["pose"])):
        raise ValueError("Parent inference file does not match the source take")
    pos = data.get("pred_obj_trans")
    if pos is None or start >= len(pos):
        return None
    velocity = data.get("pred_obj_vel")
    if velocity is not None and start < len(velocity):
        v = velocity[start]
    else:
        lo, hi = max(0, start - 1), min(len(pos) - 1, start + 1)
        if hi == lo:
            return None
        v = (pos[hi] - pos[lo]) * (FPS / (hi - lo))
    contact = data.get("pred_contact")
    c = None if contact is None or start >= len(contact) else contact[start, :3]
    return _vec3(pos[start], "pred_obj_trans"), _vec3(v, "pred_obj_vel"), c


def crop_exported_take(take_dir, source_pt_path, start_frame, end_frame, reanchor_mode="auto",
                       obj_trans_init_override=None, contact_init_override=None) -> dict:
    """Export inclusive [start_frame, end_frame], matching the timeline's out marker.

    Explicit positions are in the source playback coordinate system. Human and
    object states receive exactly the same vertical shift after re-anchoring.
    """
    path = _export_path(take_dir, source_pt_path)
    src = load_pt(path)
    if src.get("schema_version") != SCHEMA:
        raise ValueError("Unsupported capture schema")
    start, end = int(start_frame), int(end_frame)
    n = len(src["pose"])
    if not 0 <= start <= end < n:
        raise ValueError("Expected 0 <= start_frame <= end_frame < num_frames (inclusive)")
    if reanchor_mode not in ("auto", "manual", "inference", "preserve", "dock", "bimanual_clamp"):
        raise ValueError("Unsupported reanchor mode")
    status = _inspect(src, start)
    result = dict(src)
    for key in TEMPORAL_KEYS.intersection(src):
        value = src[key]
        if value is not None:
            if len(value) != n:
                raise ValueError("Temporal field has inconsistent length: " + key)
            result[key] = value[start:end + 1].clone()
    count = end - start + 1
    if "betas" in result and result["betas"] is not None:
        betas_val = result["betas"]
        if isinstance(betas_val, torch.Tensor) and betas_val.dim() == 2 and len(betas_val) == n:
            result["betas"] = betas_val[start].clone()
        elif isinstance(betas_val, torch.Tensor):
            result["betas"] = betas_val.clone()
    result.setdefault("dataset", "imuhoi_demo_capture")
    result.setdefault("frame_rate", FPS)
    result.setdefault("fps", FPS)
    result["time_s"] = torch.arange(count, dtype=torch.float32) / FPS
    result["num_frames"] = count
    result["warnings"] = list(src["warnings"])
    root_index = start + src.get("crop", {}).get("root_start_frame", 0)
    result["crop"] = dict(parent_pt=path.name, start_frame=start, end_frame=end,
                          root_start_frame=root_index, reanchor_mode=reanchor_mode)
    result["seq_name"] = "%s_crop_%d_%d" % (path.stem, start, end)
    valid = bool(src["obj_trans_valid"][start])
    anchor = src["obj_trans"][start].clone()
    speed = src["obj_vel"][start].clone() if valid else None
    contact = src["contact_init"].clone() if not start else None
    source = src["obj_trans_source"] if valid else "unknown"
    pred = None
    if start and reanchor_mode in ("auto", "inference"):
        pred = _prediction(take_dir, path, src, start)
        if pred is not None:
            anchor, speed, contact = pred
            source = "parent_inference"
            valid = True
    if reanchor_mode == "inference" and pred is None and start:
        raise ValueError("Run inference on the parent take before using this crop mode")
    if obj_trans_init_override is not None:
        anchor = _vec3(obj_trans_init_override, "obj_trans_init_override")
        valid, source = True, "manual"
    elif reanchor_mode == "manual":
        raise ValueError("Manual re-anchoring requires an object position")
    elif reanchor_mode == "bimanual_clamp":
        anchor = result["position_global_full_gt_world"][0, 22:24].mean(0)
        valid, source = True, "bimanual_clamp"
    elif reanchor_mode == "dock":
        cal = src["calibration"]
        dock_raw = cal.get("dock_position") if cal.get("dock_position") is not None else cal.get("dock_pos")
        if dock_raw is None:
            raise ValueError("No dock_position saved in calibration")
        anchor = _vec3(dock_raw, "dock_position")
        anchor[1] += src["floor_shift_y"] - cal["floor_shift_y"]
        valid, source = True, "dock"
    elif not valid and status["object_quiet"] and _unchanged_anchor(src, start):
        valid, source = True, "assumed_stationary"
    if contact_init_override is not None:
        contact = _vec3(contact_init_override, "contact_init_override")
    if contact is None:
        contact = torch.zeros(3)
        if not status["object_quiet"]:
            result["warnings"].append("Moving start without contact labels. Contacts are placeholders.")
    contact = _vec3(contact, "contact_init")
    if bool(((contact < 0) | (contact > 1)).any()):
        raise ValueError("Contact values must be in [0,1]")
    if speed is None and status["object_quiet"]:
        speed = torch.zeros(3)
    # Preserve the original file and crop interval if the new state cannot
    # be observed. For nonzero crop starts without proof of zero displacement,
    # parent inference, measured dock/anchor, or explicit override, keep
    # inference_ready=False with a clear warning.
    has_obj = bool(src.get("has_object", True))
    if not has_obj:
        result["inference_ready"] = bool(not status["has_gap"])
    else:
        result["inference_ready"] = bool(valid and speed is not None and not status["has_gap"])
    if not result["inference_ready"]:
        if has_obj and start and not valid:
            result["warnings"].append(
                "Cannot prove zero object displacement from frame 0 to crop start (%d); "
                "re-anchor via parent inference, dock/bimanual anchor, or explicit override before independent inference."
                % start
            )
        else:
            result["warnings"].append(
                "Use parent inference with this interval or re-anchor before independent inference."
            )
    result["obj_trans_source"] = source
    result["obj_trans_valid"].zero_()
    result["obj_trans_valid"][0] = valid
    result["obj_trans"] = anchor.expand(count, 3).clone()
    result["obj_vel"].zero_()
    if speed is not None:
        result["obj_vel"][0] = speed
    result["contact_init"] = contact
    shift = -float(result["position_global_full_gt_world"][:, FEET, 1].min())
    for key in ("trans", "position_global_full_gt_world", "obj_trans"):
        result[key][..., 1] += shift
    result["floor_shift_y"] = float(src["floor_shift_y"]) + shift
    result["crop"]["floor_delta_y"] = shift
    # Derivatives at the cut were computed on the full sequence. Retain the
    # surrounding samples' information rather than inventing a zero velocity.
    set_initial_states(result)
    summary = save_export(take_dir, result, result["seq_name"], is_crop=True)
    summary.update(start_frame=start, end_frame=end, floor_shift_y=result["floor_shift_y"], start_check=status)
    return summary
