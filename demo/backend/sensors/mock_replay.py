"""Deterministic physically realistic mock sensor simulator & raw .npz take replayer.

Generates synchronized 60 Hz Xsens MVN (``MXTP02`` 23-segment pose + ``MXTP23`` 17 physical
trackers) and 133 Hz TB100 object IMU streams with exact real-world physics:
  - Hidden world yaw offset between Xsens and TB100: ``psi = +37.0 deg`` (about SMPL +Y)
  - Constant inter-system latency offset: ``dt = +28.0 ms`` (TB100 lags Xsens by 28 ms)
  - TB100 negative specific force ``g - a_linear`` (``1g = 9.794 m/s^2``)
  - TB100 hardware clock drift ``+2864 ppm`` + uint32 microsecond counter
  - Realistic constant sensor-to-bone mounting rotations ``R_S_from_B`` on all 17 trackers
  - Strap positions of the six body IMUs as measured on the real captures (``HUMAN_LEVER_ARMS_M``)
  - Realistic Gaussian sensor noise

Interactive actions via ``trigger_action(action)``:
  ``"idle"``, ``"tpose"``, ``"gyro_wave"``, ``"bimanual_clamp"``, ``"palm_touch"``,
  ``"grasp_verify"``, ``"pickup_swing"``, ``"drop_tracker"``, ``"restore_trackers"``.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from ..config import (
    HUMAN_LEVER_ARMS_M,
    TB100_GRAVITY_MPS2,
    XSENS_17_TRACKER_IDS,
    XSENS_6IMU_POINT_SEGMENT_IDS,
    XSENS_6IMU_SEGMENT_IDS,
    XSENS_FPS,
)


MOCK_ACTIONS: Tuple[str, ...] = (
    "idle",
    "tpose",
    "gyro_wave",
    "bimanual_clamp",
    "palm_touch",
    "grasp_verify",
    "pickup_swing",
    "drop_tracker",
    "restore_trackers",
)

# Maps Xsens Z-up right-handed world (x, y, z) -> SMPL Y-up right-handed world (y, z, x).
XSENS_ZUP_TO_SMPL = np.array(
    [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

# Maps TB100 Z-up world -> SMPL Y-up world via Rx(-90 deg), matching tb_world_conv="Rx-90".
TB100_ZUP_TO_SMPL_RXM90 = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rotvec_to_mat(rv: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rv))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    ax = rv / theta
    x, y, z = float(ax[0]), float(ax[1]), float(ax[2])
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)


def _mat_to_rotvec(r: np.ndarray) -> np.ndarray:
    tr = float(np.trace(r))
    cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(cos_th)
    if theta < 1e-8:
        return 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=np.float64)
    denom = 2.0 * math.sin(theta)
    if abs(denom) < 1e-8:
        # Near pi: pick largest diagonal component
        diag = np.maximum(0.0, 0.5 * (np.diag(r) + 1.0))
        ax = np.sqrt(diag)
        if r[2, 1] - r[1, 2] < 0:
            ax[0] = -ax[0]
        if r[0, 2] - r[2, 0] < 0:
            ax[1] = -ax[1]
        if r[1, 0] - r[0, 1] < 0:
            ax[2] = -ax[2]
        n = float(np.linalg.norm(ax))
        return (ax / max(n, 1e-12)) * theta
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=np.float64) / denom
    return axis * theta


def _mat_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    """Convert a 3x3 SO(3) rotation matrix to a unit quaternion ``[w, x, y, z]``."""
    m00, m01, m02 = float(r[0, 0]), float(r[0, 1]), float(r[0, 2])
    m10, m11, m12 = float(r[1, 0]), float(r[1, 1]), float(r[1, 2])
    m20, m21, m22 = float(r[2, 0]), float(r[2, 1]), float(r[2, 2])
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if q[0] < 0.0:
        q = -q
    return q / n


def _smoothstep5(u: float) -> float:
    x = max(0.0, min(1.0, float(u)))
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _lerp_rot(r_a: np.ndarray, r_b: np.ndarray, alpha: float) -> np.ndarray:
    w = max(0.0, min(1.0, float(alpha)))
    if w <= 0.0:
        return r_a.copy()
    if w >= 1.0:
        return r_b.copy()
    rv = _mat_to_rotvec(r_a.T @ r_b)
    return r_a @ _rotvec_to_mat(rv * w)


def _euler_xyz_deg(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    return _rot_z(math.radians(rz_deg)) @ _rot_y(math.radians(ry_deg)) @ _rot_x(math.radians(rx_deg))


# Canonical SMPL-H neutral rest offsets (meters, SMPL Y-up: +X left, +Y up, +Z forward)
# Measured from datasets/smpl_models/smplh/neutral/model.npz with feet grounded at y=0.
_PELVIS_REST_SMPL = np.array([0.0, 0.921, 0.028], dtype=np.float64)
_BONE_OFFSETS_SMPL: Dict[int, Tuple[int, np.ndarray]] = {
    # seg_id: (parent_seg_id, rest_offset_from_parent_in_smpl_m)
    2: (1, np.array([0.0, 0.110, -0.015], dtype=np.float64)),     # L5
    3: (2, np.array([0.0, 0.085, -0.005], dtype=np.float64)),     # L3
    4: (3, np.array([0.0, 0.110, 0.005], dtype=np.float64)),      # T12
    5: (4, np.array([0.0, 0.105, -0.015], dtype=np.float64)),     # T8
    6: (5, np.array([0.0, 0.175, 0.010], dtype=np.float64)),      # Neck
    7: (6, np.array([0.0, 0.095, 0.020], dtype=np.float64)),      # Head
    8: (5, np.array([-0.080, 0.045, -0.015], dtype=np.float64)),  # Right Shoulder (collar)
    9: (8, np.array([-0.095, -0.007, -0.005], dtype=np.float64)), # Right Upper Arm
    10: (9, np.array([-0.254, -0.013, -0.021], dtype=np.float64)),# Right Forearm
    11: (10, np.array([-0.255, 0.008, -0.006], dtype=np.float64)),# Right Hand (wrist)
    12: (5, np.array([0.080, 0.045, -0.015], dtype=np.float64)),  # Left Shoulder (collar)
    13: (12, np.array([0.095, -0.007, -0.005], dtype=np.float64)),# Left Upper Arm
    14: (13, np.array([0.254, -0.013, -0.021], dtype=np.float64)),# Left Forearm
    15: (14, np.array([0.255, 0.008, -0.006], dtype=np.float64)), # Left Hand (wrist)
    16: (1, np.array([-0.070, -0.095, -0.010], dtype=np.float64)),# Right Upper Leg
    17: (16, np.array([-0.015, -0.375, -0.005], dtype=np.float64)),# Right Lower Leg
    18: (17, np.array([-0.005, -0.400, -0.030], dtype=np.float64)),# Right Foot
    19: (18, np.array([-0.015, -0.051, 0.120], dtype=np.float64)),# Right Toe
    20: (1, np.array([0.070, -0.095, -0.010], dtype=np.float64)), # Left Upper Leg
    21: (20, np.array([0.015, -0.375, -0.005], dtype=np.float64)),# Left Lower Leg
    22: (21, np.array([0.005, -0.400, -0.030], dtype=np.float64)),# Left Foot
    23: (22, np.array([0.015, -0.051, 0.120], dtype=np.float64)), # Left Toe
}

_RPALM_OFFSET_IN_RHAND = np.array([-0.107, -0.006, 0.001], dtype=np.float64)
_LPALM_OFFSET_IN_LHAND = np.array([0.107, -0.006, 0.001], dtype=np.float64)

# Deterministic non-trivial tracker strap mounting rotations R_S_from_B for all 17 trackers.
_TRACKER_MOUNT_R_SB: Dict[int, np.ndarray] = {
    1: _euler_xyz_deg(4.0, -12.0, 8.0),
    5: _euler_xyz_deg(-6.0, 15.0, -5.0),
    7: _euler_xyz_deg(8.0, 22.0, -10.0),
    8: _euler_xyz_deg(5.0, -10.0, 12.0),
    9: _euler_xyz_deg(18.0, -25.0, 14.0),
    10: _euler_xyz_deg(-22.0, 30.0, -16.0),
    11: _euler_xyz_deg(12.0, -18.0, 24.0),
    12: _euler_xyz_deg(-5.0, 10.0, -12.0),
    13: _euler_xyz_deg(-18.0, 25.0, -14.0),
    14: _euler_xyz_deg(24.0, -28.0, 15.0),
    15: _euler_xyz_deg(-12.0, 18.0, -24.0),
    16: _euler_xyz_deg(10.0, 16.0, -8.0),
    17: _euler_xyz_deg(-14.0, -24.0, 11.0),
    18: _euler_xyz_deg(7.0, 12.0, -6.0),
    20: _euler_xyz_deg(-10.0, -16.0, 8.0),
    21: _euler_xyz_deg(16.0, 20.0, -13.0),
    22: _euler_xyz_deg(-7.0, -12.0, 6.0),
}

# Strap positions of the six body IMUs: (segment whose origin is the reference point, offset in the frame
# of the sensor's segment). The other trackers sit at their segment origin.
_TRACKER_MOUNT_POS: Dict[int, Tuple[int, np.ndarray]] = {
    seg_id: (point_id, np.array(arm, dtype=np.float64))
    for seg_id, point_id, arm in zip(XSENS_6IMU_SEGMENT_IDS, XSENS_6IMU_POINT_SEGMENT_IDS, HUMAN_LEVER_ARMS_M)
}


def _tracker_pos(seg_id: int, pos: Dict[int, np.ndarray], rot: Dict[int, np.ndarray]) -> np.ndarray:
    if seg_id not in _TRACKER_MOUNT_POS:
        return pos[seg_id]
    point_id, arm = _TRACKER_MOUNT_POS[seg_id]
    return pos[point_id] + rot[seg_id] @ arm


# Exact 35.0-degree constant grasp offset G0 = R_WH^T @ R_WO for grasp_verify.
_GRASP_AXIS = np.array([0.6, 0.7, 0.3872983346207417], dtype=np.float64)
_GRASP_AXIS = _GRASP_AXIS / float(np.linalg.norm(_GRASP_AXIS))
GRASP_VERIFY_G0 = _rotvec_to_mat(math.radians(35.0) * _GRASP_AXIS)


class _KinematicSceneModel:
    """Continuous-time deterministic kinematic evaluator for all mock studio actions."""

    def __init__(
        self,
        world_yaw_deg: float = 37.0,
        tb_latency_s: float = 0.028,
        tb_drift_ppm: float = 2864.0,
    ) -> None:
        self.world_yaw_rad = math.radians(float(world_yaw_deg))
        self.tb_latency_s = float(tb_latency_s)
        self.tb_drift_ppm = float(tb_drift_ppm)
        self.R_smpl_from_tb_world = _rot_y(self.world_yaw_rad) @ TB100_ZUP_TO_SMPL_RXM90
        self.R_sensor_from_obj = np.eye(3, dtype=np.float64)

        # Precompute exact dock position from the pickup_swing grasp reach pose so contact is seamless.
        reach_locals = self._arm_reach_dock_locals()
        reach_pos, reach_rot = self._fk(reach_locals)
        self.dock_pos_smpl = reach_pos[11] + reach_rot[11] @ _RPALM_OFFSET_IN_RHAND

    @staticmethod
    def _arm_reach_dock_locals() -> Dict[int, np.ndarray]:
        return {
            5: _rot_x(math.radians(6.0)),
            9: _rot_y(math.radians(58.0)) @ _rot_z(math.radians(48.0)),
            10: _rot_y(math.radians(32.0)),  # pure 1-DOF elbow
            11: _rot_x(math.radians(-10.0)),
            13: _rot_z(math.radians(-68.0)) @ _rot_y(math.radians(-8.0)),
            14: _rot_y(math.radians(-14.0)),
        }

    def _fk(
        self,
        local_rots: Dict[int, np.ndarray],
        pelvis_pos: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        pos: Dict[int, np.ndarray] = {}
        rot: Dict[int, np.ndarray] = {}
        pos[1] = _PELVIS_REST_SMPL.copy() if pelvis_pos is None else pelvis_pos.copy()
        rot[1] = local_rots.get(1, np.eye(3, dtype=np.float64)).copy()
        for seg_id in range(2, 24):
            parent_id, offset = _BONE_OFFSETS_SMPL[seg_id]
            r_parent = rot[parent_id]
            pos[seg_id] = pos[parent_id] + r_parent @ offset
            r_local = local_rots.get(seg_id)
            rot[seg_id] = r_parent if r_local is None else (r_parent @ r_local)
        return pos, rot

    def eval_action(
        self,
        action: str,
        t: float,
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], np.ndarray, np.ndarray]:
        """Evaluate ``(seg_pos_smpl, seg_rot_smpl, obj_pos_smpl, obj_rot_smpl)`` at time ``t``."""
        if action == "tpose":
            pos, rot = self._fk({})
            obj_pos = self.dock_pos_smpl.copy()
            obj_rot = np.eye(3, dtype=np.float64)
            return pos, rot, obj_pos, obj_rot

        if action == "bimanual_clamp":
            locals_d: Dict[int, np.ndarray] = {
                9: _rot_y(math.radians(52.0)) @ _rot_z(math.radians(38.0)),
                10: _rot_y(math.radians(48.0)),
                11: _rot_y(math.radians(-10.0)),
                13: _rot_y(math.radians(-52.0)) @ _rot_z(math.radians(-38.0)),
                14: _rot_y(math.radians(-48.0)),
                15: _rot_y(math.radians(10.0)),
            }
            pos, rot = self._fk(locals_d)
            r_palm = pos[11] + rot[11] @ _RPALM_OFFSET_IN_RHAND
            l_palm = pos[15] + rot[15] @ _LPALM_OFFSET_IN_LHAND
            obj_pos = 0.5 * (r_palm + l_palm)
            obj_rot = np.eye(3, dtype=np.float64)
            return pos, rot, obj_pos, obj_rot

        if action == "palm_touch":
            locals_d = self._arm_reach_dock_locals()
            pos, rot = self._fk(locals_d)
            r_palm = pos[11] + rot[11] @ _RPALM_OFFSET_IN_RHAND
            obj_pos = r_palm + np.array([0.0, -0.06, 0.0], dtype=np.float64)
            obj_rot = np.eye(3, dtype=np.float64)
            return pos, rot, obj_pos, obj_rot

        if action == "gyro_wave":
            # Irregular multi-axis 3D wave with smooth pauses for crisp dt & 3D yaw observability.
            cyc = t % 1.8
            if cyc < 0.25:
                env = _smoothstep5(cyc / 0.25)
            elif cyc < 1.25:
                env = 1.0
            elif cyc < 1.50:
                env = 1.0 - _smoothstep5((cyc - 1.25) / 0.25)
            else:
                env = 0.0

            w1 = 2.0 * math.pi * 0.95 * t
            w2 = 2.0 * math.pi * 1.45 * t + 0.7
            w3 = 2.0 * math.pi * 1.90 * t + 1.4
            rx = env * (0.62 * math.sin(w1) + 0.24 * math.sin(w3))
            ry = env * (0.68 * math.cos(w2) + 0.20 * math.sin(w1 * 1.3))
            rz = env * (0.58 * math.sin(w2 * 0.8 + 0.5) - 0.22 * math.cos(w3))

            locals_d = {
                5: _rot_y(0.06 * env * math.sin(w1 * 0.5)),
                9: _rot_y(math.radians(48.0) + 0.22 * env * math.sin(w1))
                @ _rot_z(math.radians(42.0) + 0.18 * env * math.cos(w2)),
                10: _rot_y(math.radians(65.0) + 0.20 * env * math.sin(w2 * 0.7)),
                11: _rot_x(rx) @ _rot_y(ry) @ _rot_z(rz),
                13: _rot_z(math.radians(-68.0)),
                14: _rot_y(math.radians(-12.0)),
            }
            pos, rot = self._fk(locals_d)
            r_palm = pos[11] + rot[11] @ _RPALM_OFFSET_IN_RHAND
            obj_rot = rot[11] @ GRASP_VERIFY_G0
            return pos, rot, r_palm, obj_rot

        if action == "grasp_verify":
            # Calm smooth 3D inspection rotation (~0.25 rad/s) so live R_WO vs R_WH @ G0
            # stays < 1.0 deg even with 28 ms uncompensated TB100 pipeline lag.
            w1 = 2.0 * math.pi * 0.09 * t
            w2 = 2.0 * math.pi * 0.12 * t + 0.6
            w3 = 2.0 * math.pi * 0.10 * t + 1.3
            rx = 0.36 * math.sin(w1)
            ry = 0.38 * math.sin(w2)
            rz = 0.30 * math.cos(w3)
            locals_d = {
                9: _rot_y(math.radians(46.0) + 0.05 * math.sin(w1))
                @ _rot_z(math.radians(40.0) + 0.04 * math.cos(w2)),
                10: _rot_y(math.radians(62.0)),
                11: _rot_x(rx) @ _rot_y(ry) @ _rot_z(rz),
                13: _rot_z(math.radians(-68.0)),
                14: _rot_y(math.radians(-12.0)),
            }
            pos, rot = self._fk(locals_d)
            r_palm = pos[11] + rot[11] @ _RPALM_OFFSET_IN_RHAND
            obj_rot = rot[11] @ GRASP_VERIFY_G0
            return pos, rot, r_palm, obj_rot

        if action == "pickup_swing":
            return self._eval_pickup_swing(t)

        # Default: "idle" gentle breathing standing pose, object resting on dock.
        breath = math.sin(2.0 * math.pi * 0.25 * t)
        locals_d = {
            5: _rot_x(math.radians(1.2 * breath)),
            7: _rot_y(math.radians(2.0 * math.sin(2.0 * math.pi * 0.12 * t))),
            9: _rot_z(math.radians(68.0 + 1.0 * breath)) @ _rot_y(math.radians(8.0)),
            10: _rot_y(math.radians(14.0)),
            13: _rot_z(math.radians(-68.0 - 1.0 * breath)) @ _rot_y(math.radians(-8.0)),
            14: _rot_y(math.radians(-14.0)),
        }
        pos, rot = self._fk(locals_d)
        obj_pos = self.dock_pos_smpl.copy()
        obj_rot = np.eye(3, dtype=np.float64)
        return pos, rot, obj_pos, obj_rot

    def _eval_pickup_swing(
        self,
        t: float,
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], np.ndarray, np.ndarray]:
        """8.0-second realistic HOI loop: 1s static -> reach -> lift -> swing -> place -> 1s static."""
        u = t % 8.0

        rest_locals: Dict[int, np.ndarray] = {
            5: np.eye(3, dtype=np.float64),
            9: _rot_z(math.radians(68.0)) @ _rot_y(math.radians(8.0)),
            10: _rot_y(math.radians(14.0)),
            11: np.eye(3, dtype=np.float64),
            13: _rot_z(math.radians(-68.0)) @ _rot_y(math.radians(-8.0)),
            14: _rot_y(math.radians(-14.0)),
        }
        reach_locals = self._arm_reach_dock_locals()
        lift_locals: Dict[int, np.ndarray] = {
            5: _rot_y(math.radians(-6.0)),
            9: _rot_y(math.radians(62.0)) @ _rot_z(math.radians(12.0)),
            10: _rot_y(math.radians(58.0)),
            11: _rot_x(math.radians(12.0)) @ _rot_z(math.radians(-10.0)),
            13: _rot_z(math.radians(-64.0)) @ _rot_y(math.radians(-12.0)),
            14: _rot_y(math.radians(-18.0)),
        }

        def blend_locals(a: Dict[int, np.ndarray], b: Dict[int, np.ndarray], alpha: float) -> Dict[int, np.ndarray]:
            keys = set(a.keys()) | set(b.keys())
            out: Dict[int, np.ndarray] = {}
            eye = np.eye(3, dtype=np.float64)
            for k in keys:
                out[k] = _lerp_rot(a.get(k, eye), b.get(k, eye), alpha)
            return out

        # Reference grasp rotation at moment of contact (u=2.2) so object orientation stays continuous.
        _, reach_rot = self._fk(reach_locals)
        r_grasp_offset = reach_rot[11].T  # At u=2.2: rot[11] @ r_grasp_offset == I_3

        if u < 1.0:
            # 0..1s: strictly stationary start
            pos, rot = self._fk(rest_locals)
            return pos, rot, self.dock_pos_smpl.copy(), np.eye(3, dtype=np.float64)

        if u < 2.2:
            # 1.0..2.2s: reach smoothly to object resting on dock
            alpha = _smoothstep5((u - 1.0) / 1.2)
            pos, rot = self._fk(blend_locals(rest_locals, reach_locals, alpha))
            return pos, rot, self.dock_pos_smpl.copy(), np.eye(3, dtype=np.float64)

        if u < 3.2:
            # 2.2..3.2s: grasp & lift
            alpha = _smoothstep5((u - 2.2) / 1.0)
            pos, rot = self._fk(blend_locals(reach_locals, lift_locals, alpha))
            r_palm = pos[11] + rot[11] @ _RPALM_OFFSET_IN_RHAND
            obj_rot = rot[11] @ r_grasp_offset
            return pos, rot, r_palm, obj_rot

        if u < 5.8:
            # 3.2..5.8s: dynamic 3D swing across torso with zero velocity at both ends
            tau = (u - 3.2) / 2.6
            env = math.sin(math.pi * tau) ** 2
            ang = 2.0 * math.pi * tau
            swing_locals: Dict[int, np.ndarray] = {
                5: _rot_y(math.radians(-6.0 + 18.0 * env * math.sin(ang))),
                9: _rot_y(math.radians(62.0 + 34.0 * env * math.sin(ang)))
                @ _rot_z(math.radians(12.0 - 28.0 * env * math.sin(2.0 * ang))),
                10: _rot_y(math.radians(58.0 + 24.0 * env * math.cos(ang))),
                11: _rot_x(math.radians(12.0 + 35.0 * env * math.sin(ang)))
                @ _rot_y(math.radians(28.0 * env * math.cos(ang)))
                @ _rot_z(math.radians(-10.0 + 30.0 * env * math.sin(2.0 * ang))),
                13: _rot_z(math.radians(-64.0)) @ _rot_y(math.radians(-12.0)),
                14: _rot_y(math.radians(-18.0)),
            }
            pos, rot = self._fk(swing_locals)
            r_palm = pos[11] + rot[11] @ _RPALM_OFFSET_IN_RHAND
            obj_rot = rot[11] @ r_grasp_offset
            return pos, rot, r_palm, obj_rot

        if u < 7.0:
            # 5.8..7.0s: place smoothly back onto dock
            alpha = _smoothstep5((u - 5.8) / 1.2)
            pos, rot = self._fk(blend_locals(lift_locals, reach_locals, alpha))
            r_palm = pos[11] + rot[11] @ _RPALM_OFFSET_IN_RHAND
            obj_rot = rot[11] @ r_grasp_offset
            return pos, rot, r_palm, obj_rot

        # 7.0..8.0s: release & retract smoothly while object sits stationary on dock
        alpha = _smoothstep5((u - 7.0) / 1.0)
        pos, rot = self._fk(blend_locals(reach_locals, rest_locals, alpha))
        return pos, rot, self.dock_pos_smpl.copy(), np.eye(3, dtype=np.float64)


class _RawTakeReplayer:
    """Optional real-time looper for saved raw capture ``.npz`` folders."""

    def __init__(self, source_dir: Path) -> None:
        self.source_dir = Path(source_dir)
        raw_dir = self.source_dir / "raw" if (self.source_dir / "raw").is_dir() else self.source_dir
        self.mxtp02_frames: List[Dict[str, Any]] = self._load_mxtp02(raw_dir / "mxtp02_pose.npz")
        self.mxtp23_frames: List[Dict[str, Any]] = self._load_mxtp23(raw_dir / "mxtp23_trackers.npz")
        self.tb100_frames: List[Dict[str, Any]] = self._load_tb100(raw_dir / "tb100_imu.npz")

        t0_candidates: List[float] = []
        t1_candidates: List[float] = []
        for seq in (self.mxtp02_frames, self.mxtp23_frames, self.tb100_frames):
            if seq:
                t0_candidates.append(float(seq[0]["rel_t"]))
                t1_candidates.append(float(seq[-1]["rel_t"]))
        if t0_candidates:
            t0 = min(t0_candidates)
            for seq in (self.mxtp02_frames, self.mxtp23_frames, self.tb100_frames):
                for item in seq:
                    item["rel_t"] = float(item["rel_t"]) - t0
            self.duration_s = max(0.5, max(t1_candidates) - t0)
        else:
            self.duration_s = 1.0

    @property
    def has_data(self) -> bool:
        return bool(self.mxtp02_frames or self.mxtp23_frames or self.tb100_frames)

    @staticmethod
    def _pick_ts(npz: Any, fallback_hz: float, n: int) -> np.ndarray:
        for key in ("host_ts_s", "perf_ts_s", "timestamps", "time_s"):
            if key in npz and len(npz[key]) == n:
                arr = np.asarray(npz[key], dtype=np.float64).reshape(-1)
                if np.isfinite(arr).all():
                    return arr
        return np.arange(n, dtype=np.float64) / float(fallback_hz)

    def _load_mxtp02(self, path: Path) -> List[Dict[str, Any]]:
        if not path.is_file():
            return []
        try:
            with np.load(path, allow_pickle=False) as data:
                pos_key = next((k for k in ("segment_positions", "positions", "pos") if k in data), None)
                quat_key = next((k for k in ("segment_quats_wxyz", "quats_wxyz", "quats") if k in data), None)
                if pos_key is None or quat_key is None:
                    return []
                pos_arr = np.asarray(data[pos_key], dtype=np.float64)
                quat_arr = np.asarray(data[quat_key], dtype=np.float64)
                if pos_arr.ndim != 3 or quat_arr.ndim != 3:
                    return []
                n_frames, n_segs, _ = pos_arr.shape
                seg_ids = (
                    [int(x) for x in data["segment_ids"]]
                    if "segment_ids" in data
                    else list(range(1, n_segs + 1))
                )
                ts = self._pick_ts(data, 60.0, n_frames)
                sc = (
                    np.asarray(data["sample_counter"], dtype=np.int64)
                    if "sample_counter" in data
                    else np.arange(1, n_frames + 1, dtype=np.int64)
                )
                tc = (
                    np.asarray(data["time_code_ms"], dtype=np.int64)
                    if "time_code_ms" in data
                    else np.rint((ts - ts[0]) * 1000.0).astype(np.int64) if n_frames else np.empty(0, dtype=np.int64)
                )
        except Exception:
            return []
        frames: List[Dict[str, Any]] = []
        for i in range(n_frames):
            frames.append(
                {
                    "rel_t": float(ts[i]),
                    "sample_counter": int(sc[i]),
                    "time_code_ms": int(tc[i]),
                    "has_fingers": bool(n_segs > 23),
                    "segment_positions": {sid: pos_arr[i, j].copy() for j, sid in enumerate(seg_ids)},
                    "segment_quats_wxyz": {sid: quat_arr[i, j].copy() for j, sid in enumerate(seg_ids)},
                }
            )
        return frames

    def _load_mxtp23(self, path: Path) -> List[Dict[str, Any]]:
        if not path.is_file():
            return []
        try:
            with np.load(path, allow_pickle=False) as data:
                quat_key = next((k for k in ("quat_wxyz", "quats_wxyz", "quats") if k in data), None)
                if quat_key is None:
                    return []
                quats = np.asarray(data[quat_key], dtype=np.float64)
                if quats.ndim != 3:
                    return []
                n_frames, n_tr, _ = quats.shape
                seg_ids = (
                    [int(x) for x in data["tracker_ids"]]
                    if "tracker_ids" in data
                    else (
                        [int(x) for x in data["segment_ids"]]
                        if "segment_ids" in data
                        else list(XSENS_17_TRACKER_IDS[:n_tr])
                    )
                )
                free_acc = (
                    np.asarray(data["free_acc"], dtype=np.float64)
                    if "free_acc" in data
                    else np.zeros((n_frames, n_tr, 3), dtype=np.float64)
                )
                local_acc = (
                    np.asarray(data["local_acc"], dtype=np.float64)
                    if "local_acc" in data
                    else np.zeros((n_frames, n_tr, 3), dtype=np.float64)
                )
                ang_vel = (
                    np.asarray(data["ang_vel"], dtype=np.float64)
                    if "ang_vel" in data
                    else np.zeros((n_frames, n_tr, 3), dtype=np.float64)
                )
                mag = (
                    np.asarray(data["mag"], dtype=np.float64)
                    if "mag" in data
                    else np.zeros((n_frames, n_tr, 3), dtype=np.float64)
                )
                present = (
                    np.asarray(data["present_mask"], dtype=bool)
                    if "present_mask" in data
                    else np.ones((n_frames, n_tr), dtype=bool)
                )
                ts = self._pick_ts(data, 60.0, n_frames)
                sc = (
                    np.asarray(data["sample_counter"], dtype=np.int64)
                    if "sample_counter" in data
                    else np.arange(1, n_frames + 1, dtype=np.int64)
                )
                tc = (
                    np.asarray(data["time_code_ms"], dtype=np.int64)
                    if "time_code_ms" in data
                    else np.rint((ts - ts[0]) * 1000.0).astype(np.int64) if n_frames else np.empty(0, dtype=np.int64)
                )
        except Exception:
            return []
        frames: List[Dict[str, Any]] = []
        for i in range(n_frames):
            trackers: Dict[int, Dict[str, np.ndarray]] = {}
            for j, sid in enumerate(seg_ids):
                if not bool(present[i, j]):
                    continue
                trackers[sid] = {
                    "quat_wxyz": quats[i, j].copy(),
                    "free_acc": free_acc[i, j].copy(),
                    "local_acc": local_acc[i, j].copy(),
                    "ang_vel": ang_vel[i, j].copy(),
                    "mag": mag[i, j].copy(),
                }
            frames.append(
                {
                    "rel_t": float(ts[i]),
                    "sample_counter": int(sc[i]),
                    "time_code_ms": int(tc[i]),
                    "trackers": trackers,
                }
            )
        return frames

    def _load_tb100(self, path: Path) -> List[Dict[str, Any]]:
        if not path.is_file():
            return []
        try:
            with np.load(path, allow_pickle=False) as data:
                if "quat_wxyz" not in data:
                    return []
                quats = np.asarray(data["quat_wxyz"], dtype=np.float64)
                n_frames = quats.shape[0]
                acc_key = "acc_sensor_g" if "acc_sensor_g" in data else "acc_g"
                gyro_key = "gyro_sensor_rads" if "gyro_sensor_rads" in data else "gyro_rads"
                acc = (
                    np.asarray(data[acc_key], dtype=np.float64)
                    if acc_key in data
                    else np.tile(np.array([0.0, -1.0, 0.0]), (n_frames, 1))
                )
                gyro = (
                    np.asarray(data[gyro_key], dtype=np.float64)
                    if gyro_key in data
                    else np.zeros((n_frames, 3), dtype=np.float64)
                )
                mag = (
                    np.asarray(data["mag"], dtype=np.float64)
                    if "mag" in data
                    else np.zeros((n_frames, 3), dtype=np.float64)
                )
                ts = self._pick_ts(data, 133.0, n_frames)
                dev_us = (
                    np.asarray(data["device_ts_unwrapped_us"], dtype=np.int64)
                    if "device_ts_unwrapped_us" in data
                    else (np.arange(n_frames, dtype=np.int64) * 7500)
                )
                epochs = (
                    np.asarray(data["reset_epoch"], dtype=np.int64)
                    if "reset_epoch" in data
                    else np.zeros(n_frames, dtype=np.int64)
                )
        except Exception:
            return []
        frames: List[Dict[str, Any]] = []
        for i in range(n_frames):
            u_us = int(dev_us[i])
            frames.append(
                {
                    "rel_t": float(ts[i]),
                    "device_ts_us": u_us & 0xFFFFFFFF,
                    "device_ts_unwrapped_us": u_us,
                    "reset_epoch": int(epochs[i]),
                    "quat_wxyz": quats[i].copy(),
                    "acc_g": acc[i].copy(),
                    "gyro_rads": gyro[i].copy(),
                    "mag": mag[i].copy(),
                }
            )
        return frames


class MockSensorPlayer:
    """Real-time synthetic 60 Hz Xsens + 133 Hz TB100 simulator (or raw .npz take replayer)."""

    def __init__(
        self,
        on_mxtp02: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_mxtp23: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_tb100: Optional[Callable[[Dict[str, Any]], None]] = None,
        world_yaw_deg: float = 37.0,
        tb_latency_s: float = 0.028,
        tb_drift_ppm: float = 2864.0,
        tb_hz: float = 133.333,
        seed: int = 20261221,
    ) -> None:
        self._on_mxtp02 = on_mxtp02
        self._on_mxtp23 = on_mxtp23
        self._on_tb100 = on_tb100

        self.world_yaw_deg = float(world_yaw_deg)
        self.tb_latency_s = float(tb_latency_s)
        self.tb_drift_ppm = float(tb_drift_ppm)
        self.xsens_hz = float(XSENS_FPS)
        self.tb_hz = float(tb_hz)

        self._scene = _KinematicSceneModel(
            world_yaw_deg=self.world_yaw_deg,
            tb_latency_s=self.tb_latency_s,
            tb_drift_ppm=self.tb_drift_ppm,
        )
        self._rng = np.random.default_rng(int(seed))
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.enabled: bool = False
        self.scenario: str = "studio_demo"
        self.source_dir: Optional[str] = None
        self._replayer: Optional[_RawTakeReplayer] = None
        self._active_action: str = "idle"
        self._prev_action: str = "idle"
        self._action_switch_t: float = -10.0
        self._dropped_trackers: Set[int] = set()

        self._sample_counter: int = 0
        self._sim_t0_perf: float = 0.0
        self._tb_base_us: int = 12_345_000

    @property
    def active_action(self) -> str:
        with self._lock:
            return self._active_action

    @property
    def dropped_trackers(self) -> List[int]:
        with self._lock:
            return sorted(self._dropped_trackers)

    def start(self, scenario: str = "studio_demo", source_dir: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            self.stop_locked()
            self.scenario = str(scenario or "studio_demo")
            self.source_dir = str(source_dir) if source_dir else None
            self._replayer = None
            if self.source_dir:
                rep = _RawTakeReplayer(Path(self.source_dir))
                if rep.has_data:
                    self._replayer = rep

            self._stop_event.clear()
            self.enabled = True
            self._sim_t0_perf = time.perf_counter()
            self._action_switch_t = -10.0
            self._thread = threading.Thread(
                target=self._run_loop,
                name="mock-sensor-player",
                daemon=True,
            )
            self._thread.start()
            return self.get_status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self.stop_locked()
            return self.get_status()

    def stop_locked(self) -> None:
        self._stop_event.set()
        self.enabled = False
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            self._lock.release()
            try:
                thread.join(timeout=1.0)
            finally:
                self._lock.acquire()

    def trigger_action(self, action: str) -> Dict[str, Any]:
        act = str(action).strip().lower()
        if act not in MOCK_ACTIONS:
            return {
                "ok": False,
                "action": act,
                "active_action": self.active_action,
                "dropped_trackers": self.dropped_trackers,
                "error": f"Unknown mock action {action!r}. Valid actions: {list(MOCK_ACTIONS)}",
            }

        with self._lock:
            if act == "drop_tracker":
                self._dropped_trackers.add(10)  # RightForearm (10)
            elif act == "restore_trackers":
                self._dropped_trackers.clear()
            else:
                sim_t = max(0.0, time.perf_counter() - self._sim_t0_perf)
                self._prev_action = self._active_action
                self._active_action = act
                self._action_switch_t = sim_t
            return {
                "ok": True,
                "action": act,
                "active_action": self._active_action,
                "dropped_trackers": sorted(self._dropped_trackers),
                "error": None,
            }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "scenario": self.scenario,
                "active_action": self._active_action,
                "dropped_trackers": sorted(self._dropped_trackers),
                "source_dir": self.source_dir,
            }

    def _eval_blended_scene(
        self,
        sim_t: float,
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], np.ndarray, np.ndarray]:
        with self._lock:
            act = self._active_action
            prev = self._prev_action
            sw_t = self._action_switch_t

        blend_dur = 0.25
        elapsed = sim_t - sw_t
        if prev != act and 0.0 <= elapsed < blend_dur:
            w = _smoothstep5(elapsed / blend_dur)
            p_a, r_a, op_a, or_a = self._scene.eval_action(prev, sim_t)
            p_b, r_b, op_b, or_b = self._scene.eval_action(act, sim_t)
            pos = {k: (1.0 - w) * p_a[k] + w * p_b[k] for k in p_b}
            rot = {k: _lerp_rot(r_a[k], r_b[k], w) for k in r_b}
            obj_pos = (1.0 - w) * op_a + w * op_b
            obj_rot = _lerp_rot(or_a, or_b, w)
            return pos, rot, obj_pos, obj_rot
        return self._scene.eval_action(act, sim_t)

    def synthesize_xsens_pair(
        self,
        sim_t: float,
        host_ts_s: float,
        perf_ts_s: float,
        sample_counter: int,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Synthesize one synchronized ``(mxtp02, mxtp23)`` frame pair at continuous time ``sim_t``."""
        eps = 1e-3
        p_m, r_m, _, _ = self._eval_blended_scene(sim_t - eps)
        p_0, r_0, _, _ = self._eval_blended_scene(sim_t)
        p_p, r_p, _, _ = self._eval_blended_scene(sim_t + eps)

        c_mat = XSENS_ZUP_TO_SMPL
        ct_mat = c_mat.T
        g_mvn = np.array([0.0, 0.0, -9.81], dtype=np.float64)
        mag_world_mvn = np.array([0.30, 0.0, -0.40], dtype=np.float64)

        seg_positions: Dict[int, np.ndarray] = {}
        seg_quats_wxyz: Dict[int, np.ndarray] = {}
        seg_rots_mvn: Dict[int, np.ndarray] = {}

        for seg_id in range(1, 24):
            pos_mvn = ct_mat @ p_0[seg_id]
            rot_mvn = ct_mat @ r_0[seg_id] @ c_mat
            seg_positions[seg_id] = pos_mvn
            seg_rots_mvn[seg_id] = rot_mvn
            seg_quats_wxyz[seg_id] = _mat_to_quat_wxyz(rot_mvn)

        with self._lock:
            dropped = set(self._dropped_trackers)

        trackers: Dict[int, Dict[str, np.ndarray]] = {}
        for seg_id in XSENS_17_TRACKER_IDS:
            if seg_id in dropped:
                continue
            r_sb = _TRACKER_MOUNT_R_SB[seg_id]
            # R_bone_smpl = C @ R_mvn_from_sensor @ R_S_from_B  =>  R_mvn_from_sensor = R_mvn_seg @ C^T @ R_S_from_B^T
            r_mvn_sensor = seg_rots_mvn[seg_id] @ ct_mat @ r_sb.T
            # Tiny realistic orientation jitter (~0.08 deg)
            ori_noise = _rotvec_to_mat(self._rng.normal(0.0, 0.0014, size=3))
            r_mvn_sensor_noisy = r_mvn_sensor @ ori_noise

            # Linear acceleration in SMPL world -> MVN Z-up free_acc
            s_m, s_0, s_p = (_tracker_pos(seg_id, p, r) for p, r in ((p_m, r_m), (p_0, r_0), (p_p, r_p)))
            acc_smpl = (s_p - 2.0 * s_0 + s_m) / (eps * eps)
            free_acc_mvn = (ct_mat @ acc_smpl) + self._rng.normal(0.0, 0.025, size=3)
            local_acc_sensor = r_mvn_sensor_noisy.T @ (free_acc_mvn - g_mvn)

            # World angular velocity in SMPL -> sensor-local angular_vel
            omega_smpl = _mat_to_rotvec(r_p[seg_id] @ r_m[seg_id].T) / (2.0 * eps)
            omega_mvn = ct_mat @ omega_smpl
            ang_vel_sensor = (r_mvn_sensor_noisy.T @ omega_mvn) + self._rng.normal(0.0, 0.008, size=3)

            mag_sensor = (r_mvn_sensor_noisy.T @ mag_world_mvn) + self._rng.normal(0.0, 0.005, size=3)
            trackers[seg_id] = {
                "quat_wxyz": _mat_to_quat_wxyz(r_mvn_sensor_noisy),
                "free_acc": free_acc_mvn,
                "local_acc": local_acc_sensor,
                "ang_vel": ang_vel_sensor,
                "mag": mag_sensor,
            }

        tc_ms = int(sim_t * 1000.0) & 0xFFFFFFFF
        mxtp02 = {
            "host_ts_s": float(host_ts_s),
            "perf_ts_s": float(perf_ts_s),
            "sample_counter": int(sample_counter),
            "time_code_ms": tc_ms,
            "character_id": 0,
            "has_fingers": False,
            "source": "mock",
            "segment_positions": seg_positions,
            "segment_quats_wxyz": seg_quats_wxyz,
        }
        mxtp23 = {
            "host_ts_s": float(host_ts_s),
            "perf_ts_s": float(perf_ts_s),
            "sample_counter": int(sample_counter),
            "time_code_ms": tc_ms,
            "character_id": 0,
            "source": "mock",
            "trackers": trackers,
        }
        return mxtp02, mxtp23

    def synthesize_tb100_frame(
        self,
        sim_t: float,
        host_ts_s: float,
        perf_ts_s: float,
    ) -> Dict[str, Any]:
        """Synthesize one TB100 frame at host time ``sim_t`` (delayed by ``tb_latency_s``)."""
        eps = 1e-3
        # TB100 reflects physical motion from tb_latency_s earlier (28 ms pipeline lag).
        tau = sim_t - self.tb_latency_s
        _, _, op_m, or_m = self._eval_blended_scene(tau - eps)
        _, _, op_0, or_0 = self._eval_blended_scene(tau)
        _, _, op_p, or_p = self._eval_blended_scene(tau + eps)

        acc_smpl = (op_p - 2.0 * op_0 + op_m) / (eps * eps)
        omega_smpl = _mat_to_rotvec(or_p @ or_m.T) / (2.0 * eps)

        r_map = self._scene.R_smpl_from_tb_world
        r_so = self._scene.R_sensor_from_obj
        # R_smpl_from_sensor = R_WO @ R_SO^T
        r_smpl_sensor = or_0 @ r_so.T
        r_tb_world_sensor = r_map.T @ r_smpl_sensor
        ori_noise = _rotvec_to_mat(self._rng.normal(0.0, 0.0012, size=3))
        r_tb_noisy = r_tb_world_sensor @ ori_noise

        # TB100 negative specific force: a_linear_tb = (g_tb - R_tb @ acc_s) * 9.794
        # => acc_tb_world_g = [0, 0, -1] - (R_map^T @ acc_smpl) / 9.794
        a_lin_tb_g = (r_map.T @ acc_smpl) / TB100_GRAVITY_MPS2
        acc_tb_world_g = np.array([0.0, 0.0, -1.0], dtype=np.float64) - a_lin_tb_g
        acc_sensor_g = (r_tb_noisy.T @ acc_tb_world_g) + self._rng.normal(0.0, 0.0025, size=3)

        gyro_sensor_rads = (r_smpl_sensor.T @ omega_smpl) + self._rng.normal(0.0, 0.006, size=3)
        mag_sensor = (r_tb_noisy.T @ np.array([0.32, -0.05, -0.42], dtype=np.float64)) + self._rng.normal(
            0.0, 0.004, size=3
        )

        # Simulate +2864 ppm TB100 oscillator drift (device clock runs faster than host: device_ts > host_ts).
        # Matches fit_tb100_hardware_clock where device_drift_ppm = (1 / slope - 1) * 1e6 = +2864 ppm.
        rate_scale = 1.0 + self.tb_drift_ppm * 1e-6
        hw_elapsed_us = int(round(max(0.0, sim_t) * rate_scale * 1e6))
        unwrapped_us = self._tb_base_us + hw_elapsed_us
        return {
            "host_ts_s": float(host_ts_s),
            "perf_ts_s": float(perf_ts_s),
            "device_ts_us": int(unwrapped_us & 0xFFFFFFFF),
            "device_ts_unwrapped_us": int(unwrapped_us),
            "reset_epoch": 0,
            "device_id": "2bec4100",
            "source": "mock",
            "quat_wxyz": _mat_to_quat_wxyz(r_tb_noisy),
            "acc_g": acc_sensor_g,
            "gyro_rads": gyro_sensor_rads,
            "mag": mag_sensor,
            "temp_c": 33.0,
            "qos": 7,
            "out_rate_hz": 800,
            "crc_ok": True,
        }

    def _run_loop(self) -> None:
        if self._replayer is not None:
            self._run_npz_replay_loop(self._replayer)
            return

        dt_x = 1.0 / self.xsens_hz
        dt_t = 1.0 / self.tb_hz
        t0_perf = self._sim_t0_perf
        next_x = t0_perf
        next_t = t0_perf

        while not self._stop_event.is_set():
            now_perf = time.perf_counter()
            did_work = False

            if now_perf >= next_x:
                sim_t = next_x - t0_perf
                host_ts_s = time.time() - (now_perf - next_x)
                self._sample_counter += 1
                mxtp02, mxtp23 = self.synthesize_xsens_pair(
                    sim_t=sim_t,
                    host_ts_s=host_ts_s,
                    perf_ts_s=next_x,
                    sample_counter=self._sample_counter,
                )
                if self._on_mxtp02 is not None:
                    self._on_mxtp02(mxtp02)
                if self._on_mxtp23 is not None:
                    self._on_mxtp23(mxtp23)
                next_x += dt_x
                if now_perf - next_x > 0.2:
                    next_x = now_perf + dt_x
                did_work = True

            if now_perf >= next_t:
                sim_t = next_t - t0_perf
                host_ts_s = time.time() - (now_perf - next_t)
                tb_frame = self.synthesize_tb100_frame(
                    sim_t=sim_t,
                    host_ts_s=host_ts_s,
                    perf_ts_s=next_t,
                )
                if self._on_tb100 is not None:
                    self._on_tb100(tb_frame)
                next_t += dt_t
                if now_perf - next_t > 0.2:
                    next_t = now_perf + dt_t
                did_work = True

            if not did_work:
                wake = min(next_x, next_t) - time.perf_counter()
                if wake > 0.0005:
                    self._stop_event.wait(timeout=min(wake, 0.01))

    def _run_npz_replay_loop(self, rep: _RawTakeReplayer) -> None:
        i02 = i23 = itb = 0
        loop_start_perf = time.perf_counter()
        loop_counter = 0

        # Compute strictly monotonic per-loop spans so sample_counter, time_code_ms, and
        # device_ts_unwrapped_us advance seamlessly across loop wraps.
        xsens_sc_spans: List[int] = []
        xsens_tc_spans: List[int] = []
        for seq in (rep.mxtp02_frames, rep.mxtp23_frames):
            if seq:
                xsens_sc_spans.append(max(1, int(seq[-1]["sample_counter"]) - int(seq[0]["sample_counter"]) + 1))
                xsens_tc_spans.append(max(17, int(seq[-1]["time_code_ms"]) - int(seq[0]["time_code_ms"]) + 17))
        sc_loop_span = max(xsens_sc_spans) if xsens_sc_spans else 1
        tc_loop_span = max(
            max(xsens_tc_spans) if xsens_tc_spans else 0,
            int(round(rep.duration_s * 1000.0)) + 17,
        )
        if rep.tb100_frames:
            tb_span_us = max(
                7500,
                int(rep.tb100_frames[-1]["device_ts_unwrapped_us"])
                - int(rep.tb100_frames[0]["device_ts_unwrapped_us"])
                + 7500,
            )
            tb_epoch_span = max(
                0,
                int(rep.tb100_frames[-1].get("reset_epoch", 0)) - int(rep.tb100_frames[0].get("reset_epoch", 0)),
            )
        else:
            tb_span_us = max(7500, int(round(rep.duration_s * 1e6)) + 7500)
            tb_epoch_span = 0

        def _emit_up_to(limit_rel: float, now_wall: float, now_perf: float) -> bool:
            nonlocal i02, i23, itb
            did = False
            sc_off = loop_counter * sc_loop_span
            tc_off = loop_counter * tc_loop_span
            tb_off_us = loop_counter * tb_span_us
            tb_epoch_off = loop_counter * tb_epoch_span

            while i02 < len(rep.mxtp02_frames) and rep.mxtp02_frames[i02]["rel_t"] <= limit_rel:
                src = rep.mxtp02_frames[i02]
                i02 += 1
                if self._on_mxtp02 is not None:
                    self._on_mxtp02(
                        {
                            "host_ts_s": now_wall,
                            "perf_ts_s": now_perf,
                            "sample_counter": int(src["sample_counter"] + sc_off),
                            "time_code_ms": int(src["time_code_ms"] + tc_off) & 0xFFFFFFFF,
                            "character_id": 0,
                            "has_fingers": bool(src["has_fingers"]),
                            "source": "mock",
                            "segment_positions": {k: v.copy() for k, v in src["segment_positions"].items()},
                            "segment_quats_wxyz": {k: v.copy() for k, v in src["segment_quats_wxyz"].items()},
                        }
                    )
                did = True

            while i23 < len(rep.mxtp23_frames) and rep.mxtp23_frames[i23]["rel_t"] <= limit_rel:
                src = rep.mxtp23_frames[i23]
                i23 += 1
                with self._lock:
                    dropped = set(self._dropped_trackers)
                trackers = {
                    k: {fk: fv.copy() for fk, fv in v.items()}
                    for k, v in src["trackers"].items()
                    if k not in dropped
                }
                if self._on_mxtp23 is not None:
                    self._on_mxtp23(
                        {
                            "host_ts_s": now_wall,
                            "perf_ts_s": now_perf,
                            "sample_counter": int(src["sample_counter"] + sc_off),
                            "time_code_ms": int(src["time_code_ms"] + tc_off) & 0xFFFFFFFF,
                            "character_id": 0,
                            "source": "mock",
                            "trackers": trackers,
                        }
                    )
                did = True

            while itb < len(rep.tb100_frames) and rep.tb100_frames[itb]["rel_t"] <= limit_rel:
                src = rep.tb100_frames[itb]
                itb += 1
                unwrapped_us = int(src["device_ts_unwrapped_us"]) + tb_off_us
                if self._on_tb100 is not None:
                    self._on_tb100(
                        {
                            "host_ts_s": now_wall,
                            "perf_ts_s": now_perf,
                            "device_ts_us": int(unwrapped_us & 0xFFFFFFFF),
                            "device_ts_unwrapped_us": unwrapped_us,
                            "reset_epoch": int(src.get("reset_epoch", 0)) + tb_epoch_off,
                            "source": "mock",
                            "quat_wxyz": src["quat_wxyz"].copy(),
                            "acc_g": src["acc_g"].copy(),
                            "gyro_rads": src["gyro_rads"].copy(),
                            "mag": src["mag"].copy(),
                            "temp_c": 32.0,
                            "qos": 7,
                            "out_rate_hz": 800,
                            "crc_ok": True,
                        }
                    )
                did = True
            return did

        while not self._stop_event.is_set():
            now_perf = time.perf_counter()
            now_wall = time.time()
            rel = now_perf - loop_start_perf
            if rel >= rep.duration_s:
                # Flush all remaining tail samples before wrapping to the next loop.
                _emit_up_to(float("inf"), now_wall, now_perf)
                loop_start_perf = now_perf
                i02 = i23 = itb = 0
                loop_counter += 1
                rel = 0.0

            emitted = _emit_up_to(rel, now_wall, now_perf)
            if not emitted:
                self._stop_event.wait(timeout=0.005)
