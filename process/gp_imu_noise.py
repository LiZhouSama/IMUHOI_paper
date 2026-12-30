"""GlobalPose / PNP physical IMU noise simulation for 7-IMU (6 body + 1 object) streams.

Implements two faithful variants of the sensor + mounting + calibration error model
used in GlobalPose (Yi et al., SIGGRAPH 2025) and PNP (Yi et al., SIGGRAPH 2024,
Sec. 3.2 & Sec. 4.1), adapted to inject physical world-frame acceleration and
orientation errors into the 30 fps 7-IMU stream without altering the clean
kinematic baseline when noise is zero:

* ``gp_paper``: Strictly follows the equations and parameters stated in the PNP /
  GlobalPose papers:
    - Sensor sliding position offset (1e-2 m init expectation + 1e-3 m/sqrt(s) walk)
    - Mounting rotation drift walk (1e-2 rad/sqrt(s))
    - Raw 60 fps accelerometer noise (0.05 m/s^2 white + 1e-4 m/s^2/sqrt(s) walk)
    - Raw 60 fps gyroscope noise (5e-3 rad/s white + 1e-5 rad/s/sqrt(s) walk)
      integrated at 60 fps (using exact SO(3) step angular velocity so zero-noise
      integration introduces zero Euler truncation drift)
    - T-pose static calibration perturbations on R_BS (0.1 rad expectation) and
      R_IW (0.01 rad expectation, shared across sensors in the sequence)
    - Physically coupled gravity leakage when noisy orientation rotates specific force
    - Does NOT add the undocumented per-frame 0.1 rad white orientation jump.

* ``gp_code``: Mirrors GlobalPose's released ``imu_synthesis.py::_syn_imu(skip_ESKF=True)``
  verbatim at 60 fps on all 7 sensors, including the code-only per-frame Gaussian
  orientation perturbation ``exp(randn * 0.1 * sqrt(pi/8))`` before gravity removal.
"""
from __future__ import annotations

import math
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from configs import FRAME_RATE, _SENSOR_POS_INDICES, _SENSOR_ROT_INDICES
from utils.rotation_conversions import matrix_to_rotation_6d, rotation_6d_to_matrix
from utils.utils import (
    NOISE_KEY_REFERENCE_ROOT,
    _make_noise_generator,
    _stable_sequence_seed,
    sequence_noise_key,
)


def canonical_sequence_noise_key(file_path: str) -> str:
    """Re-root any ``.../process/...`` corpus path onto ``NOISE_KEY_REFERENCE_ROOT``."""
    real = os.path.realpath(os.path.abspath(file_path))
    if os.environ.get("IMUHOI_NOISE_KEY_MODE", "reference").strip().lower() == "native":
        return real
    posix = real.replace(os.sep, "/")
    anchor = posix.rfind("/process/")
    if anchor >= 0:
        return NOISE_KEY_REFERENCE_ROOT + posix[anchor:]
    return sequence_noise_key(file_path)

GP_NORM_TO_AXIS_STD = math.sqrt(math.pi / 8.0)  # E[||N(0, I_3)||] * sqrt(pi/8) == 1
GP_GRAVITY_WORLD = (0.0, -9.8, 0.0)
GP_SIM_FPS = 60.0

GP_PAPER_NOISE_CFG: Dict[str, float] = {
    "slide_init_mean": 1e-2,        # m, expected norm
    "slide_walk_speed": 1e-3,       # m / sqrt(s), expected norm density
    "mount_rot_init_mean": 1e-1,    # rad, expected norm (R_BS calibration error, ~5.73 deg)
    "mount_rot_walk_speed": 1e-2,   # rad / sqrt(s), expected norm density (~0.57 deg/sqrt(s))
    "world_cal_init_mean": 1e-2,    # rad, expected norm (R_IW calibration error, ~0.57 deg)
    "acc_white_std": 5e-2,          # m/s^2 per axis
    "acc_walk_std": 1e-4,           # m/s^2 / sqrt(s) per axis
    "gyro_white_std": 5e-3,         # rad/s per axis
    "gyro_walk_std": 1e-5,          # rad/s / sqrt(s) per axis
    "rot_white_mean": 0.0,          # rad, no per-frame white orientation jump in paper
    "exact_gyro_kinematics": 1.0,   # use SO(3) log angular velocity to avoid clean Euler drift
}

GP_CODE_NOISE_CFG: Dict[str, float] = {
    "slide_init_mean": 1e-2,
    "slide_walk_speed": 1e-3,
    "mount_rot_init_mean": 1e-1,
    "mount_rot_walk_speed": 1e-2,
    "world_cal_init_mean": 0.0,     # omitted in released imu_synthesis.py
    "acc_white_std": 5e-2,
    "acc_walk_std": 1e-4,
    "gyro_white_std": 5e-3,
    "gyro_walk_std": 1e-5,
    "rot_white_mean": 1e-1,         # code-only per-frame ~5.73 deg white orientation noise
    "exact_gyro_kinematics": 0.0,   # use matrix central difference as in IMUSimulator
}


def get_gp_noise_cfg(mode: str = "gp_paper", overrides: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    mode_key = str(mode).strip().lower()
    if mode_key == "gp_paper":
        cfg = dict(GP_PAPER_NOISE_CFG)
    elif mode_key == "gp_code":
        cfg = dict(GP_CODE_NOISE_CFG)
    else:
        raise ValueError(f"Unsupported GlobalPose noise mode: {mode!r} (expected 'gp_paper' or 'gp_code')")
    if overrides:
        cfg.update(overrides)
    return cfg


def _randn(shape, *, dtype: torch.dtype, device: torch.device, generator: Optional[torch.Generator]) -> torch.Tensor:
    return torch.randn(shape, dtype=dtype, device=device, generator=generator)


def _walking_noise(
    shape: Tuple[int, ...],
    step_std: float,
    *,
    dtype: torch.dtype,
    device: torch.device,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    if step_std == 0.0:
        return torch.zeros(shape, dtype=dtype, device=device)
    steps = _randn(shape, dtype=dtype, device=device, generator=generator) * float(step_std)
    return torch.cumsum(steps, dim=0)


def axis_angle_to_matrix_f64(rotvec: torch.Tensor) -> torch.Tensor:
    """Exact float64 Rodrigues exponential map from [..., 3] to [..., 3, 3]."""
    orig_shape = rotvec.shape[:-1]
    v = rotvec.reshape(-1, 3)
    theta_sq = (v * v).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta_sq)
    small = theta < 1e-8

    # Safe division for non-small angles; Taylor series for small angles.
    theta_safe = torch.where(small, torch.ones_like(theta), theta)
    theta_sq_safe = theta_safe * theta_safe
    a = torch.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        torch.sin(theta_safe) / theta_safe,
    )
    b = torch.where(
        small,
        0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
        (1.0 - torch.cos(theta_safe)) / theta_sq_safe,
    )

    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    zero = torch.zeros_like(vx)
    K = torch.stack(
        [
            zero, -vz, vy,
            vz, zero, -vx,
            -vy, vx, zero,
        ],
        dim=-1,
    ).reshape(-1, 3, 3)
    K2 = torch.bmm(K, K)
    eye = torch.eye(3, dtype=v.dtype, device=v.device).unsqueeze(0).expand(v.shape[0], -1, -1)
    R = eye + a.unsqueeze(-1) * K + b.unsqueeze(-1) * K2
    return R.reshape(*orig_shape, 3, 3)


def matrix_to_axis_angle_f64(matrix: torch.Tensor) -> torch.Tensor:
    """Stable float64 SO(3) logarithm [..., 3, 3] -> [..., 3] via Shepperd's quaternion."""
    orig_shape = matrix.shape[:-2]
    m = matrix.reshape(-1, 3, 3)
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    trace = m00 + m11 + m22

    # Four candidate unnormalized quaternions (w, x, y, z) to avoid zero division everywhere.
    q0 = torch.stack([1.0 + trace, m21 - m12, m02 - m20, m10 - m01], dim=-1)
    q1 = torch.stack([m21 - m12, 1.0 + m00 - m11 - m22, m01 + m10, m02 + m20], dim=-1)
    q2 = torch.stack([m02 - m20, m01 + m10, 1.0 - m00 + m11 - m22, m12 + m21], dim=-1)
    q3 = torch.stack([m10 - m01, m02 + m20, m12 + m21, 1.0 - m00 - m11 + m22], dim=-1)

    cands = torch.stack([q0, q1, q2, q3], dim=1)  # [B, 4, 4]
    scores = torch.stack([1.0 + trace, 1.0 + m00 - m11 - m22, 1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22], dim=-1)
    best = scores.argmax(dim=-1)
    q = cands[torch.arange(m.shape[0], device=m.device), best]
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-15)

    # Canonicalize hemisphere w >= 0 so rotation angle lies in [0, pi].
    sign = torch.where(q[:, :1] < 0.0, -torch.ones_like(q[:, :1]), torch.ones_like(q[:, :1]))
    q = q * sign
    w = q[:, :1]
    vec = q[:, 1:]
    vec_norm = torch.linalg.norm(vec, dim=-1, keepdim=True)
    small = vec_norm < 1e-10
    vec_norm_safe = torch.where(small, torch.ones_like(vec_norm), vec_norm)
    scale = torch.where(
        small,
        2.0 / w.clamp_min(1e-8),
        2.0 * torch.atan2(vec_norm_safe, w) / vec_norm_safe,
    )
    rotvec = vec * scale
    return rotvec.reshape(*orig_shape, 3)


def random_rotation_matrices_f64(
    count: int,
    *,
    device: torch.device,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    """Sample ``count`` Haar-uniform rotation matrices on SO(3)."""
    q = _randn((count, 4), dtype=torch.float64, device=device, generator=generator)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-15)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack([r00, r01, r02, r10, r11, r12, r20, r21, r22], dim=-1).reshape(count, 3, 3)


def upsample_trajectory_2x(pos_30: torch.Tensor, rot_30: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Upsample 30 fps [T, S, 3] & [T, S, 3, 3] to 60 fps [2T-1, S, 3] & [2T-1, S, 3, 3].

    Even indices ``[::2]`` match the input 30 fps frames identically.
    """
    pos_64 = pos_30.to(dtype=torch.float64, device="cpu")
    rot_64 = rot_30.to(dtype=torch.float64, device="cpu")
    T, S, _ = pos_64.shape
    if T <= 1:
        return pos_64.clone(), rot_64.clone()

    N = 2 * T - 1
    t_30 = np.arange(T, dtype=np.float64)
    t_60 = np.arange(N, dtype=np.float64) * 0.5
    if T >= 4:
        pos_60_np = CubicSpline(t_30, pos_64.numpy(), axis=0)(t_60)
        pos_60 = torch.from_numpy(pos_60_np).to(dtype=torch.float64)
        pos_60[0::2] = pos_64  # exact knot preservation
    else:
        pos_60 = torch.empty((N, S, 3), dtype=torch.float64)
        pos_60[0::2] = pos_64
        pos_60[1::2] = 0.5 * (pos_64[:-1] + pos_64[1:])

    # Exact geodesic midpoint Slerp on SO(3) for odd indices.
    rel = torch.matmul(rot_64[:-1].transpose(-1, -2), rot_64[1:])
    half_step = axis_angle_to_matrix_f64(0.5 * matrix_to_axis_angle_f64(rel))
    rot_mid = torch.matmul(rot_64[:-1], half_step)

    rot_60 = torch.empty((N, S, 3, 3), dtype=torch.float64)
    rot_60[0::2] = rot_64
    rot_60[1::2] = rot_mid
    return pos_60, rot_60


def _gp_sim_acceleration(
    p_ws: torch.Tensor,
    r_ws: torch.Tensor,
    fps: float = GP_SIM_FPS,
    g_w: Tuple[float, float, float] = GP_GRAVITY_WORLD,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """GlobalPose ``IMUSimulator.get_acceleration`` returning (aW, aS) in shape [N, S, 3]."""
    N = p_ws.shape[0]
    if N >= 4:
        a_mid = p_ws[:-2] - 2.0 * p_ws[1:-1] + p_ws[2:]
        a0 = 2.0 * p_ws[0] - 5.0 * p_ws[1] + 4.0 * p_ws[2] - p_ws[3]
        a1 = 2.0 * p_ws[-1] - 5.0 * p_ws[-2] + 4.0 * p_ws[-3] - p_ws[-4]
        a_w = torch.cat((a0.unsqueeze(0), a_mid, a1.unsqueeze(0)), dim=0) * (fps * fps)
    elif N == 3:
        a_mid = (p_ws[0] - 2.0 * p_ws[1] + p_ws[2]) * (fps * fps)
        a_w = a_mid.unsqueeze(0).expand(3, -1, -1).clone()
    else:
        a_w = torch.zeros_like(p_ws)
    g_tensor = torch.tensor(g_w, dtype=p_ws.dtype, device=p_ws.device).view(1, 1, 3)
    a_s = torch.matmul(r_ws.transpose(-1, -2), (a_w - g_tensor).unsqueeze(-1)).squeeze(-1)
    return a_w, a_s


def _gp_sim_angular_velocity_secant(r_ws: torch.Tensor, fps: float = GP_SIM_FPS) -> torch.Tensor:
    """GlobalPose ``IMUSimulator.get_angular_velocity`` (matrix central differences)."""
    N = r_ws.shape[0]
    if N >= 3:
        rdot_mid = r_ws[2:] - r_ws[:-2]
        rdot0 = -3.0 * r_ws[0] + 4.0 * r_ws[1] - r_ws[2]
        rdot1 = 3.0 * r_ws[-1] - 4.0 * r_ws[-2] + r_ws[-3]
        rdot = torch.cat((rdot0.unsqueeze(0), rdot_mid, rdot1.unsqueeze(0)), dim=0) * (fps / 2.0)
    elif N == 2:
        diff = (r_ws[1] - r_ws[0]) * fps
        rdot = torch.stack([diff, diff], dim=0)
    else:
        return torch.zeros((*r_ws.shape[:-2], 3), dtype=r_ws.dtype, device=r_ws.device)
    w_hat = torch.matmul(r_ws.transpose(-1, -2), rdot)
    w_hat = 0.5 * (w_hat - w_hat.transpose(-1, -2))
    return torch.stack((w_hat[..., 2, 1], w_hat[..., 0, 2], w_hat[..., 1, 0]), dim=-1)


def _gp_sim_angular_velocity_exact_step(r_ws: torch.Tensor, fps: float = GP_SIM_FPS) -> torch.Tensor:
    """Exact discrete body-frame angular velocity so R[t] = R[t-1] @ exp(w[t]/fps) holds identically."""
    N, S = r_ws.shape[:2]
    w = torch.zeros((N, S, 3), dtype=r_ws.dtype, device=r_ws.device)
    if N > 1:
        rel = torch.matmul(r_ws[:-1].transpose(-1, -2), r_ws[1:])
        w[1:] = matrix_to_axis_angle_f64(rel) * float(fps)
        w[0] = w[1]
    return w


def integrate_gyro_parallel_scan(r_init: torch.Tensor, w_s: torch.Tensor, fps: float = GP_SIM_FPS) -> torch.Tensor:
    """Associative prefix product on SO(3): R_sim[0] = r_init, R_sim[t] = R_sim[t-1] @ exp(w_s[t]/fps)."""
    N, S = w_s.shape[:2]
    factors = torch.empty((N, S, 3, 3), dtype=w_s.dtype, device=w_s.device)
    factors[0] = r_init
    if N > 1:
        factors[1:] = axis_angle_to_matrix_f64(w_s[1:] / float(fps))
    step = 1
    while step < N:
        updated = factors.clone()
        updated[step:] = torch.matmul(factors[:-step], factors[step:])
        factors = updated
        step <<= 1
    return factors


def simulate_globalpose_world_errors(
    pos_30: torch.Tensor,
    rot_30: torch.Tensor,
    *,
    mode: str = "gp_paper",
    noise_cfg: Optional[Dict[str, float]] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Simulate GlobalPose physical IMU errors on [T, S, 3] & [T, S, 3, 3] 30 fps trajectories.

    Returns:
        delta_acc_world: [T, S, 3] world-frame acceleration perturbation (m/s^2) at 30 fps.
        delta_rot_local: [T, S, 3, 3] right-multiplied orientation error R_clean^T @ R_meas at 30 fps.
    """
    cfg = get_gp_noise_cfg(mode=mode, overrides=noise_cfg)
    pos_60, rot_60 = upsample_trajectory_2x(pos_30, rot_30)
    N, S, _ = pos_60.shape
    device = pos_60.device
    dtype = torch.float64
    k = GP_NORM_TO_AXIS_STD
    sqrt_dt = math.sqrt(1.0 / GP_SIM_FPS)
    g_tensor = torch.tensor(GP_GRAVITY_WORLD, dtype=dtype, device=device).view(1, 1, 3)

    # Clean 60 fps reference acceleration on the unperturbed trajectory.
    a_w_clean_60, _ = _gp_sim_acceleration(pos_60, rot_60, fps=GP_SIM_FPS)

    # 1. Random mounting R_BS, sliding dp_BS, and mounting/calibration rotation dR_BS.
    r_bs = random_rotation_matrices_f64(S, device=device, generator=generator)  # [S, 3, 3]

    dp_walk = _walking_noise((N, S, 3), cfg["slide_walk_speed"] * k * sqrt_dt, dtype=dtype, device=device, generator=generator)
    dp_init = _randn((1, S, 3), dtype=dtype, device=device, generator=generator) * (cfg["slide_init_mean"] * k)
    dp = dp_walk + dp_init

    dw_walk = _walking_noise((N, S, 3), cfg["mount_rot_walk_speed"] * k * sqrt_dt, dtype=dtype, device=device, generator=generator)
    dw_init = _randn((1, S, 3), dtype=dtype, device=device, generator=generator) * (cfg["mount_rot_init_mean"] * k)
    d_r = axis_angle_to_matrix_f64(dw_walk + dw_init)

    if cfg.get("world_cal_init_mean", 0.0) > 0.0:
        dw_iw = _randn((3,), dtype=dtype, device=device, generator=generator) * (cfg["world_cal_init_mean"] * k)
        d_r_iw_t = axis_angle_to_matrix_f64(dw_iw).transpose(-1, -2).view(1, 1, 3, 3)
    else:
        d_r_iw_t = torch.eye(3, dtype=dtype, device=device).view(1, 1, 3, 3)

    p_imu = pos_60 + torch.matmul(rot_60, dp.unsqueeze(-1)).squeeze(-1)
    r_imu = torch.matmul(torch.matmul(rot_60, r_bs.unsqueeze(0)), d_r)

    # 2. Raw specific force & angular velocity at 60 fps.
    _, a_s = _gp_sim_acceleration(p_imu, r_imu, fps=GP_SIM_FPS)
    if cfg.get("exact_gyro_kinematics", 1.0) > 0.5:
        w_s = _gp_sim_angular_velocity_exact_step(r_imu, fps=GP_SIM_FPS)
    else:
        w_s = _gp_sim_angular_velocity_secant(r_imu, fps=GP_SIM_FPS)

    # 3. MEMS accelerometer & gyroscope noise (white + random-walk bias).
    a_s_noisy = (
        a_s
        + _randn((N, S, 3), dtype=dtype, device=device, generator=generator) * cfg["acc_white_std"]
        + _walking_noise((N, S, 3), cfg["acc_walk_std"] * sqrt_dt, dtype=dtype, device=device, generator=generator)
    )
    w_s_noisy = (
        w_s
        + _randn((N, S, 3), dtype=dtype, device=device, generator=generator) * cfg["gyro_white_std"]
        + _walking_noise((N, S, 3), cfg["gyro_walk_std"] * sqrt_dt, dtype=dtype, device=device, generator=generator)
    )

    # 4. Gyroscope orientation integration (GlobalPose default skip_ESKF=True).
    r_sim = integrate_gyro_parallel_scan(r_imu[0], w_s_noisy, fps=GP_SIM_FPS)

    # 5. Optional code-only per-frame white orientation perturbation before gravity removal.
    if cfg.get("rot_white_mean", 0.0) > 0.0:
        n_r = axis_angle_to_matrix_f64(
            _randn((N, S, 3), dtype=dtype, device=device, generator=generator) * (cfg["rot_white_mean"] * k)
        )
        r_sim = torch.matmul(r_sim, n_r)

    # 6. T-pose calibration back to world / bone frames.
    r_sim_world = torch.matmul(d_r_iw_t, r_sim)
    a_sim_60 = torch.matmul(r_sim_world, a_s_noisy.unsqueeze(-1)).squeeze(-1) + g_tensor
    r_bone_60 = torch.matmul(r_sim_world, r_bs.transpose(-1, -2).unsqueeze(0))

    # If using secant gyro kinematics, subtract any zero-noise secant drift only when all noise is disabled?
    # No: in gp_code we faithfully reproduce imu_synthesis.py's exact R_bone output at 30 fps instants [::2].
    delta_acc_30 = a_sim_60[0::2] - a_w_clean_60[0::2]
    delta_rot_30 = torch.matmul(rot_60[0::2].transpose(-1, -2), r_bone_60[0::2])
    return delta_acc_30.to(dtype=pos_30.dtype, device=pos_30.device), delta_rot_30.to(dtype=rot_30.dtype, device=rot_30.device)


def unpack_clean_7imu_world(
    human_imu: torch.Tensor,
    obj_imu: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode stored clean ``human_imu`` [T, 6, 9] + ``obj_imu`` [T, 9] into world [T, 7, 3] & [T, 7, 3, 3]."""
    if obj_imu.dim() == 3 and obj_imu.shape[1] == 1:
        obj_imu = obj_imu.squeeze(1)

    acc_norm = human_imu[:, :, :3]
    ori_norm = rotation_6d_to_matrix(human_imu[:, :, 3:9].reshape(-1, 6)).reshape(-1, 6, 3, 3)
    r_root = ori_norm[:, 0]
    acc_root_abs = torch.cat([acc_norm[:, :1], acc_norm[:, 1:] + acc_norm[:, :1]], dim=1)
    # Since acc_root_abs = acc_world @ R_root, acc_world = acc_root_abs @ R_root^T = (R_root @ acc_root_abs^T)^T
    acc_body_w = torch.einsum("tij,tsj->tsi", r_root, acc_root_abs)
    r_body_w = torch.cat([ori_norm[:, :1], torch.matmul(r_root.unsqueeze(1), ori_norm[:, 1:])], dim=1)

    acc_obj_w = obj_imu[:, :3].unsqueeze(1)
    r_obj_w = rotation_6d_to_matrix(obj_imu[:, 3:9].reshape(-1, 6)).reshape(-1, 1, 3, 3)

    acc_7_w = torch.cat([acc_body_w, acc_obj_w], dim=1)
    r_7_w = torch.cat([r_body_w, r_obj_w], dim=1)
    return acc_7_w, r_7_w


def pack_7imu_from_world(
    acc_7_w: torch.Tensor,
    r_7_w: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode world [T, 7, 3] & [T, 7, 3, 3] back into DynaIP ``human_imu`` [T, 6, 9] & ``obj_imu`` [T, 9]."""
    acc_body_w = acc_7_w[:, :6]
    r_body_w = r_7_w[:, :6]
    r_root = r_body_w[:, 0]

    imu_acc_norm = torch.cat([acc_body_w[:, :1], acc_body_w[:, 1:] - acc_body_w[:, :1]], dim=1).bmm(r_root)
    imu_ori_norm = torch.cat(
        [r_body_w[:, :1], torch.matmul(r_body_w[:, :1].transpose(2, 3), r_body_w[:, 1:])],
        dim=1,
    )
    human_imu = torch.cat(
        [imu_acc_norm, matrix_to_rotation_6d(imu_ori_norm.reshape(-1, 3, 3)).reshape(-1, 6, 6)],
        dim=-1,
    )

    acc_obj_w = acc_7_w[:, 6]
    r_obj_w = r_7_w[:, 6]
    obj_imu = torch.cat([acc_obj_w, matrix_to_rotation_6d(r_obj_w)], dim=-1)
    return human_imu, obj_imu


def apply_globalpose_sequence_noise(
    seq_data: dict,
    file_path: str,
    *,
    base_seed: Optional[int] = 42,
    mode: str = "gp_paper",
    noise_cfg: Optional[Dict[str, float]] = None,
) -> None:
    """In-place sequence-level GlobalPose 7-IMU noise injection compatible with ``IMUDataset``."""
    pos_all = seq_data.get("position_global_full_gt_world")
    rot_all = seq_data.get("rotation_global")
    obj_trans = seq_data.get("obj_trans")
    obj_rot = seq_data.get("obj_rot")
    if pos_all is None or rot_all is None or obj_trans is None or obj_rot is None:
        raise KeyError(f"Sequence {file_path} is missing 7-IMU world kinematics for GlobalPose synthesis.")

    if not isinstance(pos_all, torch.Tensor):
        pos_all = torch.from_numpy(np.asarray(pos_all))
    if not isinstance(rot_all, torch.Tensor):
        rot_all = torch.from_numpy(np.asarray(rot_all))
    if not isinstance(obj_trans, torch.Tensor):
        obj_trans = torch.from_numpy(np.asarray(obj_trans))
    if not isinstance(obj_rot, torch.Tensor):
        obj_rot = torch.from_numpy(np.asarray(obj_rot))

    pos_body = pos_all[:, _SENSOR_POS_INDICES, :].float()
    rot_body = rot_all[:, _SENSOR_ROT_INDICES, :, :].float()
    pos_obj = obj_trans.squeeze(-1).float().unsqueeze(1)
    rot_obj_f = obj_rot.float()
    if rot_obj_f.shape[-1] == 6 and rot_obj_f.dim() == 2:
        rot_obj_f = rotation_6d_to_matrix(rot_obj_f)
    rot_obj = rot_obj_f.reshape(-1, 1, 3, 3)

    pos_7 = torch.cat([pos_body, pos_obj], dim=1)
    rot_7 = torch.cat([rot_body, rot_obj], dim=1)

    human_imu_clean = seq_data.get("human_imu")
    obj_imu_clean = seq_data.get("obj_imu")
    if human_imu_clean is None or obj_imu_clean is None:
        from dataset.dataset_IMUHOI import _build_human_imu_root, _build_object_imu

        human_imu_clean = _build_human_imu_root(pos_all.float(), rot_all.float(), _SENSOR_POS_INDICES, _SENSOR_ROT_INDICES, FRAME_RATE)
        obj_imu_clean = _build_object_imu(matrix_to_rotation_6d(rot_obj[:, 0]), pos_obj[:, 0], FRAME_RATE)
    else:
        if not isinstance(human_imu_clean, torch.Tensor):
            human_imu_clean = torch.from_numpy(np.asarray(human_imu_clean))
        if not isinstance(obj_imu_clean, torch.Tensor):
            obj_imu_clean = torch.from_numpy(np.asarray(obj_imu_clean))
        human_imu_clean = human_imu_clean.float()
        obj_imu_clean = obj_imu_clean.float()

    acc_7_clean, r_7_clean = unpack_clean_7imu_world(human_imu_clean, obj_imu_clean)

    noise_key = canonical_sequence_noise_key(file_path)
    seq_seed = _stable_sequence_seed(base_seed, noise_key)
    generator = _make_noise_generator(seq_seed, torch.device("cpu"))

    delta_acc_w, delta_rot = simulate_globalpose_world_errors(
        pos_7,
        rot_7,
        mode=mode,
        noise_cfg=noise_cfg,
        generator=generator,
    )

    acc_7_noisy = acc_7_clean + delta_acc_w.to(acc_7_clean.dtype)
    r_7_noisy = torch.matmul(r_7_clean, delta_rot.to(r_7_clean.dtype))
    human_imu_noisy, obj_imu_noisy = pack_7imu_from_world(acc_7_noisy, r_7_noisy)

    seq_data["human_imu"] = human_imu_noisy.float()
    seq_data["obj_imu"] = obj_imu_noisy.float()
    # Ensure real-IMU override slots do not bypass the requested 7-IMU synthetic noise.
    seq_data["human_imu_real"] = None
    seq_data["obj_imu_real"] = None
    seq_data["sequence_noise_applied"] = True
