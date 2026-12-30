import math
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation as Rot

from configs import FRAME_RATE, _SENSOR_POS_INDICES, _SENSOR_ROT_INDICES
from dataset.dataset_IMUHOI import _build_human_imu_root, _build_object_imu
from process.gp_imu_noise import (
    GP_NORM_TO_AXIS_STD,
    apply_globalpose_sequence_noise,
    axis_angle_to_matrix_f64,
    integrate_gyro_parallel_scan,
    matrix_to_axis_angle_f64,
    pack_7imu_from_world,
    simulate_globalpose_world_errors,
    unpack_clean_7imu_world,
)
from utils.rotation_conversions import matrix_to_rotation_6d, rotation_6d_to_matrix


def _synthetic_sequence(T: int = 90, seed: int = 7) -> dict:
    gen = torch.Generator()
    gen.manual_seed(seed)
    t = torch.linspace(0.0, (T - 1) / float(FRAME_RATE), T, dtype=torch.float32)

    pos_all = torch.zeros((T, 24, 3), dtype=torch.float32)
    rot_all = torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3).repeat(T, 24, 1, 1)
    for j in range(24):
        phase = 0.2 * j
        pos_all[:, j, 0] = 0.4 * torch.sin(1.8 * t + phase)
        pos_all[:, j, 1] = 0.9 + 0.05 * j + 0.1 * torch.cos(2.3 * t + phase)
        pos_all[:, j, 2] = 0.3 * t + 0.15 * torch.sin(1.1 * t - phase)
        aa = torch.stack(
            [
                0.35 * torch.sin(1.5 * t + phase),
                0.50 * torch.cos(1.2 * t - phase),
                0.25 * torch.sin(2.1 * t + 0.5 * phase),
            ],
            dim=-1,
        ).to(torch.float64)
        rot_all[:, j] = axis_angle_to_matrix_f64(aa).float()

    obj_trans = torch.stack(
        [
            0.5 * torch.sin(1.6 * t),
            0.8 + 0.15 * torch.sin(2.4 * t),
            0.3 * t + 0.2,
        ],
        dim=-1,
    )
    obj_aa = torch.stack(
        [0.4 * torch.sin(1.9 * t), 0.6 * torch.cos(1.3 * t), 0.3 * torch.sin(0.9 * t)],
        dim=-1,
    ).to(torch.float64)
    obj_rot = axis_angle_to_matrix_f64(obj_aa).float()
    human_imu = _build_human_imu_root(pos_all, rot_all, _SENSOR_POS_INDICES, _SENSOR_ROT_INDICES, FRAME_RATE)
    obj_imu = _build_object_imu(matrix_to_rotation_6d(obj_rot), obj_trans, FRAME_RATE)
    return {
        "position_global_full_gt_world": pos_all,
        "rotation_global": rot_all,
        "obj_trans": obj_trans,
        "obj_rot": obj_rot,
        "human_imu": human_imu,
        "obj_imu": obj_imu,
    }


def test_so3_exp_log_matches_scipy_including_edge_angles():
    rng = np.random.RandomState(0)
    generic = rng.randn(64, 3) * 0.8
    tiny = rng.randn(16, 3) * 1e-10
    axes = rng.randn(16, 3)
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    near_pi = axes * (math.pi - 1e-7)
    exact_pi = axes * math.pi
    vecs = np.concatenate([np.zeros((1, 3)), tiny, generic, near_pi, exact_pi], axis=0)

    vecs_t = torch.from_numpy(vecs).to(torch.float64)
    mats_t = axis_angle_to_matrix_f64(vecs_t)
    mats_ref = torch.from_numpy(Rot.from_rotvec(vecs).as_matrix())
    assert torch.allclose(mats_t, mats_ref, atol=1e-12, rtol=1e-12)

    recovered = matrix_to_axis_angle_f64(mats_t)
    remapped = axis_angle_to_matrix_f64(recovered)
    assert torch.allclose(remapped, mats_t, atol=1e-11, rtol=1e-11)


def test_parallel_gyro_scan_matches_sequential_loop():
    gen = torch.Generator().manual_seed(123)
    N, S = 135, 7
    r_init = axis_angle_to_matrix_f64(torch.randn((S, 3), dtype=torch.float64, generator=gen) * 0.5)
    w_s = torch.randn((N, S, 3), dtype=torch.float64, generator=gen) * 2.0

    r_scan = integrate_gyro_parallel_scan(r_init, w_s, fps=60.0)

    r_seq = torch.empty_like(r_scan)
    r_seq[0] = r_init
    steps = axis_angle_to_matrix_f64(w_s[1:] / 60.0)
    for t in range(1, N):
        r_seq[t] = torch.matmul(r_seq[t - 1], steps[t - 1])

    assert torch.allclose(r_scan, r_seq, atol=1e-12, rtol=1e-12)


def test_pack_unpack_7imu_roundtrip_and_zero_noise_identity():
    seq = _synthetic_sequence(T=80)
    acc_w, r_w = unpack_clean_7imu_world(seq["human_imu"], seq["obj_imu"])
    himu_rt, oimu_rt = pack_7imu_from_world(acc_w, r_w)
    assert torch.allclose(himu_rt, seq["human_imu"], atol=2e-6, rtol=2e-6)
    assert torch.allclose(oimu_rt, seq["obj_imu"], atol=2e-6, rtol=2e-6)

    zero_cfg = {
        "slide_init_mean": 0.0,
        "slide_walk_speed": 0.0,
        "mount_rot_init_mean": 0.0,
        "mount_rot_walk_speed": 0.0,
        "world_cal_init_mean": 0.0,
        "acc_white_std": 0.0,
        "acc_walk_std": 0.0,
        "gyro_white_std": 0.0,
        "gyro_walk_std": 0.0,
        "rot_white_mean": 0.0,
        "exact_gyro_kinematics": 1.0,
    }
    seq_copy = {k: v.clone() for k, v in seq.items()}
    apply_globalpose_sequence_noise(
        seq_copy,
        "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/process/IMUHOI++cano/processed_split_data_OMOMO_full/test/0001.pt",
        base_seed=42,
        mode="gp_paper",
        noise_cfg=zero_cfg,
    )
    assert seq_copy["sequence_noise_applied"] is True
    assert torch.allclose(seq_copy["human_imu"], seq["human_imu"], atol=3e-6, rtol=3e-6)
    assert torch.allclose(seq_copy["obj_imu"], seq["obj_imu"], atol=3e-6, rtol=3e-6)


def test_gp_paper_vs_gp_code_statistics_and_determinism():
    seq = _synthetic_sequence(T=150)
    path_main = "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/process/IMUHOI++cano/processed_split_data_IMHD/test/seq0.pt"
    path_ws = "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix/process/IMUHOI++cano/processed_split_data_IMHD/test/seq0.pt"

    s1 = {k: v.clone() for k, v in seq.items()}
    s2 = {k: v.clone() for k, v in seq.items()}
    apply_globalpose_sequence_noise(s1, path_main, base_seed=42, mode="gp_paper")
    apply_globalpose_sequence_noise(s2, path_ws, base_seed=42, mode="gp_paper")
    assert torch.equal(s1["human_imu"], s2["human_imu"])
    assert torch.equal(s1["obj_imu"], s2["obj_imu"])

    # Monte-Carlo check over 24 realizations: GP-Paper has ~5.7 deg static bias and low frame-to-frame jitter,
    # whereas GP-Code adds ~5.7 deg per-frame white orientation jitter (much larger frame-diff angle).
    pos_7 = torch.cat(
        [seq["position_global_full_gt_world"][:, _SENSOR_POS_INDICES], seq["obj_trans"].unsqueeze(1)],
        dim=1,
    )
    rot_7 = torch.cat(
        [seq["rotation_global"][:, _SENSOR_ROT_INDICES], seq["obj_rot"].unsqueeze(1)],
        dim=1,
    )
    gen = torch.Generator().manual_seed(99)
    paper_angles, paper_steps = [], []
    code_angles, code_steps = [], []
    deg = 180.0 / math.pi
    for _ in range(24):
        _, dr_p = simulate_globalpose_world_errors(pos_7, rot_7, mode="gp_paper", generator=gen)
        _, dr_c = simulate_globalpose_world_errors(pos_7, rot_7, mode="gp_code", generator=gen)
        aa_p = matrix_to_axis_angle_f64(dr_p.to(torch.float64))
        aa_c = matrix_to_axis_angle_f64(dr_c.to(torch.float64))
        paper_angles.append(aa_p.norm(dim=-1).mean().item() * deg)
        code_angles.append(aa_c.norm(dim=-1).mean().item() * deg)
        step_p = matrix_to_axis_angle_f64(torch.matmul(dr_p[:-1].transpose(-1, -2), dr_p[1:]).to(torch.float64))
        step_c = matrix_to_axis_angle_f64(torch.matmul(dr_c[:-1].transpose(-1, -2), dr_c[1:]).to(torch.float64))
        paper_steps.append(step_p.norm(dim=-1).mean().item() * deg)
        code_steps.append(step_c.norm(dim=-1).mean().item() * deg)

    assert 4.0 < float(np.mean(paper_angles)) < 8.0
    assert 6.5 < float(np.mean(code_angles)) < 11.0
    assert float(np.mean(paper_steps)) < 0.5
    assert float(np.mean(code_steps)) > 5.0
