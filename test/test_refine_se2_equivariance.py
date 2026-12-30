"""Tests for gravity-aligned SE(2) coordinate equivariance of ObjectTrans refine_head."""
from types import SimpleNamespace
import math

import pytest
import torch
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix

from configs import _REDUCED_POSE_NAMES
from model.rnn.imuhoi_model import _infer_ot_refine_coord_frame
from model.rnn.object_trans_v2 import V2ObjectTransModule


def _yaw_matrix(angle_rad: float, dtype=torch.float32) -> torch.Tensor:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=dtype)


def _make_cfg(frame: str = "world"):
    return SimpleNamespace(
        imu_dim=9,
        obj_imu_dim=9,
        num_human_imus=6,
        hidden_dim_multiplier=1,
        refine_coord_frame=frame,
    )


def _randomize_refine_head(module: V2ObjectTransModule, seed: int = 123) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in module.refine_head.parameters():
            param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.15)


def test_default_world_frame_preserves_legacy_state_dict_keys():
    legacy = V2ObjectTransModule(SimpleNamespace(imu_dim=9, num_human_imus=6, hidden_dim_multiplier=1))
    assert legacy.refine_coord_frame == "world"
    sd = legacy.state_dict()
    assert "_refine_coord_frame_code" not in sd
    assert sd["refine_head.linear1.weight"].shape[1] == len(_REDUCED_POSE_NAMES) * 6 + 22

    reloaded = V2ObjectTransModule(_make_cfg("world"))
    reloaded.load_state_dict(sd, strict=True)

    xz_mod = V2ObjectTransModule(_make_cfg("xz_rel"))
    with pytest.raises(RuntimeError, match="refine_coord_frame"):
        xz_mod.load_state_dict(sd, strict=False)


def test_se2_refine_head_exact_translation_and_yaw_equivariance():
    torch.manual_seed(7)
    mod = V2ObjectTransModule(_make_cfg("se2"))
    mod.eval()
    _randomize_refine_head(mod, seed=99)

    bsz, seq_len = 3, 12
    pose_dim = len(_REDUCED_POSE_NAMES) * 6
    base_pose = torch.randn(bsz, seq_len, pose_dim)
    base_root = torch.randn(bsz, seq_len, 3) * 2.0
    fused_pos = base_root + torch.randn(bsz, seq_len, 3) * 0.4
    obj_vel = torch.randn(bsz, seq_len, 3)
    weights = torch.softmax(torch.randn(bsz, seq_len, 4), dim=-1)
    contact = torch.sigmoid(torch.randn(bsz, seq_len, 3))
    lhand = base_root + torch.randn(bsz, seq_len, 3) * 0.3
    rhand = base_root + torch.randn(bsz, seq_len, 3) * 0.3
    has_obj = torch.tensor([1.0, 1.0, 0.0])

    # Build valid 6-IMU stream where sensor 0 holds a valid 3D root rotation matrix (with arbitrary pitch/roll/yaw)
    human_imu = torch.randn(bsz, seq_len, 6, 9)
    root_rot = rotation_6d_to_matrix(torch.randn(bsz, seq_len, 6).reshape(-1, 6)).reshape(bsz, seq_len, 3, 3)
    human_imu[:, :, 0, 3:9] = matrix_to_rotation_6d(root_rot.reshape(-1, 3, 3)).reshape(bsz, seq_len, 6)

    out_orig = mod._compute_human_refinement(
        base_pose, base_root, fused_pos, obj_vel, weights, contact,
        lhand, rhand, has_obj, enable_refine=True, human_imu=human_imu,
    )
    assert out_orig["pose_delta"].abs().max().item() > 1e-3
    assert out_orig["root_trans_delta"].abs().max().item() > 1e-3

    # Apply arbitrary SE(2) transform: rotate around +Y by 127 deg and shift (X, Z) by (+42.5m, -73.8m)
    q_yaw = _yaw_matrix(2.216568)
    t_xz = torch.tensor([42.5, 0.0, -73.8]).view(1, 1, 3)

    def rot_vec(v):
        return torch.einsum("ij,btj->bti", q_yaw, v)

    base_root_2 = rot_vec(base_root) + t_xz
    fused_pos_2 = rot_vec(fused_pos) + t_xz
    lhand_2 = rot_vec(lhand) + t_xz
    rhand_2 = rot_vec(rhand) + t_xz
    obj_vel_2 = rot_vec(obj_vel)
    human_imu_2 = human_imu.clone()
    root_rot_2 = torch.einsum("ij,btjk->btik", q_yaw, root_rot)
    human_imu_2[:, :, 0, 3:9] = matrix_to_rotation_6d(root_rot_2.reshape(-1, 3, 3)).reshape(bsz, seq_len, 6)

    out_se2 = mod._compute_human_refinement(
        base_pose, base_root_2, fused_pos_2, obj_vel_2, weights, contact,
        lhand_2, rhand_2, has_obj, enable_refine=True, human_imu=human_imu_2,
    )

    assert torch.allclose(out_se2["pose_delta"], out_orig["pose_delta"], atol=1e-5)
    assert torch.allclose(out_se2["refined_pose"], out_orig["refined_pose"], atol=1e-5)
    expected_root_delta = rot_vec(out_orig["root_trans_delta"])
    expected_refined_root = rot_vec(out_orig["refined_root_trans"]) + t_xz
    assert torch.allclose(out_se2["root_trans_delta"], expected_root_delta, atol=1e-5)
    assert torch.allclose(out_se2["refined_root_trans"], expected_refined_root, atol=1e-5)

    # Vertical shift (+0.5m in Y) SHOULD change refine_input (absolute ground height preserved)
    t_y = torch.tensor([0.0, 0.5, 0.0]).view(1, 1, 3)
    out_y = mod._compute_human_refinement(
        base_pose, base_root + t_y, fused_pos + t_y, obj_vel, weights, contact,
        lhand + t_y, rhand + t_y, has_obj, enable_refine=True, human_imu=human_imu,
    )
    assert not torch.allclose(out_y["root_trans_delta"], out_orig["root_trans_delta"], atol=1e-4)


def test_infer_ot_refine_coord_frame_from_checkpoint(tmp_path):
    se2_mod = V2ObjectTransModule(_make_cfg("se2"))
    se2_ckpt = tmp_path / "se2_ot.pt"
    torch.save({"module_state_dict": se2_mod.state_dict()}, se2_ckpt)
    assert _infer_ot_refine_coord_frame(str(se2_ckpt)) == "se2"

    world_mod = V2ObjectTransModule(_make_cfg("world"))
    world_ckpt = tmp_path / "world_ot.pt"
    torch.save({"module_state_dict": world_mod.state_dict()}, world_ckpt)
    assert _infer_ot_refine_coord_frame(str(world_ckpt)) == "world"
