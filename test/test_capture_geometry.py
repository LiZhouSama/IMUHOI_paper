"""Reference checks for the fixed-shape RNN geometry (SAGE PyTorch3D 0.7.3)."""
import math

import pytest
import torch
from human_body_prior.body_model.lbs import batch_rigid_transform
from pytorch3d import transforms as reference

from utils.capture_geometry import matrix_to_axis_angle, rigid_transform_joints
from utils.human_pose import SMPL_PARENTS


def _bits(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def _rotations(dtype):
    rng = torch.Generator().manual_seed(14159)
    xyz = torch.eye(3, dtype=dtype)
    axes = torch.cat((xyz, xyz.new_tensor([[1, 1, 0], [1, 1, 1], [1, -1, -1]])))
    # Construct exact half-turns directly, including a tie on the diagonal:
    # axis_angle_to_matrix(pi * axis) would have a nonzero sine residual.
    half_turns = 2 * axes[:, :, None] * axes[:, None, :] / axes.square().sum(-1)[:, None, None] - xyz
    angles = xyz.new_tensor([1e-12, 1e-8, 0.99e-6, 1.01e-6, math.pi - 1e-5,
                             math.pi + 1e-5, 4.0])  # x-dominant, w < 0 at 4 rad
    vectors = (torch.nn.functional.normalize(axes, dim=-1)[:, None] * angles[:, None]).reshape(-1, 3)
    random_quats = torch.randn(63, 4, generator=rng, dtype=dtype)
    random_6d = torch.randn(65, 6, generator=rng, dtype=dtype)
    return torch.cat((xyz[None], half_turns, reference.axis_angle_to_matrix(vectors),
                      reference.quaternion_to_matrix(random_quats), reference.rotation_6d_to_matrix(random_6d)))


DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA'))]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_axis_angle_matches_noncanonical_values_and_input_gradient(dtype, device):
    rotations = _rotations(dtype).to(device)
    # Non-contiguous input with multiple leading dimensions (also used in FK).
    matrix = rotations.expand(2, -1, -1, -1).transpose(0, 1).requires_grad_()
    old = reference.matrix_to_axis_angle(matrix)
    new = matrix_to_axis_angle(matrix)
    assert torch.any(old.norm(dim=-1) > math.pi)
    assert torch.equal(_bits(new), _bits(old))

    weights = torch.randn(old.shape, dtype=dtype, generator=torch.Generator().manual_seed(321))
    old_grad, = torch.autograd.grad(old, matrix, weights.to(device))
    new_grad, = torch.autograd.grad(new, matrix, weights.to(device))
    assert torch.isfinite(old_grad).all() and torch.isfinite(new_grad).all()
    torch.testing.assert_close(new_grad, old_grad, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_axis_angle_matches_reference_inside_bf16_autocast():
    # AMP training hands the conversion the bfloat16 matmul result of ObjectTrans._rotm_delta.
    # CUDA autocast evaluates the reference's ``** 2`` in float32, so its quaternion candidates
    # are float32 even for this input; the rewrite has to follow the same dtype flow.
    if not torch.cuda.is_bf16_supported():
        pytest.skip('requires bfloat16 autocast')
    rng = torch.Generator().manual_seed(2718)
    steps = reference.axis_angle_to_matrix(0.05 * torch.randn(16, 39, 3, generator=rng))
    track = [reference.quaternion_to_matrix(torch.nn.functional.normalize(torch.randn(16, 4, generator=rng), dim=-1))]
    for frame in range(39):
        track.append(track[-1] @ steps[:, frame])
    rot6d = reference.matrix_to_rotation_6d(torch.stack(track, dim=1)).cuda().requires_grad_()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        rotm = reference.rotation_6d_to_matrix(rot6d)
        rel = torch.matmul(rotm[:, 1:].transpose(-1, -2), rotm[:, :-1]).reshape(-1, 3, 3)
        assert rel.dtype == torch.bfloat16
        old = reference.matrix_to_axis_angle(rel)
        new = matrix_to_axis_angle(rel)
    assert new.dtype == old.dtype
    assert torch.equal(_bits(new), _bits(old))

    weights = torch.randn(old.shape, generator=rng).to(device=old.device, dtype=old.dtype)
    old_grad, = torch.autograd.grad(old, rot6d, weights, retain_graph=True)
    new_grad, = torch.autograd.grad(new, rot6d, weights)
    assert torch.isfinite(old_grad).all()
    assert torch.equal(_bits(new_grad), _bits(old_grad))


def test_axis_angle_gradcheck_off_branch_boundaries():
    matrix = reference.axis_angle_to_matrix(torch.tensor([[0.2, -0.4, 0.3], [3.6, 0.1, -0.1]],
                                                         dtype=torch.double)).requires_grad_()
    assert torch.autograd.gradcheck(matrix_to_axis_angle, (matrix,))
    assert matrix_to_axis_angle(matrix[:0]).shape == (0, 3)
    assert torch.equal(_bits(matrix_to_axis_angle(matrix[0])), _bits(reference.matrix_to_axis_angle(matrix[0])))


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_rigid_transform_matches_joint_values_and_both_input_gradients(dtype, device):
    parents = tuple(SMPL_PARENTS)
    host = torch.tensor(parents)
    rng = torch.Generator().manual_seed(9753)
    all_rot = _rotations(dtype)
    rotations = all_rot.repeat(2, 1, 1)[:7 * 24].reshape(7, 24, 3, 3).to(device).requires_grad_()
    rest = torch.randn(7, 24, 3, dtype=dtype, generator=rng).to(device).requires_grad_()
    old, _ = batch_rigid_transform(rotations, rest, host, dtype=dtype)
    new = rigid_transform_joints(rotations, rest, parents, host[1:].to(device))
    assert torch.equal(_bits(new), _bits(old))

    weights = torch.randn(old.shape, dtype=dtype, generator=rng).to(device)
    old_grad = torch.autograd.grad(old, (rotations, rest), weights)
    new_grad = torch.autograd.grad(new, (rotations, rest), weights)
    for actual, expected in zip(new_grad, old_grad):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
