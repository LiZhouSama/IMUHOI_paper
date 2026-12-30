#!/usr/bin/env python3
"""bfloat16-autocast parity of utils.capture_geometry against its references.

    python amp_geometry_check.py            (needs CUDA; DEVICE=cpu runs the same comparisons in plain float32)

Under AMP training ObjectTrans._rotm_delta hands the conversion a bfloat16 matmul result.  The reference
(PyTorch3D) squares with ``** 2``, which CUDA autocast runs in float32, so its quaternion candidates are float32
even for that input.  This script compares, byte for byte, values and input gradients of
  reference  vs  utils.capture_geometry.matrix_to_axis_angle
and also evaluates the spelling with ``square()``.  In PyTorch 1.13 square() decomposes into pow and therefore
takes the same autocast rule; measured 2026-12-02 on CUDA, both spellings equal the reference bit for bit.
"""
import math
import os
import sys

import torch

from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from human_body_prior.body_model.lbs import batch_rigid_transform  # noqa: E402
from pytorch3d import transforms as reference  # noqa: E402

from utils.capture_geometry import matrix_to_axis_angle, rigid_transform_joints  # noqa: E402
from utils.human_pose import SMPL_PARENTS  # noqa: E402

device = torch.device(os.environ.get("DEVICE", "cuda"))
amp = device.type == "cuda"


def region():
    """The trainer's autocast region (a no-op in the CPU dry run; torch.autocast('cuda') would initialise CUDA)."""
    import contextlib
    return torch.autocast("cuda", dtype=torch.bfloat16) if amp else contextlib.nullcontext()


def bits(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(bits(a), bits(b))


def square_variant(matrix):
    """utils.capture_geometry.matrix_to_axis_angle with square() in place of ``** 2``."""
    batch = matrix.shape[:-2]
    xx, xy, xz, yx, yy, yz, zx, zy, zz = matrix.reshape(batch + (9,)).unbind(-1)
    squared = torch.stack((1.0 + xx + yy + zz, 1.0 + xx - yy - zz, 1.0 - xx + yy - zz, 1.0 - xx - yy + zz), dim=-1)
    positive = squared > 0
    safe = torch.where(positive, squared, torch.ones_like(squared))
    q_abs = torch.where(positive, safe.sqrt(), torch.zeros_like(squared))
    w2, x2, y2, z2 = q_abs.square().unbind(-1)
    rows = torch.stack((
        torch.stack((w2, zy - yz, xz - zx, yx - xy), dim=-1),
        torch.stack((zy - yz, x2, yx + xy, xz + zx), dim=-1),
        torch.stack((xz - zx, yx + xy, y2, zy + yz), dim=-1),
        torch.stack((yx - xy, zx + xz, zy + yz, z2), dim=-1),
    ), dim=-2)
    candidates = rows / (2.0 * q_abs.unsqueeze(-1).clamp_min(0.10000000149011612))
    best = q_abs.argmax(dim=-1).reshape(batch + (1, 1)).expand(batch + (1, 4))
    quat = candidates.gather(-2, best).squeeze(-2)
    vector = quat[..., 1:]
    half_angle = torch.atan2(torch.norm(vector, p=2, dim=-1, keepdim=True), quat[..., :1])
    angle = 2 * half_angle
    small = angle.abs() < 1e-6
    safe_angle = torch.where(small, torch.ones_like(angle), angle)
    scale = torch.where(small, 0.5 - (angle * angle) / 48, half_angle.sin() / safe_angle)
    return vector / scale


def object_rotations(batch, frames, step, seed):
    """Rotation tracks with small inter-frame steps, like an object IMU orientation stream."""
    rng = torch.Generator().manual_seed(seed)
    current = reference.random_rotations(batch) if False else reference.quaternion_to_matrix(
        torch.nn.functional.normalize(torch.randn(batch, 4, generator=rng), dim=-1))
    track = [current]
    for _ in range(frames - 1):
        delta = reference.axis_angle_to_matrix(step * torch.randn(batch, 3, generator=rng))
        current = current @ delta
        track.append(current)
    return torch.stack(track, dim=1)


failures = 0
print(f"device {device}, torch {torch.__version__}, autocast bfloat16: {amp}")
for label, step in (("slow object (0.02 rad/frame)", 0.02), ("fast object (0.3 rad/frame)", 0.3), ("static object", 0.0)):
    rot6d = reference.matrix_to_rotation_6d(object_rotations(64, 60, step, 7)).to(device).requires_grad_()
    with region():
        obj_rotm = reference.rotation_6d_to_matrix(rot6d)
        rel = torch.matmul(obj_rotm[:, 1:].transpose(-1, -2), obj_rotm[:, :-1]).reshape(-1, 3, 3)
        old = reference.matrix_to_axis_angle(rel)
        new = matrix_to_axis_angle(rel)
        sq = square_variant(rel)
    weights = torch.randn(old.shape, generator=torch.Generator().manual_seed(11)).to(device)
    old_grad, = torch.autograd.grad(old, rot6d, weights.to(old.dtype), retain_graph=True)
    new_grad, = torch.autograd.grad(new, rot6d, weights.to(new.dtype), retain_graph=True)
    sq_grad, = torch.autograd.grad(sq, rot6d, weights.to(sq.dtype))
    ok = same(new, old) and same(new_grad, old_grad)
    failures += not ok
    diff = (sq.double() - old.double()).abs()
    print(f"[{label}] input {obj_rotm.dtype}->{rel.dtype}, reference out {old.dtype}, current out {new.dtype}: "
          f"values identical {same(new, old)}, gradients identical {same(new_grad, old_grad)}")
    print(f"      square() variant: out {sq.dtype}, values identical to reference {same(sq, old)}, "
          f"max|d| {diff.max().item():.3e} rad, {int((diff > 0).sum())}/{diff.numel()} elements differ, "
          f"gradients identical {same(sq_grad, old_grad)}")

# Forward kinematics: same op sequence as the reference, checked under the same autocast region.
parents = tuple(SMPL_PARENTS)
host = torch.tensor(parents)
rng = torch.Generator().manual_seed(9753)
rot = reference.quaternion_to_matrix(torch.nn.functional.normalize(torch.randn(8 * 24, 4, generator=rng), dim=-1))
rot = rot.reshape(8, 24, 3, 3).to(device).requires_grad_()
rest = torch.randn(8, 24, 3, generator=rng).to(device).requires_grad_()
with region():
    old, _ = batch_rigid_transform(rot, rest, host, dtype=torch.float32)
    new = rigid_transform_joints(rot, rest, parents, host[1:].to(device))
weights = torch.randn(old.shape, generator=rng).to(device)
old_grad = torch.autograd.grad(old, (rot, rest), weights.to(old.dtype), retain_graph=True)
new_grad = torch.autograd.grad(new, (rot, rest), weights.to(new.dtype))
ok = same(new, old) and all(same(a, b) for a, b in zip(new_grad, old_grad))
failures += not ok
print(f"[forward kinematics] reference out {old.dtype}, current out {new.dtype}: values identical {same(new, old)}, "
      f"gradients identical {all(same(a, b) for a, b in zip(new_grad, old_grad))}")
print("RESULT:", "current tree matches the references" if not failures else f"{failures} MISMATCHING group(s)")
sys.exit(1 if failures else 0)
