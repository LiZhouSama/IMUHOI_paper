"""Fixed-shape geometry for the RNN capture path (SAGE reference semantics)."""
from typing import Sequence

import torch


# The rotation conversion implements the quaternion candidates of PyTorch3D 0.7.3.
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
#  * Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#  * Neither the name Meta nor the names of its contributors may be used to
#    endorse or promote products derived from this software without specific
#    prior written permission.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
# ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
# ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


# In 0.7.3 the positive component is the *selected* component, not necessarily w.
# Standardizing the quaternion would change the FK round trip.
def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    """Match PyTorch3D's axis-angle vector, including angles greater than pi."""
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch = matrix.shape[:-2]
    xx, xy, xz, yx, yy, yz, zx, zy, zz = matrix.reshape(batch + (9,)).unbind(-1)
    squared = torch.stack((1.0 + xx + yy + zz, 1.0 + xx - yy - zz,
                           1.0 - xx + yy - zz, 1.0 - xx - yy + zz), dim=-1)
    positive = squared > 0
    # Feeding sqrt(0) to where is not enough: its backward would form 0/0
    # on the masked branch. Match the reference's zero subgradient there.
    safe = torch.where(positive, squared, torch.ones_like(squared))
    q_abs = torch.where(positive, safe.sqrt(), torch.zeros_like(squared))
    # Spelled as in the reference. CUDA autocast runs pow in float32, so under AMP
    # the candidates are float32 even for the bfloat16 matmul result that
    # ObjectTrans._rotm_delta passes in; the rewrite must follow that dtype flow.
    # (square() decomposes into pow in PyTorch 1.13 and agrees bit for bit there.)
    w2, x2, y2, z2 = (q_abs ** 2).unbind(-1)
    rows = torch.stack((
        torch.stack((w2, zy - yz, xz - zx, yx - xy), dim=-1),
        torch.stack((zy - yz, x2, yx + xy, xz + zx), dim=-1),
        torch.stack((xz - zx, yx + xy, y2, zy + yz), dim=-1),
        torch.stack((yx - xy, zx + xz, zy + yz, z2), dim=-1),
    ), dim=-2)
    # The installed reference constructs its floor in float32, then widens it.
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


def rigid_transform_joints(
    rot_mats: torch.Tensor,
    rest_joints: torch.Tensor,
    parents: Sequence[int],
    parent_indices: torch.Tensor,
) -> torch.Tensor:
    """Posed joints from human_body_prior FK, without the unused skinning matrices.

    ``parents`` is host integer metadata for the ordered 4x4 products;
    ``parent_indices`` is the device long tensor for the gather of parents[1:].
    """
    from human_body_prior.body_model.lbs import transform_mat

    rest = rest_joints.unsqueeze(-1)
    offsets = rest.clone()
    offsets[:, 1:] -= rest[:, parent_indices]
    local = transform_mat(rot_mats.reshape(-1, 3, 3), offsets.reshape(-1, 3, 1))
    local = local.reshape(rest.shape[0], rest.shape[1], 4, 4)
    chain = [local[:, 0]]
    for joint in range(1, len(parents)):
        chain.append(torch.matmul(chain[parents[joint]], local[:, joint]))
    return torch.stack(chain, dim=1)[:, :, :3, 3]
