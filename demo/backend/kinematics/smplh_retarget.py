from __future__ import annotations

import logging

import numpy as np
from scipy.spatial.transform import Rotation

from .rotations import (
    XSENS_ZUP_TO_SMPL as C, continuous_quats, quat_wxyz_to_rotmat,
    rotation_y, rotmat_to_rot6d, rotvec_to_rotmat,
)
from .smplh_template import DEFAULT_MODEL, resolve_model_path, template_arrays


# MVN 1-based IDs. L3 has no separate SMPL joint.
BODY_IDS = (1, 20, 16, 2, 21, 17, 4, 22, 18, 5, 23, 19, 6, 12, 8, 7, 13, 9, 14, 10, 15, 11)
# For each phalanx the preceding MVN segment is its parent, including carpus/thumb.
FINGER_IDS = tuple(base + offset + k for base in (24, 44)
                   for offset in (4, 8, 16, 12, 0) for k in (1, 2, 3))
PALMS = [25, 40]
FEET = [7, 8, 10, 11]
LOG = logging.getLogger(__name__)


def _apply(R, v):
    return (R @ v[..., None])[..., 0]


def _dot(a, b):
    return (a * b).sum(axis=-1)


def _cross(a, b):
    return a[..., [1, 2, 0]] * b[..., [2, 0, 1]] - a[..., [2, 0, 1]] * b[..., [1, 2, 0]]


class RealtimeSmplhRetargeter:
    def __init__(self, model_path: str = DEFAULT_MODEL):
        self.model_path = resolve_model_path(model_path)
        arrays = template_arrays(self.model_path)
        self.J_rest = arrays["joints_rest"].astype(np.float64)
        self.parents = arrays["parents"].copy()
        self.offsets = self.J_rest - self.J_rest[self.parents]
        self.offsets[0] = 0
        # Precompute which rotated offsets contribute to each joint.
        self._paths = np.eye(52)
        for i in range(1, 52):
            self._paths[i] += self._paths[self.parents[i]]
        self._axes = self.offsets[18:22].copy()
        lengths = np.linalg.norm(self._axes, axis=1, keepdims=True)
        if np.any(lengths < 1e-9):
            raise ValueError("Degenerate arm bones in SMPL-H template")
        self._axes /= lengths
        u, f = self._axes[:2], self._axes[2:]
        self._radii = np.linalg.norm(u[:, [0, 2]], axis=1) * np.linalg.norm(f[:, [0, 2]], axis=1)
        self._phase = np.arctan2(u[:, 0] * f[:, 2] - u[:, 2] * f[:, 0],
                                 u[:, 0] * f[:, 0] + u[:, 2] * f[:, 2])
        self._body_model = None

    def _hinge(self, body):
        """Change only upper/forearm twist, leaving elbow, wrist and hand FK invariant."""
        sh = body[:, 16:18]
        u, f = self._axes[:2], self._axes[2:]
        # Solve flexion from the two observed limb directions in shoulder space.
        target = _apply(sh.swapaxes(-1, -2), _apply(body[:, 18:20], f))
        cosine = (_dot(u, target) - u[:, 1] * f[:, 1]) / np.maximum(1e-12, self._radii)
        signs = np.array([-1.0, 1.0])
        theta = self._phase + signs * np.arccos(np.clip(cosine, -1, 1))
        bent = _apply(rotation_y(theta), f)
        a = _cross(u, bent)
        b = _cross(u, target)
        twist = np.arctan2(_dot(u, _cross(a, b)), _dot(a, b))
        w = np.clip((np.degrees(theta) * signs - 5) / 15, 0, 1)
        w[(_dot(a, a) < 1e-14) | (_dot(b, b) < 1e-14)] = 0
        q = rotvec_to_rotmat(u * (twist * w * w * (3 - 2 * w))[..., None])
        sh[:] = sh @ q
        target = _apply(q.swapaxes(-1, -2), target)
        angle = np.arctan2(f[:, 2] * target[..., 0] - f[:, 0] * target[..., 2],
                           f[:, 0] * target[..., 0] + f[:, 2] * target[..., 2])
        hinge = rotation_y(angle)
        # At near-extension and for unreachable rest geometries, minimally swing
        # the hinge result onto the exact measured forearm direction.
        h = _apply(hinge, f)
        swing = np.concatenate((_cross(h, target), (1 + _dot(h, target))[..., None]), axis=-1)
        antipodal = swing[..., 3] < 1e-12
        if antipodal.any():
            vec = h[antipodal]
            axis = np.eye(3)[np.argmin(np.abs(vec), axis=1)]
            swing[antipodal] = np.column_stack((np.cross(vec, axis), np.zeros(len(vec))))
        correction = Rotation.from_quat(swing.reshape(-1, 4)).as_matrix().reshape(hinge.shape)
        body[:, 18:20] = sh @ correction @ hinge

    def _solve(self, frames):
        n = len(frames)
        if not n:
            raise ValueError("No MVN poses")
        quats = [frame["segment_quats_wxyz"] for frame in frames]
        body = C @ quat_wxyz_to_rotmat([[q[k] for k in BODY_IDS] for q in quats]) @ C.T
        self._hinge(body)
        local = np.tile(np.eye(3), (n, 52, 1, 1))
        local[:, 0] = body[:, 0]
        local[:, 1:22] = body[:, self.parents[1:22]].swapaxes(-1, -2) @ body[:, 1:]
        valid = [i for i, fr in enumerate(frames) if fr.get("has_fingers")
                 and all(k in quats[i] for k in range(24, 64))]
        if valid:
            fingers = quat_wxyz_to_rotmat([[quats[i][k] for k in range(24, 64)] for i in valid])
            idx = np.asarray(FINGER_IDS) - 24
            local[valid, 22:] = C @ fingers[:, idx - 1].swapaxes(-1, -2) @ fingers[:, idx] @ C.T
        glob = np.empty_like(local)
        glob[:, :22] = body
        for k in range(22, 25):
            glob[:, k::3] = glob[:, self.parents[k::3]] @ local[:, k::3]
        pelvis = np.asarray([fr["segment_positions"][1] for fr in frames], dtype=np.float64) @ C.T
        if not np.isfinite(pelvis).all():
            raise ValueError("Invalid pelvis position")
        # This is the joint transform part of LBS at zero betas. Pose corrective
        # blend shapes only displace vertices, never the joint centers.
        bones = _apply(glob[:, self.parents], self.offsets)
        joints = pelvis[:, None] + self._paths @ bones
        unified = np.concatenate((joints[:, :22], joints[:, PALMS]), axis=1)
        # Virtual palms inherit wrists, independently of middle finger articulation.
        rot24 = np.concatenate((body, body[:, 20:22]), axis=1)
        rot = Rotation.from_matrix(local.reshape(-1, 3, 3))
        xyzw = rot.as_quat().reshape(n, 52, 4)
        rv = rot.as_rotvec().reshape(n, 52, 3)
        return local, xyzw, rv, pelvis - self.J_rest[0], unified, rot24, valid

    def retarget_frame(self, mxtp02: dict, floor_shift_y: float = 0.0) -> dict:
        _, xyzw, rv, trans, joints, rot, valid = self._solve([mxtp02])
        trans[..., 1] += floor_shift_y
        joints[..., 1] += floor_shift_y
        hands = rot[0, 20:22].astype(np.float32)
        hq = Rotation.from_matrix(hands).as_quat().astype(np.float32)
        return dict(local_quats_xyzw=xyzw[0].astype(np.float32),
                    local_rotvecs=rv[0].astype(np.float32), root_trans=trans[0].astype(np.float32),
                    joints_24=joints[0].astype(np.float32), global_rotmats_24=rot[0].astype(np.float32),
                    hand_rotmats=dict(left=hands[0], right=hands[1]),
                    hand_quats_xyzw=dict(left=hq[0], right=hq[1]),
                    foot_min_y=float(joints[0, FEET, 1].min()), has_fingers=bool(valid))

    def _body_joints(self, rv, trans, fallback):
        if self._body_model is False:
            return fallback
        try:
            import torch
            from human_body_prior.body_model.body_model import BodyModel
            if self._body_model is None:
                self._body_model = BodyModel(bm_fname=str(self.model_path), num_betas=16).eval()
            chunks = []
            with torch.no_grad():
                for i in range(0, len(rv), 128):
                    v = torch.as_tensor(rv[i:i + 128], dtype=torch.float32)
                    t = torch.as_tensor(trans[i:i + 128], dtype=torch.float32)
                    bm = self._body_model(root_orient=v[:, 0], pose_body=v[:, 1:22].reshape(-1, 63),
                                          pose_hand=v[:, 22:].reshape(-1, 90), trans=t,
                                          betas=torch.zeros(len(v), 16))
                    chunks.append(bm.Jtr[:, list(range(22)) + PALMS].cpu().numpy())
            result = np.concatenate(chunks)
            if not np.allclose(result, fallback, atol=3e-5, rtol=1e-5):
                raise ValueError("BodyModel joints differ from neutral rigid chain")
            return result.astype(np.float64)
        except (ImportError, OSError, TypeError, AttributeError, KeyError, ValueError,
                RuntimeError, IndexError, AssertionError) as exc:
            LOG.warning("Using exact neutral SMPL-H joint transforms: %s", exc)
            self._body_model = False
            return fallback

    def retarget_batch(self, mxtp02_frames: list, ground_feet: bool = True) -> dict:
        local, xyzw, rv, trans, joints, rot, valid = self._solve(mxtp02_frames)
        joints = self._body_joints(rv, trans, joints)
        shift = -float(joints[:, FEET, 1].min()) if ground_feet else 0.0
        joints[..., 1] += shift
        trans[:, 1] += shift
        n = len(rv)
        pose = np.zeros((n, 72), dtype=np.float32)
        pose[:, :66] = rv[:, :22].reshape(n, 66)
        loc24 = local[:, :24].copy()
        loc24[:, 22:] = np.eye(3)
        return dict(pose=pose, pose_hand=rv[:, 22:].reshape(n, 90).astype(np.float32),
                    trans=trans.astype(np.float32), position_global_full_gt_world=joints.astype(np.float32),
                    rotation_global=rot.astype(np.float32),
                    rotation_local_full_gt_list=rotmat_to_rot6d(loc24).reshape(n, 144).astype(np.float32),
                    local_quats_xyzw=continuous_quats(xyzw).astype(np.float32), floor_shift_y=shift,
                    has_fingers=bool(valid),
                    host_ts_s=np.array([f["host_ts_s"] for f in mxtp02_frames], dtype=np.float64))
