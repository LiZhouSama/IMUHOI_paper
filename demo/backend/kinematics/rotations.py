from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


XSENS_ZUP_TO_SMPL = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)
TB100_RX_NEG90 = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)


def get_tb_world_conv_matrix(conv: str = "Rx-90") -> np.ndarray:
    if conv == "Rx-90":
        return TB100_RX_NEG90.copy()
    if conv == "C":
        return XSENS_ZUP_TO_SMPL.copy()
    raise ValueError("tb_world_conv must be 'Rx-90' or 'C'")


def _array(value, tail):
    a = np.asarray(value, dtype=np.float64)
    if a.shape[-len(tail):] != tail or not np.isfinite(a).all():
        raise ValueError("Expected finite array ending in %s, got %s" % (tail, a.shape))
    return a


def quat_wxyz_to_xyzw(q):
    return _array(q, (4,))[..., [1, 2, 3, 0]]


def quat_xyzw_to_wxyz(q):
    return _array(q, (4,))[..., [3, 0, 1, 2]]


def quat_wxyz_to_rotmat(q):
    xyzw = quat_wxyz_to_xyzw(q)
    return Rotation.from_quat(xyzw.reshape(-1, 4)).as_matrix().reshape(xyzw.shape[:-1] + (3, 3))


def rotmat_to_quat_xyzw(R):
    r = _array(R, (3, 3))
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(r.shape[:-2] + (4,))


def rotmat_to_quat_wxyz(R):
    return quat_xyzw_to_wxyz(rotmat_to_quat_xyzw(R))


def rotvec_to_rotmat(v):
    v = _array(v, (3,))
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(v.shape[:-1] + (3, 3))


def rotmat_to_rotvec(R):
    r = _array(R, (3, 3))
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(r.shape[:-2] + (3,))


def euler_xyz_deg_to_rotmat(angles):
    """Extrinsic X then Y then Z, active column-vector rotations."""
    a = _array(angles, (3,))
    return Rotation.from_euler("xyz", a.reshape(-1, 3), degrees=True).as_matrix().reshape(
        a.shape[:-1] + (3, 3)
    )


def rotmat_to_euler_xyz_deg(R):
    r = _array(R, (3, 3))
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_euler("xyz", degrees=True).reshape(
        r.shape[:-2] + (3,)
    )


def rotmat_to_rot6d(R):
    r = _array(R, (3, 3))
    return r[..., :2, :].reshape(r.shape[:-2] + (6,)).copy()


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(n < 1e-10):
        raise ValueError("Degenerate direction or collinear axes")
    return v / n


def rot6d_to_rotmat(d6):
    d = _array(d6, (6,))
    x, b = _unit(d[..., :3]), d[..., 3:]
    y = _unit(b - (x * b).sum(axis=-1, keepdims=True) * x)
    return np.stack((x, y, np.cross(x, y)), axis=-2)


def project_so3(matrix):
    u, _, vt = np.linalg.svd(_array(matrix, (3, 3)))
    u[..., :, -1] *= np.sign(np.linalg.det(u @ vt))[..., None]
    return u @ vt


def average_so3(R_list):
    """Average across the leading time dimension, preserving any joint axes."""
    r = _array(R_list, (3, 3))
    if r.ndim < 3 or not len(r):
        raise ValueError("At least one rotation required")
    return project_so3(r.mean(axis=0))


def geodesic_angle_deg(R1, R2):
    rel = _array(R1, (3, 3)) @ _array(R2, (3, 3)).swapaxes(-1, -2)
    skew = rel - rel.swapaxes(-1, -2)
    sine = np.linalg.norm(skew, axis=(-2, -1)) / np.sqrt(8.0)
    cosine = (np.trace(rel, axis1=-2, axis2=-1) - 1.0) * 0.5
    return np.degrees(np.arctan2(sine, cosine))


def continuous_quats(q):
    out = _array(q, (4,)).copy()
    sign = np.where((out[1:] * out[:-1]).sum(-1) < 0, -1, 1)
    out[1:] *= np.cumprod(sign, axis=0)[..., None]
    return out


def slerp_rotmats(t_src, R_src, t_dst):
    """Interpolate [T,...,3,3] on strictly increasing times, holding endpoints."""
    t = np.asarray(t_src, dtype=np.float64).reshape(-1)
    dst = np.asarray(t_dst, dtype=np.float64)
    r = _array(R_src, (3, 3))
    if (r.ndim < 3 or not len(t) or len(t) != len(r) or np.any(np.diff(t) <= 0)
            or not np.isfinite(t).all() or not np.isfinite(dst).all()):
        raise ValueError("Expected a non-empty strictly increasing source time axis")
    shape = dst.shape + r.shape[1:]
    if len(t) == 1 or not dst.size:
        return np.broadcast_to(r[0], shape).copy()
    q = continuous_quats(rotmat_to_quat_xyzw(r)).reshape(len(t), -1, 4)
    d = np.clip(dst.ravel(), t[0], t[-1])
    out = np.empty((len(d), q.shape[1], 3, 3))
    for j in range(q.shape[1]):
        out[:, j] = Slerp(t, Rotation.from_quat(q[:, j]))(d).as_matrix()
    return out.reshape(shape)


def rotation_y(psi_rad):
    psi = np.asarray(psi_rad, dtype=np.float64)
    c, s = np.cos(psi), np.sin(psi)
    r = np.zeros(psi.shape + (3, 3), dtype=np.float64)
    r[..., 0, 0] = r[..., 2, 2] = c
    r[..., 0, 2], r[..., 2, 0], r[..., 1, 1] = s, -s, 1
    return r
