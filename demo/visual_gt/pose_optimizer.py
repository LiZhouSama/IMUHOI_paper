"""Stage 3: object 6DoF trajectory from visible masks, metric depth and human motion.

Coordinates
-----------
The camera is static in the room, so poses are solved in room coordinates ``X_room = X_world + w(t)``. A pose is
``(R_WO, p_room)`` where ``p_room`` places the bounding-box centre ``c_mesh`` of the CAD mesh. Mesh vertices keep
their native frame {O}. The export converts back with ``t_WO = p_room - w(t) - R_WO c_mesh``.

Pose variables
--------------
A resting object does not move in the room. All keyframes that share a ``rest_id`` therefore share one variable
(a "node") and one composite observation. Every other keyframe is its own node.

Stages
------
1. Anchors. Rest phases and the clearest carrying keyframes are solved from scratch: a uniform SO(3) grid is rendered,
   aligned to the visible mask, scored, and the best distinct rotations are refined with a differentiable renderer.
2. Propagation. Poses travel forward and backward from every anchor. An object is either static in the room or rigid
   with a carrier (both palms, left palm or right palm), so each step starts from the best of these four motions.
   Keyframes whose silhouette still disagrees are searched globally again.
3. Selection. Viterbi decoding over all hypotheses picks the trajectory, which removes flipped rotations. Keyframes on
   which the subject hides the held object completely are carried with the hands between their visible neighbours.
4. Joint refinement of all nodes with image, contact, body, floor and motion terms, then 30 Hz interpolation.

Pixels that show the subject carry no evidence about the object behind them and are excluded from every image term.
Two physical facts replace the missing evidence. A held object stays within reach of a palm, otherwise a small visible
piece is explained just as well by a smaller, more distant silhouette. A resting object stands on a stable base, which
separates poses that look alike because the base blends into the background.
No object-IMU quantity enters this module. Its inputs are images, the CAD mesh and the Xsens body.

Known rotation
--------------
The opt-in ``fixed_rot`` replaces the rotation unknowns by a measured ``R_WO(t)`` and leaves three unknowns per node.
Stages 1 to 3 then become one search. The outline of a known rotation only changes its size with depth, so a grid of depths
together with all shifts in the image covers every position that can explain a mask. Bridging of hidden keyframes, joint
refinement and export are shared with the 6DoF mode, with every rotation frozen. Positions still come from the images, the
mesh and the body alone.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .camera_calib import CameraCalibration, opencv_to_pytorch3d_cameras, rasterize_depth
from .inputs import PT_FPS, HumanMotion
from .object_masks_depth import KIND_HELD, KIND_REST, ObjectObservations

LOG = logging.getLogger("visual_gt")


@dataclass(frozen=True)
class PoseOptConfig:
    """Tunable settings. Lengths are metres, angles degrees, energies are dimensionless."""

    # Meshes and rendering
    mesh_faces: int = 1200            # decimated mesh for differentiable rendering
    grid_faces: int = 400             # coarser mesh for the rotation grid and the outline gradient
    surface_points: int = 256
    crop_px: int = 96
    grid_px: int = 48
    crop_diameters: float = 1.9       # crop side relative to the object diameter
    faces_per_pixel: int = 12
    soft_sigma: float = 1e-4          # SoftSilhouetteShader blur in squared NDC units
    chunk: int = 320
    # Search
    num_rotations: int = 240
    top_k: int = 8
    distinct_deg: float = 25.0
    anchor_spacing_s: float = 1.0
    max_anchors: int = 48
    retry_energy: float = 0.5         # anchors this far above the lower-tercile energy get a denser grid
    max_retry: int = 12
    refine_steps: int = 40
    polish_rounds: int = 10           # derivative-free descent on the exact energy, step sizes shrink every round
    polish_samples: int = 24
    polish_deg: float = 9.0
    track_steps: int = 14
    joint_steps: int = 120
    recheck_iou_drop: float = 0.15    # global re-search if the IoU falls this far below the typical value
    max_recheck: int = 48
    lr_rot: float = 0.03
    lr_pos: float = 0.004             # on (x / z, y / z, log z)
    # Image terms
    w_iou: float = 6.0
    w_l1: float = 3.0
    w_spill: float = 4.0
    w_cover: float = 2.0
    w_depth: float = 1.0
    w_shape: float = 1.0
    shape_sigma: float = 0.03
    # Physics terms
    w_order: float = 2.0
    w_contact: float = 0.3            # weak: palms are registered to the image within several centimetres only
    w_body: float = 1.0
    w_floor: float = 1.0
    # Held objects: free while the closer palm is within ``reach_free`` of the surface, quadratic beyond. Half a metre
    # costs 61, more than the capped evidence (30) and both motion terms (12 each) of a keyframe in the Viterbi decoding.
    w_reach: float = 500.0
    reach_free: float = 0.15
    reach_start: float = 0.12         # searches start with the surface at most this far from the closer palm
    reach_depth: float = 0.8          # initial depth of the centre: palm depths +- this many diameters
    # Resting objects: at most ``w_stable``, the energy of an IoU gap of about 0.25. It settles silhouette ties.
    w_stable: float = 2.0
    support_slab: float = 0.025       # surface points this close to the lowest one carry the object
    tip_deg: float = 10.0             # a stable object survives this tilt
    lean_deg: Tuple[float, float] = (20.0, 6.0)       # free tilt off the base (rotation error, soft seat), decay beyond
    contact_gap: float = 0.04
    contact_sigma: float = 0.10
    grasp_margin: float = 0.03
    floor_tolerance: float = 0.015
    # Motion terms: allowed deviation from a rigid carrier grows with the time gap
    w_motion: float = 1.0
    w_accel: float = 0.5
    sigma_pos: Tuple[float, float] = (0.015, 0.10)    # offset, per second
    sigma_rot: Tuple[float, float] = (4.0, 25.0)
    sigma_accel_pos: float = 0.025
    sigma_accel_rot: float = 6.0
    pair_cap: float = 12.0
    # Known rotation
    num_depths: int = 32
    depth_span: float = 0.35          # resting objects: searched range of log depth on both sides of the metric depth
    strand_width: float = 0.003       # thinner shells that lie in one plane, this close together, look like a solid sheet
    strand_pitch: float = 0.010
    sigma_pos_fixed: Tuple[float, float] = (0.03, 0.15)  # Xsens palm-to-video registration slack under known R_WO
    sigma_accel_fixed: float = 0.035
    w_motion_fixed_decode: float = 0.8
    w_motion_fixed: float = 0.35
    w_accel_fixed: float = 0.30
    joint_steps_fixed: int = 50
    lr_joint_fixed_scale: float = 0.15
    rest_node_weight_cap: int = 8
    rest_rot_max_deg: float = 30.0    # check a Stage 2 rest phase if TB100 turned more than this
    rest_core_deg: float = 5.0        # its static core: keyframes within this angle of one common rotation
    rest_core_min_share: float = 0.5  # a smaller core means a background distractor, so the whole phase is rejected
    still_speed_deg_s: float = 2.0    # known rotation: an object that turns slower than this for ``still_min_s`` is at rest
    still_min_s: float = 1.0


@dataclass
class PoseTrajectory:
    """Object motion at the capture rate in the Y-up Xsens world, for vertices in the native mesh frame {O}.

    ``x_world = obj_rot[t] @ x_O + obj_trans[t]``. Observations exist on keyframes only, so the two quality curves are
    linear interpolations between observed keyframes. The raw values are in ``diagnostics["keyframe_iou"]`` and
    ``diagnostics["keyframe_depth_err_m"]`` (NaN where the object is not observed).
    """

    obj_rot: np.ndarray                 # [T, 3, 3]
    obj_trans: np.ndarray               # [T, 3]
    obj_rot_6d: np.ndarray              # [T, 6] PyTorch3D convention (first two rows)
    per_frame_iou: np.ndarray           # [T] visible-region silhouette IoU
    per_frame_depth_err_m: np.ndarray   # [T] median absolute depth error on visible object pixels
    keyframe_indices: np.ndarray        # [K]
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------
# Mesh
# ---------------------------------------------------------------------------------------------

@dataclass
class ObjectModel:
    """CAD mesh in {O} plus reduced copies. ``*_c`` vertices are relative to the bounding-box centre."""

    verts: np.ndarray           # [V, 3] full mesh in {O}
    faces: np.ndarray           # [F, 3]
    center: np.ndarray          # [3] c_mesh in {O}
    diameter: float
    mean_area: float            # mean silhouette area over viewing directions, square metres
    lite_c: torch.Tensor
    lite_faces: torch.Tensor
    grid_c: torch.Tensor
    grid_faces: torch.Tensor
    points_c: torch.Tensor      # [P, 3] evenly spread surface samples
    base_down: torch.Tensor     # [J, 3] gravity in {O} while the object rests on face j of its convex hull
    base_hold: torch.Tensor     # [J] in [0, 1], how firmly it stands on that face


def _decimate(verts: np.ndarray, faces: np.ndarray, target: int, tolerance: float) -> Tuple[np.ndarray, np.ndarray]:
    """Quadric decimation that keeps {O} and the extent of the hull. The target grows until the extent is preserved."""
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(faces))
    while target < len(faces):
        small = mesh.simplify_quadric_decimation(int(target))
        v, f = np.asarray(small.vertices), np.asarray(small.triangles)
        drift = max(np.abs(v.min(0) - verts.min(0)).max(), np.abs(v.max(0) - verts.max(0)).max())
        if len(f) and drift <= tolerance:
            return v, f.astype(np.int64)
        target = int(1.6 * target)
    return verts, faces


def _sample_surface(verts: np.ndarray, faces: np.ndarray, count: int, device: torch.device) -> torch.Tensor:
    """Area-weighted candidates thinned to ``count`` points by farthest-point sampling."""
    rng = np.random.default_rng(0)
    tri = verts[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = tri[rng.choice(len(tri), size=16 * count, p=area / area.sum())]
    a, b = np.sqrt(rng.random(len(pick)))[:, None], rng.random(len(pick))[:, None]
    pts = torch.from_numpy(((1 - a) * pick[:, 0] + a * (1 - b) * pick[:, 1] + a * b * pick[:, 2]).astype(np.float32))
    pts = pts.to(device)
    keep = [int((pts - pts.mean(0)).norm(dim=1).argmax())]
    dist = (pts - pts[keep[0]]).norm(dim=1)
    for _ in range(count - 1):
        keep.append(int(dist.argmax()))
        dist = torch.minimum(dist, (pts - pts[keep[-1]]).norm(dim=1))
    return pts[keep]


def _resting_bases(points: np.ndarray, com: np.ndarray, cfg: PoseOptConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Gravity directions ``[J, 3]`` in which a rigid body can rest on a plane, and how firmly it stands there ``[J]``.

    A body rests on a face of its convex hull and the surface points within ``support_slab`` of the lowest one carry it.
    It falls over when the centre of mass leaves the outline of these points. The tilt up to that moment therefore rates
    the base. Among bases that are equally hard to tip, a broad one below a low centre of mass is slightly preferred.
    Height counts relative to the base, because a monitor on the edge of its screen has the lower centre of mass.
    """
    normals = ConvexHull(points).equations[:, :3]
    down = normals[np.unique(np.round(normals, 2), axis=0, return_index=True)[1]]
    phi = np.arange(32) * np.pi / 16.0
    x, hold = points - com, np.zeros(len(down))
    for j, d in enumerate(down):
        below = x @ d                                                                    # along gravity
        a = np.cross(d, np.eye(3)[np.abs(d).argmin()])
        a /= np.linalg.norm(a)
        side = np.cos(phi)[:, None] * a + np.sin(phi)[:, None] * np.cross(d, a)
        # Support function of the contact outline about the centre of mass. Its minimum is the signed distance between
        # the centre of mass and the outline, positive inside.
        extent = (x[below > below.max() - cfg.support_slab] @ side.T).max(0)
        height, half = max(below.max(), 1e-3), 0.5 * (extent + np.roll(extent, 16))
        radius = np.sqrt(max(half.min(), 0.0) * half.max())                              # of the bounding ellipse
        tip = np.degrees(np.arctan2(extent.min(), height))
        hold[j] = np.clip(tip / cfg.tip_deg, 0.0, 1.0) * (0.9 + 0.1 * radius / (height + radius))
    return down, hold


def close_string_bed(verts: np.ndarray, faces: np.ndarray, cfg: PoseOptConfig = PoseOptConfig()) -> Tuple[np.ndarray, np.ndarray]:
    """Replace the string bed of a racket by the opaque sheet that a camera sees. Other meshes are returned as they are.

    Strings are thinner than a pixel and a few millimetres apart. The picture shows a solid head and so does its mask, while
    a rasterizer hits some strings and misses others, which leaves a random pattern of holes in the rendered silhouette. A
    bed consists of separate shells thinner than ``strand_width`` in one plane, about ``strand_pitch`` apart. Its sheet is the
    convex hull of the strings. They end inside the rim, so the outline of the object does not change.
    """
    index = np.unique(np.round(verts, 6), axis=0, return_inverse=True)[1][faces]        # joins seams within a shell
    links = coo_matrix((np.ones(2 * len(faces)), (index[:, :2].T.ravel(), index[:, 1:].T.ravel())), (len(verts),) * 2)
    shell = connected_components(links, directed=False)[1][index[:, 0]]                 # [F]
    strands, length = [], 0.0
    for i in np.unique(shell):
        x = verts[np.unique(faces[shell == i])]
        size = np.ptp((x - x.mean(0)) @ np.linalg.svd(x - x.mean(0), full_matrices=False)[2].T, axis=0)
        if size[1] < cfg.strand_width and size[0] > 10.0 * size[1]:
            strands.append(i)
            length += size[0]
    if len(strands) < 2:
        return verts, faces
    bed = verts[np.unique(faces[np.isin(shell, strands)])]
    middle = bed.mean(0)
    axes = np.linalg.svd(bed - middle, full_matrices=False)[2]
    q = (bed - middle) @ axes.T
    hull = ConvexHull(q[:, :2])                                                         # ``volume`` is the area in 2D
    if np.ptp(q[:, 2]) > cfg.strand_width or hull.volume > cfg.strand_pitch * length:
        return verts, faces
    ring = np.pad(q[hull.vertices, :2], ((0, 0), (0, 1))) @ axes + middle
    fan = len(verts) + np.stack([np.zeros(len(ring) - 2, np.int64), np.arange(1, len(ring) - 1), np.arange(2, len(ring))], axis=1)
    return np.concatenate([verts, ring]), np.concatenate([faces[~np.isin(shell, strands)], fan])


def load_object_model(mesh_path: Union[str, Path], mesh_scale: float, device: torch.device,
                      cfg: PoseOptConfig = PoseOptConfig(), opaque: bool = False) -> ObjectModel:
    """Read the metric mesh without moving its origin and derive the reduced copies. ``opaque`` closes a string bed."""
    from .object_masks_depth import projected_area_range

    mesh = trimesh.load(str(mesh_path), process=False, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float64) * float(mesh_scale)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if opaque:
        verts, faces = close_string_bed(verts, faces, cfg)
    lo, hi = verts.min(0), verts.max(0)
    center, diameter = 0.5 * (lo + hi), float(np.linalg.norm(hi - lo))
    lv, lf = _decimate(verts, faces, cfg.mesh_faces, 0.006 * diameter)
    gv, gf = _decimate(verts, faces, cfg.grid_faces, 0.012 * diameter)
    points = _sample_surface(verts, faces, cfg.surface_points, device)
    area = projected_area_range(_sample_surface(verts, faces, 2048, device).cpu().numpy(), num_views=48, cells=32)
    com = np.asarray(mesh.center_mass if mesh.is_watertight else mesh.centroid) * float(mesh_scale)
    down, hold = _resting_bases(np.concatenate([lv, points.cpu().numpy()]), com, cfg)

    def centred(v: np.ndarray) -> torch.Tensor:
        return torch.from_numpy((v - center).astype(np.float32)).to(device)

    return ObjectModel(
        verts=verts, faces=faces, center=center, diameter=diameter, mean_area=0.5 * (area[0] + area[1]),
        lite_c=centred(lv), lite_faces=torch.from_numpy(lf).to(device), grid_c=centred(gv),
        grid_faces=torch.from_numpy(gf).to(device),
        points_c=points - torch.from_numpy(center.astype(np.float32)).to(device),
        base_down=torch.from_numpy(down.astype(np.float32)).to(device),
        base_hold=torch.from_numpy(hold.astype(np.float32)).to(device))


# ---------------------------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------------------------

def rotation_grid(count: int) -> np.ndarray:
    """Super-Fibonacci samples: ``count`` nearly uniform rotations ``[count, 3, 3]`` (Alexa, CVPR 2022)."""
    s = np.arange(count) + 0.5
    r, q = np.sqrt(s / count), np.sqrt(1.0 - s / count)
    a, b = 2.0 * np.pi * s / np.sqrt(2.0), 2.0 * np.pi * s / 1.533751168755204288118041
    return Rotation.from_quat(np.stack([r * np.sin(a), r * np.cos(a), q * np.sin(b), q * np.cos(b)], axis=1)).as_matrix()


def _to_matrix(rot6: torch.Tensor) -> torch.Tensor:
    from pytorch3d.transforms import rotation_6d_to_matrix
    return rotation_6d_to_matrix(rot6)


def _to_6d(R: torch.Tensor) -> torch.Tensor:
    from pytorch3d.transforms import matrix_to_rotation_6d
    return matrix_to_rotation_6d(R)


def rotation_angle_deg(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    trace = (A * B).sum((-1, -2))
    return torch.rad2deg(torch.arccos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0)))


def mean_rotation(R: np.ndarray) -> Tuple[np.ndarray, float]:
    """Chordal mean of ``[N, 3, 3]`` and the largest angle (degrees) between the mean and a member."""
    U, _, Vt = np.linalg.svd(R.mean(axis=0))
    mean = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    chord = np.linalg.norm(R - mean, axis=(1, 2)).max()
    return mean, float(np.degrees(2.0 * np.arcsin(min(chord / np.sqrt(8.0), 1.0))))


def static_core(R: np.ndarray, tol_deg: float) -> np.ndarray:
    """Members ``[N]`` (bool) of ``[N, 3, 3]`` within ``tol_deg`` of the member that has the most such neighbours."""
    cos = np.clip((np.einsum("aij,bij->ab", R, R) - 1.0) / 2.0, -1.0, 1.0)
    near = np.degrees(np.arccos(cos)) <= tol_deg
    return near[near.sum(axis=1).argmax()]


def still_runs(R: np.ndarray, cfg: PoseOptConfig) -> List[Tuple[int, int]]:
    """Frame ranges ``[a, b)`` in which a known rotation ``[T, 3, 3]`` stands still, as it does for an object at rest."""
    chord = np.linalg.norm(np.diff(R, axis=0), axis=(1, 2)) / np.sqrt(8.0)
    speed = np.degrees(2.0 * np.arcsin(np.minimum(chord, 1.0))) * PT_FPS
    speed = np.convolve(np.pad(np.append(speed, speed[-1]), 2, mode="edge"), np.full(5, 0.2), "valid")
    still = np.concatenate([[0], (speed < cfg.still_speed_deg_s).astype(np.int8), [0]])
    runs = np.flatnonzero(np.diff(still)).reshape(-1, 2)
    return [(int(a), int(b)) for a, b in runs if b - a >= cfg.still_min_s * PT_FPS]


def rest_phases_from_rotation(obs: ObjectObservations, R: np.ndarray, cfg: PoseOptConfig) -> Tuple[ObjectObservations, dict]:
    """Make the rest phases of Stage 2 agree with the known rotation ``R [T, 3, 3]`` of the object.

    A Stage 2 phase that turns markedly is a background distractor, unless most of it stands still. Then it also covers the
    put-down or pick-up, and only the turning keyframes leave it. Conversely, an object that does not turn for a second lies
    still, so all keyframes of such a run share one phase and with it one position. A Stage 2 phase in the run provides the
    image evidence. Without one, the masks that agree with the majority of the run do.
    """
    kind, rest_id = np.asarray(obs.kind, dtype=np.int64).copy(), np.asarray(obs.rest_id, dtype=np.int64).copy()
    conf, frames = np.asarray(obs.mask_conf, dtype=np.float32).copy(), np.asarray(obs.frames, dtype=np.int64)
    rejected: Dict[int, float] = {}
    trimmed: Dict[int, int] = {}
    for rid in sorted(set(rest_id[(kind == KIND_REST) & (rest_id >= 0)].tolist())):
        ks = np.flatnonzero((kind == KIND_REST) & (rest_id == rid))
        turn_deg = mean_rotation(R[frames[ks]])[1] if len(ks) > 1 else 0.0
        if turn_deg <= cfg.rest_rot_max_deg:
            continue
        core = static_core(R[frames[ks]], cfg.rest_core_deg)
        if core.mean() >= cfg.rest_core_min_share:
            ks = ks[~core]
            trimmed[int(rid)] = len(ks)
        else:
            rejected[int(rid)] = round(float(turn_deg), 1)
        kind[ks], rest_id[ks], conf[ks] = KIND_HELD, -1, 0.0

    runs, masks, hidden = [], obs.obj_mask, obs.human_occ_mask
    for a, b in still_runs(R[:int(frames[-1]) + 1], cfg):
        ks = np.flatnonzero((frames >= a) & (frames < b))
        if len(ks) < 2:
            continue
        known, count = np.unique(rest_id[ks[(kind[ks] == KIND_REST) & (rest_id[ks] >= 0)]], return_counts=True)
        if len(known):
            rid = int(known[count.argmax()])
            joined = ks[(kind[ks] != KIND_REST) | (rest_id[ks] != rid)]
            conf[joined] = 0.0
        else:
            rid, joined, seen = int(rest_id.max()) + 1, ks, ks[conf[ks] > 0]
            if len(seen):
                visible = ~hidden[seen]
                mask = masks[seen] & visible
                major = mask.sum(0) >= 0.5 * np.maximum(visible.sum(0), 0.2 * len(seen))
                agree = (mask & major).sum((1, 2)) / np.maximum((mask | (major & visible)).sum((1, 2)), 1)
                conf[seen[agree < min(0.7, float(agree.max()))]] = 0.0
        kind[ks], rest_id[ks] = KIND_REST, rid
        runs.append([a, b, rid, len(joined)])
    notes = dict(rejected_rest_phases=rejected, trimmed_rest_keyframes=trimmed, still_runs=runs)
    if not (rejected or trimmed or runs):
        return obs, notes
    return replace(obs, mask_conf=conf, kind=kind, rest_id=rest_id), notes


# ---------------------------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------------------------

# Body segments whose interior the object must not enter. Arms and hands are left out: they hold the object.
_BODY_SEGMENTS = ((0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (1, 4), (2, 5), (4, 7), (5, 8))
_ARM_SEGMENTS = ((13, 16), (14, 17), (16, 18), (17, 19), (18, 20), (19, 21), (20, 22), (21, 23))
CARRIERS = ("room", "both_palms", "left_palm", "right_palm")


def _capsule_radii(motion: HumanMotion, frame: int) -> np.ndarray:
    """Radius of each body segment: lower-tercile distance of the skin vertices that belong to it."""
    joints, verts = motion.joints24[frame].astype(np.float64), motion.verts[frame].astype(np.float64)
    seg = np.array(_BODY_SEGMENTS + _ARM_SEGMENTS)
    a, ab = joints[seg[:, 0]], joints[seg[:, 1]] - joints[seg[:, 0]]
    u = np.einsum("vsi,si->vs", verts[:, None] - a, ab) / np.maximum((ab ** 2).sum(-1), 1e-9)
    d = np.linalg.norm(verts[:, None] - (a + np.clip(u, 0.0, 1.0)[..., None] * ab), axis=-1)
    owner = d.argmin(axis=1)
    return np.array([np.percentile(d[owner == i, i], 33) if (owner == i).sum() > 20 else 0.05
                     for i in range(len(_BODY_SEGMENTS))])


def carrier_frames(motion: HumanMotion, calib: CameraCalibration, frames: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rotation ``[K, 4, 3, 3]`` and origin ``[K, 4, 3]`` (room) of the frames an object can be rigid with."""
    joints = motion.joints24[frames].astype(np.float64) + calib.world_offset[frames][:, None]
    rot = motion.rot24[frames].astype(np.float64)
    K = len(frames)
    C, m = np.tile(np.eye(3), (K, 4, 1, 1)), np.zeros((K, 4, 3))
    # The chest axis keeps the two-palm frame defined when the hands touch each other.
    x = joints[:, 22] - joints[:, 23] + 0.1 * rot[:, 9, :, 0]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    z = np.cross(x, rot[:, 9, :, 1])
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)
    C[:, 1] = np.stack([x, np.cross(z, x), z], axis=-1)
    m[:, 1] = joints[:, 22:24].mean(1)
    C[:, 2], m[:, 2], C[:, 3], m[:, 3] = rot[:, 20], joints[:, 22], rot[:, 21], joints[:, 23]
    return C, m


class _Evidence:
    """Image crops and body geometry of every node, on the GPU."""

    def __init__(self, obs: ObjectObservations, calib: CameraCalibration, motion: HumanMotion, model: ObjectModel,
                 device: torch.device, cfg: PoseOptConfig):
        self.cfg, self.device = cfg, device
        frames = np.asarray(obs.frames, dtype=np.int64)
        self.frames, self.time = frames, frames / PT_FPS
        K = len(frames)
        self.of_key = np.empty(K, dtype=np.int64)
        members: List[List[int]] = []
        phase: Dict[int, int] = {}
        for k in range(K):
            rid = int(obs.rest_id[k]) if obs.kind[k] == KIND_REST else -1
            if rid >= 0 and rid in phase:
                self.of_key[k] = phase[rid]
                members[phase[rid]].append(k)
                continue
            self.of_key[k] = len(members)
            if rid >= 0:
                phase[rid] = len(members)
            members.append([k])
        self.members = [np.array(m) for m in members]
        self.rest = np.array([obs.kind[m[0]] == KIND_REST for m in members])
        self.held = np.array([obs.kind[m[0]] == KIND_HELD for m in members])
        self.key_kind = torch.from_numpy(np.asarray(obs.kind, dtype=np.int64)).to(device)
        # Visits of the trajectory: (node, first keyframe, last keyframe).
        self.chain: List[Tuple[int, int, int]] = []
        for k in range(K):
            if self.chain and self.chain[-1][0] == self.of_key[k]:
                self.chain[-1] = (self.chain[-1][0], self.chain[-1][1], k)
            else:
                self.chain.append((int(self.of_key[k]), k, k))

        self.R_cw = torch.from_numpy(calib.R_cw.astype(np.float32)).to(device)
        self.t_cw = torch.from_numpy(calib.t_cw.astype(np.float32)).to(device)
        self._body(motion, calib)
        self._crops(obs, model)

    @property
    def num_nodes(self) -> int:
        return len(self.members)

    def _body(self, motion: HumanMotion, calib: CameraCalibration) -> None:
        to = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device)
        C, m = carrier_frames(motion, calib, self.frames)
        self.carrier_R, self.carrier_o = to(C), to(m)                                   # per keyframe
        rep = np.array([k[len(k) // 2] for k in self.members])
        f = self.frames[rep]
        joints = motion.joints24[f].astype(np.float64) + calib.world_offset[f][:, None]
        seg = np.array(_BODY_SEGMENTS)
        self.palms = to(joints[:, 22:24])                                               # per node, room
        self.seg_a, self.seg_b = to(joints[:, seg[:, 0]]), to(joints[:, seg[:, 1]])
        self.radius = to(_capsule_radii(motion, int(self.frames[0])))
        self.offset_y = to(np.array([calib.world_offset[self.frames[k], 1].mean() for k in self.members]))
        cam = joints[:, 22:24] @ calib.R_cw.T + calib.t_cw
        self.palm_z = np.maximum(cam[..., 2].mean(1), 0.5)
        self.palm_range = np.stack([cam[..., 2].min(1), cam[..., 2].max(1)], axis=1)    # nearer and farther palm

    def _crops(self, obs: ObjectObservations, model: ObjectModel) -> None:
        cfg, S, M = self.cfg, self.cfg.crop_px, self.num_nodes
        H, W = obs.image_size
        focal = float(obs.K_work[0, 0])
        occluded = obs.human_occ_mask
        kernel = np.ones((3, 3), np.uint8)
        rng = np.random.default_rng(0)
        out = {n: np.zeros((M, S, S), dtype=np.float32) for n in ("mask", "valid", "depth", "depth_w", "human", "person", "spill")}
        self.conf = np.zeros(M, dtype=np.float32)
        K_crop, z0, side = np.tile(np.eye(3), (M, 1, 1)), np.zeros(M), np.zeros(M)
        gate, observed_uv = np.zeros((M, 2), dtype=np.float32), np.zeros((M, 96, 2), dtype=np.float32)
        area, centroid = np.zeros(M), np.zeros((M, 2))
        for n, ks in enumerate(self.members):
            seen = ks[obs.mask_conf[ks] > 0]
            if len(seen):
                # A rest phase shows the same silhouette all the time, so occluders are removed by pooling its frames.
                self.conf[n] = float(np.max(obs.mask_conf[seen]))
                soft = obs.obj_soft[seen].max(0)
                hidden = occluded[seen].all(0)
                inner = cv2.erode((soft >= 128).astype(np.uint8), kernel) > 0
                pick = seen[np.linspace(0, len(seen) - 1, min(15, len(seen))).round().astype(int)]
                stack = np.where(obs.obj_mask[pick], obs.depth_m[pick], np.nan)
                depth = stack[0] if len(pick) == 1 else _nanmedian_np(stack, inner)
                inner &= np.isfinite(depth)
            else:
                soft, hidden = np.zeros((H, W), np.uint8), occluded[ks].all(0)
                inner, depth = np.zeros((H, W), bool), np.zeros((H, W), np.float32)
            if self.held[n]:
                # No surface point of a held object is farther from the palms. Such depth is the wall behind a mask gap.
                middle, reach = self.palm_range[n].mean(), 0.5 * np.ptp(self.palm_range[n]) + cfg.reach_free + model.diameter
                inner &= np.abs(np.nan_to_num(depth) - middle) < reach
            single = len(ks) == 1
            human = obs.human_depth_m[ks[0]] if single else np.zeros((H, W), np.float32)
            hard = soft >= 128
            if hard.sum() < 6:
                self.conf[n] = 0.0
            if self.conf[n] > 0:
                ys, xs = np.where(hard)
                c, extent = np.array([xs.min() + xs.max(), ys.min() + ys.max()]) * 0.5, max(np.ptp(xs), np.ptp(ys)) + 1.0
                z = float(np.median(depth[inner])) if inner.any() else self.palm_z[n]
                if not self.rest[n]:
                    slack = cfg.reach_depth * model.diameter
                    z = float(np.clip(z, self.palm_range[n, 0] - slack, self.palm_range[n, 1] + slack))
            else:
                c, extent, z = obs.palms_uv[ks[0]].mean(0), 1.0, float(self.palm_z[n])
            z0[n] = z = float(np.clip(z, 0.5, 10.0))
            side[n] = np.clip(max(cfg.crop_diameters * model.diameter * focal / z, 1.4 * extent), 24.0, 1.5 * W)
            origin = c + 0.5 - 0.5 * side[n]
            scale = S / side[n]
            K_crop[n] = [[focal * scale, 0.0, (obs.K_work[0, 2] + 0.5 - origin[0]) * scale - 0.5],
                         [0.0, obs.K_work[1, 1] * scale, (obs.K_work[1, 2] + 0.5 - origin[1]) * scale - 0.5], [0, 0, 1]]
            # The outline next to an occluder belongs to the occluder.
            hidden = cv2.dilate(hidden.astype(np.uint8), kernel)
            take = lambda im: _crop(im, origin, side[n], S)
            mask = take(soft.astype(np.float32) / 255.0)
            valid = take(np.ones((H, W), np.float32)) - take(hidden.astype(np.float32))
            out["mask"][n], out["valid"][n] = mask, np.where(valid > 0.5, valid, 0.0)
            w = take(inner.astype(np.float32))
            out["depth"][n] = np.where(w > 0.5, take(np.where(inner, depth, 0.0).astype(np.float32)) / np.maximum(w, 1e-6), 0)
            out["depth_w"][n] = w > 0.5
            body = take((human > 0).astype(np.float32))
            out["human"][n] = np.where(body > 0.5, take(human) / np.maximum(body, 1e-6), 0.0)
            if single:
                out["person"][n] = take((obs.person_mask[ks[0]] & ~hard).astype(np.float32)) > 0.5
            if self.conf[n] > 0 and (mask > 0.5).any():
                out["spill"][n] = np.maximum(cv2.distanceTransform((mask < 0.5).astype(np.uint8), cv2.DIST_L2, 5) - 1.5, 0)
                ys, xs = np.where(mask > 0.5)
                pick = rng.integers(0, len(xs), 96)
                observed_uv[n] = np.stack([xs[pick], ys[pick]], axis=1)
                wv = mask * out["valid"][n]
                area[n] = wv.sum()
                yy, xx = np.mgrid[0:S, 0:S]
                centroid[n] = np.array([(wv * xx).sum(), (wv * yy).sum()]) / max(area[n], 1e-6)
                if self.held[n]:
                    far = cv2.distanceTransform((~hard).astype(np.uint8), cv2.DIST_L2, 5)
                    uv = np.rint(obs.palms_uv[ks[0]]).astype(int)
                    d = far[np.clip(uv[:, 1], 0, H - 1), np.clip(uv[:, 0], 0, W - 1)] * z / focal
                    gate[n] = np.exp(-(d / 0.12) ** 2)
                    gate[n, d.argmin()] = max(gate[n, d.argmin()], 0.5)
            else:
                self.conf[n] = 0.0
        to = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float32)).to(self.device)
        self.K, self.z0, self.gate, self.observed_uv = to(K_crop), to(z0), to(gate), to(observed_uv)
        self.mask, self.valid, self.depth, self.depth_w = (to(out[n]) for n in ("mask", "valid", "depth", "depth_w"))
        self.human, self.person = to(out["human"]), to(out["person"])
        self.diam_px = to(model.diameter * focal / z0 * S / side)
        self.spill = to(out["spill"]) / self.diam_px[:, None, None]
        nominal = model.mean_area * (focal / z0 * S / side) ** 2
        self.nominal = to(nominal)
        self.area = to(np.maximum(area, 0.1 * nominal))
        self.centroid = to(centroid)
        # Small visible pieces constrain the pose less than a complete silhouette.
        self.visible = np.clip(area / (0.35 * nominal), 0.0, 1.0)
        self.weight = to(self.conf * np.where(self.conf > 0, np.maximum(self.visible, 0.1), 0.0))
        self.sigma_depth = float(np.clip(1.5 * obs.diagnostics.get("depth_human_residual_median_m", 0.12), 0.03, 0.3))

    # -- geometry ------------------------------------------------------------------------------

    def to_ray(self, p: torch.Tensor) -> torch.Tensor:
        """Room position to ``(x / z, y / z, log z)``, which decouples image position and depth."""
        c = p @ self.R_cw.T + self.t_cw
        return torch.cat([c[..., :2] / c[..., 2:], c[..., 2:].clamp(min=0.2).log()], dim=-1)

    def from_ray(self, q: torch.Tensor) -> torch.Tensor:
        z = q[..., 2:].exp()
        return (torch.cat([q[..., :2] * z, z], dim=-1) - self.t_cw) @ self.R_cw


def _nanmedian_np(stack: np.ndarray, where: np.ndarray) -> np.ndarray:
    out = np.full(stack.shape[1:], np.nan, dtype=np.float32)
    if where.any():
        with np.errstate(all="ignore"):
            out[where] = np.nanmedian(stack[:, where], axis=0)
    return out


def _crop(image: np.ndarray, origin: np.ndarray, side: float, size: int) -> np.ndarray:
    """Area-preserving resample of the square ``[origin, origin + side]`` (pixel-edge coordinates), zero outside."""
    q = max(1, int(np.ceil(side / size)))
    step = side / (size * q)
    A = np.array([[step, 0.0, origin[0] + 0.5 * step - 0.5], [0.0, step, origin[1] + 0.5 * step - 0.5]])
    fine = cv2.warpAffine(image, A, (size * q, size * q), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return fine.reshape(size, q, size, q).mean(axis=(1, 3)) if q > 1 else fine


# ---------------------------------------------------------------------------------------------
# Rendering and energies
# ---------------------------------------------------------------------------------------------

def _huber(x: torch.Tensor) -> torch.Tensor:
    a = x.abs()
    return torch.where(a < 1.0, 0.5 * a * a, a - 0.5)


def _saturate(x2: torch.Tensor, cap: float) -> torch.Tensor:
    """Geman-McClure: quadratic for small residuals, bounded by ``cap`` for outliers."""
    return x2 / (1.0 + x2 / cap)


class _Objective:
    """Per-hypothesis energies. ``n`` indexes nodes, ``(R, p)`` are poses of the mesh centre in the room."""

    def __init__(self, ev: _Evidence, model: ObjectModel, cfg: PoseOptConfig):
        from pytorch3d.renderer import BlendParams, SoftSilhouetteShader

        self.ev, self.model, self.cfg = ev, model, cfg
        self.shader = SoftSilhouetteShader(blend_params=BlendParams(sigma=cfg.soft_sigma, gamma=1e-4))
        self.blur = float(np.log(1.0 / 1e-4 - 1.0) * cfg.soft_sigma)

    def _rasterize(self, verts: torch.Tensor, faces: torch.Tensor, K: torch.Tensor, size: int, blur: float, layers: int):
        """Naive rasterization, which is the fastest option for small crops and light meshes."""
        from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
        from pytorch3d.structures import Meshes

        B = verts.shape[0]
        cams = opencv_to_pytorch3d_cameras(K, self.ev.R_cw.expand(B, 3, 3), self.ev.t_cw.expand(B, 3), (size, size), True)
        meshes = Meshes(verts=verts, faces=faces[None].expand(B, -1, -1))
        settings = RasterizationSettings(image_size=size, blur_radius=blur, faces_per_pixel=layers, bin_size=0)
        return MeshRasterizer(cameras=cams, raster_settings=settings)(meshes), meshes, cams

    def render(self, n: torch.Tensor, R: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Silhouette, depth and hit mask ``[B, S, S]`` on the node crops.

        Values come from an exact z-buffer. A union of blurred faces is wider than the object, which would bias the
        depth by a few percent, and dense surface detail can exhaust its face layers. ``SoftSilhouetteShader`` on the
        light mesh only supplies the gradient of the outline.
        """
        cfg, K, Rt = self.cfg, self.ev.K[n], R.transpose(1, 2)
        exact, _, _ = self._rasterize(self.model.lite_c @ Rt + p[:, None], self.model.lite_faces, K, cfg.crop_px, 0.0, 1)
        hit = exact.pix_to_face[..., 0] >= 0
        depth = torch.where(hit, exact.zbuf[..., 0], torch.zeros_like(exact.zbuf[..., 0]))
        if not torch.is_grad_enabled():
            return hit.float(), depth, hit
        soft, meshes, cams = self._rasterize(self.model.grid_c @ Rt + p[:, None], self.model.grid_faces, K, cfg.crop_px,
                                             self.blur, cfg.faces_per_pixel)
        alpha = self.shader(soft, meshes, cameras=cams)[..., 3]
        return alpha + (hit.float() - alpha).detach(), depth, hit

    def image_terms(self, n: torch.Tensor, R: torch.Tensor, p: torch.Tensor) -> Dict[str, torch.Tensor]:
        ev, cfg = self.ev, self.cfg
        S, Z, hit = self.render(n, R, p)
        M, human = ev.mask[n], ev.human[n]
        # The rendered body hides the object as well, even where the instance mask misses the subject.
        behind = hit & (human > 0) & (human < Z.detach() - 0.03) & (M < 0.5)
        v = ev.valid[n] * (~behind).float()
        # Only misclassified pixels exert a force. IoU has a non-zero slope even at perfect alignment and the blurred
        # outline is steeper outside than inside, so differentiating it would inflate the object. It enters by value.
        inside, solid = M > 0.5, S.detach()
        l1 = ((S - inside.float()).abs() * v).sum((1, 2)) / ev.area[n]
        iou = (solid * inside * v).sum((1, 2)) / (torch.maximum(solid, inside.float()) * v).sum((1, 2)).clamp(min=1.0)
        overlap = (1.0 - iou) + (l1 - l1.detach())
        spill = (S * v * ev.spill[n]).sum((1, 2)) / ev.area[n]

        cam = (self.model.points_c @ R.transpose(1, 2) + p[:, None]) @ ev.R_cw.T + ev.t_cw
        uv = cam[..., :2] / cam[..., 2:].clamp(min=0.1) * ev.K[n][:, None, [0, 1], [0, 1]] + ev.K[n][:, None, :2, 2]
        gap = torch.cdist(ev.observed_uv[n], uv).min(-1).values / ev.diam_px[n][:, None]
        cover = _saturate((F.relu(gap - 0.07) / 0.05) ** 2, 1.0).mean(-1)                # 0.07: spacing of the samples

        on = hit.float() * ev.depth_w[n]
        count = on.sum((1, 2)).clamp(min=1.0)
        res = (Z - ev.depth[n]).clamp(-1.0, 1.0) * on
        mean = res.sum((1, 2)) / count
        shape = (_huber((res - mean[:, None, None]) / cfg.shape_sigma) * on).sum((1, 2)) / count

        # A pixel that shows the subject cannot contain an object in front of the subject.
        front = S * ev.person[n] * (human > 0).float() * ((human - 0.06 - Z) / 0.05).clamp(0.0, 2.0)
        order = front.sum((1, 2)) / ev.nominal[n]
        terms = dict(silhouette=cfg.w_iou * overlap + cfg.w_l1 * l1, spill=cfg.w_spill * spill, cover=cfg.w_cover * cover,
                     depth=cfg.w_depth * _huber(mean / ev.sigma_depth), shape=cfg.w_shape * shape)
        return dict(terms, energy=ev.weight[n] * sum(terms.values()) + cfg.w_order * order, order=cfg.w_order * order, iou=iou)

    def reach_barrier(self, n: torch.Tensor, R: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Energy of a held object that left the hands, quadratic beyond ``reach_free`` and never capped."""
        held = torch.as_tensor(self.ev.held, device=p.device)[n]
        gap = torch.cdist(self.ev.palms[n], self.model.points_c @ R.transpose(1, 2) + p[:, None]).amin((1, 2))
        return self.cfg.w_reach * held * F.relu(gap - self.cfg.reach_free) ** 2

    @torch.no_grad()
    def within_reach(self, n: torch.Tensor, R: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Shift held hypotheses straight to the closer palm until their surface is ``reach_start`` away from it.

        A descent that begins behind the barrier spends its steps on the way back instead of on the silhouette.
        """
        way = self.ev.palms[n][:, :, None] - (self.model.points_c @ R.transpose(1, 2) + p[:, None])[:, None]
        way = way.flatten(1, 2)                                                          # [B, 2 P, 3]
        gap, j = way.norm(dim=-1).min(1)
        share = torch.as_tensor(self.ev.held, device=p.device)[n] * F.relu(1.0 - self.cfg.reach_start / gap.clamp(min=1e-6))
        return p + share[:, None] * way[torch.arange(len(n), device=p.device), j]

    def instability(self, n: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """Energy of a resting object that no base supports. It depends on the gravity direction in {O} only.

        The best base counts, by its firmness and its distance from the pose. Testing the support outline of the tilted
        object itself would not do: ten degrees of rotation error lift a good base off the plane and make an upright
        object look as unstable as an inverted one.
        """
        cfg, cos = self.cfg, -R[:, 1] @ self.model.base_down.T                           # [B, J]
        lean = torch.rad2deg(torch.arccos(cos.clamp(-1.0 + 1e-6, 1.0 - 1e-6)))
        support = self.model.base_hold * torch.exp(-(F.relu(lean - cfg.lean_deg[0]) / cfg.lean_deg[1]) ** 2)
        return cfg.w_stable * torch.as_tensor(self.ev.rest, device=R.device)[n] * (1.0 - support.amax(-1))

    def physics(self, n: torch.Tensor, R: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Contact with the holding palms and their reach, body non-penetration, floor and stable rest."""
        ev, cfg = self.ev, self.cfg
        X = self.model.points_c @ R.transpose(1, 2) + p[:, None]                         # [B, P, 3]
        reach = torch.cdist(ev.palms[n], X).min(-1).values                               # [B, 2]
        contact = (ev.gate[n] * _saturate((F.relu(reach - cfg.contact_gap) / cfg.contact_sigma) ** 2, 2.0)).sum(-1)
        a, ab = ev.seg_a[n][:, None], (ev.seg_b[n] - ev.seg_a[n])[:, None]               # [B, 1, C, 3]
        d = X[:, :, None] - a
        u = ((d * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-9)).clamp(0.0, 1.0)
        inside = F.relu(ev.radius - cfg.grasp_margin - (d - u[..., None] * ab).norm(dim=-1)).amax(-1)
        rest = torch.as_tensor(ev.rest, device=X.device)[n]
        body = torch.where(rest, torch.zeros_like(contact), _saturate((inside / 0.02).pow(2).mean(-1) * 8.0, 6.0))
        low = (self.model.lite_c @ R.transpose(1, 2))[..., 1].min(-1).values + p[:, 1] - ev.offset_y[n]
        sink = _saturate((F.relu(-cfg.floor_tolerance - low) / 0.02) ** 2, 20.0)
        # A resting object that nearly touches the floor stands on it.
        support = torch.where(rest & (low.abs() < 0.05), (low / 0.03) ** 2, torch.zeros_like(low))
        return cfg.w_contact * contact + cfg.w_body * body + cfg.w_floor * (sink + 0.3 * support) \
            + self.reach_barrier(n, R, p) + self.instability(n, R)

    @torch.no_grad()
    def evaluate(self, n: torch.Tensor, R: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Total energy and visible IoU of any number of hypotheses."""
        E, I = [], []
        for s in range(0, len(n), self.cfg.chunk):
            i = slice(s, s + self.cfg.chunk)
            t = self.image_terms(n[i], R[i], p[i])
            E.append(t["energy"] + self.physics(n[i], R[i], p[i]))
            I.append(t["iou"])
        return torch.cat(E), torch.cat(I)

    def refine(self, n: torch.Tensor, R: torch.Tensor, p: torch.Tensor, steps: int, lr_scale: float = 1.0,
               prior: float = 0.0, frozen: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Independent Adam descent for every hypothesis. ``prior`` ties the solution to its starting pose.

        ``frozen`` keeps ``R`` as it is and starts exactly at ``p``.
        """
        cfg, ev = self.cfg, self.ev
        p = p if frozen else self.within_reach(n, R, p)
        rot = _to_6d(R).detach().clone().requires_grad_(not frozen)
        ray = ev.to_ray(p).detach().clone().requires_grad_(True)
        R0, p0 = R.detach(), p.detach()
        groups = [dict(params=[rot], lr=cfg.lr_rot * lr_scale), dict(params=[ray], lr=cfg.lr_pos * lr_scale)]
        opt = torch.optim.Adam(groups[1:] if frozen else groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0)
        best_E = torch.full((len(n),), float("inf"), device=self.ev.device)
        best_rot, best_ray, now = rot.detach().clone(), ray.detach().clone(), torch.empty_like(best_E)

        def remember() -> None:
            better = now < best_E
            best_E[better], best_rot[better], best_ray[better] = now[better], rot.detach()[better], ray.detach()[better]

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for s in range(0, len(n), cfg.chunk):
                i = slice(s, s + cfg.chunk)
                Ri, pi = R0[i] if frozen else _to_matrix(rot[i]), ev.from_ray(ray[i])
                e = self.image_terms(n[i], Ri, pi)["energy"] + self.physics(n[i], Ri, pi)
                if prior > 0:
                    e = e + prior * (((pi - p0[i]) / 0.05).pow(2).sum(-1)
                                     + 0.5 * (Ri - R0[i]).pow(2).sum((1, 2)) / np.radians(10.0) ** 2)
                now[i] = e.detach()
                e.sum().backward()
            remember()
            opt.step()
            sched.step()
        R1, p1 = R0 if frozen else _to_matrix(best_rot), ev.from_ray(best_ray)
        return (R1, p1) + self.evaluate(n, R1, p1)


    @torch.no_grad()
    def polish(self, n: torch.Tensor, R: torch.Tensor, p: torch.Tensor, E: torch.Tensor,
               iou: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shrinking random search. It closes the last degrees where the outline gradient is sparse."""
        from pytorch3d.transforms import so3_exp_map

        cfg, ev, H, Q = self.cfg, self.ev, len(n), self.cfg.polish_samples
        R, ray, E, iou = R.clone(), ev.to_ray(p), E.clone(), iou.clone()
        gen = torch.Generator(device=self.ev.device).manual_seed(0)
        lateral = 0.03 * torch.exp(-ray[:, 2:])                                          # 3 cm in the image plane
        for r in range(cfg.polish_rounds):
            shrink = 0.65 ** r
            noise = torch.randn(H, Q, 6, generator=gen, device=R.device) * shrink
            turn = so3_exp_map(noise[..., :3].reshape(-1, 3) * np.radians(cfg.polish_deg)).view(H, Q, 3, 3)
            step = noise[..., 3:] * torch.cat([lateral, lateral, 2.0 * lateral], dim=1)[:, None]
            Rq, rq = turn @ R[:, None], ray[:, None] + step
            Eq, Iq = self.evaluate(n.repeat_interleave(Q), Rq.reshape(-1, 3, 3), ev.from_ray(rq.reshape(-1, 3)))
            best = Eq.view(H, Q).min(1)
            row = torch.nonzero(best.values < E)[:, 0]
            j = best.indices[row]
            R[row], ray[row], E[row], iou[row] = Rq[row, j], rq[row, j], best.values[row], Iq.view(H, Q)[row, j]
        return R, ev.from_ray(ray), E, iou


# ---------------------------------------------------------------------------------------------
# Motion model
# ---------------------------------------------------------------------------------------------

def carrier_deviation(cfg: PoseOptConfig, dt: torch.Tensor, Ca: torch.Tensor, oa: torch.Tensor, Ra: torch.Tensor,
                      pa: torch.Tensor, Cb: torch.Tensor, ob: torch.Tensor, Rb: torch.Tensor,
                      pb: torch.Tensor, known_rot: bool = False) -> torch.Tensor:
    """Squared normalised change ``[..., 4]`` of the object pose relative to each carrier between two keyframes.

    When ``known_rot`` is True, ``R_WO(t)`` is already measured by the object IMU. For a palm holding a fixed point on
    the object surface, the palm-to-centre offset expressed in the object's own frame ``R^T (p - o)`` is strictly
    invariant even when the object swings freely on the fingers (e.g. a briefcase handle or badminton racket) or when
    Xsens wrist rotation differs from the object IMU. Carrier 0 (``room``) compares room positions directly.
    """
    if known_rot:
        sp = cfg.sigma_pos_fixed[0] + cfg.sigma_pos_fixed[1] * dt
        d_room = (pb - pa).pow(2).sum(-1, keepdim=True)
        ga = (Ra.transpose(-1, -2)[..., None, :, :] @ (pa[..., None, :] - oa[..., 1:, :])[..., None])[..., 0]
        gb = (Rb.transpose(-1, -2)[..., None, :, :] @ (pb[..., None, :] - ob[..., 1:, :])[..., None])[..., 0]
        d_palm = (gb - ga).pow(2).sum(-1)
        return torch.cat([d_room, d_palm], dim=-1) / sp[..., None] ** 2
    pos_a = (Ca.transpose(-1, -2) @ (pa[..., None, :] - oa)[..., None])[..., 0]
    pos_b = (Cb.transpose(-1, -2) @ (pb[..., None, :] - ob)[..., None])[..., 0]
    turn = Ca.transpose(-1, -2) @ Ra[..., None, :, :] - Cb.transpose(-1, -2) @ Rb[..., None, :, :]
    sp = cfg.sigma_pos[0] + cfg.sigma_pos[1] * dt
    sr = torch.deg2rad(cfg.sigma_rot[0] + cfg.sigma_rot[1] * dt)
    # Half the squared Frobenius distance equals 4 sin^2(angle / 2), the squared angle for small angles.
    turned = 0.5 * (turn ** 2).sum((-1, -2)) / sr[..., None] ** 2
    return ((pos_a - pos_b) ** 2).sum(-1) / sp[..., None] ** 2 + turned


class _Solver:
    """Runs the four stages on one take."""

    known_rot = False                   # the rotations are measured and stay as they are

    def __init__(self, ev: _Evidence, model: ObjectModel, cfg: PoseOptConfig):
        self.ev, self.model, self.cfg, self.device = ev, model, cfg, ev.device
        self.obj = _Objective(ev, model, cfg)
        self.grid = torch.from_numpy(rotation_grid(cfg.num_rotations).astype(np.float32)).to(self.device)
        self.time = torch.from_numpy(ev.time.astype(np.float32)).to(self.device)
        self.hyp: List[Dict[str, torch.Tensor]] = [dict() for _ in range(ev.num_nodes)]
        self.hidden = torch.from_numpy(ev.held & (ev.conf <= 0)).to(self.device)        # held, but no pixel shows it
        self.notes: Dict[str, Any] = {}

    # -- 1. anchors ----------------------------------------------------------------------------

    def select_anchors(self) -> np.ndarray:
        """Rest phases plus the clearest carrying keyframes, at least ``anchor_spacing_s`` apart."""
        ev = self.ev
        size = ev.diam_px.cpu().numpy() * ev.cfg.crop_diameters / ev.cfg.crop_px
        score = ev.conf * ev.visible * np.sqrt(np.clip(size, 0.2, 1.0))
        first = np.array([ev.time[m[0]] for m in ev.members])
        usable = (ev.conf > 0) & (ev.visible > 0.15)
        chosen = [int(n) for n in np.where(ev.rest & usable)[0]]
        spans = [(ev.time[ev.members[n][0]], ev.time[ev.members[n][-1]]) for n in chosen]
        for n in np.argsort(-score):
            if len(chosen) >= max(self.cfg.max_anchors, int(ev.rest.sum())):
                break
            if ev.rest[n] or not usable[n]:
                continue
            if all(max(a - first[n], first[n] - b) >= self.cfg.anchor_spacing_s for a, b in spans):
                chosen.append(int(n))
                spans.append((first[n], first[n]))
        if not chosen:
            if not (ev.conf > 0).any():
                raise RuntimeError("The object is not observed in any keyframe")
            chosen = [int(np.argmax(score))]
        return np.array(sorted(chosen))

    @torch.no_grad()
    def search_rotations(self, nodes: np.ndarray, keep: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Render the rotation grid at every node, align it to the visible mask and keep distinct maxima."""
        ev, cfg, s = self.ev, self.cfg, self.cfg.grid_px
        factor = cfg.crop_px // s
        pool = lambda x: F.avg_pool2d(x[:, None], factor)[:, 0]
        yy, xx = torch.meshgrid(torch.arange(s, device=self.device).float(), torch.arange(s, device=self.device).float(),
                                indexing="ij")
        scale = torch.diag(torch.tensor([1.0 / factor, 1.0 / factor, 1.0], device=self.device))
        shift = torch.tensor([[0, 0, (0.5 / factor) - 0.5], [0, 0, (0.5 / factor) - 0.5], [0, 0, 0]], device=self.device)

        def moments(w: torch.Tensor) -> Tuple[torch.Tensor, ...]:
            m = w.sum((1, 2)).clamp(min=1e-3)
            cx, cy = (w * xx).sum((1, 2)) / m, (w * yy).sum((1, 2)) / m
            dx, dy = xx - cx[:, None, None], yy - cy[:, None, None]
            a, b, c = (w * dx * dx).sum((1, 2)) / m, (w * dx * dy).sum((1, 2)) / m, (w * dy * dy).sum((1, 2)) / m
            spread = torch.sqrt((a - c) ** 2 + 4.0 * b ** 2)
            return m, cx, cy, 0.5 * torch.atan2(2.0 * b, a - c), spread / (a + c).clamp(min=1e-6)

        out_n, out_R, out_p = [], [], []
        G = len(self.grid)
        for start in range(0, len(nodes), 6):
            n = torch.as_tensor(nodes[start:start + 6], device=self.device)
            N = len(n)
            K = (scale @ ev.K[n] + shift).repeat_interleave(G, 0)
            M, v = pool(ev.mask[n]), (pool(ev.valid[n]) > 0.5).float()
            D, Dw, spill = pool(ev.depth[n]), (pool(ev.depth_w[n]) > 0.99).float(), pool(ev.spill[n])
            Mv = M * v
            target = [t.repeat_interleave(G, 0) for t in moments(Mv)]
            Mv, v, D, Dw, spill = (t.repeat_interleave(G, 0) for t in (Mv, v, D, Dw, spill))
            R = self.grid.repeat(N, 1, 1)
            each = n.repeat_interleave(G)
            z_ref = ev.z0[each]
            ray = torch.stack([(target[1] - K[:, 0, 2]) / K[:, 0, 0], (target[2] - K[:, 1, 2]) / K[:, 1, 1], z_ref.log()], -1)
            score = None
            for it in range(4):
                p = self.obj.within_reach(each, R, ev.from_ray(ray))
                ray = ev.to_ray(p)
                frags, _, _ = self.obj._rasterize(self.model.grid_c @ R.transpose(1, 2) + p[:, None],
                                                  self.model.grid_faces, K, s, 0.0, 1)
                z = frags.zbuf[..., 0]
                Sv = (z > 0).float() * v
                m, cx, cy, angle, stretch = moments(Sv)
                if it == 3:
                    iou = torch.minimum(Sv, Mv).sum((1, 2)) / torch.maximum(Sv, Mv).sum((1, 2)).clamp(min=1.0)
                    on = Sv * Dw
                    cnt = on.sum((1, 2)).clamp(min=1.0)
                    r = (z - D) * on
                    mean = r.sum((1, 2)) / cnt
                    shape = (_huber((r - mean[:, None, None]) / cfg.shape_sigma) * on).sum((1, 2)) / cnt
                    low = (self.model.grid_c @ R.transpose(1, 2))[..., 1].min(-1).values + p[:, 1] - ev.offset_y[each]
                    score = 9.0 * (1.0 - iou) + 4.0 * (Sv * spill).sum((1, 2)) / target[0] \
                        + cfg.w_shape * shape.clamp(max=4.0) + cfg.w_depth * _huber(mean / ev.sigma_depth) \
                        + _saturate((F.relu(-0.03 - low) / 0.03) ** 2, 4.0) + self.obj.instability(each, R)
                    break
                if it == 0:
                    # Turn about the viewing ray so that the principal axes agree.
                    turn = torch.remainder(target[3] - angle + 0.5 * np.pi, np.pi) - 0.5 * np.pi
                    turn = torch.where((stretch > 0.2) & (target[4] > 0.2) & (m > 1.0), turn, torch.zeros_like(turn))
                    c, q, o, one = turn.cos(), turn.sin(), torch.zeros_like(turn), torch.ones_like(turn)
                    Rz = torch.stack([c, -q, o, q, c, o, o, o, one], -1).view(-1, 3, 3)
                    R = ev.R_cw.T @ Rz @ ev.R_cw @ R
                seen = m > 1.0
                ray[:, 0] += torch.where(seen, (target[1] - cx) / K[:, 0, 0], torch.zeros_like(cx))
                ray[:, 1] += torch.where(seen, (target[2] - cy) / K[:, 1, 1], torch.zeros_like(cy))
                if it > 0:
                    # The visible area fixes the depth within the uncertainty of the monocular depth.
                    grow = 0.5 * torch.log((m / target[0]).clamp(0.3, 3.0))
                    band = (2.0 * ev.sigma_depth / z_ref).clamp(min=0.04, max=0.3)
                    ray[:, 2] = torch.maximum(torch.minimum(ray[:, 2] + torch.where(seen, grow, torch.zeros_like(grow)),
                                                            z_ref.log() + band), z_ref.log() - band)
            p = ev.from_ray(ray)
            order = score.view(N, G).argsort(1)
            for i in range(N):
                picked: List[int] = []
                for j in order[i].tolist():
                    j += i * G
                    if all(float(rotation_angle_deg(R[j], R[q])) > cfg.distinct_deg for q in picked):
                        picked.append(j)
                        if len(picked) == keep:
                            break
                out_n.append(n[i].expand(len(picked)))
                out_R.append(R[picked])
                out_p.append(p[picked])
        return torch.cat(out_n), torch.cat(out_R), torch.cat(out_p)

    def add_hypotheses(self, n: torch.Tensor, R: torch.Tensor, p: torch.Tensor, E: torch.Tensor,
                       iou: torch.Tensor) -> None:
        for node in n.unique().tolist():
            sel = n == node
            new = dict(R=R[sel], p=p[sel], E=E[sel], iou=iou[sel])
            old = self.hyp[node]
            self.hyp[node] = {k: torch.cat([old[k], new[k]]) for k in new} if old else new

    def solve_globally(self, nodes: np.ndarray, keep: int, steps: int) -> None:
        """Grid search and refinement, followed by the look-alikes of the best pose.

        A flat or boxy object has almost the same outline after a half turn about a box axis, and after mirroring the
        pose in depth together with one object axis (exact for a symmetric object seen from far away). These six
        partners are tested explicitly because small details or depth relief decide between them.
        """
        ev = self.ev
        axes = 2.0 * torch.diag_embed(torch.eye(3, device=self.device)) - torch.eye(3, device=self.device)
        mirror = torch.diag(torch.tensor([1.0, 1.0, -1.0], device=self.device))

        def polish_best(count: int) -> None:
            top = [(q, int(j)) for q in nodes.tolist() for j in self.hyp[q]["E"].argsort()[:count]]
            n = torch.tensor([q for q, _ in top], device=self.device)
            pick = [torch.stack([self.hyp[q][k][j] for q, j in top]) for k in ("R", "p", "E", "iou")]
            self.add_hypotheses(n, *self.obj.polish(n, *pick))

        n, R, p = self.search_rotations(nodes, keep)
        self.add_hypotheses(n, *self.obj.refine(n, R, p, steps))
        polish_best(2)
        n = torch.as_tensor(nodes, device=self.device).repeat_interleave(6)
        best = [int(self.hyp[q]["E"].argmin()) for q in nodes.tolist()]
        seen = torch.stack([self.hyp[q]["R"][j] for q, j in zip(nodes.tolist(), best)])[:, None]
        R = torch.cat([seen @ axes, ev.R_cw.T @ mirror @ ev.R_cw @ seen @ -axes], dim=1).reshape(-1, 3, 3)
        p = torch.stack([self.hyp[q]["p"][j] for q, j in zip(nodes.tolist(), best)]).repeat_interleave(6, 0)
        self.add_hypotheses(n, *self.obj.refine(n, R, p, max(steps // 2, 20)))
        polish_best(3)

    # -- 2. propagation ------------------------------------------------------------------------

    def holder(self, key: torch.Tensor, R: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Carrier that holds the object at keyframes ``key``: both palms if both are at its surface, else the closer one."""
        gap = torch.cdist(self.ev.carrier_o[key, 2:], self.model.points_c @ R.transpose(1, 2) + p[:, None]).amin(-1)
        both = (gap[:, 0] - gap[:, 1]).abs() < self.cfg.reach_free
        return (gap.argmin(1) + CARRIERS.index("left_palm")).masked_fill(both, CARRIERS.index("both_palms"))

    def propagate(self, anchors: np.ndarray) -> None:
        """Track from every anchor to its neighbours in both directions, all fronts in parallel."""
        ev, chain = self.ev, self.ev.chain
        is_anchor = np.zeros(ev.num_nodes, dtype=bool)
        is_anchor[anchors] = True
        for step in (1, -1):
            fronts = []
            for i, (node, _, _) in enumerate(chain):
                if is_anchor[node]:
                    best = int(self.hyp[node]["E"].argmin()) if self.path is None else self.path[i]
                    fronts.append((i, self.hyp[node]["R"][best], self.hyp[node]["p"][best]))
            while True:
                fronts = [f for f in fronts if 0 <= f[0] + step < len(chain) and not is_anchor[chain[f[0] + step][0]]]
                if not fronts:
                    break
                here = [chain[f[0]] for f in fronts]
                there = [chain[f[0] + step] for f in fronts]
                a = torch.tensor([h[2] if step > 0 else h[1] for h in here], device=self.device)
                b = torch.tensor([t[1] if step > 0 else t[2] for t in there], device=self.device)
                n = torch.tensor([t[0] for t in there], device=self.device)
                R, p = torch.stack([f[1] for f in fronts]), torch.stack([f[2] for f in fronts])
                turn = ev.carrier_R[b] @ ev.carrier_R[a].transpose(-1, -2)                       # [F, 4, 3, 3]
                Rc = turn @ R[:, None]
                pc = (turn @ (p[:, None] - ev.carrier_o[a])[..., None])[..., 0] + ev.carrier_o[b]
                Q = len(CARRIERS)
                E, _ = self.obj.evaluate(n.repeat_interleave(Q), Rc.reshape(-1, 3, 3), pc.reshape(-1, 3))
                # No pixel ranks the carriers of a hidden object. It moves with the hands that hold it.
                best = torch.where(self.hidden[n], self.holder(a, R, p), E.view(-1, Q).argmin(1))
                row = torch.arange(len(n), device=self.device)
                R, p, E, iou = self.obj.refine(n, Rc[row, best], pc[row, best], self.cfg.track_steps, 0.6, prior=0.05)
                for j in range(len(n)):
                    self.add_hypotheses(n[j:j + 1], R[j:j + 1], p[j:j + 1], E[j:j + 1], iou[j:j + 1])
                fronts = [(f[0] + step, R[j], p[j]) for j, f in enumerate(fronts)]

    # -- 3. selection --------------------------------------------------------------------------

    @torch.no_grad()
    def decode(self, only: Optional[np.ndarray] = None) -> List[int]:
        """Viterbi over the hypotheses of all visits (or of the visits of the nodes ``only``)."""
        ev, cfg = self.ev, self.cfg
        allowed = np.ones(ev.num_nodes, dtype=bool) if only is None else np.isin(np.arange(ev.num_nodes), only)
        visits = [i for i, (n, _, _) in enumerate(ev.chain) if allowed[n] and self.hyp[n]]
        cost, back = None, []
        for j, i in enumerate(visits):
            node, first, _ = ev.chain[i]
            h = self.hyp[node]
            # Only the evidence is capped. A pose out of reach stays more expensive than any pose in the hands.
            barrier = self.obj.reach_barrier(torch.full((len(h["E"]),), node, device=self.device), h["R"], h["p"])
            unary = (h["E"] - barrier).clamp(max=30.0) + barrier
            if j == 0:
                cost = unary
                continue
            prev_node, _, last = ev.chain[visits[j - 1]]
            g = self.hyp[prev_node]
            A, B = len(g["E"]), len(h["E"])
            dt = (self.time[first] - self.time[last]).expand(A, B)
            dev = carrier_deviation(cfg, dt, ev.carrier_R[last], ev.carrier_o[last], g["R"][:, None].expand(A, B, 3, 3),
                                    g["p"][:, None].expand(A, B, 3), ev.carrier_R[first], ev.carrier_o[first],
                                    h["R"][None].expand(A, B, 3, 3), h["p"][None].expand(A, B, 3), self.known_rot)
            w_mot = cfg.w_motion_fixed_decode if self.known_rot else cfg.w_motion
            total = cost[:, None] + w_mot * _saturate(dev.min(-1).values, cfg.pair_cap)
            best = total.min(0)
            back.append(best.indices)
            cost = best.values + unary
        path = {visits[-1]: int(cost.argmin())}
        for j in range(len(visits) - 1, 0, -1):
            path[visits[j - 1]] = int(back[j - 1][path[visits[j]]])
        # A rest phase that is visited twice keeps one pose.
        owner: Dict[int, int] = {}
        for i in visits:
            path[i] = owner.setdefault(ev.chain[i][0], path[i])
        return [path.get(i, -1) for i in range(len(ev.chain))]

    @torch.no_grad()
    def carry_hidden(self, R: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Move a held object with the hands while the subject hides it completely.

        Only the motion prior and the reach of the hands are left there. The pose relative to one carrier then changes at
        a constant rate between the last keyframe that shows the object and the next one. The carrier with the smallest
        change that keeps the object in reach is chosen. At an end of the take the hands keep their last grasp.
        """
        ev, cfg, chain = self.ev, self.cfg, self.ev.chain
        R, p, Q = R.clone(), p.clone(), len(CARRIERS)
        blind = np.array([bool(self.hidden[node]) for node, _, _ in chain])
        for i, j in np.flatnonzero(np.diff(np.concatenate([[False], blind, [False]]).astype(np.int8))).reshape(-1, 2):
            ends = [(chain[v][0], chain[v][key]) for v, key in ((i - 1, 2), (j, 1)) if 0 <= v < len(chain)]
            if not ends:
                continue
            node, key = (torch.tensor(q, device=self.device) for q in zip(*(ends if len(ends) == 2 else ends * 2)))
            C, o = ev.carrier_R[key], ev.carrier_o[key]                                  # [2, 4, ...]
            grasp_R = C.transpose(-1, -2) @ R[node][:, None]
            grasp_p = (C.transpose(-1, -2) @ (p[node][:, None] - o)[..., None])[..., 0]
            n, k = (torch.tensor([chain[v][q] for v in range(i, j)], device=self.device) for q in (0, 1))
            span = (self.time[key[1]] - self.time[key[0]]).abs()
            s = ((self.time[k] - self.time[key[0]]) / span.clamp(min=1e-3)).clamp(0.0, 1.0)[:, None, None]
            turn = Rotation.from_matrix((grasp_R[0].transpose(-1, -2) @ grasp_R[1]).cpu().numpy().astype(np.float64)).as_rotvec()
            step = s.cpu().numpy() * turn                                                # [H, 4, 3]
            step = torch.from_numpy(Rotation.from_rotvec(step.reshape(-1, 3)).as_matrix().astype(np.float32)).to(self.device)
            Rk = ev.carrier_R[k] @ grasp_R[0] @ step.view(-1, Q, 3, 3)
            pk = (ev.carrier_R[k] @ (grasp_p[0] + s * (grasp_p[1] - grasp_p[0]))[..., None])[..., 0] + ev.carrier_o[k]
            if len(ends) == 2:
                change = carrier_deviation(cfg, span, C[0], o[0], R[node[0]], p[node[0]], C[1], o[1], R[node[1]], p[node[1]])
                barrier = self.obj.reach_barrier(n.repeat_interleave(Q), Rk.reshape(-1, 3, 3), pk.reshape(-1, 3))
                c = int((change + barrier.view(-1, Q).mean(0)).argmin())
            else:
                c = int(self.holder(key[:1], R[node[:1]], p[node[:1]]))
            R[n], p[n] = Rk[:, c], pk[:, c]
        return R, p

    # -- 4. joint refinement -------------------------------------------------------------------

    def refine_jointly(self, R: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ev, cfg = self.ev, self.cfg
        node = torch.from_numpy(ev.of_key).to(self.device)
        K = len(node)
        a = torch.arange(K - 1, device=self.device)
        a = a[node[:-1] != node[1:]]
        mid = torch.arange(1, K - 1, device=self.device)
        gap = (self.time[1:] - self.time[:-1]).clamp(min=1e-3)
        # Second differences are scaled to the median keyframe spacing. Wide gaps say nothing about acceleration.
        base = gap.median() if K > 1 else torch.tensor(1.0, device=self.device)
        near = ((gap[1:] < 0.5) & (gap[:-1] < 0.5)).float() if K > 2 else None
        if self.known_rot and near is not None:
            same_phase = (ev.key_kind[1:-1] == ev.key_kind[:-2]) & (ev.key_kind[1:-1] == ev.key_kind[2:])
            near = near * same_phase.float()
        steps = min(cfg.joint_steps, cfg.joint_steps_fixed) if self.known_rot else cfg.joint_steps
        node_mult = torch.tensor([min(len(m), cfg.rest_node_weight_cap) if self.known_rot else 1 for m in ev.members],
                                 dtype=torch.float32, device=self.device)
        w_motion = cfg.w_motion_fixed if self.known_rot else cfg.w_motion
        w_accel = cfg.w_accel_fixed if self.known_rot else cfg.w_accel
        sigma_accel = cfg.sigma_accel_fixed if self.known_rot else cfg.sigma_accel_pos
        rot = _to_6d(R).detach().clone().requires_grad_(not self.known_rot)
        ray = ev.to_ray(p).detach().clone().requires_grad_(True)
        lr_pos = (cfg.lr_joint_fixed_scale if self.known_rot else 0.5) * cfg.lr_pos
        groups = [dict(params=[rot], lr=0.5 * cfg.lr_rot), dict(params=[ray], lr=lr_pos)]
        opt = torch.optim.Adam(groups[1:] if self.known_rot else groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0)
        nodes = torch.arange(ev.num_nodes, device=self.device)
        best, best_rot, best_ray = float("inf"), rot.detach().clone(), ray.detach().clone()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            total = torch.zeros((), device=self.device)
            for s in range(0, len(nodes), cfg.chunk):
                i = nodes[s:s + cfg.chunk]
                Ri, pi = R[i] if self.known_rot else _to_matrix(rot[i]), ev.from_ray(ray[i])
                e = (node_mult[i] * (self.obj.image_terms(i, Ri, pi)["energy"] + self.obj.physics(i, Ri, pi))).sum()
                e.backward()
                total += e.detach()
            if len(a):
                Rk, pk = (R if self.known_rot else _to_matrix(rot))[node], ev.from_ray(ray)[node]
                b = a + 1
                dev = carrier_deviation(cfg, gap[a], ev.carrier_R[a], ev.carrier_o[a], Rk[a], pk[a], ev.carrier_R[b],
                                        ev.carrier_o[b], Rk[b], pk[b], self.known_rot)
                loss = w_motion * _saturate(-torch.logsumexp(-dev, dim=-1) + np.log(4.0), cfg.pair_cap).sum()
                if K > 2:
                    acc_p = (pk[mid + 1] - pk[mid]) * (base / gap[mid])[:, None] - (pk[mid] - pk[mid - 1]) * (base / gap[mid - 1])[:, None]
                    acc_R = (Rk[mid + 1] - Rk[mid]) * (base / gap[mid])[:, None, None] \
                        - (Rk[mid] - Rk[mid - 1]) * (base / gap[mid - 1])[:, None, None]
                    e = acc_p.pow(2).sum(-1) / sigma_accel ** 2
                    if not self.known_rot:
                        e = e + 0.5 * acc_R.pow(2).sum((1, 2)) / np.radians(cfg.sigma_accel_rot) ** 2
                    loss = loss + w_accel * (_saturate(e, cfg.pair_cap) * near).sum()
                loss.backward()
                total += loss.detach()
            if float(total) < best:
                best, best_rot, best_ray = float(total), rot.detach().clone(), ray.detach().clone()
            opt.step()
            sched.step()
        return R if self.known_rot else _to_matrix(best_rot), ev.from_ray(best_ray)

    # -- driver --------------------------------------------------------------------------------

    def run(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return node rotations ``[M, 3, 3]`` and room positions ``[M, 3]``."""
        ev, cfg = self.ev, self.cfg
        clock = [time.time()]
        seconds: Dict[str, float] = {}

        def lap(name: str) -> None:
            torch.cuda.synchronize() if self.device.type == "cuda" else None
            clock.append(time.time())
            seconds[name] = round(clock[-1] - clock[-2], 2)

        anchors = self.select_anchors()
        self.solve_globally(anchors, cfg.top_k, cfg.refine_steps)
        # A correct pose explains its evidence. Anchors with a conspicuous residual are searched on a denser grid.
        energy = np.array([float(self.hyp[q]["E"].min()) for q in anchors])
        hard = anchors[energy > np.quantile(energy, 0.3) + cfg.retry_energy]
        hard = np.sort(hard[np.argsort(-np.array([float(self.hyp[q]["E"].min()) for q in hard]))][:cfg.max_retry]) if len(hard) else hard
        if len(hard):
            coarse, self.grid = self.grid, torch.from_numpy(rotation_grid(3 * cfg.num_rotations).astype(np.float32)).to(self.device)
            self.solve_globally(hard, 2 * cfg.top_k, cfg.refine_steps)
            self.grid = coarse
        lap("anchors")
        self.path = self.decode(only=anchors)
        self.propagate(anchors)
        lap("propagate")

        best_iou = np.array([float(h["iou"].max()) if h else 0.0 for h in self.hyp])
        solid = (ev.conf > 0) & (ev.visible > 0.3)
        typical = float(np.median(best_iou[solid])) if solid.any() else 0.0
        lost = np.where(solid & (best_iou < typical - cfg.recheck_iou_drop))[0]
        lost = np.array([q for q in lost if q not in set(anchors.tolist())], dtype=np.int64)
        lost = np.sort(lost[np.argsort(best_iou[lost])][:cfg.max_recheck])
        if len(lost):
            self.solve_globally(lost, 4, cfg.refine_steps // 2)
        lap("recheck")

        self.path = self.decode()
        R = torch.empty(ev.num_nodes, 3, 3, device=self.device)
        p = torch.empty(ev.num_nodes, 3, device=self.device)
        for (node, _, _), j in zip(ev.chain, self.path):
            R[node], p[node] = self.hyp[node]["R"][j], self.hyp[node]["p"][j]
        R, p = self.carry_hidden(R, p)
        _, iou0 = self.obj.evaluate(torch.arange(ev.num_nodes, device=self.device), R, p)
        lap("decode")
        R, p = self.refine_jointly(R, p)
        E1, iou1 = self.obj.evaluate(torch.arange(ev.num_nodes, device=self.device), R, p)
        lap("joint")

        seen = ev.conf > 0
        self.notes.update(
            seconds=seconds, num_nodes=ev.num_nodes, num_anchors=len(anchors), num_retried=int(len(hard)), num_rechecked=int(len(lost)),
            anchors=[dict(frame=int(ev.frames[ev.members[q][0]]), rest=bool(ev.rest[q]), conf=round(float(ev.conf[q]), 3),
                          iou=round(float(self.hyp[q]["iou"][int(self.hyp[q]["E"].argmin())]), 3),
                          energy=[round(float(e), 2) for e in self.hyp[q]["E"].sort().values[:3]]) for q in anchors],
            node_iou_before_joint=float(iou0.cpu().numpy()[seen].mean()), node_iou_after_joint=float(iou1.cpu().numpy()[seen].mean()))
        return R.cpu().numpy().astype(np.float64), p.cpu().numpy().astype(np.float64)


class _PositionSolver(_Solver):
    """Object positions for known rotations ``R [M, 3, 3]`` of all nodes."""

    known_rot = True

    def __init__(self, ev: _Evidence, model: ObjectModel, cfg: PoseOptConfig, R: np.ndarray):
        super().__init__(ev, model, cfg)
        self.R = torch.from_numpy(R.astype(np.float32)).to(self.device)

    @torch.no_grad()
    def search_positions(self, nodes: np.ndarray) -> None:
        """Hypotheses of every node: ``num_depths`` depths, each at the image shift that explains the mask best.

        Moving an object of fixed rotation parallel to the image shifts its outline. One render per depth and its correlation
        with the mask, the visible region and the spill map therefore yield the silhouette terms of all shifts at once. Mask
        centroids are no substitute: an occluder, or a racket shaft that the mask misses, displaces them by centimetres.
        """
        ev, cfg, D, P = self.ev, self.cfg, self.cfg.num_depths, self.cfg.crop_px // 2
        # A held object is as far away as the palms, give or take its own size.
        z0, slack = ev.z0.cpu().numpy(), cfg.reach_depth * self.model.diameter
        near = np.where(ev.held, ev.palm_range[:, 0] - slack, z0 * np.exp(-cfg.depth_span))
        far = np.where(ev.held, ev.palm_range[:, 1] + slack, z0 * np.exp(cfg.depth_span))
        depth = torch.from_numpy(np.geomspace(np.maximum(near, 0.4), np.maximum(far, 0.5), D, axis=1).astype(np.float32)).to(self.device)
        for start in range(0, len(nodes), max(1, cfg.chunk // D)):
            n = torch.as_tensor(nodes[start:start + max(1, cfg.chunk // D)], device=self.device)
            N, each = len(n), n.repeat_interleave(D)
            R, K = self.R[each], ev.K[each]
            solid, valid = (ev.mask[n] > 0.5).float() * ev.valid[n], ev.valid[n]
            maps = F.pad(torch.stack([solid, valid, valid * ev.spill[n]]), (P, P, P, P))                  # [3, N, 2 S, 2 S]
            total, area = (x.repeat_interleave(D)[:, None, None] for x in (solid.sum((1, 2)), ev.area[n]))
            ray = torch.cat([(ev.centroid[each] - K[:, :2, 2]) / K[:, [0, 1], [0, 1]], depth[n].reshape(-1, 1).log()], dim=1)
            outline = self.obj.render(each, R, ev.from_ray(ray))[0]
            both, seen, spill = F.conv2d(maps, outline[:, None], groups=N)                               # [N D, 2 P + 1, 2 P + 1]
            cost = cfg.w_iou * (1.0 - both / (seen + total - both).clamp(min=1.0)) \
                + (cfg.w_l1 * (seen + total - 2.0 * both) + cfg.w_spill * spill) / area
            best = cost.flatten(1).argmin(1)
            shift = torch.stack([best % (2 * P + 1), torch.div(best, 2 * P + 1, rounding_mode="floor")], dim=1) - P
            ray[:, :2] += shift / K[:, [0, 1], [0, 1]]
            p = ev.from_ray(ray)
            self.add_hypotheses(each, R, p, *self.obj.evaluate(each, R, p))

    @torch.no_grad()
    def bridge(self, p: torch.Tensor) -> torch.Tensor:
        """Positions of the nodes without evidence, from the neighbours that show the object.

        The object moves with one carrier across such a gap. Its position relative to the carrier changes at a constant rate
        between the neighbours, and not at all at an end of the take. The motion prior picks the carrier: the one that keeps
        the object closest to a rigid motion under its known rotation, and a held object within reach of the hands.
        """
        ev, cfg, chain, p, Q = self.ev, self.cfg, self.ev.chain, p.clone(), len(CARRIERS)
        blind = np.array([ev.conf[node] <= 0 for node, _, _ in chain])
        for i, j in np.flatnonzero(np.diff(np.concatenate([[False], blind, [False]]).astype(np.int8))).reshape(-1, 2):
            ends = [(chain[v][0], chain[v][q]) for v, q in ((i - 1, 2), (j, 1)) if 0 <= v < len(chain)]
            node, key = (torch.tensor(q, device=self.device) for q in zip(*(ends if len(ends) == 2 else ends * 2)))
            o_end = ev.carrier_o[key]                                                                     # [2, 4, 3]
            R_end = self.R[node]                                                                          # [2, 3, 3]
            grasp_palm = (R_end.transpose(-1, -2)[:, None] @ (p[node][:, None] - o_end[:, 1:])[..., None])[..., 0]
            lo, hi = max(i - 1, 0), min(j + 1, len(chain))                                               # with the visible ends
            n, first, last = (torch.tensor([chain[v][q] for v in range(lo, hi)], device=self.device) for q in range(3))
            s = ((self.time[first] - self.time[key[0]]) / (self.time[key[1]] - self.time[key[0]]).clamp(min=1e-3)).clamp(0.0, 1.0)
            C, o = ev.carrier_R[first], ev.carrier_o[first]                                              # [V, 4, ...]
            way_room = p[node[0]] + s[:, None] * (p[node[1]] - p[node[0]])                                # [V, 3]
            grasp_t = grasp_palm[0] + s[:, None, None] * (grasp_palm[1] - grasp_palm[0])                  # [V, 3, 3]
            way_palm = (self.R[n][:, None] @ grasp_t[..., None])[..., 0] + o[:, 1:]                       # [V, 3, 3]
            way = torch.cat([way_room[:, None], way_palm], dim=1)                                         # [V, 4, 3]
            hidden = torch.from_numpy(blind[lo:hi]).to(self.device)
            way = torch.where(hidden[:, None, None], way, p[n][:, None])
            x, dt = last[:-1], self.time[first[1:]] - self.time[last[:-1]]
            cost = torch.stack([carrier_deviation(cfg, dt, ev.carrier_R[x], ev.carrier_o[x], self.R[n[:-1]], way[:-1, c], C[1:],
                                                  o[1:], self.R[n[1:]], way[1:, c], True)[:, c].sum() for c in range(Q)])
            barrier = self.obj.reach_barrier(n.repeat_interleave(Q), self.R[n].repeat_interleave(Q, 0), way.reshape(-1, 3))
            best = int((cost + barrier.view(-1, Q).mean(0)).argmin())
            p[n[hidden]] = way[hidden, best]
        return p

    def run(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return the known node rotations ``[M, 3, 3]`` and the room positions ``[M, 3]``."""
        ev, cfg = self.ev, self.cfg
        clock, seconds = [time.time()], {}

        def lap(name: str) -> None:
            torch.cuda.synchronize() if self.device.type == "cuda" else None
            clock.append(time.time())
            seconds[name] = round(clock[-1] - clock[-2], 2)

        nodes = np.flatnonzero(ev.conf > 0)
        if not len(nodes):
            raise RuntimeError("The object is not observed in any keyframe")
        n = torch.from_numpy(nodes).to(self.device)
        self.search_positions(nodes)
        lap("search")
        path = {node: j for (node, _, _), j in zip(ev.chain, self.decode())}
        p = ev.from_ray(torch.zeros(ev.num_nodes, 3, device=self.device))
        start = torch.stack([self.hyp[q]["p"][path[q]] for q in nodes.tolist()])
        _, p[n], _, iou0 = self.obj.refine(n, self.R[n], start, min(cfg.refine_steps, 25), lr_scale=0.5, prior=0.1, frozen=True)
        lap("refine")
        p = self.bridge(p)
        _, p = self.refine_jointly(self.R, p)
        _, iou1 = self.obj.evaluate(n, self.R[n], p[n])
        lap("joint")
        self.notes.update(seconds=seconds, num_nodes=ev.num_nodes, num_anchors=len(nodes), num_bridged=int(ev.num_nodes - len(nodes)),
                          node_iou_before_joint=float(iou0.mean()), node_iou_after_joint=float(iou1.mean()))
        return self.R.cpu().numpy().astype(np.float64), p.cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------------------------
# Interpolation and quality measures
# ---------------------------------------------------------------------------------------------

def interpolate_positions(frames: np.ndarray, p: np.ndarray, num_frames: int) -> np.ndarray:
    """Keyframe positions to every frame by a monotone cubic, constant between equal keyframes and beyond the ends."""
    if len(frames) == 1:
        return np.repeat(p, num_frames, axis=0)
    t = np.clip(np.arange(num_frames, dtype=np.float64), frames[0], frames[-1])
    return PchipInterpolator(frames, p, axis=0)(t)


def interpolate_poses(frames: np.ndarray, R: np.ndarray, p: np.ndarray, num_frames: int) -> Tuple[np.ndarray, np.ndarray]:
    """Keyframe poses to every frame: monotone cubic positions and cubic Hermite rotations on SO(3).

    Both interpolants are constant between equal keyframes, so resting segments stay exactly still. Frames outside the
    keyframe range hold the nearest pose.
    """
    pos = interpolate_positions(frames, p, num_frames)
    if len(frames) == 1:
        return np.repeat(R, num_frames, axis=0), pos
    t = np.clip(np.arange(num_frames, dtype=np.float64), frames[0], frames[-1])
    rot = Rotation.from_matrix(R)
    h = np.diff(frames).astype(np.float64)[:, None]
    step = (rot[:-1].inv() * rot[1:]).as_rotvec()
    rate = step / h
    # Body-frame angular velocity at the keyframes, limited like PCHIP slopes.
    omega = np.zeros((len(frames), 3))
    prod = rate[:-1] * rate[1:]
    omega[1:-1] = np.where(prod > 0, 2.0 * prod / np.where(prod > 0, rate[:-1] + rate[1:], 1.0), 0.0)
    i = np.clip(np.searchsorted(frames, t, side="right") - 1, 0, len(frames) - 2)
    s = ((t - frames[i]) / h[i, 0])[:, None]
    local = (s ** 3 - 2 * s ** 2 + s) * h[i] * omega[i] + (3 * s ** 2 - 2 * s ** 3) * step[i] + (s ** 3 - s ** 2) * h[i] * omega[i + 1]
    return (rot[i] * Rotation.from_rotvec(local)).as_matrix(), pos


def measure_keyframes(obs: ObjectObservations, calib: CameraCalibration, model: ObjectModel, R: np.ndarray, p_room: np.ndarray,
                      device: torch.device, chunk: int = 24) -> Tuple[np.ndarray, np.ndarray]:
    """Visible-region IoU and median absolute depth error ``[K]`` of the full mesh at working resolution."""
    size = obs.image_size
    verts = torch.from_numpy((model.verts - model.center).astype(np.float32)).to(device)
    faces = torch.from_numpy(model.faces).to(device)
    to = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
    K, R_cw, t_cw = to(obs.K_work)[None], to(calib.R_cw)[None], to(calib.t_cw)[None]
    iou, err = np.full(len(R), np.nan), np.full(len(R), np.nan)
    for s in range(0, len(R), chunk):
        i = slice(s, s + chunk)
        z = rasterize_depth(verts @ to(R[i]).transpose(1, 2) + to(p_room[i])[:, None], faces, K, R_cw, t_cw, size)
        M, occ = torch.from_numpy(obs.obj_mask[i]).to(device), torch.from_numpy(obs.human_occ_mask[i]).to(device)
        human, D = torch.from_numpy(obs.human_depth_m[i]).to(device), torch.from_numpy(obs.depth_m[i]).to(device)
        S = z > 0
        v = ~(occ | (S & ~M & (human > 0) & (human < z - 0.03)))
        both = S & M
        q = ((both & v).flatten(1).sum(1).float() / ((S | M) & v).flatten(1).sum(1).clamp(min=1)).cpu().numpy()
        for j in range(len(q)):
            if obs.mask_conf[s + j] > 0:
                iou[s + j] = q[j]
                if bool(both[j].any()):
                    err[s + j] = float((z[j] - D[j]).abs()[both[j]].median())
    return iou, err


def _fill(frames: np.ndarray, value: np.ndarray, num_frames: int) -> np.ndarray:
    ok = np.isfinite(value)
    return np.interp(np.arange(num_frames), frames[ok], value[ok]) if ok.any() else np.full(num_frames, np.nan)


# ---------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------

def recover_object_pose(mesh_path: Union[str, Path], mesh_scale: float, obs: ObjectObservations, calib: CameraCalibration,
                        motion: HumanMotion, device: torch.device, config: Optional[PoseOptConfig] = None,
                        fixed_rot: Optional[np.ndarray] = None) -> PoseTrajectory:
    """Recover the object pose at every capture frame.

    ``mesh_path`` and ``mesh_scale`` are the allow-listed mesh metadata, ``obs`` the Stage 2 keyframe evidence, ``calib``
    the Stage 1 camera and ``motion`` the Xsens SMPL-H body of the same take.

    ``fixed_rot [T, 3, 3]`` is a measured ``R_WO`` per capture frame. It is exported unchanged and only the translation is
    solved. Stage 2 has already applied the video offset, so keyframe ``f`` belongs to ``fixed_rot[f]``.
    """
    cfg = config or PoseOptConfig()
    start = time.time()
    torch.manual_seed(0)
    T, fixed = motion.num_frames, None
    if fixed_rot is not None:
        fixed = np.asarray(fixed_rot, dtype=np.float64)
        if fixed.ndim != 3 or fixed.shape[1:] != (3, 3) or len(fixed) < T:
            raise ValueError("fixed_rot has shape %s, expected (%d, 3, 3)" % (fixed.shape, T))
    model = load_object_model(mesh_path, mesh_scale, device, cfg, opaque=fixed is not None)
    obs_use, phases = (obs, {}) if fixed is None else rest_phases_from_rotation(obs, fixed, cfg)
    ev = _Evidence(obs_use, calib, motion, model, device, cfg)
    prepared = time.time() - start
    if fixed is None:
        solver = _Solver(ev, model, cfg)
    else:
        # A rest phase has one pose, so its rotation is the mean over its keyframes. All other nodes take theirs as it is.
        node_R = fixed[ev.frames[[ks[0] for ks in ev.members]]]
        spread = {}
        for q in np.flatnonzero([len(ks) > 1 for ks in ev.members]):
            node_R[q], spread[int(obs_use.rest_id[ev.members[q][0]])] = mean_rotation(fixed[ev.frames[ev.members[q]]])
        solver = _PositionSolver(ev, model, cfg, node_R)
        solver.notes.update(fixed_rot_mode=True, rest_rot_spread_deg=spread, **phases)
    node_R, node_p = solver.run()

    frames = ev.frames
    key_R, key_p = node_R[ev.of_key] if fixed is None else fixed[frames], node_p[ev.of_key]
    iou, err = measure_keyframes(obs_use, calib, model, key_R, key_p, device)
    if fixed is None:
        R, p_room = interpolate_poses(frames, key_R, key_p, T)
    else:
        R, p_room = fixed[:T], interpolate_positions(frames, key_p, T)
    trans = p_room - calib.world_offset[:T] - R @ model.center
    notes = solver.notes
    notes["seconds"].update(prepare=round(prepared, 2), total=round(time.time() - start, 2))
    held, rest = np.asarray(obs_use.kind) == KIND_HELD, np.asarray(obs_use.kind) == KIND_REST
    mean = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else None
    notes.update(
        keyframe_iou=np.round(iou, 4), keyframe_depth_err_m=np.round(err, 4), iou_mean=mean(iou), iou_held=mean(iou[held]),
        iou_rest=mean(iou[rest]), depth_err_median_m=float(np.nanmedian(err)) if np.isfinite(err).any() else None,
        mesh_center_obj=model.center.tolist(), mesh_faces_render=int(len(model.lite_faces)), mesh_faces_grid=int(len(model.grid_faces)))
    LOG.info("  stage 3: %d nodes, %d anchors, %s; IoU %.3f (held %s, rest %s); %.1fs", ev.num_nodes, notes["num_anchors"],
             "%d re-searched" % notes["num_rechecked"] if fixed is None else "%d bridged, rotation fixed (turns by up to %.1f deg "
             "within a rest phase)" % (notes["num_bridged"], max(spread.values(), default=0.0)), notes["iou_mean"] or 0.0,
             "-" if notes["iou_held"] is None else "%.3f" % notes["iou_held"],
             "-" if notes["iou_rest"] is None else "%.3f" % notes["iou_rest"], notes["seconds"]["total"])
    return PoseTrajectory(
        obj_rot=R.astype(np.float32), obj_trans=trans.astype(np.float32),
        obj_rot_6d=_to_6d(torch.from_numpy(R)).numpy().astype(np.float32),
        per_frame_iou=_fill(frames, iou, T).astype(np.float32), per_frame_depth_err_m=_fill(frames, err, T).astype(np.float32),
        keyframe_indices=frames.copy(), diagnostics=notes)
