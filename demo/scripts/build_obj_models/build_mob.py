"""Generate the wooden cloth mop, mounting profile and calibration report.

Design dimensions are in mm in the TB100 frame. Only the exported mesh and
offset vectors use metres. Run with Python 3.8+ and NumPy from any directory.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OBJ = "demo/profiles/meshes/mob.obj"
PROFILE = "demo/profiles/objects/mob.json"
REPORT = "demo/scripts/build_obj_models/mob_report.json"
NAME = "木柄拖把 (Cloth Mop)"
SEED = 20261223
TAU = 2.0 * np.pi

# Signed X landmarks. The sensor box is a clearance gauge only.
BUTT, WOOD_END = 570.0, -562.0
NECK, CINCH, TIP = -502.0, -554.0, -880.0
AXIS_Z, SHAFT_R = -22.5, 14.0
TAPE_START, TAPE_END, TAPE_R = -60.0, 192.0, 14.5
SENSOR = (26.0, 26.0, 14.0)
HEAD_WIDTH, HEAD_DEPTH = 310.0, 200.0
STRIPS = "mop_cloth_strips"


def check(condition, message):
    """Keep geometry assertions active even with python -O."""
    if not condition:
        raise AssertionError(message)


def unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    check(np.all(length > 1e-15), "Undefined frame or vertex normal")
    return v / length


@dataclass
class Solid:
    group: str
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    volume: float


def check_manifold(name, faces, count):
    # The directed link at every vertex must be one cycle. This also rejects
    # pinched vertices that a simple two-faces-per-edge test would miss.
    links = [{} for _ in range(count)]
    for a, b, c in faces.tolist():
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            check(j not in links[i], name + ": repeated directed edge")
            links[i][j] = k
    for link in links:
        check(link, name + ": unused vertex")
        start = next(iter(link))
        current = start
        while current in link:
            current = link.pop(current)
        check(current == start and not link, name + ": open or split vertex fan")


def make_solid(group, name, vertices_mm, faces):
    # Validate after quantizing the actual output coordinates. Use a local
    # reference point and double precision for small volumes far from zero.
    vertices = (np.asarray(vertices_mm) * 0.001).astype(np.float32)
    check(vertices.dtype == np.float32 and np.isfinite(vertices).all(), name + ": bad vertex")
    check(faces.min() >= 0 and faces.max() < len(vertices), name + ": index out of range")
    check(faces.shape[1] == 3 and np.all(faces != np.roll(faces, 1, axis=1)),
          name + ": repeated triangle index")
    check_manifold(name, faces, len(vertices))
    p = vertices.astype(np.float64)
    p -= p.mean(axis=0)

    def measure(triangles):
        a, b, c = p[triangles].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        return cross, float(np.sum(a * cross) / 6.0)

    area_vectors, volume = measure(faces)
    if volume < 0.0:
        faces = faces[:, [0, 2, 1]]
        area_vectors, volume = measure(faces)
    check(np.isfinite(volume) and volume > 0.0, name + ": non-positive signed volume")
    check(np.all(np.linalg.norm(area_vectors, axis=1) * 0.5 > 1e-12),
          name + ": degenerate face")
    normals = np.zeros_like(p)
    for corner in faces.T:
        np.add.at(normals, corner, area_vectors)
    return Solid(group, name, vertices, faces, unit(normals), volume)


def loft(group, name, rings, *, periodic=False, caps=None):
    """Join cross sections without duplicate seam vertices or collapsed rings."""
    rows, sides, _ = rings.shape
    grid = np.arange(rows * sides).reshape(rows, sides)
    a = grid if periodic else grid[:-1]
    b = np.roll(grid, -1, axis=0) if periodic else grid[1:]
    c, d = np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)
    faces = [np.stack((a, d, c), axis=-1).reshape(-1, 3),
             np.stack((a, c, b), axis=-1).reshape(-1, 3)]
    points = rings.reshape(-1, 3)
    if not periodic:
        if caps is None:
            caps = rings[[0, -1]].mean(axis=1)
        first, last = grid[0], grid[-1]
        faces.extend([
            np.column_stack((np.full(sides, len(points)), np.roll(first, -1), first)),
            np.column_stack((np.full(sides, len(points) + 1), last, np.roll(last, -1))),
        ])
        points = np.vstack((points, caps))
    return make_solid(group, name, points, np.vstack(faces))


def revolved(profile, sides, lobes=0):
    """Elliptical sections (x, ry, rz[, fractional pleat depth]) about the pole."""
    profile = np.asarray(profile, dtype=float)
    x, ry, rz = profile[:, :3].T[:, :, None]
    theta = TAU * np.arange(sides) / sides
    scale = 1.0
    if lobes:
        phase = lobes * theta + 0.012 * (x - CINCH) + 0.36 * np.sin(3 * theta)
        folded = np.cos(phase) + 0.23 * np.sin(5 * theta + 0.7)
        scale = 1.0 + profile[:, 3:4] * folded
    y = ry * np.cos(theta) * scale
    z = AXIS_Z + rz * np.sin(theta) * scale
    return np.stack((np.broadcast_to(x, y.shape), y, z), axis=-1)


def handle():
    r = SHAFT_R
    profile = [(WOOD_END, r - 0.4), (WOOD_END + 4, r + 0.2), (NECK, r + 0.2)]
    # Mirror the eased 4 mm tape shoulders. Sample x = 0 and theta = pi/2
    # explicitly so a vertex witnesses the closest point on the TB100.
    ramp = [(0, r), (1, r + 0.08), (3, TAPE_R - 0.08), (4, TAPE_R)]
    profile.extend((TAPE_START + dx, radius) for dx, radius in ramp)
    profile.append((0, TAPE_R))
    profile.extend((TAPE_END - dx, radius) for dx, radius in reversed(ramp))
    profile.extend([(BUTT - 24, r - 0.4), (BUTT - 6, r - 0.4),
                    (BUTT - 3, r - 0.95), (BUTT - 1.1, r - 3.0),
                    (BUTT - 0.25, r - 7.8)])
    rings = revolved([(x, radius, radius) for x, radius in profile], 24)
    return loft("wooden_handle", "wooden_handle", rings,
                caps=[(WOOD_END, 0, AXIS_Z), (BUTT, 0, AXIS_Z)])


def cushion():
    # Roll the rear lip back into an annular bore around the wood.
    rings = revolved([
        (NECK - 2, SHAFT_R, SHAFT_R, 0),
        (NECK, 22, 20, 0.025),
        (NECK - 5, 34, 29, 0.045),
        (NECK - 15, 40, 35, 0.065),
        (CINCH + 27, 41.5, 36.5, 0.058),
        (CINCH + 17, 39, 34, 0.063),
        (CINCH + 10, 34, 30, 0.030),
        (CINCH + 6, 28, 25, 0.015),
        (CINCH + 7, SHAFT_R, SHAFT_R, 0),
    ], 56, lobes=14)
    return loft("rear_cloth_cushion", "rear_cloth_cushion", rings, periodic=True)


def binding():
    # Four individual, slightly flattened wire turns. Leave their seams
    # independent so the normals on adjacent ribs do not blend together.
    pitch = 22.0 / 4
    phi = TAU * np.arange(8) / 8
    for i in range(4):
        center = CINCH + (i - 1.5) * pitch
        offset = 2.35 * np.sin(phi)
        rings = revolved(np.column_stack((
            center + (pitch / 2 - 0.01) * np.cos(phi), 35.65 + offset, 31.65 + offset,
        )), 24)
        yield loft("wire_binding_collar", "wire_turn_%02d" % (i + 1), rings, periodic=True)


def core():
    # Broad flutes fade into the wire and wind gently toward the front dome.
    rings = revolved([
        (CINCH + 2, 31, 27, 0.010),
        (CINCH - 11, 34, 30, 0.021),
        (-582, 57, 42, 0.058),
        (-611, 81, 55, 0.081),
        (-648, 99, 65, 0.089),
        (-680, 105, 68, 0.088),
        (-717, 101, 64, 0.095),
        (-747, 87, 56, 0.110),
        (-769, 64, 42, 0.121),
        (-780, 39, 26, 0.116),
        (-784, 17, 12, 0.084),
    ], 48, lobes=12)
    return loft("mop_inner_core", "mop_inner_core", rings,
                caps=[(CINCH + 2, 0, AXIS_Z), (-785, 0, AXIS_Z)])


# Flat faces with four bevels. Each station is a full section, even at a tip.
SECTION = np.array([
    [-0.80, -1], [0.80, -1], [1, -0.47], [1, 0.47],
    [0.80, 1], [-0.80, 1], [-1, 0.47], [-1, -0.47],
])


def ribbon(name, path, angle, width, thickness, twist, tip_x=None):
    """Bishop transport along the spine, then apply the intended fabric roll."""
    segments = unit(np.diff(path, axis=0))
    tangent = unit(np.vstack((segments[0], segments[:-1] + segments[1:], segments[-1])))
    across = np.empty_like(path)
    seed = np.array([0.0, -np.sin(angle), np.cos(angle)])
    across[0] = unit(seed - tangent[0] * np.dot(seed, tangent[0]))
    for i in range(1, len(path)):
        a, b = tangent[i - 1], tangent[i]
        check(np.dot(a, b) > 0.0, name + ": sharp reversal")
        # Minimal rotation taking a to b, specialized to a vector normal to a.
        w = across[i - 1]
        across[i] = unit(w - (a + b) * (np.dot(w, b) / (1.0 + np.dot(a, b))))
    across = (np.cos(twist)[:, None] * across
              + np.sin(twist)[:, None] * np.cross(tangent, across))
    normal = np.cross(tangent, across)
    check(np.all(np.sum(across[:-1] * across[1:], axis=1) > 0), name + ": frame flip")

    half_w = 0.5 * width[:, None] * across
    half_h = 0.5 * thickness[:, None] * normal
    rings = (path[:, None, :] + SECTION[None, :, 0:1] * half_w[:, None, :]
             + SECTION[None, :, 1:2] * half_h[:, None, :])
    # A separating plane between each pair of sections prevents a folded
    # inside rail on the tight U-bends. Compare all eight corners on each side.
    rear = np.sum(rings[:-1] * segments[:, None, :], axis=2)
    front = np.sum(rings[1:] * segments[:, None, :], axis=2)
    check(np.all(rear.max(axis=1) < front.min(axis=1)), name + ": pinched sweep")
    caps = path[[0, -1]].copy()
    if tip_x is not None:
        caps[-1] += segments[-1] * ((tip_x - path[-1, 0]) / segments[-1, 0])
    return loft(STRIPS, name, rings, caps=caps)


def polar_path(x, radii, angle):
    return np.column_stack((x, radii[:, 0] * np.cos(angle),
                            AXIS_Z + radii[:, 1] * np.sin(angle)))


def skirts(rng):
    # Each pair describes the Y/Z radii of a tier's spines, not the outer
    # surface. Leave room at the silhouette for half-thickness and roll.
    ry, rz = HEAD_WIDTH / 2 - 4.5, HEAD_DEPTH / 2 - 4.5
    stations = [CINCH, CINCH - 12, -586, -617, -651, -688, -725, -759]
    tiers = [
        ("outer", 22, 0.0, TIP, -830, (0.70, 0.96), [
            (27, 24), (34, 30), (67, 47), (108, 71),
            (0.92 * ry, 0.93 * rz), (ry, rz), (0.98 * ry, 0.98 * rz), (136, 86),
        ]),
        ("middle", 14, 0.46, -878, -840, (0.46, 0.70), [
            (22, 19), (28, 24), (56, 40), (90, 60),
            (115, 74), (126, 80), (123, 77), (108, 69),
        ]),
        ("inner", 10, 0.24, -865, -810, (0.06, 0.31), [
            (16, 15), (20, 18), (41, 27), (64, 42),
            (76, 50), (80, 51), (75, 46), (65, 40),
        ]),
    ]
    for tier, count, shift, longest, shortest, spread, profile in tiers:
        for i in range(count):
            angle = TAU * (i + shift + rng.uniform(-0.12, 0.12)) / count
            phase, roll = rng.uniform(0, TAU, size=2)
            tip = longest if i == 0 else rng.uniform(longest, shortest)
            # Split the last few mm more finely to round off the sewn edge.
            tail = np.array([0.54 * stations[-1] + 0.46 * tip, tip + 18, tip + 6, tip + 1.7])
            x = np.r_[stations, tail]
            u = (tail - stations[-1]) / (tip - stations[-1])
            blend = (u * (1.72 - 0.72 * u))[:, None]
            extent = rng.uniform(*spread) * np.array([ry, rz])
            if tier == "inner":
                # Alternate long and short radial reaches across the end view.
                extent = np.array([ry, rz]) * (0.10 + 0.17 * (i % 2) + rng.uniform(-0.04, 0.04))
            radii = np.vstack((profile, (1 - blend) * profile[-1] + blend * extent))
            t = (CINCH - x) / (CINCH - tip)
            wave = np.sin(TAU * 1.55 * t + phase)
            swing = 0.075 * wave * np.sin(np.pi * t) + rng.uniform(-0.23, 0.23) * t**2
            radii *= (1 + (0.012 + 0.045 * t**2) * np.sin(TAU * 2.1 * t + roll))[:, None]
            path = polar_path(x, radii, angle + swing)
            twist = (0.36 * np.sin(TAU * 1.16 * t + roll)
                     + rng.uniform(-0.62, 0.62) * t + 0.18 * wave)
            taper = np.array([0.32, 0.52, 0.81, 0.97, 1, 1, 1, 1, 1, 0.99, 0.81, 0.39])
            width = rng.uniform(16.6, 19.5) * taper * (1 + 0.025 * wave)
            thickness = rng.uniform(4.6, 5.4) * np.sqrt(taper)
            yield ribbon("%s_%02d" % (tier, i + 1), path, angle, width, thickness, twist, tip)


def shoulders(rng):
    # The axial folds back the billows in both side views. Only the diagonal
    # folds turn toward the butt, once clear of the projected wire silhouette.
    tucked = np.array([-568, -572, -574, -573, -577, -586, -600, -616, -638, -658])
    folded = np.array([-568, -572, -574, -574, -572, -559, -564, -580, -608, -655])
    reach = np.array([28, 40, 52, 65, 79, 91, 101, 106, 109, 78])
    t = np.linspace(0.0, 1.0, len(reach))
    arc = np.sin(np.pi * t)
    taper = np.array([0.4, 0.72, 0.94, 1, 1, 1, 1, 0.98, 0.85, 0.53])
    for i in range(8):
        diagonal = i % 2
        angle = TAU * i / 8 + rng.uniform(-0.03, 0.03)
        r = reach + rng.uniform(-3, 3) * arc
        x = (folded if diagonal else tucked) + rng.uniform(-1, 2) * arc**2
        rz = r * (0.88 if diagonal else 0.77)
        path = polar_path(x, np.column_stack((r, rz)), angle + rng.uniform(-0.10, 0.10) * t)
        twist = 0.25 * np.sin(TAU * t + rng.uniform(0, TAU))
        part = ribbon("shoulder_%02d" % (i + 1), path, angle, rng.uniform(16, 20) * taper,
                      rng.uniform(4.5, 5.5) * np.sqrt(taper), twist)
        # Test entire triangles, including the bevels, against the collar's
        # bounding rectangles as seen along +Y and +Z.
        tri = part.vertices[part.faces].astype(float) * 1000
        over = tri[tri[:, :, 0].max(axis=1) >= CINCH - 11]
        for axis, center, radius in ((1, 0, 38), (2, AXIS_Z, 34)):
            coord = over[:, :, axis] - center
            check(np.all((coord.min(axis=1) > radius) | (coord.max(axis=1) < -radius)),
                  part.name + ": obscures the binding")
        yield part


def bounds(vertices):
    return np.array([vertices.min(axis=0), vertices.max(axis=0)], dtype=float)


def centers(vertices):
    return {
        "bbox_center_m": bounds(vertices).mean(axis=0).round(9).tolist(),
        "vertex_centroid_m": vertices.mean(axis=0, dtype=np.float64).round(9).tolist(),
    }


def inspect_mesh(parts):
    vertices = np.vstack([part.vertices for part in parts])
    box = bounds(vertices)
    extents = 1000 * (box[1] - box[0])
    count = sum(len(part.faces) for part in parts)
    check(5000 < count < 16000, "Triangle count outside budget")
    check(-0.90 <= box[0, 0] <= -0.86 and 0.565 <= box[1, 0] <= 0.575,
          "Incorrect sensor-to-end distances")
    check(1440 <= extents[0] <= 1460 and 295 <= extents[1] <= 325
          and 185 <= extents[2] <= 215, "Incorrect dimensions (mm): %s" % extents)

    near = (np.abs(vertices[:, 0]) <= 0.020) & (np.abs(vertices[:, 1]) <= 0.020)
    check(near.any() and np.all(vertices[near, 2] <= -0.0075), "TB100 clearance violation")
    # Also cover triangles crossing X = +/-30 mm even if all their vertices
    # lie outside the test window. A linear face cannot exceed its highest vertex.
    handle_mesh = next(p for p in parts if p.group == "wooden_handle")
    triangles = handle_mesh.vertices[handle_mesh.faces]
    x = triangles[:, :, 0]
    overlap = (x.min(axis=1) <= 0.030) & (x.max(axis=1) >= -0.030)
    top = float(triangles[overlap, :, 2].max())
    check(top <= -0.008 and np.isclose(vertices[near, 2].max(), top),
          "Sleeve exceeds the calibrated height")
    clearance = round(-SENSOR[2] / 2 - 1000 * top, 6)
    check(abs(clearance - 1.0) < 1e-5, "Unexpected gap below the TB100")

    cloth = np.vstack([p.vertices for p in parts
                       if p.group in ("rear_cloth_cushion", "mop_inner_core", STRIPS)])
    offsets = {
        "geometric_center_offset_m": centers(vertices),
        "mop_head_center_offset_m": centers(cloth),
        "wire_collar_center_offset_m": [CINCH / 1000, 0.0, AXIS_Z / 1000],
        "handle_butt_offset_m": [BUTT / 1000, 0.0, AXIS_Z / 1000],
        "shaft_centerline_yz_m": [0.0, AXIS_Z / 1000],
    }
    stats = {
        "total_vertices": len(vertices),
        "total_faces": count,
        "closed_solids": len(parts),
        "bounds_m": box.round(9).tolist(),
        "extents_mm": extents.round(4).tolist(),
        "total_volume_m3": sum(p.volume for p in parts),
        "volume_convention": "Sum of positive shell volumes. Embedded roots and overlaps count in each solid.",
        "tb100_min_clearance_mm": clearance,
        "output_paths": {"obj": OBJ, "profile": PROFILE, "report": REPORT},
    }
    return offsets, stats


def calibration_proof():
    """Keep measured pixel spans separate from rounded CAD landmarks."""
    def scale(mm, px):
        return {"mm": mm, "px": px, "mm_per_px": round(mm / px, 7)}

    def span(px, mm_per_px):
        return {"px": px, "mm": round(px * mm_per_px, 4)}

    orbit, photo = 0.494, 0.905
    binding_scale = 554.3 / 947.7
    return {
        "standards_mm": {
            "ZAKKALAND": {"graduations": 150.0, "overall_plastic": 160.0},
            "TB100_housing_xyz": SENSOR,
        },
        "method": (
            "Scale = reference mm / image px. The floor ruler and elevated lid bracket "
            "the shaft plane. Multiply axial pixel spans by the estimated shaft-plane scale."
        ),
        "tb100_closeup.jpg": {
            "resolution_px": [921, 1228],
            "lid_edge": scale(26.0, 128),
            "shaft_depth_behind_lid_mm": 22,
            "perspective_factor": 1.055,
            "corrected_shaft_diameter": span(124, 26 / 128 * 1.055),
            "axis_check": "Gold +X toward the white JST and butt, +Y right, +Z out through lid.",
        },
        "orbit_01_f0082_t1.4s.jpg": {
            "resolution_px": [1080, 1920],
            "ruler_overall": scale(160.0, 317),
            "ruler_graduations": scale(150.0, 297),
            "lid_edge": scale(26.0, 54),
            "shaft_plane_mm_per_px": orbit,
            "tb100_xy_px": [497, 236],
            "butt_xy_px": [510, 1397],
            "tb100_to_butt": span(1161.1, orbit),
            "shaft_diameter": span(57, orbit),
            "estimated_tape_x_mm": [-60, 192],
        },
        "photo_IMG_20261223_000540.jpg": {
            "resolution_px": [1200, 1600],
            "ruler_overall": scale(160.0, 175),
            "lid_edge": scale(26.0, 29),
            "shaft_plane_mm_per_px": photo,
            "tb100_xy_px": [572, 840.5],
            "butt_xy_px": [546, 1468],
            "tb100_to_butt": span(628.0, photo),
            "shaft_diameter": span(30.5, photo),
            "tb100_to_cloth_entry": span(554.5, photo),
            "tb100_to_cushion_center": span(582.5, photo),
            "tb100_to_binding_center": span(612.5, photo),
            "crop": "Cloth tips outside frame. Use orbit_05 for the complete head.",
        },
        "orbit_05_f0270_t4.5s.jpg": {
            "resolution_px": [1080, 1920],
            "tb100_xy_px": [455, 1667],
            "binding_xy_px": [419, 720],
            "transferred_binding_scale": scale(554.3, 947.7),
            "shaft_check": span(48, binding_scale),
            "tip_x_range_mm": [-885, -875],
            "floor_spread_y_mm": [340, 370],
        },
        "selection": (
            "The two butt estimates support +570 mm and shaft widths support a 28 mm pole. "
            "Use -502 mm for entry and -554 mm for the band. The tracking envelope is "
            "a rounded 3D fan with less lateral spread than the flattened floor pose. "
            "orbit_08_f0392_t6.5s.jpg and photo_IMG_20261223_000509.jpg show the folded neck."
        ),
    }


def mounting_profile(offsets):
    head = offsets["mop_head_center_offset_m"]["bbox_center_m"]
    return {
        "profile_id": "mob",
        "name": NAME,
        "R_sensor_from_obj": np.eye(3).tolist(),
        "euler_deg": [0.0, 0.0, 0.0],
        "r_O_to_S": [0.0, 0.0, 0.0],
        "lever_arm_sensor_m": [0.0, 0.0, 0.0],
        "mesh_path": OBJ,
        "mesh_scale": 1.0,
        "dock_position": None,
        "default_touch_offset_obj_m": [0.0, 0.0, 0.0],
        "notes": (
            "Mesh in metres in {S}, origin at the centre of the 26 x 26 x 14 mm TB100. "
            "+X follows the gold arrow to the JST and free butt, +Y right in the lid view "
            "with the mop head up, +Z outward through the lid. ZAKKALAND 150 mm scale "
            "(297 px), 160 mm body (317 px) and 26 mm lid (54 px) bracket the shaft "
            "scale of 0.494 mm/px. The full view gives 0.905 mm/px. "
            f"Wood diameter {2 * SHAFT_R:g} mm, exposed length {BUTT - NECK:g} mm, "
            f"shaft at Y=0, Z={AXIS_Z:g} mm. The taped sleeve clears the housing by 1 mm. "
            f"Butt offset {offsets['handle_butt_offset_m']} m, cloth entry X={NECK:g} mm, "
            f"wire centre X={CINCH:g} mm, longest tip X={TIP:g} mm. "
            f"Cloth head bounding-box centre {head} m in the tracking pose, "
            f"nominal fan {HEAD_WIDTH:g} x {HEAD_DEPTH:g} mm. Overall length {BUTT - TIP:g} mm."
        ),
    }


def metrology_report(parts, offsets, stats):
    return {
        "object_id": "mob",
        "display_name": NAME,
        "units": "m",
        "seed": SEED,
        "scale_calibration_proof": calibration_proof(),
        "measured_dimensions_mm": {
            "total_length": BUTT - TIP,
            "handle_exposed_length": BUTT - NECK,
            "handle_total_length": BUTT - WOOD_END,
            "handle_diameter": 2 * SHAFT_R,
            "tb100_to_butt": BUTT,
            "tb100_to_collar": -NECK,
            "tb100_to_cushion_center": 527.2,
            "tb100_to_wire_binding": -CINCH,
            "binding_axial_length": 22.0,
            "binding_diameters_yz": [76.0, 68.0],
            "mop_head_length": NECK - TIP,
            "mop_head_width": HEAD_WIDTH,
            "mop_head_thickness": HEAD_DEPTH,
            "skirt_beyond_wire": CINCH - TIP,
            "shaft_z_offset": AXIS_Z,
            "tape_x_range": [TAPE_START, TAPE_END],
            "tape_radius": TAPE_R,
            "tb100_clearance": stats["tb100_min_clearance_mm"],
        },
        "coordinate_frame": {
            "origin": "Physical centre of the TB100 housing. OBJ frame equals {S}.",
            "+X": "Down the pole, away from the cloth head, toward the free butt and JST.",
            "+Y": "Right viewed from +Z with the cloth head at the top.",
            "+Z": "+X cross +Y, radially outward through the aluminium lid.",
            "tb100_bounds_m": (np.array([[-1], [1]]) * np.array(SENSOR) / 2000).tolist(),
        },
        "key_offsets_m": offsets,
        "head_center_basis": "Cushion, core and all cloth strips including the shoulder folds.",
        "components": [
            {
                "name": p.name, "group": p.group,
                "vertices": len(p.vertices), "faces": len(p.faces),
                "bounds_m": bounds(p.vertices).round(9).tolist(),
                "signed_volume_m3": p.volume,
            } for p in parts
        ],
        "mesh_stats": stats,
    }


def vertex_colors(part):
    """Use the single-file OBJ sRGB extension. No external material references."""
    x, y, z = part.vertices.astype(float).T * 1000
    angle = np.arctan2(z - AXIS_Z, y)
    if part.group == "wooden_handle":
        grain = 0.92 + 0.055 * np.sin(7 * angle + 0.009 * x) + 0.04 * np.cos(11 * angle)
        wood = grain[:, None] * [0.67, 0.53, 0.36]
        tape = grain[:, None] * [0.89, 0.63, 0.20]
        return np.where(((x > TAPE_START + 0.5) & (x < TAPE_END - 0.5))[:, None], tape, wood)
    if part.group == "wire_binding_collar":
        return (0.95 + 0.11 * np.sin(5 * angle))[:, None] * [0.19, 0.17, 0.16]
    shade = 0.54 + 0.04 * np.cos(5 * angle + 0.023 * x)
    if part.group == STRIPS:
        # Paired dark selvages on the narrow edges of the eight-point section.
        shade[:-2].reshape(-1, 8)[:, [2, 3, 6, 7]] *= 0.57
    elif part.group == "mop_inner_core":
        shade *= 0.66
    return shade[:, None] * [1.0, 0.99, 1.02]


def obj_text(parts):
    lines = ["# mob | metres | TB100 {S} | v x y z r g b (sRGB)", "o mob"]
    for part in parts:
        for (x, y, z), (r, g, b) in zip(part.vertices, vertex_colors(part)):
            lines.append(f"v {x:.9g} {y:.9g} {z:.9g} {r:.5f} {g:.5f} {b:.5f}")
    for part in parts:
        lines.extend(f"vn {x:.9f} {y:.9f} {z:.9f}" for x, y, z in part.normals)
    group, first = None, 1
    for part in parts:
        if part.group != group:
            group = part.group
            lines.append("g " + group)
        lines.append("# " + part.name)
        lines.extend(f"f {a}//{a} {b}//{b} {c}//{c}" for a, b, c in part.faces + first)
        first += len(part.vertices)
    return "\n".join(lines) + "\n"


def main():
    rng = np.random.default_rng(SEED)
    parts = [handle(), cushion(), *binding(), core(), *skirts(rng), *shoulders(rng)]
    offsets, stats = inspect_mesh(parts)
    profile = mounting_profile(offsets)
    report = metrology_report(parts, offsets, stats)

    # Finish every geometry check and both strict JSON encodings before writing.
    outputs = {OBJ: obj_text(parts)}
    for path, data in ((PROFILE, profile), (REPORT, report)):
        outputs[path] = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    for path, content in outputs.items():
        target = ROOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        print(path)
    print(f"{stats['total_vertices']} vertices, {stats['total_faces']} triangles, "
          f"{stats['closed_solids']} solids, XYZ {stats['extents_mm']} mm, "
          f"TB100 clearance {stats['tb100_min_clearance_mm']:.3f} mm")


if __name__ == "__main__":
    main()
