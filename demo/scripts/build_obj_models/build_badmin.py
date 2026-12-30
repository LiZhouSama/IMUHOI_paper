"""Build the measured Voltric Z-Force II in the TB100 housing frame.

Design dimensions are in mm. Quantize each shell to float32 metres before
checking it, then use those same positions for clipping, QA and OBJ output.
The shells overlap at joints and string crossings. They are never welded.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[3]
OBJ_PATH = ROOT / "demo/profiles/meshes/badmin.obj"
PROFILE_PATH = ROOT / "demo/profiles/objects/badmin.json"
REPORT_PATH = ROOT / "demo/scripts/build_obj_models/badmin_report.json"

GRID = 25.0
TB_HALF = np.array([13.0, 13.0, 7.0])
MID_Z = -float(TB_HALF[2])
TIP_GAP = 1.5
HEAD_LENGTH, HEAD_WIDTH = 250.0, 194.0
RIM_TIP, RIM_SIDE, RIM_THROAT = 10.0, 10.5, 11.5
RIM_DEPTH, THROAT_DEPTH = 10.6, 11.2
NECK_LENGTH = 22.5
THROAT_TO_CONE = 223.0
SHAFT_DIAMETERS = (6.6, 7.0)
CONE_LENGTH, GRIP_LENGTH, BUTT_LENGTH = 40.0, 147.0, 15.0
GRIP_SIZE = np.array([24.8, 23.8])
BUTT_SIZE = np.array([29.5, 28.5])
WRAP_START_ON_CONE = 15.0
WRAP_TURNS, WRAP_RELIEF = 11.5, 0.45

# Axial datums, all relative to the housing centre.
TIP = -float(TB_HALF[0]) - TIP_GAP - RIM_TIP
WIDEST = TIP + 0.44 * HEAD_LENGTH
THROAT = TIP + HEAD_LENGTH
SHAFT = THROAT + NECK_LENGTH
CONE = THROAT + THROAT_TO_CONE
GRIP = CONE + CONE_LENGTH
FLARE = GRIP + GRIP_LENGTH
END = FLARE + BUTT_LENGTH

MAIN_PITCH = 7.7
MAINS = (np.arange(22) - 10.5) * MAIN_PITCH
# Twenty intervals between the two specified outside crosses give 10.4 mm.
CROSSES = np.linspace(-4.0, 204.0, 21)
STRING_WIDTH, STRING_DEPTH = 1.1, 1.0
STRING_Z = MID_Z - STRING_DEPTH / 2
EMBED = 2.5


def require(condition, message):
    """Keep export guards active even under python -O."""
    if not condition:
        raise ValueError(message)


def ensure_outward_closed_mesh(vertices, faces):
    """Check one connected shell in metres without implicit repairs or welding."""
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    require(vertices.ndim == 2 and vertices.shape[1] == 3 and
            np.isfinite(vertices).all(), "Invalid positions")
    require(faces.ndim == 2 and faces.shape[1] == 3 and
            0 <= faces.min() and faces.max() < len(vertices), "Invalid triangles")
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    require(mesh.is_watertight and mesh.is_winding_consistent, "Open or miswound loft")
    require(np.all(mesh.area_faces > 1e-12), "Degenerate triangle")
    if mesh.volume < 0:
        mesh.invert()
    require(np.isfinite(mesh.volume) and mesh.volume > 0, "Invalid shell volume")
    return mesh


def loft(rings, periodic=False):
    """Stitch successive sections without a duplicated seam or split cap edges."""
    rings = np.asarray(rings, dtype=np.float64)
    rows, sides, _ = rings.shape
    indices = np.arange(rows * sides).reshape(rows, sides)
    a = indices if periodic else indices[:-1]
    d = np.roll(indices, -1, axis=0) if periodic else indices[1:]
    b = np.roll(a, -1, axis=1)
    c = np.roll(d, -1, axis=1)
    faces = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
    vertices = rings.reshape(-1, 3)
    if not periodic:
        # Only the two terminal sections need to be planar and star-shaped.
        caps = []
        for row, edge in ((0, indices[0][::-1]), (-1, indices[-1])):
            center = np.full(sides, len(vertices))
            caps.append(np.column_stack((center, edge, np.roll(edge, -1))))
            vertices = np.vstack((vertices, rings[row].mean(axis=0)))
        faces = np.vstack([faces] + caps)
    return ensure_outward_closed_mesh(vertices / 1000.0, faces)


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bezier_arc(points, steps, width, depth):
    """Return outer rail, outward unit normal, wall width and Z depth."""
    p = np.asarray(points, dtype=float)
    t = np.linspace(0, 1, steps + 1)[:, None]
    s = 1 - t
    xy = s**3 * p[0] + 3 * s**2 * t * p[1] + 3 * s * t**2 * p[2] + t**3 * p[3]
    u, v, w = np.diff(p, axis=0)
    tangent = s**2 * u + 2 * s * t * v + t**2 * w
    normal = tangent[:, ::-1] * [-1, 1]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    change = [width[1] - width[0], depth[1] - depth[0]]
    wh = np.array([width[0], depth[0]]) + smooth(t) * change
    return np.column_stack((xy, normal, wh))


def build_frame():
    half = HEAD_WIDTH / 2
    # A flatter crown, matched curvature at the cheek and a longer lower arc.
    reach = 0.575 * (WIDEST - TIP)
    crown = bezier_arc(
        [(TIP, 0), (TIP, 0.60 * half), (WIDEST - reach, half), (WIDEST, half)],
        32, (RIM_TIP, RIM_SIDE), (RIM_DEPTH, RIM_DEPTH))
    lower = bezier_arc(
        [(WIDEST, half), (WIDEST + reach * math.sqrt(1.25), half),
         (THROAT, 0.50 * half), (THROAT, 0)],
        40, (RIM_SIDE, RIM_THROAT), (RIM_DEPTH, THROAT_DEPTH))
    right = np.vstack((crown, lower[1:]))
    rail = np.vstack((right, right[-2:0:-1] * [1, -1, 1, -1, 1, 1]))
    outer, normal = rail[:, :2], rail[:, 2:4]
    radius, height = rail[:, 4:5] / 2, rail[:, 5:6] / 2
    centers = outer - radius * normal

    # The straight portions at +/-1 span the full string depth. Thus the
    # two polygon rails below are the actual walls throughout each string.
    section = np.array([
        [1, 0], [1, .30], [.87, .74], [.50, .96], [0, 1],
        [-.50, .96], [-.87, .74], [-1, .30], [-1, 0], [-1, -.30],
        [-.87, -.74], [-.50, -.96], [0, -1], [.50, -.96], [.87, -.74], [1, -.30],
    ])
    require(0.30 * height.min() > STRING_DEPTH, "Strings exceed straight rim wall")
    xy = centers[:, None, :] + (radius * normal)[:, None, :] * section[None, :, :1]
    z = MID_Z + height * section[:, 1]
    frame = loft(np.dstack((xy, z)), periodic=True)
    panels = frame.vertices.reshape(len(rail), len(section), 3) * 1000
    inner = panels[:, 8, :2]
    outer = panels[:, 0, :2]

    # Each strip of 16 quads is behind its own inner-wall supporting line.
    # The whole sensor footprint must lie strictly in front of EVERY line.
    # These inequalities separate even triangles whose vertices miss the box.
    edge = np.roll(inner, -1, axis=0) - inner
    inward = edge[:, ::-1] * [1, -1]
    inward /= np.linalg.norm(inward, axis=1, keepdims=True)
    for ring in (panels, np.roll(panels, -1, axis=0)):
        dist = ((ring[:, :, :2] - inner[:, None, :]) * inward[:, None, :]).sum(axis=2)
        require(dist.max() < 1e-8, "Rim panel folds into opening")
    gaps = -(inner * inward).sum(axis=1) - np.abs(inward) @ TB_HALF[:2]
    require(gaps.min() > 0, "Rim intersects TB100 footprint")
    require(not (np.abs(panels) <= TB_HALF).all(axis=2).any(), "Rim vertex in TB100")
    return frame, inner, outer, float(gaps.min())


def chord(rail, axis, level):
    """Exact interval along X or Y through a closed, piecewise-linear rail."""
    other = 1 - axis
    nxt = np.roll(rail, -1, axis=0)
    # Half-open intervals count a shared vertex only once.
    hit = (rail[:, other] > level) != (nxt[:, other] > level)
    p, q = rail[hit], nxt[hit]
    require(len(p) == 2, f"Expected two rim intersections at {level} mm")
    t = (level - p[:, other]) / (q[:, other] - p[:, other])
    return np.sort(p[:, axis] + t * (q[:, axis] - p[:, axis]))


def build_strings(inner, outer):
    # Pointed top and bottom avoid coincident flat faces at crossings and
    # give the housing line contact at exactly -7 mm. Both layers share Z.
    lateral = np.array([1, 0, -1, -1, 0, 1]) * (STRING_WIDTH / 2)
    z = STRING_Z + np.array([.46, 1, .46, -.46, -1, -.46]) * (STRING_DEPTH / 2)
    parts = {}
    min_seat, min_cover = math.inf, math.inf
    for axis, label, levels in ((0, "main", MAINS), (1, "cross", CROSSES)):
        for i, level in enumerate(levels, 1):
            lo, hi = chord(inner, axis, level)
            if hi - lo < 20.0:
                continue
            ends = np.array([lo - EMBED, hi + EMBED])
            rings = np.empty((2, len(z), 3))
            rings[:, :, axis] = ends[:, None]
            rings[:, :, 1 - axis] = level + lateral
            rings[:, :, 2] = z
            rod = loft(rings)
            require(rod.vertices[:, 2].max() <= MID_Z / 1000, "String enters TB100")
            parts[f"{label}_{i:02d}"] = rod

            # Test the entire end caps, including rail breakpoints between
            # their two lateral extremes. Each gap is linear on each interval.
            low, high = rod.bounds[:, 1 - axis] * 1000
            a, b = rod.bounds[:, axis] * 1000
            for rail, inside in ((inner, True), (outer, False)):
                knots = rail[:, 1 - axis]
                for offset in np.r_[low, high, knots[(knots > low) & (knots < high)]]:
                    left, right = chord(rail, axis, offset)
                    if inside:
                        min_seat = min(min_seat, left - a, b - right)
                    else:
                        min_cover = min(min_cover, a - left, right - b)
    require(min_seat > 0 and min_cover > 0, "String endpoint outside rim material")
    require(len(parts) == 22 + 21, "Unexpected string count for measured head")
    return parts, float(min_seat), float(min_cover)


def section_x(x, yz):
    """Place a YZ section on the common shaft axis."""
    return np.column_stack((np.full(len(yz), x), yz[:, 0], yz[:, 1] + MID_Z))


def build_neck():
    # Distance from the outer throat, two radii, superellipse exponent.
    # The first ring is buried in the frame. Wide wings pick up the rim,
    # then the underside narrows much faster than the upper and lower faces.
    stations = [
        (-7.5, 9.50, 4.35, 2.60),
        (-5.2, 15.20, 5.30, 2.65),
        (-3.3, 16.50, 5.61, 2.65),
        (-1.8, 14.30, 5.65, 2.60),
        (0.0, 10.50, 5.56, 2.50),
        (2.0, 7.85, 5.33, 2.40),
        (5.0, 5.95, 4.94, 2.30),
        (8.5, 4.87, 4.39, 2.20),
        (13.0, 4.00, 3.85, 2.08),
        (17.5, 3.55, 3.53, 2.02),
        (NECK_LENGTH - 1.0, 3.36, 3.36, 2.00),
        (NECK_LENGTH + 0.8, 3.19, 3.19, 2.00),
    ]
    angle = np.arange(20) * (math.tau / 20)
    unit = np.column_stack((np.cos(angle), np.sin(angle)))
    rings = []
    for dx, ry, rz, exponent in stations:
        section = np.sign(unit) * np.abs(unit) ** (2.0 / exponent)
        rings.append(section_x(THROAT + dx, section * [ry, rz]))
    return loft(rings)


def build_shaft():
    angle = np.arange(24) * (math.tau / 24)
    unit = np.column_stack((np.cos(angle), np.sin(angle)))
    r0, r1 = np.array(SHAFT_DIAMETERS) / 2
    # Short, undersize tenons keep both flat caps inside their sockets.
    return loft([section_x(x, unit * r) for x, r in (
        (SHAFT - 1.4, r0 - .04), (SHAFT, r0),
        (CONE - .1, r1), (CONE + 1.4, r1 - .04),
    )])


def rounded_octagon():
    """Wider cardinal flats, four shorter bevels and eight tangent fillets."""
    angle = np.linspace(0.0, math.pi / 4, 3)
    radius = 0.16
    arc = np.column_stack((1 - radius + radius * np.cos(angle),
                           0.41 + radius * np.sin(angle)))
    mid = arc[-1].mean()
    quadrant = np.vstack(([1, 0], arc, [mid, mid], arc[::-1, ::-1]))
    y, z = quadrant.T
    rotated = np.column_stack((-z, y))
    return np.vstack((quadrant, rotated, -quadrant, -rotated))


def build_cone(octagon):
    # The two narrow steps at the end of the black neck form the tape lip.
    band = WRAP_START_ON_CONE
    stations = [
        (-.9, 3.15, 0.0), (0, 3.52, 0.0), (1.5, 3.68, 0.0),
        (5.5, 4.28, .02), (10.5, 5.41, .07),
        (band - .65, 6.43, .13), (band - .15, 6.54, .15),
        (band, 6.83, .17), (band + .65, 7.04, .20), (band + 1.4, 7.01, .23),
        (20, 7.98, .34), (25.5, 9.43, .58), (32, 10.94, .85),
        (38.4, 11.66, .99), (CONE_LENGTH, 11.75, 1.0),
    ]
    circle = octagon / np.linalg.norm(octagon, axis=1, keepdims=True)
    rings = []
    for dx, radius, blend in stations:
        section = (1 - blend) * circle + blend * octagon
        rings.append(section_x(CONE + dx, section * [radius, radius - .5 * blend]))
    return loft(rings)


def build_grip(octagon):
    direction = octagon / np.linalg.norm(octagon, axis=1, keepdims=True)
    theta = np.arctan2(direction[:, 1], direction[:, 0])
    rings = [section_x(GRIP - 1.1, octagon * [11.45, 10.95])]
    # A single lapped helix runs across fixed flats. A cubed cosine lobe
    # gives a narrow raised edge, with its mean removed to preserve sizing.
    samples = int(round(8 * WRAP_TURNS)) + 1
    for dx in np.linspace(0.0, GRIP_LENGTH, samples):
        shoulder = smooth(dx / 8)
        fade = shoulder * smooth((GRIP_LENGTH - dx) / 5)
        radii = GRIP_SIZE / 2 - (1 - shoulder) * .60
        phase = math.tau * WRAP_TURNS * dx / GRIP_LENGTH + theta
        ridge = ((.5 + .5 * np.cos(phase)) ** 3 - 5 / 16) * WRAP_RELIEF * fade
        rings.append(section_x(GRIP + dx, octagon * radii + direction * ridge[:, None]))

    # Roll around the lip, turn radially inward across the flat land, and
    # step back in X to close the recessed centre in the same shell.
    for dx in (2.0, 5.0, 9.0, 11.5, 12.8):
        size = GRIP_SIZE + (BUTT_SIZE - GRIP_SIZE) * smooth(dx / 12.8)
        rings.append(section_x(FLARE + dx, octagon * size / 2))
    for setback, inset in ((1.15, .05), (.35, .32), (0, .83), (0, 2.05),
                           (.44, 2.48), (.52, 2.85)):
        rings.append(section_x(END - setback, octagon * (BUTT_SIZE / 2 - inset)))
    return loft(rings)


def vertex_colors(name, vertices):
    """sRGB vertex colours for OBJ readers that support inline RGB."""
    x, _, z = vertices.T * 1000
    rgb = np.full((len(x), 3), [21, 26, 35], dtype=np.uint8)
    if name.startswith(("main_", "cross_")):
        rgb[:] = [214, 251, 44]
    elif name == "frame":
        bevel = (np.abs(z - MID_Z) > 3.5) & (np.abs(z - MID_Z) < 4.5)
        rgb[bevel] = [32, 49, 65]
        inlay = (x < TIP + 6) | (np.abs(x - 20) < 9) | (np.abs(x - 170) < 14)
        rgb[bevel & inlay] = [62, 136, 173]
    elif name == "cone":
        rgb[x >= CONE + WRAP_START_ON_CONE - .05] = [240, 239, 231]
    elif name == "grip":
        rgb[:] = [236, 232, 218]
        # The last vertex is the centre of the recessed, flat end plug.
        rgb[np.isclose(x, x[-1], rtol=0, atol=.0001)] = [43, 80, 68]
    return rgb / 255.0


def assemble(parts):
    # Concatenation preserves the verified topology of each individual shell.
    faces = []
    offset = 0
    for part in parts.values():
        faces.append(part.faces + offset)
        offset += len(part.vertices)
    vertices = np.vstack([p.vertices for p in parts.values()]).astype(np.float32)
    faces = np.vstack(faces)
    require(vertices.dtype == np.float32 and np.isfinite(vertices).all(), "Nonfinite OBJ")
    require(faces.shape[1] == 3 and 6000 <= len(faces) <= 18000, "Triangle budget")
    require(len(np.unique(vertices, axis=0)) == len(vertices), "Coincident vertices")
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    require(mesh.is_watertight and mesh.is_winding_consistent, "Invalid assembly")
    require(np.all(mesh.area_faces > 1e-12), "Degenerate final face")
    normals = np.asarray(mesh.vertex_normals)
    require(np.isfinite(normals).all() and
            np.allclose(np.linalg.norm(normals, axis=1), 1), "Invalid OBJ normals")

    expected_bounds = np.array([[TIP, -HEAD_WIDTH / 2, MID_Z - BUTT_SIZE[1] / 2],
                                [END, HEAD_WIDTH / 2, MID_Z + BUTT_SIZE[1] / 2]])
    require(np.allclose(mesh.bounds * 1000, expected_bounds, rtol=0, atol=.0001),
            "Assembly extents disagree with measured datums")
    require(abs(mesh.extents[0] * 1000 - 27 * GRID) < .0001, "Grid scale mismatch")
    box_min = np.array([-TB_HALF[0], -TB_HALF[1], MID_Z + .05]) / 1000
    inside = (vertices >= box_min) & (vertices <= TB_HALF / 1000)
    require(not inside.all(axis=1).any(), "TB100 housing penetration")
    qa = {
        "vertices": len(vertices),
        "faces": len(faces),
        "components": len(parts),
        "component_faces": {k: len(v.faces) for k, v in parts.items()},
        "component_signed_volumes_m3": {k: float(v.volume) for k, v in parts.items()},
        "bounds_m": np.round(mesh.bounds, 7).tolist(),
        "extents_mm": np.round(mesh.extents * 1000, 4).tolist(),
        "is_watertight": bool(mesh.is_watertight),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
        "finite": bool(np.isfinite(vertices).all()),
        "vertex_dtype": str(vertices.dtype),
        "min_face_area_m2": float(mesh.area_faces.min()),
        "tb100_clearance_verified": True,
        "topology": "Individually closed shells overlap at sockets and string crossings.",
    }
    return vertices, faces, normals, qa


def obj_text(parts, vertices, faces, normals):
    """One position and normal index per vertex, no MTL or texture files."""
    lines = ["# TB100 frame, metres, v x y z r g b (sRGB)", "o badmin"]
    colors = np.vstack([vertex_colors(k, v.vertices) for k, v in parts.items()])
    for (x, y, z), (r, g, b) in zip(vertices, colors):
        # NumPy's shortest decimal strings round-trip to the same float32.
        lines.append(f"v {x!s} {y!s} {z!s} {r:.5f} {g:.5f} {b:.5f}")
    lines.extend(f"vn {x:.8f} {y:.8f} {z:.8f}" for x, y, z in normals)
    start = 0
    for name, part in parts.items():
        end = start + len(part.faces)
        lines.append(f"# {name}")
        lines.extend(f"f {a}//{a} {b}//{b} {c}//{c}" for a, b, c in faces[start:end] + 1)
        start = end
    return "\n".join(lines) + "\n"


def offsets(vertices, bounds):
    def on_axis(x, z=MID_Z):
        return [x / 1000, 0.0, z / 1000]

    return {
        "tb100_origin_m": [0.0, 0.0, 0.0],
        "racket_midplane_z_m": MID_Z / 1000,
        "bbox_geometric_center_m": np.round(np.mean(bounds, axis=0), 7).tolist(),
        "vertex_centroid_m": vertices.mean(axis=0, dtype=np.float64).tolist(),
        "head_sweetspot_center_m": on_axis((TIP + RIM_TIP + THROAT - RIM_THROAT) / 2,
                                           STRING_Z),
        "outer_head_center_m": on_axis((TIP + THROAT) / 2),
        "t_joint_center_m": on_axis(THROAT),
        "handle_grip_center_m": on_axis((GRIP + FLARE) / 2),
        "butt_cap_end_m": on_axis(END),
    }


def mounting_profile(key):
    zero = [0.0, 0.0, 0.0]
    return {
        "profile_id": "badmin",
        "name": "羽毛球拍 (Badminton Racket)",
        "R_sensor_from_obj": np.eye(3).tolist(),
        "euler_deg": zero,
        "r_O_to_S": zero,
        "lever_arm_sensor_m": zero,
        "mesh_path": OBJ_PATH.relative_to(ROOT).as_posix(),
        "mesh_scale": 1.0,
        "dock_position": None,
        "default_touch_offset_obj_m": zero,
        "notes": (
            f"Yonex Voltric Z-Force II, {END - TIP:g} x {HEAD_WIDTH:g} mm. "
            "Optical breadboard M6 pitch 25 mm, ZAKKALAND 150 mm = 6 pitches, "
            "racket = 27 pitches. Origin at TB100 centre inside the 12 o'clock rim, "
            f"z_midplane = {MID_Z / 1000:g} m. +X down shaft to butt cap, "
            "+Y right across head, +Z out of string plane through lid. "
            f"Bounding-box centre {key['bbox_geometric_center_m']} m, "
            f"main grip centre {key['handle_grip_center_m']} m."
        ),
    }


def metrology_report(key, qa):
    return {
        "object_id": "badmin",
        "model_reference": "Yonex Voltric Z-Force II",
        "markings": ["ISOMETRIC", "EXTRA SLIM SHAFT", "TRI-VOLTAGE SYSTEM", "NANOMETRIC"],
        "scale_proof": {
            "reference": "M6 optical breadboard, centre-to-centre in both axes",
            "grid_pitch_mm": GRID,
            "ruler": "ZAKKALAND, use the graduated span",
            "ruler_outer_length_approx_mm": 160.0,
            "ruler_scale_mm": 150.0,
            "ruler_pitches": 150.0 / GRID,
            "head_length_pitches": HEAD_LENGTH / GRID,
            "head_width_pitches": HEAD_WIDTH / GRID,
            "throat_to_cone_pitches": THROAT_TO_CONE / GRID,
            "cone_pitches": CONE_LENGTH / GRID,
            "racket_pitches": (END - TIP) / GRID,
            "racket_length_from_grid_mm": 27 * GRID,
            "model_spec_length_mm": 675.0,
            "mesh_length_mm": qa["extents_mm"][0],
        },
        "measured_dimensions_mm": {
            "tb100_xyz": (2 * TB_HALF).tolist(),
            "overall_length": END - TIP,
            "head_outer_length": HEAD_LENGTH,
            "head_outer_width": HEAD_WIDTH,
            "head_inner_length": HEAD_LENGTH - RIM_TIP - RIM_THROAT,
            "head_inner_width": HEAD_WIDTH - 2 * RIM_SIDE,
            "rim_radial_tip_side_throat": [RIM_TIP, RIM_SIDE, RIM_THROAT],
            "rim_depth_tip_throat": [RIM_DEPTH, THROAT_DEPTH],
            "t_joint_transition": NECK_LENGTH,
            "throat_to_cone": THROAT_TO_CONE,
            "exposed_shaft_length": CONE - SHAFT,
            "shaft_diameter_head_to_cone": list(SHAFT_DIAMETERS),
            "cone_length": CONE_LENGTH,
            "cone_shoulder_yz": [23.5, 22.5],
            "grip_main_length": GRIP_LENGTH,
            "grip_flat_to_flat_yz": GRIP_SIZE.tolist(),
            "butt_length": BUTT_LENGTH,
            "butt_flat_to_flat_yz": BUTT_SIZE.tolist(),
            "cone_grip_butt_length": END - CONE,
            "white_wrap_length": END - CONE - WRAP_START_ON_CONE,
            "helical_relief_peak_to_valley": WRAP_RELIEF,
            "helical_pitch": GRIP_LENGTH / WRAP_TURNS,
        },
        "geometry": {
            "wrap_turns_on_main_grip": WRAP_TURNS,
            "stations_x_mm": {
                "outer_tip": TIP, "inner_tip": TIP + RIM_TIP,
                "widest": WIDEST, "inner_throat": THROAT - RIM_THROAT,
                "outer_throat": THROAT, "exposed_shaft_start": SHAFT,
                "cone_start": CONE, "white_wrap_start": CONE + WRAP_START_ON_CONE,
                "main_grip_start": GRIP, "flare_start": FLARE, "butt_end": END,
            },
            "string_bed": {
                "main_count": len(MAINS), "cross_count": len(CROSSES),
                "main_y_mm": MAINS.round(4).tolist(),
                "cross_x_mm": CROSSES.round(4).tolist(),
                "main_pitch_mm": MAIN_PITCH,
                "cross_pitch_mm": float((CROSSES[-1] - CROSSES[0]) / (len(CROSSES) - 1)),
                "cross_spacing_basis": "21 equally spaced centres from -4 to 204 mm.",
                "section_width_depth_mm": [STRING_WIDTH, STRING_DEPTH],
                "center_z_mm": STRING_Z, "top_z_mm": STRING_Z + STRING_DEPTH / 2,
                "axial_embedment_mm": EMBED,
            },
        },
        "coordinate_frame_S": {
            "units": "m",
            "handedness": "right",
            "origin": "Centre of the TB100 housing on the strings inside the 12 o'clock rim.",
            "+X": "Gold X arrow and JST connector, down the shaft towards the butt.",
            "+Y": "Right across the head viewed from the lid with the tip at the top.",
            "+Z": "X cross Y, out of the string plane through the lid, away from the table.",
            "tb100_bounds_m": (np.stack((-TB_HALF, TB_HALF)) / 1000).tolist(),
            "tb100_tip_gap_m": TIP_GAP / 1000,
            "lid_above_top_rim_m": (TB_HALF[2] - MID_Z - RIM_DEPTH / 2) / 1000,
            "mesh_contents": "Racket only. The housing is a clearance gauge.",
        },
        "key_offsets_m": key,
        "offset_definitions": {
            "head_sweetspot_center_m": "Geometric proxy at the opening midpoint on the strings.",
            "t_joint_center_m": "Shaft axis at the outer 6 o'clock rim datum.",
            "handle_grip_center_m": "Midpoint of the 147 mm grip, excluding cone and butt flare.",
            "butt_cap_end_m": "Shaft axis at the outermost lip plane.",
        },
        "mesh_qa": qa,
    }


def main():
    frame, inner, outer, gap = build_frame()
    strings, seat, cover = build_strings(inner, outer)
    octagon = rounded_octagon()
    parts = {
        "frame": frame,
        "t_joint": build_neck(),
        **strings,
        "shaft": build_shaft(),
        "cone": build_cone(octagon),
        "grip": build_grip(octagon),
    }
    vertices, faces, normals, qa = assemble(parts)
    qa.update({
        "min_frame_to_tb100_xy_gap_mm": gap,
        "inner_rim_x_at_tb100_corners_mm": [
            float(chord(inner, 0, y)[0]) for y in (-TB_HALF[1], TB_HALF[1])],
        "max_string_z_m": float(max(p.bounds[1, 2] for p in strings.values())),
        "min_string_end_seating_mm": seat,
        "min_string_end_outer_cover_mm": cover,
    })
    key = offsets(vertices, qa["bounds_m"])
    profile = mounting_profile(key)
    report = metrology_report(key, qa)

    # Complete validation and serialization before touching any output.
    outputs = {OBJ_PATH: obj_text(parts, vertices, faces, normals)}
    for path, data in ((PROFILE_PATH, profile), (REPORT_PATH, report)):
        outputs[path] = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print(path.relative_to(ROOT))
    print(f"{len(vertices)} vertices, {len(faces)} triangles, {len(parts)} closed shells")


if __name__ == "__main__":
    main()
