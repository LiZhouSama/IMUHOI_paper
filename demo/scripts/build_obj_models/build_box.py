"""Build the closed Jetson AGX Orin presentation box in the TB100 frame.

Run with Python 3.8+ and NumPy. The construction frame is in millimetres
from the left/front/bottom corner. Only the exported frame uses metres.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
MESH_PATH = "demo/profiles/meshes/box.obj"
PROFILE_PATH = "demo/profiles/objects/box.json"
REPORT_PATH = "demo/scripts/build_obj_models/box_report.json"


@dataclass(frozen=True)
class Box:
    """Dimensions in mm. Height is to the mounting plane, excluding the rims."""

    width: float = 228.0
    depth: float = 214.0
    height: float = 152.0
    sensor_side: float = 26.0
    sensor_height: float = 14.0
    sensor_dx: float = 4.0
    sensor_dy: float = 5.0

    radius: float = 2.2
    support: float = 1.5
    rim_width: float = 5.0
    rim_rise: float = 0.8
    channel_width: float = 2.4
    channel_depth: float = 2.6
    channel_chamfer: float = 0.8
    seam_width: float = 2.2
    front_seam_depth: float = 1.6
    rear_seam_depth: float = 1.0
    tuck_center: float = 12.0
    tuck_height: float = 1.8
    tuck_depth: float = 1.4
    hinge_below_lid: float = 6.0
    hinge_height: float = 1.6
    hinge_depth: float = 1.0
    score_chamfer: float = 0.6
    label_low: float = 42.0
    label_high: float = 102.0
    label_depth: float = 0.6
    bottom_rim: float = 12.0
    bottom_recess: float = 1.6
    panel_chamfer: float = 0.7

    @property
    def size(self):
        return np.array([self.width, self.depth, self.height])

    @property
    def sensor(self):
        return self.size * [0.5, 0.5, 1.0] + [
            self.sensor_dx, self.sensor_dy, self.sensor_height / 2,
        ]

    @property
    def hinge(self):
        return self.height - self.hinge_below_lid

    @property
    def arc_knot(self):
        # The projection of (r, r / sqrt(3)) has polar angle 30 degrees.
        return self.radius * (1.0 - 1.0 / np.sqrt(3.0))

    @property
    def channel_floor(self):
        return (self.rim_width + self.channel_chamfer,
                self.rim_width + self.channel_width - self.channel_chamfer)

    def in_sensor_m(self, points_mm):
        # Verify the very same micrometre lattice that the OBJ will contain.
        return np.round((np.asarray(points_mm) - self.sensor) / 1000.0, 6)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def grid_axes(p):
    """Common station lines on opposite faces, including flat support strips."""
    r, t, s = p.radius, p.arc_knot, p.support
    a, b = p.channel_floor
    lip, bevel = p.bottom_rim, p.panel_chamfer
    panel = [lip, lip + bevel, lip + bevel + s]

    def mirrored(length, half):
        return half + [length / 2] + [length - d for d in reversed(half)]

    def score(center, height):
        lo, hi = center - height / 2, center + height / 2
        c = p.score_chamfer
        return [lo - s, lo, lo + c, center, hi - c, hi, hi + s]

    x = mirrored(p.width, [
        0, t, r, r + s, p.rim_width, a, (a + b) / 2, b,
        p.rim_width + p.seam_width, p.rim_width + p.channel_width,
        p.rim_width + p.channel_width + s,
    ] + panel)
    y = mirrored(p.depth, [0, r, r + s, lip - s] + panel)
    lo, hi = p.label_low, p.label_high
    z = (
        [0, t, r, r + s, r + s + bevel]
        + score(p.tuck_center, p.tuck_height)
        + [lo - s, lo, lo + bevel, lo + bevel + s,
           hi - bevel - s, hi - bevel, hi, hi + s]
        + score(p.hinge, p.hinge_height)
        + [p.height - r, p.height - t, p.height]
    )
    axes = tuple(np.asarray(knots, dtype=np.float64) for knots in (x, y, z))
    require(all(np.all(np.diff(k) > 0) for k in axes), "Overlapping grid stations")
    require(p.hinge_below_lid - p.hinge_height / 2 > r + p.channel_depth,
            "The channel fold would overlap the hinge score")
    return axes


def cube_surface(axes, p):
    """Index only boundary vertices. Cyclic (u,v) gives u cross v = +axis."""
    last = [len(k) - 1 for k in axes]
    ids = {}
    triangles, sides = [], []

    def vertex(key):
        return ids.setdefault(tuple(key), len(ids))

    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for sign in (-1, 1):
            k = [0, 0, 0]
            k[axis] = last[axis] if sign > 0 else 0
            for i in range(last[u]):
                for j in range(last[v]):
                    k[u], k[v] = i, j
                    left, front = k[0] < last[0] // 2, k[1] < last[1] // 2
                    mid_z = (axes[2][k[2]] + axes[2][k[2] + 1]) / 2 if axis != 2 else 0
                    # Mirror the split about the box centre. At inset corners
                    # run the diagonal down the mitre, including score joins.
                    if axis == 2:
                        ac = left == front
                    elif axis == 0:
                        ac = front == (mid_z < p.height / 2)
                    else:
                        center = p.tuck_center if sign < 0 else p.hinge
                        height = p.tuck_height if sign < 0 else p.hinge_height
                        if abs(mid_z - center) < height / 2:
                            ac = left == (mid_z > center)
                        else:
                            ac = left == (mid_z < (p.label_low + p.label_high) / 2)
                    a = vertex(k)
                    k[u] += 1
                    b = vertex(k)
                    k[v] += 1
                    c = vertex(k)
                    k[u] -= 1
                    d = vertex(k)
                    if sign < 0:
                        b, d = d, b
                    triangles.extend(((a, b, c), (a, c, d)) if ac else
                                     ((a, b, d), (b, c, d)))
                    sides.extend([sign * (axis + 1)] * 2)

    indices = np.array(list(ids), dtype=np.int32)
    xyz = np.column_stack([axis[indices[:, i]] for i, axis in enumerate(axes)])
    return xyz, np.asarray(triangles, dtype=np.int32), np.asarray(sides)


def rounded_box(xyz, p):
    """Sample true 0/30/60/90 degree arcs and spherical corner patches."""
    r, t = p.radius, p.arc_knot
    d = np.minimum(xyz, p.size - xyz)
    x_end, y_end, z_end = (d == 0).T
    # A direct projection of a cube edge forces a 45-degree station. Move
    # the shared index to a 30-degree station before projecting instead.
    # Y needs one interval, X and Z have two. On XZ the spare X interval
    # becomes a flat support line. The same rule works at all eight poles.
    d[y_end & (x_end | z_end), 1] = t
    cap = z_end & (d[:, 0] <= r + 1e-9)
    d[cap, 0] = np.interp(d[cap, 0], [0, t, r], [t, r, r + p.support / 2])
    q = np.where(xyz <= p.size / 2, d, p.size - d)
    core = np.clip(q, r, p.size - r)
    outward = q - core
    return core + r * outward / np.linalg.norm(outward, axis=1, keepdims=True)


def ramp(value, low, high):
    return np.clip((value - low) / (high - low), 0.0, 1.0)


def band(value, low, high, bevel):
    return ramp(np.minimum(value - low, high - value), 0.0, bevel)


def clamshell(xyz, p):
    """Displace the rounded surface, translating the entire fold at each X."""
    x, y, z = rounded_box(xyz, p).T
    dx = np.minimum(x, p.width - x)
    dy = np.minimum(y, p.depth - y)
    r, lip, bevel = p.radius, p.bottom_rim, p.panel_chamfer
    a, b = p.channel_floor

    # The rim is the raised end of the outer channel wall. Both channels
    # and the vertical seams have the same floor stations and centreline.
    roof = np.interp(dx, [p.rim_width, a, b, p.rim_width + p.channel_width],
                     [p.rim_rise, -p.channel_depth, -p.channel_depth, 0.0])
    seam = np.interp(dx, [p.rim_width, a, b, p.rim_width + p.seam_width],
                     [0.0, 1.0, 1.0, 0.0])
    seam *= ramp(z, r + p.support, r + p.support + bevel)

    def score(center, height, depth):
        relief = band(z, center - height / 2, center + height / 2, p.score_chamfer)
        return np.where(dx >= (a + b) / 2, depth * relief, 0.0)

    front = np.maximum(p.front_seam_depth * seam,
                       score(p.tuck_center, p.tuck_height, p.tuck_depth))
    rear = np.maximum(p.rear_seam_depth * seam,
                      score(p.hinge, p.hinge_height, p.hinge_depth))
    panel_x = ramp(dx, lip, lip + bevel)
    label = band(z, p.label_low, p.label_high, bevel)
    front += p.label_depth * np.minimum(panel_x, label)
    base = p.bottom_recess * np.minimum(panel_x, ramp(dy, lip, lip + bevel))

    # A radial cut deeper than the fillet would invert the fold. Translate
    # its centre in Y and Z instead, fading only on the tangent planes.
    shift_y = np.where(y < p.depth / 2, front, -rear)
    shift_y *= 1.0 - ramp(dy, r, lip - p.support)
    shift_z = roof * ramp(z, p.hinge + p.hinge_height / 2, p.height - r)
    shift_z += np.where(xyz[:, 2] == 0, base, 0.0)
    return p.in_sensor_m(np.column_stack((x, y + shift_y, z + shift_z)))


def check_topology(vertex_count, faces):
    """Check half-edges, a single circular link at each vertex, and connectivity."""
    links = [{} for _ in range(vertex_count)]
    for i, j, k in faces.tolist():
        for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
            require(b not in links[a], "Repeated directed edge")
            links[a][b] = c
    for a, ring in enumerate(links):
        require(ring and all(a in links[b] for b in ring), "Unpaired half-edge")
        require(set(ring.values()) == set(ring), "Broken vertex link")
        start = b = next(iter(ring))
        visited = set()
        while b not in visited:
            visited.add(b)
            b = ring[b]
        require(b == start and len(visited) == len(ring), "Pinched vertex")

    connected, pending = {0}, [0]
    while pending:
        for b in links[pending.pop()]:
            if b not in connected:
                connected.add(b)
                pending.append(b)
    require(len(connected) == vertex_count, "Disconnected mesh")
    edges = sum(map(len, links)) // 2
    require(vertex_count - edges + len(faces) == 2, "Expected Euler characteristic 2")
    return edges


def face_geometry(vertices, faces, sides):
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    require(np.min(twice_area) > 2e-10, "Degenerate triangle")
    # Check each grid patch locally as well as the signed volume globally.
    projected = cross[np.arange(len(faces)), np.abs(sides) - 1] * np.sign(sides)
    require(np.all(projected > 0), "Inverted cell on a cube face")
    return tri, cross, twice_area


def vertex_normals(vertices, faces, tri, cross, twice_area):
    """Corner-angle weighting keeps long panel triangles from biasing bevels."""
    normals = np.zeros_like(vertices)
    unit = cross / twice_area[:, None]
    for i in range(3):
        a = tri[:, (i + 1) % 3] - tri[:, i]
        b = tri[:, (i + 2) % 3] - tri[:, i]
        angle = np.arctan2(twice_area, np.einsum("ij,ij->i", a, b))
        np.add.at(normals, faces[:, i], unit * angle[:, None])
    lengths = np.linalg.norm(normals, axis=1)
    require(np.all(lengths > 0), "Undefined vertex normal")
    normals /= lengths[:, None]
    require(np.all(np.einsum("ijk,ik->ij", normals[faces], unit) > 0),
            "Vertex normal crosses an incident face")
    return normals


def check_fit(p, raw, vertices, normals, tri, sides):
    """Check exported coordinates, including the triangles spanning the TB100."""
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    floor = -p.sensor[2] / 1000
    lid = -p.sensor_height / 2000
    expected = p.in_sensor_m([[0, 0, 0], [p.width, p.depth, p.height + p.rim_rise]])
    require(np.allclose([low, high], expected, rtol=0, atol=5e-7), "Incorrect bounds")

    inside = np.all(np.abs(vertices[:, :2]) <= 0.020, axis=1)
    top = raw[:, 2] == p.height
    require(np.any(top & inside), "No mounting samples")
    require(np.max(np.abs(vertices[top & inside, 2] - lid)) < 1e-6
            and np.max(vertices[inside, 2]) <= lid + 1e-12, "TB100 interference")
    # The projected triangle bounds give a conservative superset of every
    # intersecting triangle, even if all three corners lie outside the pad.
    half = max(0.040, p.sensor_side / 2000)
    xy = tri[:, :, :2]
    overlap = ((sides == 3) & np.all(xy.min(axis=1) <= half, axis=1)
               & np.all(xy.max(axis=1) >= -half, axis=1))
    require(np.any(overlap), "Missing top surface")
    error = float(np.max(np.abs(tri[overlap, :, 2] - lid)))
    require(error < 1e-9 and np.allclose(normals[top & inside], [0, 0, 1]),
            "TB100 pad is not flat")

    def plane(mask, axis, value, name):
        require(np.any(mask) and np.max(np.abs(vertices[mask, axis] - value)) < 1e-6,
                "Incorrect " + name)

    dx, dy = np.minimum(raw[:, :2], p.size[:2] - raw[:, :2]).T
    top = top & (dy >= p.radius - 1e-8)
    a, b = p.channel_floor
    plane(top & (dx >= p.rim_width + p.channel_width - 1e-8), 2, lid, "lid")
    plane(top & (dx >= p.radius - 1e-8) & (dx <= p.rim_width), 2,
          lid + p.rim_rise / 1000, "raised rims")
    plane(top & (dx >= a - 1e-8) & (dx <= b + 1e-8), 2,
          lid - p.channel_depth / 1000, "channel floors")
    edge = np.minimum(dx, dy)
    bottom = raw[:, 2] == 0
    rest = bottom & (edge >= p.radius - 1e-8) & (edge <= p.bottom_rim)
    plane(rest, 2, floor, "resting perimeter")
    plane(bottom & (edge >= p.bottom_rim + p.panel_chamfer - 1e-8), 2,
          floor + p.bottom_recess / 1000, "bottom recess")

    front = raw[:, 1] == 0
    rear = raw[:, 1] == p.depth
    middle = raw[:, 0] == p.width / 2
    seam = np.isclose(dx, (a + b) / 2) & (raw[:, 2] == p.label_low)
    plane(front & seam, 1, low[1] + p.front_seam_depth / 1000, "front seams")
    plane(rear & seam, 1, high[1] - p.rear_seam_depth / 1000, "rear seams")
    plane(front & middle & (raw[:, 2] == p.tuck_center), 1,
          low[1] + p.tuck_depth / 1000, "flap score")
    plane(front & middle & (raw[:, 2] == p.label_low + p.panel_chamfer), 1,
          low[1] + p.label_depth / 1000, "label recess")
    plane(rear & middle & (raw[:, 2] == p.hinge), 1,
          high[1] - p.hinge_depth / 1000, "hinge score")
    return {
        "bounds_S_m": [low.tolist(), high.tolist()],
        "mount_zone_half_width_m": half,
        "mount_zone_triangles_checked": int(overlap.sum()),
        "mount_max_abs_error_m": error,
        "resting_rim_samples": int(rest.sum()),
        "minimum_z_m": float(low[2]),
    }


def verify(p, axes, raw, vertices, faces, sides):
    dims = [len(axis) for axis in axes]
    x, y, z = (n - 1 for n in dims)
    require(2500 <= len(faces) <= 7500, "Triangle budget exceeded")
    require(len(faces) == 4 * (x*y + y*z + z*x), "Missing grid cells")
    require(faces.shape[1] == 3 and faces.min() >= 0 and faces.max() < len(vertices),
            "Invalid triangle indices")
    v32 = vertices.astype(np.float32)
    require(np.isfinite(vertices).all() and np.isfinite(v32).all(), "Nonfinite coordinates")
    require(len(np.unique(v32, axis=0)) == len(vertices), "Coincident float32 vertices")
    edges = check_topology(len(vertices), faces)
    tri, cross, twice_area = face_geometry(vertices, faces, sides)
    _, _, area32 = face_geometry(v32, faces, sides)
    volume = float(np.einsum("ij,ij->", tri[:, 0], cross) / 6)
    nominal = float(np.prod(p.size / 1000))
    require(volume > 0 and abs(volume / nominal - 1) < 0.05, "Unexpected signed volume")
    normals = vertex_normals(vertices, faces, tri, cross, twice_area)
    fit = check_fit(p, raw, vertices, normals, tri, sides)
    stats = {
        "grid_shape_xyz": dims, "vertices": len(vertices), "edges": edges,
        "triangles": len(faces), "euler_number": len(vertices) - edges + len(faces),
        "components": 1, "genus": 0, "is_watertight": True,
        "is_winding_consistent": True, "duplicate_vertices": 0,
        "degenerate_triangles": 0, "float32_safe": True,
        "min_triangle_area_m2": float(twice_area.min() / 2),
        "min_triangle_area_float32_m2": float(area32.min() / 2),
        "surface_area_m2": float(twice_area.sum() / 2),
        "signed_volume_m3": volume, "nominal_volume_m3": nominal,
        "volume_ratio": volume / nominal, "fit": fit,
    }
    try:
        import trimesh
    except ImportError:
        stats["trimesh"] = None
    else:
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        require(mesh.is_watertight and mesh.is_winding_consistent and mesh.euler_number == 2,
                "Trimesh validation failed")
        stats["trimesh"] = {
            "is_watertight": bool(mesh.is_watertight),
            "is_winding_consistent": bool(mesh.is_winding_consistent),
            "euler_number": int(mesh.euler_number),
        }
    return normals, stats


def calibration_evidence(p):
    """Trace the supplied measurements to the design dimensions without refitting."""
    def lid_measurement(pixels, scale, quoted_mm):
        measured = np.array(pixels) / scale
        return {
            "lid_pixels": pixels, "corrected_lid_px_per_mm": scale,
            "supplied_mm": quoted_mm,
            "pixels_divided_by_scale_mm": measured.round(4).tolist(),
            "difference_from_design_mm": (measured - p.size[:len(pixels)]).round(4).tolist(),
        }

    ruler_fit = np.array([233.0, 219.0, 151.6])
    return {
        "source": "Supplied upright photogrammetry and packaging measurements",
        "reference_views": [
            "tb100_zoom.png", "tb100_closeup.jpg", "sheet_upright_box.jpg",
            "clip_220353", "clip_220404", "orbit_00", "orbit_03", "orbit_05",
        ],
        "ruler": {
            "model": "ZAKKALAND", "tick_range_cm": [0, 15],
            "graduated_length_mm": 150.0, "approx_body_length_mm": 158.0,
            "plane_relative_to_lid_mm": -p.height,
        },
        "parallax": {
            "approx_lid_to_table_image_scale_ratio": 1.5,
            "TB100_top_relative_to_lid_mm": 14.0,
            "method": "Use the corrected lid scale for each view. The ruler ticks "
                      "and the TB100 top are on separate planes.",
        },
        "clip_220404": {
            "TB100_side_px": 88.5, "TB100_side_mm": 26.0,
            "TB100_top_px_per_mm": 88.5 / 26.0,
            "top_to_lid_scale_factor": 3.270 / (88.5 / 26.0),
            **lid_measurement([745.7, 692.4], 3.270, [228.0, 211.7]),
        },
        "clip_220353": lid_measurement([1022.0], 4.533, [225.4]),
        "ruler_only_bundle_adjustment": {
            "views": ["orbit_03", "orbit_05", "clip_220404"],
            "constrained_TB100_size": False, "reprojection_rmse_px": 4.9,
            "fit_xyz_mm": ruler_fit.tolist(),
            "difference_from_design_mm": (ruler_fit - p.size).round(4).tolist(),
            "approx_TB100_prediction_error_percent": 3.0,
        },
        "approx_packaging_cross_check_xyz_mm": [221.0, 213.0, 155.0],
        "homography_TB100_xy_from_lid_center_mm": {
            "clip_220404": [4.04, 4.57], "clip_220353": [3.62, 9.04],
        },
        "adopted_consensus_xyz_mm": p.size.tolist(),
        "adopted_TB100_xy_from_lid_center_mm": [p.sensor_dx, p.sensor_dy],
        "width_to_depth": p.width / p.depth,
    }


def mounting_data(p):
    xy = [p.width / 2, p.depth / 2]
    lid = p.in_sensor_m(xy + [p.height]).tolist()
    center = p.in_sensor_m(p.size / 2).tolist()
    bottom = p.in_sensor_m(xy + [0]).tolist()
    offsets = {
        "geometric_center_S_m": center, "top_lid_center_S_m": lid,
        "bottom_center_S_m": bottom,
        "bottom_center_definition": "Centre of the floor contact perimeter, "
                                    "below the recessed bottom panel",
    }
    notes = (
        f"NVIDIA Jetson AGX Orin rigid clamshell, {p.width:g} x {p.depth:g} x "
        f"{p.height:g} mm to the lid. Side rims rise {p.rim_rise:g} mm higher. "
        "Scale uses the ZAKKALAND 150 mm graduated ruler on the table and the "
        f"{p.sensor_side:g} x {p.sensor_side:g} x {p.sensor_height:g} mm TB100 "
        "with lid-plane parallax correction. OBJ and sensor frames coincide at the "
        f"housing centre, {p.sensor_dx:+g} mm X, {p.sensor_dy:+g} mm Y from the lid "
        f"centre. The mounting plane is z={-p.sensor_height / 2:g} mm. "
        "+X points right along the green front label toward the JST connector and "
        "spec label, +Y goes back to the hinge, +Z goes up. "
        f"Geometric center {center} m. Floor bottom center {bottom} m. "
        "These mesh offsets are already in the sensor frame. The lever arm is zero."
    )
    profile = {
        "profile_id": "box",
        "name": "黑色方盒 (Jetson Orin Box)",
        "R_sensor_from_obj": np.eye(3).tolist(),
        "euler_deg": [0.0, 0.0, 0.0],
        "r_O_to_S": [0.0, 0.0, 0.0],
        "lever_arm_sensor_m": [0.0, 0.0, 0.0],
        "default_touch_offset_obj_m": [0.0, 0.0, 0.0],
        "mesh_path": MESH_PATH, "mesh_scale": 1.0,
        "dock_position": None, "notes": notes,
    }
    return profile, offsets


def make_report(p, offsets, stats):
    a, b = p.channel_floor
    return {
        "profile_id": "box", "mesh_path": MESH_PATH, "profile_path": PROFILE_PATH,
        "dimensions_mm": {
            "width_X": p.width, "depth_Y": p.depth, "height_Z": p.height,
            "floor_to_rim_top": p.height + p.rim_rise,
            "flat_lid_width": p.width - 2 * (p.rim_width + p.channel_width),
        },
        "design_parameters_mm": asdict(p),
        "construction": {
            "outer_fillet_degrees": [0, 30, 60, 90],
            "side_inset_channel_floor_mm": [a, b],
            "side_inset_vertical_seam_floor_mm": [a, b],
            "label_side_inset_mm": p.bottom_rim,
            "label_height_range_above_floor_mm": [p.label_low, p.label_high],
            "rear_score_center_above_floor_mm": p.hinge,
            "vertical_seam_start_above_floor_mm": p.radius + p.support,
            "top_lid_z_S_mm": -p.sensor_height / 2,
            "rim_z_S_mm": -p.sensor_height / 2 + p.rim_rise,
            "channel_floor_z_S_mm": -p.sensor_height / 2 - p.channel_depth,
            "resting_z_S_mm": -p.height - p.sensor_height / 2,
            "bottom_panel_z_S_mm": -p.height - p.sensor_height / 2 + p.bottom_recess,
            "normals": "Corner-angle weighted, one per shared OBJ vertex",
        },
        "scale_calibration": calibration_evidence(p),
        "frame": {
            "name": "OBJ = {S}", "units": "m", "handedness": "right",
            "origin": "Physical centre of the TB100 housing",
            "+X": "Right across NVIDIA lettering toward JST and white spec label",
            "-X": "Left rigid side wall",
            "+Y": "Back toward the rear hinge and wire exit",
            "-Y": "Front wrap-over flap with green JETSON AGX ORIN label",
            "+Z": "Up from the lid, +X cross +Y",
            "-Z": "Down toward the table",
        },
        "TB100": {
            "size_xyz_mm": [p.sensor_side, p.sensor_side, p.sensor_height],
            "center_S_m": [0.0, 0.0, 0.0],
            "center_from_lid_center_mm": [p.sensor_dx, p.sensor_dy, p.sensor_height / 2],
            "bottom_face_z_S_m": -p.sensor_height / 2000,
            "top_face_z_S_m": p.sensor_height / 2000,
            "contact": "Flush on the flat lid. Housing, adhesive, wire and PCB omitted.",
        },
        **offsets,
        "mesh_quality": stats,
    }


def obj_text(vertices, normals, faces):
    lines = ["# Jetson AGX Orin box in TB100 sensor coordinates (metres)", "o box"]
    lines.extend("v %.6f %.6f %.6f" % tuple(v) for v in vertices)
    lines.extend("vn %.9f %.9f %.9f" % tuple(n) for n in normals)
    lines.extend(f"f {i}//{i} {j}//{j} {k}//{k}" for i, j, k in faces + 1)
    return "\n".join(lines) + "\n"


def json_text(data):
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def main():
    p = Box()
    axes = grid_axes(p)
    raw, faces, sides = cube_surface(axes, p)
    vertices = clamshell(raw, p)
    normals, stats = verify(p, axes, raw, vertices, faces, sides)
    profile, offsets = mounting_data(p)
    report = make_report(p, offsets, stats)
    outputs = {
        MESH_PATH: obj_text(vertices, normals, faces),
        PROFILE_PATH: json_text(profile),
        REPORT_PATH: json_text(report),
    }
    print(f"box verified | {len(vertices)} vertices, {len(faces)} triangles, "
          f"watertight, Euler {stats['euler_number']} | "
          f"volume {stats['signed_volume_m3']:.9f} m^3 | "
          f"min area {stats['min_triangle_area_m2']:.3g} m^2 | "
          f"pad error {stats['fit']['mount_max_abs_error_m']:.3g} m")
    for relative, content in outputs.items():
        path = ROOT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
