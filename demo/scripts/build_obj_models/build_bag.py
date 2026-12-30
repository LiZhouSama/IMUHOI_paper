"""Build the briefcase in the TB100 frame. Run this file from any directory.

Model in millimetres, then validate the actual float32 metre coordinates used
by the OBJ. The sewn pieces are separate closed solids with small overlaps.
The sensor, ruler, electronics and loose shoulder strap are not mesh parts.
"""

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OBJ = "demo/profiles/meshes/bag.obj"
PROFILE = "demo/profiles/objects/bag.json"
REPORT = "demo/scripts/build_obj_models/bag_report.json"
NAME = "手提电脑包 (Laptop Briefcase)"

# Nominal pattern dimensions. X is up, Y is left, Z is out of the front.
HEIGHT, WIDTH = 355.0, 450.0
DEPTH, GUSSET = 66.0, 54.0
CORNER, FILLET = 28.0, 12.0
SENSOR_SIDE, SENSOR_DEPTH = 26.0, 14.0
CONTACT = -SENSOR_DEPTH / 2
CX, CY, CZ = -4.0, 4.0, CONTACT - DEPTH / 2
HX, HY, HZ = HEIGHT / 2, WIDTH / 2, GUSSET / 2
TOP = CX + HX
INSET = FILLET + 1.6
FLAT = 24.0

SLIT, SLOT_WIDTH, SLOT_DEPTH = 43.0, 4.4, 2.1
WELT_HEIGHT = 56.0
PATCH_BASE, PATCH_HEIGHT = SLIT + WELT_HEIGHT, 32.0
PATCH_TOP = PATCH_BASE + PATCH_HEIGHT
PITCH, SPLAY = 136.0, 6.0
PATCH_WIDTH, PATCH_FLARE, PATCH_LIFT = 37.0, 3.0, 4.0
STRAP_WIDTH, STRAP_THICKNESS = 32.0, 4.0
LEG_Z, STACK = 32.0, 2.25
BEND, RISE = 43.0, 45.0
GRASP_X = TOP + RISE
CUFF_LENGTH, CUFF_HEIGHT, CUFF_DEPTH = 86.0, 23.0, 40.0
TAB_X, TAB_WIDTH, WIRE = TOP - 85.0, 23.0, 3.6
RING_RADIUS, BAR_OUT = 13.0, 2.0


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def rounded_rect(a, b, r, steps=2):
    """CCW section with half sizes a,b and true circular corner arcs."""
    arc = np.linspace(0, np.pi / 2, steps + 1)
    points = []
    for i, (s, t) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        theta = arc + i * np.pi / 2
        points.extend(zip(s * (a - r) + r * np.cos(theta),
                          t * (b - r) + r * np.sin(theta)))
    return np.asarray(points)


def quads(ids, wrap=False, loop=False):
    """Triangulate a rectangular index net, optionally periodic in either axis."""
    if loop:
        ids = np.vstack((ids, ids[0]))
    if wrap:
        ids = np.column_stack((ids, ids[:, 0]))
    a, b = ids[:-1, :-1].ravel(), ids[1:, :-1].ravel()
    c, d = ids[1:, 1:].ravel(), ids[:-1, 1:].ravel()
    return np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))


def loft(name, sections, loop=False):
    """Connect equally sampled rings. Cap open sweeps with shared rim indices."""
    sections = np.asarray(sections, dtype=float)
    v = sections.reshape(-1, 3)
    ids = np.arange(len(v)).reshape(sections.shape[:2])
    f = quads(ids, wrap=True, loop=loop)
    if not loop:
        for rim in (ids[0], ids[-1, ::-1]):
            cap = np.column_stack((rim, np.roll(rim, -1), np.full(len(rim), len(v))))
            v = np.vstack((v, v[rim].mean(axis=0)))
            f = np.vstack((f, cap))
    return name, v, f


def cord(name, path, axis, radius, loop=False, sides=6):
    """Sweep a round thread or wire, using a fixed binormal for the bend."""
    p = np.asarray(path, dtype=float)
    tangent = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    if not loop:
        tangent[0], tangent[-1] = p[1] - p[0], p[-1] - p[-2]
    cross = unit(np.cross(axis, tangent))
    t = np.arange(sides)[:, None] * (2 * np.pi / sides)
    section = np.cos(t) * axis + np.sin(t) * cross[:, None, :]
    return loft(name, p[:, None, :] + radius * section, loop)


def pad(x, y):
    """Distance from the median plane to either panel, before seam details."""
    def falloff(d, half):
        u = np.clip((np.abs(d) - FLAT) / (half - INSET - FLAT), 0.0, 1.0)
        return 1.0 - u ** 2

    return HZ + (DEPTH / 2 - HZ) * falloff(x - CX, HX) * falloff(y - CY, HY)


def body():
    # The outer three rows on each side map square corners to quarter disks.
    # Keeping the centre Cartesian gives the slit and sensor their own rows.
    ax, ay = HX - CORNER, HY - CORNER
    r = CORNER - INSET
    rim = r * np.sqrt(2.0) * np.sin(np.arange(1, 4) * np.pi / 12)
    xs = [CX - ax, CX - 108, CX - 60, CX - FLAT, 0, CX + FLAT,
          SLIT - 5, SLIT - SLOT_WIDTH / 2, SLIT - 0.8, SLIT + 0.8,
          SLIT + SLOT_WIDTH / 2, SLIT + 6, SLIT + WELT_HEIGHT / 2,
          PATCH_BASE, PATCH_TOP, CX + ax]
    ys = np.array([-ay, -161, -116, -75, -50, -FLAT, -CY, FLAT, 50, 75, 116, 161, ay])
    x, y = np.meshgrid(np.r_[-ax - rim[::-1], np.array(xs) - CX, ax + rim],
                       np.r_[-ay - rim[::-1], ys, ay + rim], indexing="ij")
    u, v = np.clip(x, -ax, ax), np.clip(y, -ay, ay)
    dx, dy = x - u, y - v
    x = u + dx * np.sqrt(1 - 0.5 * (dy / r) ** 2) + CX
    y = v + dy * np.sqrt(1 - 0.5 * (dx / r) ** 2) + CY
    ids = np.arange(x.size).reshape(x.shape)
    border = np.r_[ids[:-1, 0], ids[-1, :-1], ids[:0:-1, -1], ids[0, :0:-1]]
    xy = np.column_stack((x.ravel(), y.ravel()))
    radial = unit(xy[border] - np.column_stack((u.ravel() + CX, v.ravel() + CY))[border])
    outline = xy[border] + INSET * radial

    h = pad(x, y).ravel()
    h[border] = HZ
    cut = np.interp(np.abs(x - SLIT), [0, 0.8, SLOT_WIDTH / 2], [1, 1, 0])
    cut *= ease((HY - INSET - np.abs(y - CY)) / 13)
    front = np.column_stack((xy, CZ + h - SLOT_DEPTH * cut.ravel()))
    back = np.column_stack((xy, CZ - h))

    # A narrow valley and rolled piping, followed by a circular edge fillet.
    # These rings share edges with the panels, including at all four corners.
    profile = [(FILLET + d, HZ + z) for d, z in
               ((1.05, -0.45), (0.6, 0.55), (-0.2, 1.05),
                (-1.0, 0.55), (-1.5, -0.3))]
    for t in np.linspace(0, np.pi / 2, 6)[1:]:
        profile.append((FILLET * (1 - np.sin(t)), HZ - FILLET * (1 - np.cos(t))))

    # Shrink the recessed zipper and its centre coil into the lower binding.
    zip_weight = ease((outline[:, 0] - CX + HX - 35) / 95)
    track = [(d * (0.4 + 0.6 * zip_weight), z * (0.47 + 0.53 * zip_weight))
             for d, z in ((0, 6), (1.8, 4), (1.8, 2.5), (0.85, 1.6),
                          (1.45, 0), (0.85, -1.6), (1.8, -2.5), (1.8, -4), (0, -6))]
    rings = []
    for inset, z in profile + track + [(d, -z) for d, z in reversed(profile)]:
        line = outline - np.asarray(inset).reshape(-1, 1) * radial
        rings.append(np.column_stack((line, np.broadcast_to(CZ + z, len(border)))))
    middle = np.vstack(rings)
    side_ids = np.arange(len(middle)).reshape(-1, len(border)) + 2 * x.size
    side = quads(np.vstack((border, side_ids, border + x.size)), wrap=True)
    panel = quads(ids)
    return ("quilted_body", np.vstack((front, back, middle)),
            np.vstack((panel, panel[:, ::-1] + x.size, side)))


def pocket():
    # The folded lower lip overhangs the recess. A shallow step halfway up
    # the welt marks the return fold visible in the straight-on frames.
    profile = np.array([(2.4, -1.2), (1.1, 0.5), (1.1, 2.3), (1.9, 3.1),
                        (4, 3.3), (25, 2.6), (28, 2.25), (31, 2.45),
                        (WELT_HEIGHT - 2, 1.85), (WELT_HEIGHT, 0.8),
                        (WELT_HEIGHT, -1.2), (28, -1.2)])
    x = SLIT + profile[:, 0]
    end = HY - INSET
    sections = []
    for y in CY + np.linspace(-end, end, 17):
        z = CZ + pad(x, y) + profile[:, 1]
        sections.append(np.column_stack((x, np.full_like(x, y), z)))
    yield loft("pocket_welt", sections)
    for s, side in ((1, "left"), (-1, "right")):
        y = CY + s * (end - 59)
        path = [(SLIT + d, y, CZ + pad(SLIT + d, y) + dz)
                for d, dz in ((5, 3.25), (15, 2.94), (26, 2.63))]
        yield cord(side + "_bar_tack", path, (0, 0, 1), 0.52)


def anchor(sign, side, prefix):
    """Splayed patch sewn over the first few mm of webbing, with box-X tack."""
    def centre(x):
        return CY + side * (PITCH / 2 + SPLAY * (PATCH_TOP - x) / PATCH_HEIGHT)

    sections = []
    for t, bevel in ((0, 1), (0.04, 0.2), (0.12, 0), (0.5, 0),
                     (0.92, 0), (0.98, 0.25), (1, 0.95)):
        x = PATCH_BASE + t * PATCH_HEIGHT
        w = PATCH_WIDTH + (1 - t) * PATCH_FLARE
        section = rounded_rect(w / 2 - bevel, (PATCH_LIFT + 1) / 2 - bevel, 1.25)
        y = centre(x) + section[:, 0]
        z = CZ + sign * (pad(x, y) + (PATCH_LIFT - 1) / 2 + section[:, 1])
        sections.append(np.column_stack((np.full_like(y, x), y, z)))
    yield loft(prefix + "_patch", sections)

    def stitch(label, points, loop=False):
        line = []
        for dx, dy in points:
            x = PATCH_BASE + PATCH_HEIGHT / 2 + dx
            y = centre(x) + dy
            line.append((x, y, CZ + sign * (pad(x, y) + PATCH_LIFT - 0.05)))
        return cord(prefix + label, line, (0, 0, 1), 0.35, loop)

    a, b = PATCH_HEIGHT / 2 - 3, PATCH_WIDTH / 2 - 3
    yield stitch("_border", rounded_rect(a, b, 1.8, 1), True)
    for i in (1, -1):
        yield stitch("_cross_%d" % i, [(-a, -b * i), (a, b * i)])


def webbing(sign, name):
    # Roll the ribbon through 90 degrees while bringing the two legs together.
    # At the grip, the width spans Z and the two layers stack along X.
    section = rounded_rect(STRAP_WIDTH / 2, STRAP_THICKNESS / 2, 1.5)
    # A single diagonal across a twisting 32 mm face can cut through the
    # opposite face of the ribbon. Subdivide both broad sides of the section.
    w, d = np.vstack([
        np.linspace(p, q, 3, endpoint=False) if abs(p[0] - q[0]) > STRAP_WIDTH / 2 else p
        for p, q in zip(section, np.roll(section, -1, axis=0))
    ]).T
    half = []
    straight = PITCH / 2 - BEND
    for x, lift in ((PATCH_TOP - 5, 1.0), (PATCH_TOP, 1.8),
                    (PATCH_TOP + 9, 3.0), (TOP - 12, None)):
        y = CY - PITCH / 2 + w
        offset = LEG_Z if lift is None else pad(x, y) + lift
        half.append(np.column_stack((np.full_like(w, x), y, CZ + sign * offset + d)))
    for t in np.linspace(0, np.pi / 2, 17):
        roll = np.pi / 2 * ease((t - 0.10) / 1.03)
        separation = LEG_Z + (STACK - LEG_Z) * ease(t / 1.35)
        layer = sign * separation + d
        radius = BEND - w * np.cos(roll) + layer * np.sin(roll)
        half.append(np.column_stack((GRASP_X - BEND + radius * np.sin(t),
                                     CY - straight - radius * np.cos(t),
                                     CZ + w * np.sin(roll) + layer * np.cos(roll))))
    other = np.array(half[::-1])
    other[:, :, 1] = 2 * CY - other[:, :, 1]
    return loft(name, np.concatenate((half, other)))


def grip():
    """An open-ended padded sleeve with a curved bore, rolled lips and end ribs."""
    end = CUFF_LENGTH / 2
    outer = [(0, -1.8), (1.3, -0.15), (3, 0), (4.5, -0.75),
             (6, -0.1), (12, -0.5), (24, -0.2)]
    rings = []

    def ring(y, a, b, r):
        sag = BEND - np.sqrt(BEND ** 2 - max(0, abs(y) - (PITCH / 2 - BEND)) ** 2)
        dx, dz = rounded_rect(a, b, r, 3).T
        return np.column_stack((GRASP_X - sag + dx, np.full_like(dx, CY + y), CZ + dz))

    stations = [(u - end, d) for u, d in outer] + [(0, 0)]
    stations += [(end - u, d) for u, d in reversed(outer)]
    for y, d in stations:
        rings.append(ring(y, CUFF_HEIGHT / 2 + d, CUFF_DEPTH / 2 + d, 7.5))
    for y in (end, end - 4, end - 10, 24, -24, 10 - end, 4 - end, -end):
        bore = STACK + STRAP_THICKNESS / 2 - 0.13 + 1.83 * ease((abs(y) - 30) / 13)
        rings.append(ring(y, bore, STRAP_WIDTH / 2 + 0.45, 2.0))
    return loft("padded_grip_sleeve", rings, loop=True)


def hardware(side, label):
    # Fold the tab over the shoulder of the gusset and down around the D bar.
    dx, dr = rounded_rect(TAB_WIDTH / 2, 1.55, 1.15).T
    sections = []
    for t in np.linspace(0, np.pi / 2, 7):
        r = FILLET + 0.9 + dr
        y = CY + side * (HY - FILLET + r * np.sin(t))
        z = CZ + HZ - FILLET + r * np.cos(t)
        sections.append(np.column_stack((TAB_X + dx, y, z)))
    for z, lift in ((9, 1), (5, 2.3), (2, 3.5), (-1, 2.4), (-4, 0.9)):
        y = CY + side * (HY + lift + dr)
        sections.append(np.column_stack((TAB_X + dx, y, np.full_like(y, CZ + z))))
    yield loft(label + "_tab", sections)

    r = RING_RADIUS
    arc = np.linspace(0, np.pi, 15)
    d_path = [(-r + 3, 0), (r - 3, 0), (r - 1, 0.65), (r, 2)]
    d_path.extend(zip(r * np.cos(arc), 5 + r * np.sin(arc)))
    d_path.extend([(-r, 2), (-r + 1, 0.65)])
    line = [(TAB_X + x, CY + side * (HY + BAR_OUT + 0.8 * u), CZ + 2 - 0.6 * u)
            for x, u in d_path]
    yield cord(label + "_D_ring", line, (0, 0.6 * side, 0.8), WIRE / 2, True, 8)

    # Park the sliders on opposite sides of the tabs, as in orbits 01 and 04.
    sx = TAB_X + side * 23
    sections = []
    for lift, bevel in ((-2.1, 1), (-0.4, 0), (2.5, 0), (3.5, 1)):
        x, z = rounded_rect(7 - bevel, 4.7 - bevel, 2).T
        y = np.full_like(x, CY + side * (HY + lift))
        sections.append(np.column_stack((sx + x, y, CZ + z)))
    yield loft(label + "_slider", sections)

    sections = []
    for a, b, radius, h in ((11, 4.5, 3.3, -1), (11, 4.5, 3.3, 1),
                             (7.6, 2.1, 1.7, 1), (7.6, 2.1, 1.7, -1)):
        x, z = rounded_rect(a, b, radius, 3).T
        y = CY + side * (HY + 3.5 + 0.32 * (11 + x) + h)
        sections.append(np.column_stack((sx + side * (x + 11), y, CZ + z)))
    yield loft(label + "_pull_eye", sections, loop=True)


def parts():
    yield body()
    yield from pocket()
    for sign, panel in ((1, "front"), (-1, "back")):
        for side, label in ((1, "left"), (-1, "right")):
            yield from anchor(sign, side, panel + "_" + label)
        yield webbing(sign, panel + "_handle")
    yield grip()
    for side, label in ((1, "left"), (-1, "right")):
        yield from hardware(side, label)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_topology(name, count, faces):
    """Every directed edge occurs once, with a reverse, in a single vertex fan."""
    links = [{} for _ in range(count)]
    for i, j, k in faces.tolist():
        for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
            require(b not in links[a], name + ": duplicate directed edge")
            links[a][b] = c
    for fan in links:
        require(fan and fan.keys() == set(fan.values()), name + ": open edge")
        start = current = next(iter(fan))
        for step in range(len(fan)):
            current = fan[current]
            if current == start:
                break
        require(step + 1 == len(fan), name + ": non-manifold vertex")
    seen, todo = {0}, [0]
    while todo:
        for i in links[todo.pop()]:
            if i not in seen:
                seen.add(i)
                todo.append(i)
    require(len(seen) == count, name + ": disconnected solid")


def validate(name, mm, faces):
    # Quantize first, then accumulate areas, volumes and angles in float64.
    vertices = (mm / 1000.0).astype(np.float32)
    v = vertices.astype(np.float64)
    require(np.isfinite(v).all() and v.shape[1] == 3, name + ": invalid coordinates")
    require(faces.ndim == 2 and faces.shape[1] == 3 and faces.min() >= 0
            and faces.max() < len(v), name + ": invalid triangle indices")
    check_topology(name, len(v), faces)
    a, b, c = v[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    area2 = np.linalg.norm(cross, axis=1)
    require(area2.min() > 2e-11, name + ": degenerate triangle")
    volume = np.sum((a - v.mean(axis=0)) * cross) / 6
    if volume < 0:
        faces, cross, volume = faces[:, [0, 2, 1]], -cross, -volume
    require(np.isfinite(volume) and volume > 0, name + ": non-positive volume")
    # With consistent edge winding on one closed solid, the positive sign
    # fixes the global orientation. Check each corner normal against its face.
    fn = cross / area2[:, None]
    normals = np.zeros_like(v)
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        p = v[faces[:, i]]
        dot = np.sum((v[faces[:, j]] - p) * (v[faces[:, k]] - p), axis=1)
        np.add.at(normals, faces[:, i], fn * np.arctan2(area2, dot)[:, None])
    normals = unit(normals).astype(np.float32)
    alignment = np.einsum("fij,fj->fi", normals[faces], fn)
    require(np.isfinite(normals).all() and alignment.min() > 0, name + ": inward normal")
    stats = dict(name=name, vertices=len(v), faces=len(faces), watertight=True,
                 boundary_edges=0, outward_winding=True, signed_volume_cm3=float(volume * 1e6),
                 min_triangle_area_m2=float(area2.min() / 2),
                 min_corner_normal_dot=float(alignment.min()))
    return vertices, normals, faces, stats


def check_contact(vertices, normals, faces):
    v = vertices.astype(np.float64)
    half, z = SENSOR_SIDE / 2000, CONTACT / 1000
    inside = (np.abs(v[:, :2]) <= half + 1e-9).all(axis=1)
    require(inside.any() and v[inside, 2].max() <= -0.0068, "TB100 vertex intrusion")
    origin = np.flatnonzero((v[:, :2] == 0).all(axis=1))
    require(len(origin) > 0, "missing contact vertex")
    i = origin[np.argmax(v[origin, 2])]
    require(abs(v[i, 2] - z) < 1e-8 and np.allclose(normals[i], [0, 0, 1], atol=1e-6),
            "TB100 base is not flush or is tilted")

    # Conservative triangle boxes also catch overhangs with all vertices
    # outside the footprint. The entire front patch must be planar.
    tri = v[faces]
    xy = tri[:, :, :2]
    near = tri[((xy.min(axis=1) <= half) & (xy.max(axis=1) >= -half)).all(axis=1)]
    high = near[:, :, 2].max()
    require(high <= z + 1e-8, "triangle crosses the TB100 base")
    cross = np.cross(near[:, 1] - near[:, 0], near[:, 2] - near[:, 0])
    front = near[cross[:, 2] > 0]
    require(len(front) and np.max(np.abs(front[:, :, 2] - z)) < 1e-8,
            "non-planar front within TB100 footprint")
    xy = front[:, :, :2]
    edge = np.roll(xy, -1, axis=1) - xy
    for x in (-half, 0, half):
        for y in (-half, 0, half):
            d = [x, y] - xy
            signed = edge[:, :, 0] * d[:, :, 1] - edge[:, :, 1] * d[:, :, 0]
            require((signed >= -1e-14).all(axis=1).any(), "gap under TB100")
    return dict(tb100_front_surface_z_m=round(float(v[i, 2]), 9),
                tb100_front_normal=normals[i].tolist(),
                tb100_footprint_clearance_mm=round(float((z - high) * 1000), 6))


def build_mesh():
    vertices, normals, faces, components = [], [], [], []
    offset = 0
    for part in parts():
        v, n, f, stats = validate(*part)
        vertices.append(v)
        normals.append(n)
        faces.append(f + offset)
        components.append(stats)
        offset += len(v)
    v, n, f = map(np.vstack, (vertices, normals, faces))
    require(4000 <= len(f) <= 16000, "triangle count outside budget")
    bounds = np.array([v.min(axis=0), v.max(axis=0)], dtype=float)
    stats = dict(vertex_count=len(v), face_count=len(f), component_count=len(components),
                 components=components, bounds_m=bounds.round(9).tolist(),
                 extents_mm=((bounds[1] - bounds[0]) * 1000).round(4).tolist(),
                 watertight=True, boundary_edges=0, **check_contact(v, n, f))
    return v, n, f, stats


def write_obj(path, vertices, normals, faces):
    with path.open("w", encoding="ascii", newline="\n") as stream:
        for tag, rows in (("v", vertices), ("vn", normals)):
            for row in rows:
                stream.write(tag + " " + " ".join(map(str, row)) + "\n")
        for i, j, k in faces + 1:
            stream.write(f"f {i}//{i} {j}//{j} {k}//{k}\n")


def calibration_proof():
    # Least-squares inverse homography from orbit_00 hole centres. Coordinates
    # on this intermediate plane increase right/down, unlike the sensor axes.
    matrix = np.array([[0.436945955, -0.012401339, -410.482877],
                       [-0.016123774, 0.484263844, -18.741820],
                       [-0.0000195444882, 0.000118538836, 1.0]])

    def span(p, q):
        rays = np.array([p + [1], q + [1]]) @ matrix.T
        a, b = rays[:, :2] / rays[:, 2:]
        return float(np.linalg.norm(b - a))

    ticks = ([744, 937], [732, 1393])
    scale = 150.0 / span(*ticks)
    segments = {
        "ruler_graduations": ticks,
        "acrylic_body": ([740, 923], [727, 1409]),
        "tb100_lid_width": ([208, 906], [284, 906]),
        "tb100_lid_height": ([247, 869], [244, 944]),
        "body_height": ([250, 436], [250, 1438]),
        "half_width_from_handle_axis": ([265, 911], [898, 911]),
        "sensor_to_handle_axis": ([251, 911], [265, 911]),
        "sensor_to_slit": ([250, 911], [250, 786]),
        "welt_height": ([250, 631], [250, 786]),
        "handle_pitch": ([73, 548], [453, 552]),
        "patch_width": ([401, 550], [500, 550]),
        "patch_height": ([453, 552], [460, 634]),
        "grip_centre_rise": ([250, 436], [250, 327]),
        "grip_length": ([150, 344], [383, 326]),
        "tab_below_top": ([870, 470], [870, 702]),
    }
    readings = {}
    for key, (p, q) in segments.items():
        length = span(p, q)
        readings[key] = dict(endpoints_px=[p, q], pixels=round(float(np.linalg.norm(
            np.subtract(p, q))), 2), table_projection_mm=round(length, 3),
            front_plane_mm=round(scale * length, 3))
    # Estimate the effect of dropping from the padded face to the gusset.
    # The effective camera height is approximate, not an intrinsic calibration.
    camera_height = 490.0
    edge_scale = scale + (DEPTH / 2 - HZ + FILLET) / camera_height
    h = span(*segments["body_height"])
    w = 2 * span(*segments["half_width_from_handle_axis"])
    return {
        "method": "Manual landmarks in original 1080x1920 frames, pixels from top left. "
                  "Dimensions are nominal CAD estimates. Decimal places document the arithmetic.",
        "breadboard": {
            "pitch_mm": 25.0, "orbit_00_pixel_to_table_mm": matrix.tolist(),
            "check_endpoints_px": [[941.6, 69.8], [982.5, 1508.2]], "intervals": 24,
            "expected_mm": 600.0, "recovered_mm": round(span([941.6, 69.8], [982.5, 1508.2]), 3),
            "parallax": "Divide homogeneous coordinates by the third coordinate. Table spans "
                        "overestimate raised lengths. Multiply by 150 / rectified tick span "
                        "to transfer the metric to the front fabric."
        },
        "ZAKKALAND": {
            "graduated_mm": 150.0, "approx_acrylic_mm": 160.0,
            "front_to_table_span_ratio": scale,
            "orbit_00_graduated_px_per_mm": readings["ruler_graduations"]["pixels"] / 150,
            "orbit_03_acrylic_endpoints_px": [[961, 492], [985, 906]],
            "orbit_04_acrylic_endpoints_px_approx": [[426, 937], [248, 1648]],
            "orbit_04_mean_px_per_mm": round(float(np.hypot(178, 711) / 160), 3),
            "interpretation": "The oblique views show the right gusset below the ruler. "
                              "Their local pixel scales cannot be transferred to orbit_00."
        },
        "TB100": {
            "housing_mm": [SENSOR_SIDE, SENSOR_SIDE, SENSOR_DEPTH],
            "approx_lid_width_height_px": {"orbit_00": [76, 75], "orbit_03": [78, 57],
                                           "orbit_07": [98, 100], "orbit_11": [81, 79]},
            "orbit_00_ruler_scaled_lid_error_mm": [
                round(readings[key]["front_plane_mm"] - SENSOR_SIDE, 3)
                for key in ("tb100_lid_width", "tb100_lid_height")],
            "uncorrected_lid_ratio_checks_mm": {
                "orbit_00_height_1002px": round(1002 * SENSOR_SIDE / 75, 2),
                "orbit_00_width_twice_633px": round(2 * 633 * SENSOR_SIDE / 76, 2),
                "orbit_11_height_1055px": round(1055 * SENSOR_SIDE / 79, 2)
            },
            "mount": "The housing base and ruler rest on the same fabric plane. The visible "
                     "lid is 14 mm higher. Treat its edges as a local cross-check, with "
                     "foreshortening strongest in orbit_03.",
            "slit_checks_mm": {"closeup": round(370 * 26 / 239, 2),
                               "orbit_07": round(150 * 26 / 100, 2),
                               "orbit_11": round(125 * 26 / 79, 2)},
            "slit_method": "Lid-centre to slit pixels times 26 divided by apparent lid height. "
                           "The orbit_00 fabric-base estimate includes the lid-to-base shift."
        },
        "orbit_00_measurements": readings,
        "silhouette": {
            "height_width_if_all_on_front_mm": [round(h * scale, 2), round(w * scale, 2)],
            "approx_camera_height_mm": camera_height,
            "camera_model": "Approximate pinhole fit to the grid with image centre (540,960) "
                            "and effective focal length about 1260 px from the oblique views.",
            "inferred_face_elevation_mm": round(camera_height * (1 - scale), 1),
            "edge_scale": edge_scale,
            "height_width_at_fillet_tangent_mm": [round(h * edge_scale, 2), round(w * edge_scale, 2)],
            "adopted_height_width_mm": [HEIGHT, WIDTH],
            "reasoning": "Double the visible right half about the handle axis. The left edge "
                         "is cropped in orbit_00. Orbit_11 shows the opposite half. The outer "
                         "contour lies between the front plane and the gusset tangent, modelled "
                         "18 mm lower. The edge ratio adds 18 / 490 to the front ratio.",
            "mount_offset": "The raw vertical midpoint is 937 px versus the base near 911 px. "
                            "Rectification gives almost equal distances to both edges. Use a "
                            "small positive X offset within this spread. The base is about "
                            "14 px right of the projected handle axis, hence negative Y.",
            "uncertainty": "Allow roughly 10 mm for the soft outline and several mm for the "
                           "mount centre. The crown, back, fillets, hardware and strap thickness "
                           "are inferred from the oblique silhouettes and symmetry."
        }
    }


def dimensions():
    return dict(
        body_height=HEIGHT, body_width=WIDTH, edge_gusset_thickness=GUSSET,
        max_pillow_thickness=DEPTH, crown_per_face=(DEPTH - GUSSET) / 2,
        corner_radius=CORNER, edge_fillet_radius=FILLET,
        overall_height_including_handles=HEIGHT + RISE + CUFF_HEIGHT / 2,
        pocket=dict(slit_x=SLIT, slit_width=SLOT_WIDTH, recess=SLOT_DEPTH,
                    welt_height=WELT_HEIGHT, welt_span=WIDTH - 2 * INSET,
                    welt_top_x=PATCH_BASE, lip_lift=3.3),
        anchor_patches=dict(count=4, height=PATCH_HEIGHT, upper_width=PATCH_WIDTH,
                            lower_width=PATCH_WIDTH + PATCH_FLARE, lift=PATCH_LIFT,
                            upper_centres_xy=[[PATCH_TOP, CY + s * PITCH / 2] for s in (1, -1)],
                            lower_centres_xy=[[PATCH_BASE, CY + s * (PITCH / 2 + SPLAY)]
                                              for s in (1, -1)]),
        handles=dict(anchor_spacing=PITCH, arch_centre_rise=RISE,
                     padded_apex_rise=RISE + CUFF_HEIGHT / 2, strap_width=STRAP_WIDTH,
                     strap_thickness=STRAP_THICKNESS, bend_radius=BEND,
                     leg_z_separation=2 * LEG_Z, grip_z_separation=0,
                     stacked_layer_spacing_x=2 * STACK,
                     grip_size_xyz=[CUFF_HEIGHT, CUFF_LENGTH, CUFF_DEPTH]),
        side_hardware=dict(tab_width=TAB_WIDTH, below_top=TOP - TAB_X, ring_wire_diameter=WIRE,
                           ring_bar_centres_xyz=[[TAB_X, CY + s * (HY + BAR_OUT), CZ + 2]
                                                 for s in (1, -1)],
                           ring_outer_height=2 * RING_RADIUS + WIRE,
                           slider_x_left_right=[TAB_X + 23, TAB_X - 23]))


def make_metadata(stats):
    bounds = np.array(stats["bounds_m"])
    centre = [CX / 1000, CY / 1000, CZ / 1000]
    grasp = [GRASP_X / 1000, CY / 1000, CZ / 1000]
    offsets = dict(body_geometric_center_m=centre,
                   full_mesh_bbox_center_m=bounds.mean(axis=0).round(9).tolist(),
                   top_handle_grasp_center_m=grasp,
                   tb100_contact_surface_point_m=[0.0, 0.0, CONTACT / 1000])
    frame = {
        "origin": "Geometric centre of the TB100 aluminium housing", "origin_m": [0, 0, 0],
        "front_fabric_surface_z_mm": CONTACT, "tb100_offset_from_body_center_mm": [-CX, -CY, -CZ],
        "+X": "Up toward the white JST connector, top zipper and handles",
        "+Y": "Left when facing the bag upright, toward the Bluetooth board",
        "+Z": "Out through the aluminium lid, away from the fabric",
        "handedness": "right-handed, +X cross +Y = +Z",
        "axis_references": ["tb100_zoom.png", "tb100_closeup.jpg", "sheet_upright_bag.jpg"]
    }
    report = dict(object_id="bag", name=NAME, scale_calibration_proof=calibration_proof(),
                  dimensions_mm=dimensions(), coordinate_frame=frame, key_offsets_m=offsets,
                  mesh_stats=stats)
    zero = [0.0, 0.0, 0.0]
    notes = (
        f"Grey laptop briefcase, {WIDTH:g} mm wide, {HEIGHT:g} mm high, "
        f"{GUSSET:g} mm at gusset and {DEPTH:g} mm over padding. "
        "Scaled from the 150 mm ZAKKALAND graduations (~160 mm acrylic), "
        "26 x 26 x 14 mm TB100 and perspective-corrected 25 mm table grid. "
        "OBJ in metres in {S}, origin at TB100 housing centre, fabric flush at z=-0.007 m. "
        "+X up to JST and handles, +Y left when facing the upright bag, +Z out of the lid. "
        f"Body centre {centre} m and padded grip centre {grasp} m in {{S}}."
    )
    profile = dict(profile_id="bag", name=NAME, R_sensor_from_obj=np.eye(3).tolist(),
                   euler_deg=zero, r_O_to_S=zero, lever_arm_sensor_m=zero, mesh_path=OBJ,
                   mesh_scale=1.0, dock_position=None, default_touch_offset_obj_m=zero, notes=notes)
    return profile, report


def main():
    # Use the actual application loader without leaving bytecode in the project.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "demo"))
    from backend.kinematics.calibration import ObjectMountingProfile

    vertices, normals, faces, stats = build_mesh()
    profile, report = make_metadata(stats)
    rotation = np.asarray(profile["R_sensor_from_obj"])
    require(np.array_equal(np.cross(rotation[:, 0], rotation[:, 1]), rotation[:, 2])
            and np.linalg.det(rotation) == 1, "invalid sensor frame")
    profile_text, report_text = [
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        for data in (profile, report)
    ]
    loaded = ObjectMountingProfile.from_dict(json.loads(profile_text))
    require(loaded.to_dict() == profile, "ObjectMountingProfile round-trip failed")
    require(json.loads(report_text) == report, "report round-trip failed")
    for path in (OBJ, PROFILE, REPORT):
        (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    write_obj(ROOT / OBJ, vertices, normals, faces)
    (ROOT / PROFILE).write_text(profile_text, encoding="utf-8")
    (ROOT / REPORT).write_text(report_text, encoding="utf-8")
    print(f"bag: {len(vertices)} vertices, {len(faces)} faces, {stats['component_count']} solids")


if __name__ == "__main__":
    main()
