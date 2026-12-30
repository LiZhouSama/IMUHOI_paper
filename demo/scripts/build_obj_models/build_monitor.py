"""Dell 5:4 desktop LCD, object 6. Build in mm, export in the TB100 frame in m.

Run without arguments to write the OBJ, profile and measurement report.
--check runs the same construction, serialization and checks entirely in memory.
--tilt-deg changes the screen pose about the fixed horizontal hinge.
"""
from __future__ import annotations

import argparse
import io
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import trimesh


REPO_ROOT = Path(__file__).resolve().parents[3]
OBJ = "demo/profiles/meshes/monitor.obj"
PROFILE = "demo/profiles/objects/monitor.json"
REPORT = "demo/scripts/build_obj_models/monitor_report.json"
TB = np.array([26.0, 26.0, 14.0])
MOUNT = -TB[2] / 2
PITCH = 25.0


@dataclass(frozen=True)
class Dimensions:
    # Heights in this table are above the breadboard. Depths increase rearward.
    imu_height: float = 193.0
    case_width: float = 412.0
    case_height: float = 342.0
    lcd_height: float = 301.0
    chin: float = 24.0
    recess: float = 4.6
    rim_depth: float = 21.0
    plateau_depth: float = 57.0
    plateau_width: float = 234.0
    plateau_height: float = 200.0
    vesa_side: float = 120.0
    vesa_recess: float = 3.0
    hinge_height: float = 237.0
    hinge_z: float = -63.0
    front_to_axis: float = 65.0
    hinge_radius: float = 16.0
    column_width: float = 78.0
    column_flat: float = 66.0
    column_depth: float = 17.0
    window_low: float = 88.0
    window_high: float = 136.0
    window_width: float = 22.0
    base_width: float = 285.0
    base_depth: float = 149.0
    base_height: float = 12.0
    base_rear_z: float = float(MOUNT)  # ruler clears the heel down to the table
    heel_width: float = 54.0
    toe_run: float = 40.0
    toe_inset: float = 35.0
    notch_width: float = 66.0
    notch_depth: float = 77.0

    @property
    def lcd_width(self):
        return self.lcd_height * 5 / 4

    @property
    def lcd_x(self):
        return self.chin + (self.lcd_height - self.case_height) / 2

    @property
    def pivot(self):
        return np.array([self.hinge_height - self.imu_height, 0.0, self.hinge_z])


D = Dimensions()
DEFAULT_TILT = 10.0
# Single-file OBJ vertex colours, no external textures or MTL.
CASE = (42, 43, 46)
EDGE = (55, 56, 59)
BEZEL = (49, 50, 52)
GLASS = (36, 38, 41)
SHADOW = (16, 17, 19)
SILVER = (173, 174, 170)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


class Display:
    """Panel coordinates (up, front-view right, rear), front rim at depth zero."""

    def __init__(self, tilt):
        self.tilt = tilt
        t = math.radians(tilt)
        c, s = math.cos(t), math.sin(t)
        self.R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        self.front = -self.R[:, 2]

    def __call__(self, xyz):
        return (np.asarray(xyz) - [0, 0, D.front_to_axis]) @ self.R.T + D.pivot


def rounded_rect(a, b, radius, steps):
    """CCW rectangular loop, half extents a,b, starting on the +u side."""
    require(0 < radius < min(a, b), "Invalid corner radius")
    theta = (np.arange(4)[:, None] + np.linspace(0, 1, steps + 1)) * (np.pi / 2)
    centres = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [a - radius, b - radius]
    arc = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    return (centres[:, None, :] + radius * arc).reshape(-1, 2)


class Shell:
    """Indexed rings. Each edge is shared even at vents and around the window."""

    def __init__(self, name):
        self.name = name
        self.vertices = []
        self.colours = []
        self.faces = []

    def add(self, points, colour):
        p = np.atleast_2d(points)
        ids = np.arange(len(p)) + len(self.vertices)
        self.vertices.extend(p)
        self.colours.extend(np.broadcast_to(colour, p.shape))
        return ids

    def xyz(self, ids):
        return np.array([self.vertices[i] for i in ids])

    def quad(self, a, b, c, d):
        self.faces.extend([(a, b, c), (a, c, d)])

    def link(self, a, b, skip=()):
        require(len(a) == len(b), "Unequal ring sizes")
        for i in range(len(a)):
            if i not in skip:
                j = (i + 1) % len(a)
                self.quad(a[i], a[j], b[j], b[i])

    def cap(self, loop, reverse=False, centre=None, colour=None):
        if centre is None:
            centre = self.xyz(loop).mean(axis=0)
        if colour is None:
            colour = self.colours[loop[0]]
        c = self.add(centre, colour)[0]
        ids = loop[::-1] if reverse else loop
        self.faces.extend((c, a, b) for a, b in zip(ids, np.roll(ids, -1)))

    def frame(self, quad, loop):
        """Annulus from (--,+-,++,-+) corners to a rounded inner boundary."""
        q = np.roll(quad, -2)
        arcs = loop.reshape(4, -1)
        for i, arc in enumerate(arcs):
            j = (i + 1) % 4
            self.faces.extend((q[i], b, a) for a, b in zip(arc, arc[1:]))
            self.quad(q[i], q[j], arcs[j, 0], arc[-1])

    def loft(self, rings, centre=None):
        self.cap(rings[0], reverse=True, centre=centre)
        for a, b in zip(rings, rings[1:]):
            self.link(a, b)
        self.cap(rings[-1])

    def finish(self, transform=None):
        v = np.asarray(self.vertices)
        if transform is not None:
            v = transform(v)
        # Freeze the actual delivered precision before any topology or area tests.
        self.vertices = np.asarray(v * 0.001, dtype=np.float32)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        self.colours = np.asarray(self.colours, dtype=np.float64) / 255.0
        require(np.isfinite(self.vertices).all(), self.name + " has nonfinite positions")
        m = trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=False)
        if m.volume < 0:
            self.faces = self.faces[:, ::-1].copy()
            m = trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=False)
        require(m.is_watertight and m.is_winding_consistent and m.volume > 0,
                self.name + " must be a closed, consistently outward solid")
        require(np.isfinite(m.face_normals).all() and m.area_faces.min() > 1e-13,
                self.name + " has a degenerate triangle")
        require(len(np.unique(self.vertices, axis=0)) == len(self.vertices),
                self.name + " has duplicate vertices")
        self.mesh = m
        return self


def section(shell, previous, h, w, r, z, colour, x=0, y=0, steps=6):
    xy = rounded_rect(h / 2, w / 2, r, steps) + [x, y]
    loop = shell.add(np.column_stack((xy, np.full(len(xy), z))), colour)
    if previous is not None:
        shell.link(previous, loop)
    return loop


def flank_axes(shell, q):
    a, b, c, d = shell.xyz(q)
    u = (b - a) / np.linalg.norm(b - a)
    origin = (a + b) * 0.5
    span = (c + d) * 0.5 - origin
    length = np.linalg.norm(span)
    normal = np.cross(u, span / length)
    return origin, u, span, length, normal


def vent_bank(shell, q, count):
    """Tile a trapezoid with independent blind slots. Shorten slots at the mitres."""
    o, u, span, length, normal = flank_axes(shell, q)
    a, b, c, d = shell.xyz(q)
    outer, inner = np.linalg.norm(a - b) / 2, np.linalg.norm(c - d) / 2
    half = outer - 0.18 * (outer - inner) - 1.5
    width = 2 * half / count
    edges = np.linspace(-half, half, count + 1)
    stop = np.minimum(0.94, (outer - 1.5 - np.abs(edges)) / (outer - inner))
    start = 0.045
    low = shell.add(o + edges[:, None] * u + start * span, CASE)
    high = shell.add(o + edges[:, None] * u + stop[:, None] * span, CASE)

    # Join the subdivided inner contour to the four original, unsplit edges.
    k = int(np.argmax(stop))
    paths = [low, [low[-1], *high[:count - k - 1:-1]],
             high[k:count - k + 1][::-1], [*high[k::-1], low[0]]]
    for side, path in enumerate(paths):
        left, right = q[side], q[(side + 1) % 4]
        mid = len(path) // 2
        shell.faces.append((left, right, path[mid]))
        for i, (p, r) in enumerate(zip(path, path[1:])):
            shell.faces.append((left if i < mid else right, r, p))

    # Each groove has its own chamfer, dark well and end radii.
    for i in range(count):
        t0, t1 = 0.080, min(stop[i], stop[i + 1]) - 0.035
        half_length = (t1 - t0) * length / 2
        centre = o + u * (edges[i] + width / 2) + span * ((t0 + t1) / 2)
        loops = []
        for radius, shrink, depth, rgb in [(1.28, 0, 0, CASE), (0.92, 0.42, 1.9, (9, 10, 12))]:
            uv = rounded_rect(radius, half_length - shrink, radius * 0.88, 2)
            points = centre + uv[:, :1] * u + uv[:, 1:] * (span / length) - depth * normal
            loops.append(shell.add(points, rgb))
        shell.frame([low[i], low[i + 1], high[i + 1], high[i]], loops[0])
        shell.link(*loops)
        shell.cap(loops[1])


def io_bay(shell, q):
    o, u, span, length, normal = flank_axes(shell, q)
    centre = o + 0.52 * span
    last = None
    for inset, depth, colour in [(0, 0, CASE), (1.5, 1.4, EDGE), (2.5, 5.6, SHADOW),
                                 (3.3, 6.2, (26, 27, 29))]:
        uv = rounded_rect(97 - inset, 0.30 * length - inset, 4 - 0.7 * inset, 4)
        points = centre + uv[:, :1] * u + uv[:, 1:] * (span / length) - depth * normal
        loop = shell.add(points, colour)
        if last is None:
            shell.frame(q, loop)
        else:
            shell.link(last, loop)
        last = loop
    shell.cap(last)


def nameplate(name, panel, centre, right, up, height, ink):
    """Raised, symmetric badge. The lettering is vertex colour within its face."""
    shell = Shell(name)
    # Read left to right on each face. The E is canted on the original badge.
    rows = [
        "####.. ...##.. #..... #.....",
        "#####. ..##... #..... #.....",
        "##..## .##..#. #..... #.....",
        "##..## ##..##. #..... #.....",
        "##..## .####.. #..... #.....",
        "##..## ..##..# #..... #.....",
        "#####. ...###. ###### ######",
        "####.. ....#.. ###### ######",
    ]
    marks = np.pad(np.array([list(row) for row in rows[::-1]]) == "#", 1)
    ny, nx = marks.shape
    u, v = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny))
    normal = np.cross(right, up)
    edge = np.abs(u * v) == 1
    u[edge] *= 0.987
    v[edge] *= 0.955
    xy = height / 2 * (3.8 * u[..., None] * right + v[..., None] * up)
    colours = np.where(marks[..., None], ink, CASE)
    face = shell.add((centre + xy + 0.72 * normal).reshape(-1, 3),
                     colours.reshape(-1, 3)).reshape(ny, nx)
    for row, nxt in zip(face, face[1:]):
        for i in range(nx - 1):
            shell.quad(row[i], row[i + 1], nxt[i + 1], nxt[i])
    border = np.r_[face[0, :-1], face[:-1, -1], face[-1, :0:-1], face[:0:-1, 0]]
    foot = shell.add(centre + 1.024 * (shell.xyz(border) - centre) - 1.12 * normal, CASE)
    shell.link(foot, border)
    shell.cap(foot, reverse=True)
    return shell.finish(panel)


def display_case(panel):
    shell = Shell("lcd_bezel_and_vented_case")
    last = None
    for lip, depth, rgb in [(0, D.recess, GLASS), (0.55, D.recess, SHADOW),
                            (0.90, D.recess - 0.48, SHADOW), (2.5, 0.65, (29, 30, 33)),
                            (3.3, 0, EDGE)]:
        last = section(shell, last, D.lcd_height + 2 * lip, D.lcd_width + 2 * lip,
                       1.2 + 0.38 * lip, depth, rgb, D.lcd_x)
        if lip == 0:
            shell.cap(last, reverse=True, colour=(42, 44, 47))

    # Front chamfer, mould split, side grip and the rear rim.
    for inset, r, depth, rgb in [(2.1, 3.1, 0, BEZEL), (0.6, 4.2, 0.8, EDGE),
                                 (0, 4.8, 1.8, BEZEL), (0, 4.8, 4.5, BEZEL),
                                 (0.7, 4.3, 4.95, SHADOW), (0.7, 4.3, 5.55, SHADOW),
                                 (0, 4.8, 6, CASE), (0, 4.8, D.rim_depth - 1.8, CASE),
                                 (1.4, 5, D.rim_depth, EDGE)]:
        last = section(shell, last, D.case_height - 2 * inset, D.case_width - 2 * inset,
                       r, depth, rgb)

    shoulder = section(shell, None, D.plateau_height + 10, D.plateau_width + 10,
                       13, D.plateau_depth - 1.2, CASE)
    straights = [6, 13, 20, 27]  # last sample of each corner
    shell.link(last, shoulder, skip=straights)
    for side, i in enumerate(straights):
        j = (i + 1) % len(last)
        q = [last[i], last[j], shoulder[j], shoulder[i]]
        if side == 1:
            io_bay(shell, q)
        else:
            vent_bank(shell, q, 47 if side == 3 else 39)
        if side == 3:
            o, right, span, length, _ = flank_axes(shell, q)
            rear_badge = nameplate("rear_badge", panel, o + 0.52 * span,
                                   -right, -span / length, 26.0, (82, 83, 85))

    last = section(shell, shoulder, D.plateau_height, D.plateau_width, 11,
                   D.plateau_depth, CASE)
    for inset, depth, rgb in [(0, 0, CASE), (0.8, 0.65, SHADOW),
                              (1.2, D.vesa_recess - 0.65, SHADOW),
                              (2, D.vesa_recess, (38, 39, 42))]:
        side = D.vesa_side - 2 * inset
        last = section(shell, last, side, side, 3.5 - inset,
                       D.plateau_depth - depth, rgb)
    shell.cap(last)
    return [shell.finish(panel), rear_badge]


def pad(name, panel, x, y, h, w, r, z0, z1, rgb, bevel=0.4):
    shell = Shell(name)
    direction = np.sign(z1 - z0)
    loops = [section(shell, None, h - 2 * inset, w - 2 * inset, r - inset, z,
                     colour, x, y, steps=4)
             for inset, z, colour in [(0, z0, SHADOW), (0, z1 - direction * bevel, rgb),
                                      (bevel, z1, rgb)]]
    shell.loft(loops)
    return shell.finish(panel)


def trim_and_controls(panel):
    x = (D.chin - D.case_height) / 2 - 1.2
    centre = np.array([x, 0, 0])
    yield nameplate("chin_badge", panel, centre, np.array([0, 1, 0]),
                    np.array([1, 0, 0]), 10.2, SILVER)
    y = D.case_width / 2 - 42
    yield pad("osd_reveal", panel, x, y, 9, 69, 3.6, 0.35, -0.48, SHADOW, 0.22)
    for i in range(4):
        yield pad("osd_%d" % (i + 1), panel, x, y - 26 + i * 12, 5.3, 9.0, 2.1,
                  -0.28, -1.55, (73, 74, 76))
    yield pad("power", panel, x, y + 26, 7.6, 7.6, 3.74, -0.25, -1.7, EDGE, 0.55)
    yield pad("power_light", panel, x, y + 26, 1.2, 3.8, 0.57, -1.52, -1.85,
              (119, 161, 125), 0.12)
    floor = D.plateau_depth - D.vesa_recess
    yield pad("hinge_saddle", panel, 0, 0, 36, 76, 4, floor - 0.6, floor + 4.0, CASE, 1.0)


def hinge():
    shell = Shell("tilt_knuckle")
    angle = np.arange(40) * (2 * np.pi / 40)
    loops = []
    for y, bevel, rgb in [(-37, 2.5, EDGE), (-36.5, 1.1, EDGE), (-35, 0, CASE),
                          (-31.5, 0, CASE), (-31, 0.65, SHADOW), (-30.5, 0, CASE),
                          (30.5, 0, CASE), (31, 0.65, SHADOW), (31.5, 0, CASE),
                          (35, 0, CASE), (36.5, 1.1, EDGE), (37, 2.5, EDGE)]:
        r = D.hinge_radius - bevel
        points = np.column_stack((r * np.cos(angle), np.full(len(angle), y),
                                  r * np.sin(angle)))
        loops.append(shell.add(points + D.pivot, rgb))
    shell.loft(loops)
    return shell.finish()


def cable_window(shell, rear, front):
    """Bridge the two bevels through the post, leaving an actual open tunnel."""
    throats = []
    centre_x = (D.window_high + D.window_low) / 2 - D.imu_height
    height = D.window_high - D.window_low
    for q, sign, z in [(rear, -1, MOUNT), (front, 1, MOUNT - D.column_depth)]:
        last = None
        for margin, depth, rgb in [(1.7, 0, CASE), (0.6, 0.65, EDGE), (0, 1.6, SHADOW)]:
            uv = rounded_rect(D.window_width / 2 + margin, height / 2 + margin,
                              2.0 + margin, 5)
            points = np.column_stack((centre_x + uv[:, 1], sign * uv[:, 0],
                                      np.full(len(uv), z + sign * depth)))
            loop = shell.add(points, rgb)
            if last is None:
                shell.frame(q, loop)
            else:
                shell.link(last, loop)
            last = loop
        throats.append(last)
    back, face = throats
    # Match the opposite traversal on the other wall without twisting the tunnel.
    delta = shell.xyz(back)[:, None, :2] - shell.xyz(face)[None, :, :2]
    match = np.argmin(np.sum(delta ** 2, axis=2), axis=1)
    require(np.allclose(shell.xyz(back)[:, :2], shell.xyz(face[match])[:, :2]),
            "Cable tunnel correspondence")
    shell.link(back, face[match])


def stand():
    shell = Shell("riser_spine_and_neck")
    w = D.column_width
    f = MOUNT - D.column_depth
    radius = (w - D.column_flat) / 2
    h = D.hinge_height
    # (height above table, width, forward face, rear face, corner radius)
    stations = [
        (D.base_height - 1.4, 62, -63, -48, 3),
        (D.base_height + 2, 66, -63.5, -45, 3.5),
        (23, 69, -55, -35, 4), (43, 74, -35, -14, 5),
        (50, 76, -28, -9.2, 5.5), (56, 77, f - 0.7, MOUNT - 0.4, 5.8),
        (64, w, f, MOUNT, radius),
        (D.imu_height - 17, w, f, MOUNT, radius),
        (D.imu_height + 17, w, f, MOUNT, radius),
        (h - 20, w, f, MOUNT, radius),
        (h - 14, 77, f - 3, MOUNT - 2, 6),
        (h - 9, 76, f - 12, MOUNT - 5, 6),
        (h - 4, 74, D.hinge_z + 14, MOUNT - 12, 5.5),
        (h + 2, 72, D.hinge_z + 4, D.hinge_z + 33, 5),
        (h + 7, 69, D.hinge_z, D.hinge_z + 21, 4),
        (h + 11, 66, D.hinge_z - 3, D.hinge_z + 10, 3),
    ]
    last = None
    for i, (above, width, z0, z1, r) in enumerate(stations):
        yz = rounded_rect(width / 2, (z1 - z0) / 2, r, 5)
        yz[:, 1] += (z1 + z0) / 2
        loop = shell.add(np.column_stack((np.full(len(yz), above - D.imu_height), yz)),
                         CASE)
        if last is None:
            shell.cap(loop, reverse=True)
        elif i in (7, 8):
            shell.link(last, loop, skip=(5, 17) if i == 7 else (5,))
            rear = [last[5], last[6], loop[6], loop[5]]
            if i == 7:
                cable_window(shell, rear, [last[17], last[18], loop[18], loop[17]])
            else:
                # Explicit, flat 26 x 26 contact patch. No sensor box in the OBJ.
                hx, hy = TB[:2] / 2
                patch = shell.add([[hx, -hy, MOUNT], [hx, hy, MOUNT],
                                   [-hx, hy, MOUNT], [-hx, -hy, MOUNT]], CASE)
                shell.frame(rear, patch)
                shell.cap(patch)
        else:
            shell.link(last, loop)
        last = loop
    shell.cap(last)
    return shell.finish()


def footprint():
    """CCW plan in (Y,Z), with the two re-entrant corners of the front notch."""
    rear = D.base_rear_z
    front = rear - D.base_depth
    a, b = D.heel_width / 2, D.base_width / 2
    left = [(-a, rear), (-b, front + D.toe_run), (-b + D.toe_inset, front),
            (-D.notch_width / 2, rear - D.notch_depth)]
    return np.array(left + [(-y, z) for y, z in reversed(left)])


def foot():
    shell = Shell("chevron")
    p = footprint()
    delta = np.roll(p, -1, axis=0) - p
    tangent = delta / np.linalg.norm(delta, axis=1)[:, None]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    r = np.array([5, 3.4, 3.0, 2.8, 2.8, 3.0, 3.4, 5])[:, None]
    t = np.linspace(0, 1, 6)[:, None]
    last = None
    for h, inset, toe, rgb in [(0, 0, 0, SHADOW), (1.6, 0, 0, CASE),
                               (D.base_height - 3.3, 0.5, 6, CASE),
                               (D.base_height - 1, 1.1, 9.5, EDGE),
                               (D.base_height, 2.3, 11.3, (49, 49, 51))]:
        # Offset the supporting lines, including a longer chamfer at both toes.
        shift = np.full(8, inset, dtype=float)
        shift[[1, 5]] += toe
        corners = []
        for i in range(8):
            pair = [i - 1, i]
            corners.append(p[i] + np.linalg.solve(normal[pair], shift[pair]))
        corners = np.array(corners)
        enter = corners - np.roll(tangent, 1, axis=0) * r
        leave = corners + tangent * r
        arcs = [(1 - t) ** 2 * a + 2 * (1 - t) * t * b + t ** 2 * c
                for a, b, c in zip(enter, corners, leave)]
        yz = np.vstack(arcs)
        loop = shell.add(np.column_stack((np.full(len(yz), h - D.imu_height), yz)), rgb)
        if last is not None:
            shell.link(last, loop)
        if h in (0, D.base_height):
            centre = np.array([0, D.base_rear_z - 21])
            y, z = (yz - centre).T
            require(np.all(y * np.roll(z, -1) - z * np.roll(y, -1) > 0),
                    "Foot cap centre outside the chevron kernel")
            shell.cap(loop, reverse=(h == 0), centre=[h - D.imu_height, *centre])
        last = loop
    return shell.finish()


def assemble(panel):
    parts = [*display_case(panel), *trim_and_controls(panel), hinge(), stand(), foot()]
    post, base = parts[-2:]
    require(post.mesh.euler_number == 0, "The spine must have exactly one through-hole")
    require(all(p.mesh.euler_number == 2 for p in parts if p is not post), "Unexpected handle")
    # The hub is concave. Test containment by ray crossings, not convex half-spaces.
    top = base.vertices[base.vertices[:, 0] == base.vertices[:, 0].max(), 1:][:-1]
    embed = post.vertices[post.vertices[:, 0] < base.vertices[:, 0].max(), 1:]
    y, z = embed.T
    inside = np.zeros(len(embed), dtype=bool)
    for (a, b), (c, d) in zip(top, np.roll(top, -1, axis=0)):
        if b != d:
            inside ^= ((b > z) != (d > z)) & (y < a + (z - b) * (c - a) / (d - b))
    require(len(embed) > 0 and inside.all(), "Riser must intersect the base within the hub")
    return parts


def obj_bytes(parts):
    lines = ["# TB100 {S} | metres | v x y z r g b | CCW exterior", "o monitor", "s off"]
    for part in parts:
        for point, colour in zip(part.vertices, part.colours):
            # Shortest decimals that round-trip to the same float32, including -0.007.
            xyz = " ".join(np.format_float_positional(v, unique=True, trim="-") for v in point)
            lines.append("v %s %.6f %.6f %.6f" % (xyz, *colour))
    start = 1
    for part in parts:
        lines.append("# " + part.name)
        lines.extend(f"f {a} {b} {c}" for a, b, c in part.faces + start)
        start += len(part.vertices)
    return ("\n".join(lines) + "\n").encode("ascii")


def contact_area(mesh):
    """Clip triangles against the entire sensor footprint, including edge crossings."""
    triangles = mesh.triangles * 1000
    half = TB[:2] / 2
    hit = ((triangles[:, :, :2].min(axis=1) <= half).all(axis=1)
           & (triangles[:, :, :2].max(axis=1) >= -half).all(axis=1)
           & (triangles[:, :, 2].max(axis=1) >= MOUNT - 1e-5))
    area = 0.0
    for tri in triangles[hit]:
        poly = list(tri)
        for axis, sign in [(0, 1), (0, -1), (1, 1), (1, -1)]:
            out = []
            for a, b in zip(poly, poly[1:] + poly[:1]):
                da, db = half[axis] - sign * a[axis], half[axis] - sign * b[axis]
                if da >= 0:
                    out.append(a)
                if (da >= 0) != (db >= 0):
                    out.append(a + (b - a) * (da / (da - db)))
            poly = out
        if poly:
            x, y, z = np.asarray(poly).T
            require(z.max() <= MOUNT + 1e-5, "TB100 housing penetration")
            if len(poly) >= 3 and z.min() >= MOUNT - 1e-5:
                area += 0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))
    require(abs(area - TB[0] * TB[1]) < 0.001, "Incomplete or inverted TB100 contact")
    return float(area)


def verify(source, parts, panel):
    mesh = trimesh.load(source, file_type="obj", force="mesh", process=False)
    vertices = np.vstack([p.vertices for p in parts])
    total = sum(len(p.faces) for p in parts)
    require(4000 <= total <= 16000 and len(mesh.faces) == total, "Triangle count")
    require(6000 <= total <= 14000, "Outside target triangle budget")
    require(vertices.dtype == np.float32 and np.isfinite(mesh.vertices).all()
            and np.array_equal(mesh.vertices.astype(np.float32), vertices), "OBJ positions")
    expected = np.stack([vertices.min(axis=0), vertices.max(axis=0)])
    require(np.array_equal(mesh.bounds.astype(np.float32), expected), "OBJ bounds changed")
    require(mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0,
            "OBJ topology or winding")
    require(np.all(np.isfinite(mesh.face_normals)) and np.all(mesh.area_faces > 1e-13)
            and np.allclose(np.linalg.norm(mesh.face_normals, axis=1), 1), "Invalid faces")

    components = {}
    vi = fi = 0
    for p in parts:
        nv, nf = len(p.vertices), len(p.faces)
        indices = mesh.faces[fi:fi + nf] - vi
        require(np.array_equal(indices, p.faces), p.name + " changed indices")
        solid = trimesh.Trimesh(mesh.vertices[vi:vi + nv], indices, process=False)
        require(solid.is_watertight and solid.is_winding_consistent and solid.volume > 0,
                p.name + " failed reload")
        components[p.name] = dict(vertices=nv, triangles=nf, watertight=True,
                                  winding_consistent=True, signed_volume_m3=float(solid.volume),
                                  euler_number=int(solid.euler_number))
        vi, fi = vi + nv, fi + nf

    floor = -D.imu_height / 1000
    require(np.float32(mesh.bounds[0, 0]) == np.float32(floor), "Incorrect desk height")
    base = parts[-1].mesh
    on_floor = (base.triangles[:, :, 0] == np.float32(floor)).all(axis=1)
    require(on_floor.any() and np.all(base.face_normals[on_floor, 0] < -0.99999),
            "Underside must be coplanar and downward facing")
    require(np.float32(base.bounds[1, 2]) == np.float32(MOUNT / 1000), "Heel datum")
    if panel.tilt == DEFAULT_TILT:
        require(parts[0].mesh.bounds[0, 2] < base.bounds[0, 2], "Check lower bezel overhang")
    # Float32 quantization affects the small corner triangles most. Test their
    # orientation individually and the whole glass plane by its area vector.
    glass = mesh.face_normals[:28]
    mean_normal = np.average(glass, weights=mesh.area_faces[:28], axis=0)
    require(panel.front[0] > 0 and panel.front[2] < 0 and panel.R[2, 0] > 0
            and np.all(glass @ panel.front > 0.9999999)
            and np.allclose(mean_normal, panel.front, atol=1e-6),
            "LCD must face forward and up")
    stats = dict(total_vertices=len(vertices), total_faces=total, triangle_budget=[6000, 14000],
                 finite_float32=True, watertight=True, outward_winding=True, degenerate_faces=0,
                 min_triangle_area_m2=float(mesh.area_faces.min()), surface_area_m2=float(mesh.area),
                 bounds_m=mesh.bounds.tolist(), extents_mm=(1000 * mesh.extents).tolist(),
                 desk_contact_area_mm2=float(base.area_faces[on_floor].sum() * 1e6),
                 tb100_contact_area_mm2=contact_area(mesh), tb100_penetration_mm=0.0,
                 obj_reload="trimesh.load(force='mesh', process=False), identical float32 "
                            "positions, bounds, face order and per-component winding",
                 components=components)
    return mesh, stats


def offsets_m(mesh, panel):
    # Side contacts are on the straight wall between the mould seam and rear bevel.
    def point(x, y, z):
        return (panel([x, y, z]) / 1000).tolist()

    return {
        "bbox_center": mesh.bounds.mean(axis=0).tolist(),
        "area_weighted_center": mesh.centroid.tolist(),
        "screen_center": point(D.lcd_x, 0, D.recess),
        "hinge_center": (D.pivot / 1000).tolist(),
        "x_floor": -D.imu_height / 1000,
        "desk_below_origin": [-D.imu_height / 1000, 0.0, 0.0],
        "left_bezel_grasp": point(D.lcd_x, -D.case_width / 2, 13),
        "right_bezel_grasp": point(D.lcd_x, D.case_width / 2, 13),
    }


def mounting_profile(panel, offsets):
    def mm(key):
        return "(" + ", ".join(f"{v * 1000:.2f}" for v in offsets[key]) + ")"

    notes = (
        f"19-inch-class Dell 5:4 LCD. Dimensions and XYZ offsets in mm unless specified. "
        f"Case {D.case_width:g} x {D.case_height:g}, active {D.lcd_width:g} x {D.lcd_height:g}, "
        f"glass recess {D.recess:g}, backward tilt {panel.tilt:g} deg, "
        f"chevron nominal {D.base_width:g} x {D.base_depth:g}. "
        f"OBJ = TB100 {{S}}. Origin at the centre of the 26 x 26 x 14 housing, "
        f"{D.imu_height:g} above desk, centred on the rear column face at z={MOUNT:g}. "
        "+X up toward JST, +Y rear-view left / LCD-view right, +Z rearward through the lid. "
        f"x_floor={offsets['x_floor']:.6f} m. Screen {mm('screen_center')}, "
        f"bbox centre {mm('bbox_center')}, area centroid {mm('area_weighted_center')}. "
        f"Facing LCD, left grasp {mm('left_bezel_grasp')}, right grasp {mm('right_bezel_grasp')}. "
        "The sensor, wires and Bluetooth board are excluded."
    )
    return dict(profile_id="monitor", name="戴尔显示器 (Dell LCD Monitor)",
                mesh_path=OBJ, mesh_scale=1.0, R_sensor_from_obj=np.eye(3).tolist(),
                euler_deg=[0.0] * 3, r_O_to_S=[0.0] * 3, lever_arm_sensor_m=[0.0] * 3,
                default_touch_offset_obj_m=[0.0] * 3, dock_position=None, notes=notes)


def grid_measurement(holes, landmarks):
    """Fit a separate plane homography per view. Only the desk is at height zero."""
    holes = np.asarray(holes, dtype=float)
    x, y = holes[:, :2].T * PITCH
    u, v = holes[:, 2:].T
    xy1 = np.column_stack((x, y, np.ones_like(x)))
    zero = np.zeros_like(xy1)
    a = np.vstack((np.column_stack((xy1, zero, -u * x, -u * y)),
                   np.column_stack((zero, xy1, -v * x, -v * y))))
    h = np.r_[np.linalg.lstsq(a, np.r_[u, v], rcond=None)[0], 1.0].reshape(3, 3)
    uvw = xy1 @ h.T
    residual = uvw[:, :2] / uvw[:, 2:] - holes[:, 2:]
    samples = np.column_stack((landmarks, np.ones(len(landmarks)))) @ np.linalg.inv(h).T
    xy = samples[:, :2] / samples[:, 2:]
    return dict(holes_ij_uv=holes.astype(int).tolist(), landmarks_uv=landmarks,
                table_xy_mm=xy.round(2).tolist(),
                rms_reprojection_px=float(np.sqrt(np.mean((residual ** 2).sum(axis=1)))),
                first_pair_mm=float(np.linalg.norm(xy[1] - xy[0])))


def scale_proof():
    # Manually picked hole centres, with arbitrary integer origins in each image.
    rear = grid_measurement([
        (0, 0, 459, 1522), (6, 0, 951, 1445), (9, 0, 1178, 1409),
        (-5, -1, 41, 1510), (0, -1, 458, 1450), (9, -1, 1131, 1348),
        (-5, -4, 108, 1324), (9, -3, 1053, 1248), (-5, -7, 154, 1196),
        (0, -7, 448, 1162), (10, -7, 991, 1096), (13, -7, 1140, 1077)],
        [(261, 1252), (976, 1173), (590, 1427), (371, 1166), (839, 1118)])
    oblique = grid_measurement([
        (0, 0, 164, 1673), (5, 0, 498, 1907), (0, 2, 25, 1791), (-2, 0, 53, 1596),
        (-2, -2, 175, 1505), (-2, -5, 328, 1389), (-2, -9, 499, 1260),
        (-2, -12, 605, 1179), (3, -3, 518, 1633), (5, -5, 749, 1607),
        (7, -7, 970, 1581), (1, -15, 840, 1159), (5, -15, 1059, 1235)],
        [(156, 1660), (156, 1533), (675, 1581)])
    front = grid_measurement([
        (0, 0, 412, 1315), (-9, 0, 13, 1161), (10, 0, 1026, 1548),
        (5, 0, 690, 1421), (2, -1, 554, 1324), (-1, -2, 429, 1240),
        (-1, -4, 490, 1190), (-8, -5, 228, 1075), (-8, -7, 290, 1039),
        (5, -2, 748, 1352), (6, -1, 781, 1406), (-13, -4, 17, 1033),
        (-3, -7, 485, 1099), (8, -7, 1027, 1263), (-13, -10, 205, 943)],
        [(466, 1309), (994, 1517), (705, 1296), (861, 1347)])
    side = grid_measurement([
        (0, 0, 314, 1349), (4, 0, 598, 1431), (9, 0, 1004, 1547),
        (-4, 0, 55, 1269), (0, -4, 434, 1195), (0, -8, 527, 1078),
        (0, -12, 601, 986), (6, 2, 713, 1589), (2, 5, 266, 1675),
        (-2, -9, 444, 1031), (6, 4, 663, 1725), (-4, -9, 345, 1008),
        (5, -12, 856, 1040), (9, 1, 994, 1606)],
        [(912, 1500), (1058, 1469), (707, 1218), (670, 1223)])
    final = grid_measurement([
        (0, 0, 446, 1503), (2, 0, 567, 1539), (-4, 0, 220, 1439),
        (-7, 0, 64, 1393), (2, 7, 362, 1912), (0, 7, 209, 1855),
        (-2, 7, 68, 1800), (2, -5, 662, 1365), (2, -11, 747, 1213),
        (2, -16, 800, 1117), (-5, 3, 58, 1534), (-10, -6, 115, 1198),
        (-8, -10, 295, 1138), (-14, -10, 68, 1089), (-11, -16, 304, 1020)],
        [(445, 1488), (574, 1464), (726, 1217), (355, 1268)])
    points = np.array(rear["table_xy_mm"])
    lateral = points[1] - points[0]
    forward = np.array([lateral[1], -lateral[0]]) / np.linalg.norm(lateral)
    depth = (points[3:] - points[2]) @ forward
    # 1-D projective interpolation from the physical ends and visible 110-130 ticks.
    def ruler(v):
        return round(160 * (1447 - v) / (478 - 0.13 * (v - 969)), 2)

    return {
        "basis": "Manual pixel landmarks (u right, v down). Estimates include parallax, "
                 "occlusion and rounded-edge uncertainty. CAD datums use nominal dimensions.",
        "ruler": {
            "image": "photo_IMG_20261223_001749.jpg", "scale_mm": [0, 150],
            "physical_length_mm_approx": 160, "bottom_top_v_px": [1447, 969],
            "ticks_110_120_130_v_px": [1117, 1085, 1051],
            "mapping": "h(v)=160*(1447-v)/(478-0.13*(v-969)). Tick zero is above the desk.",
            "tick_heights_with_end_margin_mm": [ruler(v) for v in (1117, 1085, 1051)],
            "sensor_bottom_centre_v_px": [904, 852],
            "apparent_bottom_centre_mm": [ruler(904), ruler(852)],
            "gap_from_ruler_top_mm": ruler(904) - 160,
            "window_bottom_top_v_px": [1179, 1033],
            "apparent_window_mm": [ruler(1179), ruler(1033)],
            "window_estimate": "Allow about 5-8 mm for line-of-sight offset through the "
                               "clear rule and bevel. The bright background marks only part "
                               "of the opening. The lower edge is less certain.",
            "heel": "In orbit_05 and the rear photo the rule runs down behind the heel. "
                    "Place the rear tangent at the mounting plane, with no rear projection.",
        },
        "tb100": {
            "images": ["tb100_zoom.png", "tb100_closeup_p.jpg"],
            "housing_mm": TB.tolist(), "lid_width_px": 267, "lid_px_per_mm": 267 / TB[1],
            "flat_and_overall_px_approx": [535, 656],
            "uncorrected_lid_plane_widths_mm": (TB[1] * np.array([535, 656]) / 267).tolist(),
            "width_check": "The lid is 14 mm nearer the camera. Its pixel scale alone "
                           "underestimates post widths. The same-view overall/flat ratio "
                           "656/535 predicts about 81 mm for a 66 mm flat. The 78 and 66 mm "
                           "nominals are constrained estimates, not direct caliper readings.",
            "gold_arrows": "X points toward JST. Y points toward the blue board when installed.",
        },
        "grid": {
            "pitch_mm": PITCH, "method": "Least-squares homography from (25*i,25*j) to "
                "(u,v), then inverse projection. Toe rims above the desk bias spans.",
            "rear_outer_corners_heel_and_tips": rear, "orbit_01_near_toe": oblique,
            "orbit_03_inner_tips": front, "orbit_05_near_toe": side, "orbit_11_near_toe": final,
            "rear_width_mm": rear["first_pair_mm"], "rear_depth_samples_mm": depth.tolist(),
            "front_width_with_two_toe_insets_mm": front["first_pair_mm"] + 2 * D.toe_inset,
            "toe_width_samples_mm": [m["first_pair_mm"] for m in (oblique, side, final)],
            "fit": "The nominal width is slightly below the projected outer spans. "
                   "The two heel-to-tip projections are close to the selected depth.",
        },
        "display_class": {
            "overview": "sheet_upright_monitor.jpg", "selected": "19-inch class, exact SKU unreadable",
            "candidates_width_height_mm": {"17": [375, 310], "19": [412, 342]},
            "orbit_03_top_bottom_left_badge_uv": [[438, 165], [267, 1011], [720, 1130]],
            "orbit_11_top_bottom_left_badge_uv": [[168, 327], [505, 1354], [690, 1096]],
            "cross_check": "Two-view pinhole estimate using the common grid, centred principal "
                           "point and about 1710 px focal length. Left edge about 335 mm, "
                           "left corner to central badge about 203 mm, visible LCD height "
                           "about 301 mm. These favour the larger case. The table homography "
                           "alone is invalid for elevated features.",
            "edge_fit_tilt_deg_approx": [20.5, 20.8],
            "pose": "Default uses the specified 10 deg backward pose. The uncalibrated "
                    "camera fits suggest more tilt. Use --tilt-deg to rotate about the pivot.",
            "detail_limits": "VESA depth, glass recess, neck profile, button relief, slots "
                             "and I/O recess are design estimates constrained by the views.",
        },
    }


def report(panel, parts, offsets, stats):
    leg = footprint()
    direction = (leg[1] + leg[2] - leg[0] - leg[3]) / 2
    outer = leg[1] - leg[0]
    thickness = abs(np.linalg.det(np.stack((outer, leg[3] - leg[0])))) / np.linalg.norm(outer)
    dimensions = dict(
        asdict(D), tb100=TB.tolist(), tb100_bottom=D.imu_height - TB[0] / 2,
        tb100_top=D.imu_height + TB[0] / 2, mount_z=float(MOUNT),
        lcd_width=D.lcd_width, bezel_side=(D.case_width - D.lcd_width) / 2,
        bezel_top=D.case_height - D.lcd_height - D.chin, window_height=D.window_high - D.window_low,
        stand_top=D.hinge_height + D.hinge_radius,
        screen_case_bottom_clearance=D.imu_height + 1000 * float(parts[0].mesh.bounds[0, 0]),
        screen_glass_bottom=D.imu_height + float(panel([D.lcd_x - D.lcd_height / 2, 0, D.recess])[0]),
        overall_height=stats["extents_mm"][0],
        rounded_base_yz=(parts[-1].mesh.extents[1:] * 1000).tolist(),
        lower_bezel_overhang=1000 * float(parts[-1].mesh.bounds[0, 2] - parts[0].mesh.bounds[0, 2]),
        leg_width_normal=float(thickness), toe_edge=float(np.linalg.norm(leg[2] - leg[1])),
        base_plan_yz=leg.tolist(), io_recess=6.2, vent_depth=1.9,
    )
    return {
        "profile_id": "monitor", "object_number": 6, "mesh_path": OBJ,
        "dimensions_mm": dimensions, "scale_proof": scale_proof(),
        "display_diagonal_in": math.hypot(D.lcd_height, D.lcd_width) / 25.4,
        "leg_sweep_from_forward_deg": math.degrees(math.atan2(abs(direction[0]), -direction[1])),
        "tilt_deg": panel.tilt, "R_sensor_from_display": panel.R.tolist(),
        "front_normal_sensor": panel.front.tolist(),
        "coordinate_frame": {
            "origin": "Physical TB100 housing centre, OBJ = {S}, metres",
            "+X": "Up the vertical post toward the white JST",
            "+Y": "Left viewed from rear, right viewed from LCD, toward Bluetooth module",
            "+Z": "X cross Y, rearward out of the aluminium lid",
            "mount_surface_z_m": float(MOUNT / 1000),
            "tilt": "Ry(-theta), upper bezel rearward, lower bezel forward",
        },
        "offsets_m": offsets,
        "offset_basis": "All vectors from {S} origin. Screen centre on recessed glass. "
                        "Left and right as seen facing LCD. Area centroid includes all "
                        "triangle surfaces including embedded joint surfaces.",
        "assembly": "Individually sealed solids overlap at mechanical joints. No sensor, "
                    "PCB, ruler or cables. Upper bank 47 slots and two side banks of 39.",
        "mesh_qa": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tilt-deg", type=float, default=DEFAULT_TILT)
    parser.add_argument("--check", action="store_true", help="validate in memory without writing")
    args = parser.parse_args()
    panel = Display(args.tilt_deg)
    parts = assemble(panel)
    data = obj_bytes(parts)
    mesh, stats = verify(io.BytesIO(data), parts, panel)
    offsets = offsets_m(mesh, panel)
    profile = mounting_profile(panel, offsets)
    details = report(panel, parts, offsets, stats)
    payloads = [(name, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
                for name, obj in [(PROFILE, profile), (REPORT, details)]]
    if not args.check:
        obj_path = REPO_ROOT / OBJ
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        obj_path.write_bytes(data)
        reloaded, _ = verify(str(obj_path), parts, panel)
        require(np.array_equal(reloaded.bounds, mesh.bounds), "On-disk bounds differ")
        for name, content in payloads:
            path = REPO_ROOT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        print(OBJ, PROFILE, REPORT, sep="\n")
    print(f"{len(parts)} closed solids, {len(mesh.faces)} triangles, "
          f"{len(mesh.vertices)} vertices, bounds {mesh.bounds.tolist()} m, "
          f"TB100 contact {stats['tb100_contact_area_mm2']:.3f} mm^2")


if __name__ == "__main__":
    main()
