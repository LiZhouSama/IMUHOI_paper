"""Build the ruler-calibrated ISO chair in the TB100 sensor frame.

Run with the project's SAGE Python 3.8 from any directory. Construction uses
millimetres. Only the final vertex buffer, OBJ and sensor offsets use metres.
The sensor, wiring, radio and ruler are calibration references, not chair parts.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path(__file__).resolve().relative_to(ROOT).as_posix()
OBJ = "demo/profiles/meshes/chair.obj"
PROFILE = "demo/profiles/objects/chair.json"
REPORT = "demo/scripts/build_obj_models/chair_report.json"

# Survey datums in {S}. Positive lateral coordinates are the sitter's right.
YC, XC = -3.0, -16.0
TB_EDGE, TB_HEIGHT = 26.0, 14.0
SEAT_Z = -TB_HEIGHT / 2
SEAT_HEIGHT = 450.0
FLOOR = SEAT_Z - SEAT_HEIGHT
SEAT_W, SEAT_D = 460.0, 425.0
FOAM, PAN = 42.0, 10.0
SEAT_T = FOAM + PAN
ARCH_Y, ARCH_Z = 258.0, -47.0
ARCH_SECTION, POST_SECTION = (30.0, 16.0), (28.0, 14.0)
POST_Y = 185.0
BAR_X, BAR_Z, BAR_D = (-145.0, 125.0), -72.0, 19.0
# Foot centre X, half track and rake from plumb (in the XZ plane).
FRONT, REAR = (-225.0, 250.0, 5.5), (275.0, 262.0, 13.0)
GLIDE_H = 22.0
BACK_W, BACK_H, BACK_TOP = 475.0, 302.0, 350.0
RECLINE, WRAP = 12.5, 42.0
ANGLE = np.deg2rad(RECLINE)
BACK_LOW = BACK_TOP - BACK_H * np.cos(ANGLE)
BEZEL, RECESS, RELIEF = 44.0, 10.0, 7.0
SHELL_X = 45.0

# sRGB vertex colours keep the OBJ self-contained. No external MTL or texture.
FABRIC = (0.4118, 0.5176, 0.6353)
STEEL = (0.0706, 0.0745, 0.0902)
ABS = (0.1569, 0.1608, 0.1725)
RUBBER = (0.0941, 0.0980, 0.1059)


def check(ok, message):
    """Keep geometry checks active even when Python is run with -O."""
    if not ok:
        raise AssertionError(message)


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mirrored(positive):
    """Include the symmetry line just once."""
    a = np.asarray(positive, dtype=float)
    return np.r_[-a[:0:-1], a]


def rounded_grid(u, v, half_width, low, high, r_low, r_high):
    """Map [-1,1] x [0,1] onto a rectangle with circular corner quadrants.

    The square-to-disk map acts only inside each corner square. Both curved
    caps and the intervening rolls therefore have the same boundary indexing.
    """
    y, h = np.meshgrid(half_width * u, low + (high - low) * v)
    for edge, direction, radius in ((low, 1, r_low), (high, -1, r_high)):
        a = np.maximum(0.0, 1.0 - (half_width - np.abs(y)) / radius)
        b = np.maximum(0.0, 1.0 - direction * (h - edge) / radius)
        y -= np.sign(y) * radius * a * (1.0 - np.sqrt(1.0 - 0.5 * b * b))
        h += direction * radius * b * (1.0 - np.sqrt(1.0 - 0.5 * a * a))
    return y, h


def border(grid):
    return np.concatenate((grid[0, :-1], grid[:-1, -1],
                           grid[-1, :0:-1], grid[:0:-1, 0]))


def quilt(indices):
    """Split quads with mirrored diagonals running into the four corners."""
    a, b = indices[:-1, :-1], indices[:-1, 1:]
    c, d = indices[1:, 1:], indices[1:, :-1]
    rows, cols = a.shape
    i, j = np.indices(a.shape)
    flip = (i < rows // 2) != (j < cols // 2)
    first = np.stack((a, b, c, a, c, d), axis=-1)
    second = np.stack((a, b, d, b, c, d), axis=-1)
    return np.where(flip[..., None], second, first).reshape(-1, 3)


def strips(index_rings):
    """Zip cyclic sections, sharing indices at every seam."""
    rings = np.asarray(index_rings)
    a, d = rings[:-1], rings[1:]
    b, c = np.roll(a, -1, axis=1), np.roll(d, -1, axis=1)
    return np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)


def recess_band(outer, inner, vertices, start):
    """Join unequal-width contours by the shorter valid diagonal in YZ.

    Near the lower sill, adjacent rings change by 54 mm in half-width but
    only 2 mm in height. Matching by column there would crease the wrap.
    """
    yz = vertices[:, 1:]
    end = start + len(outer)
    a = b = start
    faces = []
    while a < end or b < end:
        i, j = outer[a % len(outer)], inner[b % len(inner)]
        p, q = outer[(a + 1) % len(outer)], inner[(b + 1) % len(inner)]
        dy, dz = yz[j] - yz[i]
        left, right = yz[[p, q]] - yz[i]
        take_p = a < end and left[0] * dz - left[1] * dy > 1e-8
        take_q = b < end and right[0] * dz - right[1] * dy > 1e-8
        check(take_p or take_q, "Recess contours crossed")
        if take_p and (not take_q or np.linalg.norm(yz[p] - yz[j]) <
                       np.linalg.norm(yz[i] - yz[q])):
            faces.append((i, p, j))
            a += 1
        else:
            faces.append((i, q, j))
            b += 1
    return np.asarray(faces)


def pad_solid(front, rolls, rear, recess_bands=()):
    """Close two full surface grids through concentric perimeter fillets."""
    check(front.shape == rear.shape, "Mismatched pad grids")
    first = np.arange(front.size // 3).reshape(front.shape[:2])
    edge = border(first)
    rings = np.stack([border(g) for g in rolls])
    mid = first.size + np.arange(rings.size // 3).reshape(rings.shape[:2])
    last = first + first.size + mid.size
    vertices = np.vstack([a.reshape(-1, 3) for a in (front, rings, rear)])
    loops = np.vstack((edge, mid, border(last)))
    sides = strips(loops).reshape(len(loops) - 1, 2 * edge.size, 3)
    for k in recess_bands:
        sides[k] = recess_band(loops[k], loops[k + 1], vertices, first.shape[1] // 2)
    faces = np.vstack((quilt(first)[:, ::-1], sides.reshape(-1, 3), quilt(last)))
    return vertices, faces


def disk(loop):
    """Triangulate a convex planar cap in strips, with no centre pole."""
    lo, hi = 0, len(loop) - 1
    triangles = []
    while hi - lo > 1:
        triangles.append((loop[lo], loop[lo + 1], loop[hi]))
        lo += 1
        if hi - lo > 1:
            triangles.append((loop[lo], loop[hi - 1], loop[hi]))
            hi -= 1
    return np.asarray(triangles)


def tube_solid(rings):
    grid = np.asarray(rings)
    index = np.arange(grid.size // 3).reshape(grid.shape[:2])
    faces = np.vstack((disk(index[0])[:, ::-1], strips(index), disk(index[-1])))
    return grid.reshape(-1, 3), faces


def seat_drop(x, y):
    """Crown loss up to the start of the edge roll, in mm."""
    # The small level crown covers the whole offset TB100 footprint. Squared
    # ramps join it with zero slope and preserve symmetry about YC.
    flat_x = abs(XC) + TB_EDGE / 2 + 1.0
    flat_y = abs(YC) + TB_EDGE / 2 + 1.0
    u = np.maximum(np.abs(y - YC) - flat_y, 0.0) / (SEAT_W / 2 - flat_y)
    v = np.maximum(np.abs(x - XC) - flat_x, 0.0) / (SEAT_D / 2 - flat_x)
    waterfall = np.maximum(-150.0 - x, 0.0) / (SEAT_D / 2 - XC - 150.0)
    return 15.0 * u**2 + 5.0 * v**2 + 13.0 * waterfall**2


SEAT_SHIFT = SEAT_Z + seat_drop(0.0, 0.0)


def seat_top(x, y):
    return SEAT_SHIFT - seat_drop(x, y)


def seat_outline(u, v, inset):
    w, d = SEAT_W / 2, SEAT_D / 2
    lateral, depth = rounded_grid(u, v, w - inset, -d + inset, d - inset,
                                  70.0 - inset, 77.0 - inset)
    # A shallow plan-view bow on both ends, and a 445 mm rear shoulder.
    x = XC + depth - 11.0 * (depth / d)**3 * (lateral / w)**2
    y = YC + lateral * (1.0 - 7.5 / w * smooth(depth / (0.67 * d)))
    return x, y


def seat_cushion():
    u = mirrored([0, 0.083, 0.28, 0.47, 0.65, 0.78, 0.875, 0.948, 1])
    v = 0.5 + 0.5 * mirrored([0, 0.165, 0.34, 0.53, 0.68, 0.79, 0.88, 0.95, 1])

    def surface(inset, roll, underside=False):
        x, y = seat_outline(u, v, inset)
        top = seat_top(x, y)
        if underside:
            base = SEAT_Z - FOAM - 0.46 * seat_drop(x, y)
            z = base + roll * (top - 16.0 - base)
        else:
            z = top - roll
        return np.stack((x, y, z), axis=-1)

    rim = [surface(d, loss) for d, loss in
           [(21, 1.0), (12, 3.4), (5.5, 7.1), (1.5, 11.4), (0, 16)]]
    rim += [surface(d, f, True) for d, f in
            [(0.5, 0.64), (2.8, 0.30), (7.5, 0.09), (13, 0.015)]]
    return pad_solid(surface(32, 0), rim, surface(23, 0, True))


def underpan():
    u = mirrored([0, 0.32, 0.57, 0.73, 0.856, 0.946, 1])
    v = 0.5 * (u + 1.0)

    def surface(inset, height):
        x, y = seat_outline(u, v, inset)
        z = SEAT_Z - SEAT_T + height - 0.40 * seat_drop(x, y)
        return np.stack((x, y, z), axis=-1)

    # The concealed flange seats just inside the fabric return.
    rim = [surface(d, h) for d, h in
           [(10, PAN), (8, 8), (8.2, 5.6), (10, 2.7), (14, 0.8), (20, 0.1)]]
    return pad_solid(surface(19, PAN + 1.2), rim, surface(32, 0))


def back_plane(z, lateral):
    """Nominal front at a given Z. Depth and the 42 mm wrap are along X."""
    return 205.0 + (z - 68.0) * np.tan(ANGLE) - WRAP * (lateral / (BACK_W / 2))**2


def back_xyz(y, h, depth):
    """Drape a pattern cut in lateral / along-recline coordinates."""
    t = h / BACK_H
    # Slightly narrower lower corners. Leave the central relief at full scale.
    y = y - np.sign(y) * 10.0 * smooth((np.abs(y) - 90.0) / 147.5) * smooth(1 - 2 * t)
    z = BACK_LOW + h * np.cos(ANGLE)
    z += 4.0 * (y / (BACK_W / 2))**2 * (1.0 - t)**3
    z -= 14.0 * (y / (BACK_W / 2 - 65.0))**2 * t**3
    return np.stack((back_plane(z, y) + depth, YC + y, z), axis=-1)


def back_cushion():
    u = mirrored([0, 0.19, 0.36, 0.52, 150.0 / (BACK_W / 2), 0.75, 0.85, 0.94, 1])
    v = np.array([0, .029, .064, .12, .22, .34, .47, .60, .70, .78,
                  .845, .901, .946, .977, 1])

    def surface(inset, depth, softness):
        y, h = rounded_grid(u, v, BACK_W / 2 - inset, inset, BACK_H - inset,
                            32.0 - inset, 65.0 - inset)
        pillow = 3.8 * (y / (BACK_W / 2))**2 + 1.8 * ((h - 120.0) / 160.0)**2
        return back_xyz(y, h, depth + softness * pillow)

    rolls = [surface(*s) for s in [
        (14, 0.55, 1), (8, 2.1, 1), (3.6, 5.4, 0.93), (1, 9.8, 0.77),
        (0, 15, 0.5), (0.65, 19.4, 0.27), (2.4, 23, 0.1), (5.7, 25, 0),
    ]]
    return pad_solid(surface(22, 0, 1), rolls, surface(20, 26, 0))


def back_shell():
    """One continuous moulding from the seat-facing lip through all four ribs."""
    # Concentrate the last grid's columns on the three radiused channels.
    # Matching ring counts allow the relief to be part of the original shell.
    half, height, foot = 80.0, 185.0, 21.0
    bevel = 6.0
    cap_w, cap_h = half - bevel, height - 2 * bevel
    fine_u = mirrored([0, 2.6, 4.4, 6.25, 8.5, 31.5, 33.75, 35.6,
                       37.4, 40, 42.6, 44.4, 46.25, 48.5, 69, cap_w]) / cap_w
    ends = np.array([0, 6, 8, 9.6, 11.4, 14])
    fine_v = np.r_[ends, cap_h / 2, cap_h - ends[::-1]] / cap_h
    u = np.linspace(-1.0, 1.0, len(fine_u))
    v = np.array([0, .034, .071, .15, .29, .43, .57, .71, .8, .86, .91, .956, 1])
    bed = SHELL_X - RECESS

    def bezel(inset, depth):
        # Wide on the top and sides, narrow sill below the recessed field.
        bottom = min(inset, 10.0) + 0.12 * max(0.0, inset - 10.0)
        y, h = rounded_grid(u, v, BACK_W / 2 - inset, bottom, BACK_H - inset,
                            max(14.0, 32.0 - inset), max(23.0, 65.0 - inset))
        return back_xyz(y, h, depth)

    def tablet(inset, depth, cut=False):
        y, h = rounded_grid(fine_u, fine_v, half - inset, foot + inset,
                            foot + height - inset, 14.0 - inset, 14.0 - inset)
        if cut:
            # Distance to three finite line segments gives round slot ends.
            dy = np.minimum(np.abs(y), np.abs(np.abs(y) - 40.0))
            dh = np.maximum(0.0, np.abs(h - foot - height / 2) - (cap_h / 2 - 14))
            depth = depth - 4.8 * (1 - smooth((np.hypot(dy, dh) - 2.6) / 3.4))
        return back_xyz(y, h, depth)

    lip = bezel(14, 24.5)
    rings = [bezel(d, x) for d, x in [
        (6, 24.5), (3.3, 25.4), (2.5, 28), (2.5, 37),
        (3.65, 41.5), (6.3, 44), (10, SHELL_X), (BEZEL - 10, SHELL_X),
        (BEZEL - 5, SHELL_X - 0.5), (BEZEL - 2, SHELL_X - 2.6),
        (BEZEL + 0.5, bed + 1.5), (BEZEL + 4, bed),
    ]]
    # Interpolate the sample locations across the broad, curved recess.
    field = len(rings)
    y, h = rounded_grid((u + fine_u) / 2, (v + fine_v) / 2, 136, 17, 230, 15, 19)
    rings.append(back_xyz(y, h, bed))
    rings.extend(tablet(d, bed + lift) for d, lift in
                 [(-2, 0), (0, 0.7), (2.2, RELIEF - 1.5), (3.9, RELIEF - 0.3)])
    return pad_solid(lip, rings, tablet(bevel, bed + RELIEF, cut=True),
                     recess_bands=(field, field + 1))


def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def oval(n, exponent=2.25):
    """A mildly flattened oval, with samples on both principal axes."""
    a = np.arange(n) * (2.0 * np.pi / n)
    circle = np.stack((np.cos(a), np.sin(a)))
    circle[np.abs(circle) < 1e-12] = 0
    return np.sign(circle) * np.abs(circle)**(2.0 / exponent)


def sweep(centres, subdivisions, section, n=16):
    """Sweep on a chord-length C2 spline with discrete Bishop transport."""
    p = np.asarray(centres, dtype=float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    check(len(subdivisions) == len(s) - 1, "Missing spline interval")
    spline = CubicSpline(s, p, bc_type="natural")
    stations = np.concatenate([np.linspace(a, b, k, endpoint=False)
                               for a, b, k in zip(s, s[1:], subdivisions)] + [s[-1:]])
    tangent = unit(spline(stations, 1))
    minor = np.empty_like(tangent)
    lateral = np.array([0., 1., 0.])
    minor[0] = unit(lateral - tangent[0, 1] * tangent[0])
    for i in range(1, len(stations)):
        t0, t1 = tangent[i - 1], tangent[i]
        v = np.cross(t0, t1)
        c = np.dot(t0, t1)
        check(c > 0.75, "Insufficient samples on a tube bend")
        delta = np.cross(v, minor[i - 1])
        transported = minor[i - 1] + delta + np.cross(v, delta) / (1.0 + c)
        minor[i] = unit(transported - t1 * np.dot(t1, transported))
    major = np.cross(minor, tangent)
    a, b = oval(n) * (np.asarray(section)[:, None] / 2)
    rings = (spline(stations)[:, None, :] + major[:, None, :] * a[None, :, None]
             + minor[:, None, :] * b[None, :, None])
    return tube_solid(rings)


def leg_track(z, track):
    t = max(0.0, (ARCH_Z - z) / (ARCH_Z - FLOOR))
    return ARCH_Y + (track - ARCH_Y) * t**1.35


def leg_and_bend(foot, direction):
    """The circular guide is tangent to the measured leg line and arch."""
    x0, track, rake = foot
    angle = np.deg2rad(rake)
    radius = 70.0
    cz = ARCH_Z - 4.0 - radius
    tangent_z = cz + radius * np.sin(angle)
    tangent_x = x0 + direction * (tangent_z - FLOOR) * np.tan(angle)
    cx = tangent_x + direction * radius * np.cos(angle)
    line = [(x0 + direction * (z - FLOOR) * np.tan(angle), z)
            for z in (FLOOR + 8, FLOOR + GLIDE_H + 2, -200, tangent_z - 22)]
    bend = [(cx - direction * radius * np.cos(a), cz + radius * np.sin(a))
            for a in np.linspace(angle, np.pi / 2, 6)]
    return [(x, YC + leg_track(z, track), z) for x, z in line + bend]


def side_frame():
    front, rear = leg_and_bend(FRONT, 1), leg_and_bend(REAR, -1)
    bridge = [(x, YC + ARCH_Y, ARCH_Z - loss)
              for x, loss in [(-84, 1.8), (0, 0), (84, 1.8)]]
    steps = [1] * 4 + [2] * 5
    return sweep(front + bridge + rear[::-1], steps + [1] * 4 + steps[::-1],
                 ARCH_SECTION)


def foot_glide(foot, direction):
    """Horizontal courses keep the sole planar even on the raked rear legs."""
    x0, track, rake = foot
    angle = np.deg2rad(rake)
    a, b = oval(12)
    rings = []
    for h, rx, ry in [(0, 14.4, 8.1), (0.8, 15.8, 9.7), (2.7, 16.2, 10),
                      (GLIDE_H - 4, 16, 9.4), (GLIDE_H - 1.1, 16.1, 9.6),
                      (GLIDE_H, 15.35, 8.6)]:
        x = x0 + direction * h * np.tan(angle)
        y = YC + leg_track(FLOOR + h, track)
        rings.append(np.column_stack((x + rx * a / np.cos(angle), y + ry * b,
                                      np.full_like(a, FLOOR + h))))
    return tube_solid(rings)


def crossbar(x):
    """Round tube and flared weld bosses, including their rolled shoulders."""
    a, b = oval(12, 2.0)
    end = [(239, BAR_D / 2), (243, BAR_D / 2), (246, 11.7),
           (248.5, 12.5), (252.5, 12.5), (254, 11.0)]
    sections = [(-y, radius) for y, radius in reversed(end)] + end
    return tube_solid([np.column_stack((x + radius * a, np.full_like(a, YC + y),
                                        BAR_Z + radius * b))
                       for y, radius in sections])


def support_rail():
    y = YC + POST_Y
    front, rear = BAR_X
    return sweep([(x, y, BAR_Z + 1.5) for x in (front, front + 9, rear - 9, rear)],
                 [1, 1, 1], (20, 14), n=12)


def post_axis(z):
    return back_plane(z, POST_Y) + 41.0


def upright():
    # The inside of a 28 mm bend needs space below the pan. The bend runs
    # slightly lower than the rail, then straightens into the inclined socket.
    y = YC + POST_Y
    radius = 56.0
    cx, cz = 154.0, -21.0
    bend = [(cx + radius * np.sin(t), y, cz - radius * np.cos(t))
            for t in np.linspace(0.0, np.pi / 2, 6)]
    line = [(BAR_X[1] - 1, y, BAR_Z), (140, y, -75.5)]
    stem = [(210.2, y, -2), (211.7, y, 21)]
    stem += [(post_axis(z), y, z) for z in (44, 78, BACK_LOW + 51)]
    return sweep(line + bend + stem, [1, 1] + [2] * 5 + [1] * 5, POST_SECTION)


def socket():
    """Bevelled socket follows the inserted tube and blends into the bezel."""
    a, b = oval(12, 2.6)
    rings = []
    for h, shift, rx, ry in [(-4, 0, 15.7, 9.5), (-3, 0, 17.5, 11.8),
                             (0, 0, 18.5, 13.0), (47, 0, 18, 13),
                             (56, -1, 17.5, 12.5), (64, -5, 14.5, 11.5),
                             (71, -10, 10, 9.5)]:
        z = BACK_LOW + h
        rings.append(np.column_stack((post_axis(z) + shift + rx * a,
                                      YC + POST_Y + ry * b, np.full_like(a, z))))
    return tube_solid(rings)


def components():
    """Build each bilateral pair once. Reflect the completed surface in {S}."""
    yield "seat_cushion", FABRIC, seat_cushion()
    yield "seat_underpan", ABS, underpan()
    yield "backrest_cushion", FABRIC, back_cushion()
    yield "backrest_shell", ABS, back_shell()
    for label, x in zip(("front", "rear"), BAR_X):
        yield "underframe_crossbar_" + label, STEEL, crossbar(x)
    for name, color, (vertices, faces) in [
        ("side_frame", STEEL, side_frame()),
        ("foot_glide_front", RUBBER, foot_glide(FRONT, 1)),
        ("foot_glide_rear", RUBBER, foot_glide(REAR, -1)),
        ("underframe_rail", STEEL, support_rail()),
        ("backrest_upright", STEEL, upright()),
        ("backrest_socket", ABS, socket()),
    ]:
        yield name + "_pos_y", color, (vertices, faces)
        mirror = vertices.copy()
        mirror[:, 1] = 2 * YC - vertices[:, 1]
        yield name + "_neg_y", color, (mirror, faces[:, ::-1])


def checked_part(name, geometry):
    """Validate at export precision, without merging separate CAD components."""
    points, faces = geometry
    vertices = np.ascontiguousarray(points / 1000.0, dtype=np.float32)
    check(vertices.ndim == 2 and vertices.shape[1] == 3 and
          np.isfinite(vertices).all(), name + ": invalid coordinates")
    check(faces.ndim == 2 and faces.shape[1] == 3 and
          np.issubdtype(faces.dtype, np.integer) and
          0 <= faces.min() and faces.max() < len(vertices), name + ": bad indices")
    tri = vertices[faces].astype(float)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    keep = np.linalg.norm(cross, axis=1) > 1e-12
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces[keep], process=False)
    if not keep.all():
        mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_winding(mesh)
    if mesh.volume < 0:
        mesh.invert()
    check(mesh.is_watertight and mesh.is_winding_consistent and mesh.euler_number == 2,
          name + ": open seam or inconsistent topology")
    check(mesh.volume > 0 and np.isfinite(mesh.volume), name + ": bad signed volume")
    return mesh


def vertex_normals(vertices, faces):
    """Corner-angle weights keep large quads from overpowering small fillets."""
    tri = vertices.astype(float)[faces]
    normals = np.zeros(vertices.shape, dtype=float)
    for i in range(3):
        a = tri[:, (i + 1) % 3] - tri[:, i]
        b = tri[:, (i + 2) % 3] - tri[:, i]
        cross = np.cross(a, b)
        length = np.linalg.norm(cross, axis=1)
        check(np.all(length > 1e-12), "Degenerate triangle in combined mesh")
        angle = np.arctan2(length, (a * b).sum(axis=1))
        np.add.at(normals, faces[:, i], cross * (angle / length)[:, None])
    check(np.all(np.linalg.norm(normals, axis=1) > 1e-9), "Undefined vertex normal")
    return unit(normals)


def assemble():
    parts, stats = {}, []
    verts, faces, colors = [], [], []
    v0, f0 = 0, 0
    for name, color, geometry in components():
        part = checked_part(name, geometry)
        parts[name] = part
        nv, nf = len(part.vertices), len(part.faces)
        stats.append({
            "name": name, "vertices": nv, "faces": nf,
            "is_watertight": bool(part.is_watertight),
            "is_winding_consistent": bool(part.is_winding_consistent),
            "volume_cm3": round(float(part.volume * 1e6), 6),
            "first_vertex_1based": v0 + 1, "first_face_1based": f0 + 1,
            "srgb": list(color),
        })
        verts.append(part.vertices)
        faces.append(part.faces + v0)
        colors.append(np.tile(color, (nv, 1)))
        v0 += nv
        f0 += nf
    vertices = np.vstack(verts).astype(np.float32)
    triangles = np.vstack(faces)
    check(vertices.dtype == np.float32 and np.isfinite(vertices).all(), "Non-finite OBJ")
    check(6000 <= len(triangles) <= 18000, "Triangle count outside the QA budget")
    chair = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    check(chair.is_watertight and chair.is_winding_consistent and chair.volume > 0,
          "Invalid assembled mesh")
    normals = vertex_normals(vertices, triangles)
    return chair, parts, stats, vertices, np.vstack(colors), normals


def vertical_hits(mesh, x, y):
    """Z intersections in metres by XY barycentrics, including shared edges."""
    a, b, c = mesh.triangles.transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    idx = np.flatnonzero(np.abs(det) > 1e-14)
    dx, dy = x - a[idx, 0], y - a[idx, 1]
    s = (dx * v[idx, 1] - dy * v[idx, 0]) / det[idx]
    t = (dy * u[idx, 0] - dx * u[idx, 1]) / det[idx]
    inside = (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1.0 + 1e-8)
    check(inside.any(), "Vertical probe missed mesh at (%.6f, %.6f)" % (x, y))
    return (a[idx, 2] + s * u[idx, 2] + t * v[idx, 2])[inside]


def vector(value):
    return np.asarray(value, dtype=float).round(8).tolist()


def mm(metres):
    return round(float(metres * 1000.0), 4)


def measure(chair, parts, stats):
    seat, pan = parts["seat_cushion"], parts["seat_underpan"]
    pad = parts["backrest_cushion"]
    yc, xc = YC / 1000, XC / 1000
    target, floor = SEAT_Z / 1000, FLOOR / 1000
    check(abs(seat_top(0.0, 0.0) - SEAT_Z) < 1e-10, "Incorrect analytic datum")
    contact = vertical_hits(seat, 0.0, 0.0).max()
    footprint = [-TB_EDGE / 2000, 0.0, TB_EDGE / 2000]
    patch_error = max(abs(vertical_hits(seat, x, y).max() - target)
                      for x in footprint for y in footprint)
    check(patch_error < 0.0002 and seat.bounds[1, 2] <= target + 1e-7,
          "TB100 contact error exceeds tolerance")
    feet = {k: float(p.bounds[0, 2]) for k, p in parts.items()
            if k.startswith("foot_glide_")}
    foot_error = max(abs(z - floor) for z in feet.values())
    spread = max(feet.values()) - min(feet.values())
    check(len(feet) == 4 and max(foot_error, spread) < 0.0002 and
          abs(chair.bounds[0, 2] - floor) < 1e-7, "Glide or floor datum error")

    mirrored_points = np.array(chair.vertices)
    mirrored_points[:, 1] = 2 * yc - mirrored_points[:, 1]
    symmetry_error = cKDTree(chair.vertices).query(mirrored_points)[0].max()
    check(symmetry_error < 1e-6 and abs(chair.bounds[:, 1].mean() - yc) < 1e-7,
          "Bilateral symmetry lost")
    nose = seat.vertices[seat.vertices[:, 0].argmin()]
    tail = seat.vertices[seat.vertices[:, 0].argmax()]
    check(nose[0] < 0 < tail[0] and nose[2] < tail[2] < contact and
          abs(seat.bounds[:, 0].mean() - xc) < 1e-7, "Waterfall or seat offset error")
    check(min(parts[k].bounds[0, 0] for k in ("backrest_cushion", "backrest_shell")) > 0
          and min(parts[k].bounds[0, 2] for k in ("backrest_cushion", "backrest_shell")) > 0,
          "Backrest must be behind and above the sensor")
    gap = pad.bounds[0, 2] - tail[2]
    check(80.0 <= mm(gap) <= 85.0, "Incorrect gap above the rear edge")

    def grasp(lateral):
        # These centre and shoulder stations are explicit columns of the roll.
        candidates = pad.vertices[np.abs(pad.vertices[:, 1] - yc - lateral / 1000) < 1e-7]
        check(len(candidates) > 0, "Missing crown station")
        return vector(candidates[candidates[:, 2].argmax()])

    rise = parts["side_frame_pos_y"].vertices
    arch_width = 2 * (rise[np.abs(rise[:, 0]) < 0.005, 1].max() - yc)
    seat_level = vertical_hits(seat, xc, yc).max()
    underside = vertical_hits(pan, xc, yc).min()
    for value, intended, label in [
        (seat.extents[1], SEAT_W, "seat width"), (seat.extents[0], SEAT_D, "seat depth"),
        (seat_level - underside, SEAT_T, "seat thickness"), (pad.extents[1], BACK_W, "pad width"),
        (pad.bounds[1, 2], BACK_TOP, "backrest crown"),
        (arch_width, 2 * ARCH_Y + ARCH_SECTION[1], "arch width"),
    ]:
        check(abs(mm(value) - intended) < 0.2, "Unexpected " + label)

    offsets = {
        "tb100_origin_m": [0.0, 0.0, 0.0],
        "seat_center_m": vector([xc, yc, seat_level]),
        "seat_stack_midpoint_m": vector([xc, yc, (seat_level + underside) / 2]),
        "geometric_bbox_center_m": vector(chair.bounds.mean(axis=0)),
        "mesh_centroid_m": vector(chair.centroid),
        "floor_height_z_m": floor,
        "backrest_top_grasp_offset_m": grasp(0),
        "backrest_two_hand_grasp_offsets_m": {
            "sitter_right_pos_y": grasp(150), "sitter_left_neg_y": grasp(-150),
        },
    }
    dimensions = {
        "overall_width_y": mm(chair.extents[1]), "overall_depth_x": mm(chair.extents[0]),
        "overall_height_z": mm(chair.extents[2]), "outer_arch_width_y": mm(arch_width),
        "seat_width_y": mm(seat.extents[1]), "seat_depth_x": mm(seat.extents[0]),
        "seat_thickness_z": mm(seat_level - underside),
        "seat_height_above_floor": mm(contact - min(feet.values())),
        "seat_foam": FOAM, "seat_pan": PAN, "backrest_width_y": mm(pad.extents[1]),
        "backrest_pad_height": mm(pad.extents[2] / np.cos(ANGLE)),
        "backrest_vertical_span_z": mm(pad.extents[2]),
        "backrest_thickness": SHELL_X, "backrest_recline_deg": RECLINE,
        "backrest_wrap_depth_x": WRAP, "backrest_gap_above_seat_rear": mm(gap),
        "backrest_bezel_width": BEZEL, "rear_panel_recess": RECESS,
        "central_panel_lift": RELIEF, "central_panel_size": [160, 185],
        "groove_centres_y_relative_to_chair": [-40, 0, 40],
        "side_arch_tube_mm": list(ARCH_SECTION), "upright_tube_mm": list(POST_SECTION),
        "upright_spacing_y": 2 * POST_Y, "crossbar_diameter_mm": BAR_D,
        "front_leg_splay_deg": FRONT[2], "rear_leg_splay_deg": REAR[2],
        "front_foot_spacing_y": 2 * FRONT[1], "rear_foot_spacing_y": 2 * REAR[1],
        "foot_glide_height": GLIDE_H,
    }
    mesh_stats = {
        "vertices": len(chair.vertices), "faces": len(chair.faces),
        "finite": bool(np.isfinite(chair.vertices).all()),
        "is_watertight": bool(chair.is_watertight),
        "is_winding_consistent": bool(chair.is_winding_consistent),
        "bounds_m": vector(chair.bounds), "extents_mm": vector(chair.extents * 1000),
        "seat_top_at_origin_z_m": round(float(contact), 9),
        "seat_contact_z_error_mm": float(abs(contact - target) * 1000),
        "tb100_max_probe_error_mm": float(patch_error * 1000),
        "foot_glide_min_z_m": {k: round(z, 7) for k, z in feet.items()},
        "foot_coplanarity_error_mm": float(spread * 1000),
        "foot_max_floor_error_mm": float(foot_error * 1000),
        "max_symmetry_error_mm": float(symmetry_error * 1000),
        "submeshes": stats,
    }
    return offsets, dimensions, mesh_stats


def scale_proof():
    """Keep readings at different image depths separate."""
    def reading(length, pixels):
        return {"mm": length, "px": pixels, "px_per_mm": round(pixels / length, 6)}

    return {
        "ruler": "ZAKKALAND clear ruler on -Y, graduated 150 mm, body 160 mm",
        "tb100_housing_mm": [TB_EDGE, TB_EDGE, TB_HEIGHT],
        "clip_235114_01": {
            "image_size_px": [1080, 1440],
            "ruler_graduated": reading(150.0, 276.5),
            "ruler_body": reading(160.0, 294.8),
            "tb100_width": reading(TB_EDGE, 51.8),
            "tb100_depth": reading(TB_EDGE, 51.8),
            "tb100_to_ruler_scale_ratio": round((51.8 / TB_EDGE) / (276.5 / 150), 6),
            "perspective": "Sensor top is about 32 mm closer to camera than the ruler.",
            "seat_u_percent": [11.2, 89.5], "seat_v_percent": [48.2, 98.1],
            "tb100_uv_percent": [50.0, 71.4],
        },
        "orbit_02": {"seat_u_percent": [14.5, 77.2], "tb100_u_percent": 45.35},
        "orbit_06": {
            "image_size_px": [1080, 1920], "tb100_width": reading(TB_EDGE, 61.5),
            "tb100_height": reading(TB_HEIGHT, 32.6),
        },
        "derived_ratios": {
            "image_frame_to_seat_width": round(90.5 / 78.3, 6),
            "seat_width_from_ruler_mm": round(1080 * 0.783 / (276.5 / 150), 3),
            "frame_width_from_seat_mm": round(SEAT_W * 90.5 / 78.3, 3),
            "frame_to_seat_width": round((2 * ARCH_Y + ARCH_SECTION[1]) / SEAT_W, 6),
            "seat_depth_to_width": round(SEAT_D / SEAT_W, 6),
            "backrest_to_seat_width": round(BACK_W / SEAT_W, 6),
            "upright_spacing_to_backrest_width": round(2 * POST_Y / BACK_W, 6),
        },
    }


def profile_data(offsets, dims):
    grasp = offsets["backrest_top_grasp_offset_m"]
    notes = (
        "All dimensions in mm unless labelled. ZAKKALAND 150 mm scale / 160 mm body "
        "span 276.5 / 294.8 px (about 1.843 px/mm). TB100 26 x 26 x 14 measures "
        "51.8 px across overhead (1.992 px/mm), 61.5 x 32.6 px in profile. "
        "OBJ frame {S} has its origin at the TB100 centre. +X points back toward the "
        "backrest and JST, +Y left in front view (sitter's right), +Z up. "
        f"Seat {SEAT_W:g} wide x {SEAT_D:g} deep x {SEAT_T:g} thick, "
        f"surface centre offset [{XC:g}, {YC:g}, {SEAT_Z:g}], "
        f"seat height {SEAT_HEIGHT:g}, z_floor={FLOOR / 1000:.3f} m. "
        f"Outer arch width {dims['outer_arch_width_y']:.1f}, upright spacing {2 * POST_Y:g}. "
        f"Backrest {BACK_W:g} x {BACK_H:g}, {RECLINE:g} deg recline, {WRAP:g} wrap. "
        f"Overall W x D x H {dims['overall_width_y']:.1f} x "
        f"{dims['overall_depth_x']:.1f} x {dims['overall_height_z']:.1f}. "
        f"Geometric bounding-box centre offset {offsets['geometric_bbox_center_m']} m. "
        f"Backrest top grasp offset {grasp} m in {{S}}."
    )
    return {
        "profile_id": "chair",
        "name": "\u84dd\u8272\u529e\u516c\u6905 (Conference Chair)",
        "R_sensor_from_obj": np.eye(3).tolist(),
        "euler_deg": [0.0, 0.0, 0.0],
        "r_O_to_S": [0.0, 0.0, 0.0],
        "lever_arm_sensor_m": [0.0, 0.0, 0.0],
        "mesh_path": OBJ, "mesh_scale": 1.0, "dock_position": None,
        "default_touch_offset_obj_m": [0.0, 0.0, 0.0],
        "notes": notes,
    }


def report_data(offsets, dims, stats):
    return {
        "profile_id": "chair", "mesh_path": OBJ, "profile_path": PROFILE,
        "script_path": SCRIPT,
        "ruler_scale_proof": scale_proof(),
        "measured_dimensions_mm": dims,
        "origin_and_axes": {
            "tb100_origin": "Physical centre of the 26 x 26 x 14 mm TB100, OBJ frame {S}",
            "seat_top_under_tb100_z_m": stats["seat_top_at_origin_z_m"],
            "x_pos": "Backward toward the backrest and white JST connector",
            "y_pos": "Left in front view, sitter's right, opposite the ruler",
            "z_pos": "Up, normal to the sensor mounting plane",
            "chair_symmetry_y_m": YC / 1000,
        },
        "offsets_in_sensor_frame_m": offsets,
        "measurement_notes": {
            "overall_width": "Includes rear glides. Outer arch width is measured at X=0.",
            "seat_center_m": "Plan centre on the top surface. Stack midpoint includes the pan.",
            "backrest": "Pad height follows the recline. Thickness is nominal along X at the rim.",
            "gap": "From the rearmost seat edge to the lowest upholstery at the backrest centre.",
            "grasp": "Highest points on the fabric at lateral stations 0 and +/-150 mm.",
            "mesh_centroid_m": "Area-weighted surface centroid of the complete assembly.",
            "construction": "Individually closed solids overlap at concealed joins and welds.",
        },
        "mesh_stats": stats,
    }


def obj_bytes(vertices, faces, colors, normals, stats):
    """Use one index stream so process=False preserves shared seams."""
    extents = " ".join("%.7f" % v for v in np.ptp(vertices.astype(float), axis=0))
    out = io.StringIO()
    out.write("# chair | units=meters | frame={S} | TB100 centre | +X back +Y sitter-right +Z up\n")
    out.write("# extents_xyz_m " + extents + "\n")
    out.write("# components in face order: " + ", ".join(p["name"] for p in stats) + "\n")
    out.write("# v x y z r g b (sRGB, 0..1) | vn nx ny nz\n")
    np.savetxt(out, np.column_stack((vertices, colors)),
               fmt="v %.7f %.7f %.7f %.4f %.4f %.4f")
    np.savetxt(out, normals, fmt="vn %.8f %.8f %.8f")
    for i, j, k in faces + 1:
        out.write(f"f {i}//{i} {j}//{j} {k}//{k}\n")
    return out.getvalue().encode("ascii")


def check_obj(source, original):
    restored = trimesh.load(source, file_type="obj", force="mesh", process=False)
    check(isinstance(restored, trimesh.Trimesh) and
          restored.vertices.shape == original.vertices.shape and
          restored.faces.shape == original.faces.shape and
          np.isfinite(restored.vertices).all() and np.all(restored.area_faces > 0) and
          restored.is_watertight and restored.is_winding_consistent and
          restored.volume > 0 and
          np.allclose(restored.bounds, original.bounds, rtol=0, atol=1e-7),
          "OBJ round trip failed")


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def main():
    chair, parts, stats, vertices, colors, normals = assemble()
    offsets, dims, mesh_stats = measure(chair, parts, stats)
    payload = obj_bytes(vertices, chair.faces, colors, normals, stats)
    check_obj(io.BytesIO(payload), chair)
    mesh_stats["obj_round_trip_verified"] = True
    profile = json_bytes(profile_data(offsets, dims))
    report = json_bytes(report_data(offsets, dims, mesh_stats))

    # Validate all payloads before touching any of the three deliverables.
    for path in (OBJ, PROFILE, REPORT):
        (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / OBJ).write_bytes(payload)
    check_obj(str(ROOT / OBJ), chair)
    (ROOT / PROFILE).write_bytes(profile)
    (ROOT / REPORT).write_bytes(report)
    print("chair: %d vertices, %d triangles, %d closed parts" %
          (len(vertices), len(chair.faces), len(parts)))
    print("Seat contact %.9f m, floor %.3f m, lumbar gap %.2f mm" %
          (mesh_stats["seat_top_at_origin_z_m"], offsets["floor_height_z_m"],
           dims["backrest_gap_above_seat_rear"]))


if __name__ == "__main__":
    main()
