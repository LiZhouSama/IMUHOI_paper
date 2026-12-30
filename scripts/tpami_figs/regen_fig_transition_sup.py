#!/usr/bin/env python3
"""Generate the single-column Method Sec. 3.3.2 diagram (transition_supervision.pdf):
Visualizes how the two training-only auxiliary heads on the body-only pose encoding b_t
(1. Transition endpoint head; 2. Transition anticipation head) structure interaction lifecycle semantics.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KF_DIR = ROOT / "experiments/15_pose_encoding_map/transition_supervision_kfs"
OUT_STEM = ROOT / "experiments/15_pose_encoding_map/figures/transition_supervision"

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["font.size"] = 6.2

WIDTH = 3.48   # IEEE TPAMI \columnwidth (in)
HEIGHT = 2.50  # Compact single-column height (in)

INK = "#141619"
INK2 = "#4b5058"
MUTED = "#8a9099"
BLUE = "#2a78d6"
BLUE_DARK = "#1a539c"
CORAL = "#d64545"
AMBER = "#d9820f"
AMBER_FILL = "#fef3df"
HOLD_FILL = "#e6f0fb"
REST_FILL = "#f2f3f5"


def rerender_keyframes() -> None:
    """Re-render the 6 heading-aligned SMPL-X + ghosted-box keyframes from OMOMO test seq 3813."""
    import torch
    from PIL import Image, ImageFilter

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts/qual_render"))
    from aitviewer.configuration import CONFIG as AIT
    AIT.update_conf({"z_up": False})
    from aitviewer.headless import HeadlessRenderer
    from aitviewer.scene.light import spherical_coordinates_from_direction

    from common import body_metadata
    from model.rnn.velocity_contact_v4 import heading_rotation_matrix
    from process.preprocess import load_object_geometry
    from utils.human_pose import load_body_model
    from utils.rotation_conversions import axis_angle_to_matrix, rotation_6d_to_matrix
    from vis_IMUHOI import StableMeshes, _smpl_forward_chunked

    def make_uv_sphere(radius: float, rings: int = 12, sectors: int = 16):
        verts, faces = [], []
        for r in range(rings + 1):
            phi = math.pi * r / rings
            for s in range(sectors):
                th = 2.0 * math.pi * s / sectors
                verts.append([radius * math.sin(phi) * math.cos(th),
                              radius * math.cos(phi),
                              radius * math.sin(phi) * math.sin(th)])
        for r in range(rings):
            for s in range(sectors):
                sn = (s + 1) % sectors
                i0, i1 = r * sectors + s, r * sectors + sn
                i2, i3 = (r + 1) * sectors + s, (r + 1) * sectors + sn
                faces += [[i0, i2, i1], [i1, i2, i3]]
        return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)

    def make_torus(R: float = 0.029, r: float = 0.0056, n_maj: int = 24, n_min: int = 10):
        verts, faces = [], []
        for i in range(n_maj):
            th = 2.0 * math.pi * i / n_maj
            ct, st = math.cos(th), math.sin(th)
            for j in range(n_min):
                ph = 2.0 * math.pi * j / n_min
                cp, sp = math.cos(ph), math.sin(ph)
                verts.append([(R + r * cp) * ct, r * sp, (R + r * cp) * st])
        for i in range(n_maj):
            inext = (i + 1) % n_maj
            for j in range(n_min):
                jnext = (j + 1) % n_min
                a, b = i * n_min + j, inext * n_min + j
                c, d = inext * n_min + jnext, i * n_min + jnext
                faces += [[a, b, c], [a, c, d]]
        return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)

    def rot_from_y_to_normal(normal: np.ndarray) -> np.ndarray:
        y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        n = normal.astype(np.float64) / max(np.linalg.norm(normal), 1e-8)
        c = float(np.dot(y, n))
        if c > 0.9999:
            return np.eye(3, dtype=np.float32)
        if c < -0.9999:
            return np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        v = np.cross(y, n)
        s = np.linalg.norm(v)
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
        return (np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))).astype(np.float32)

    def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        vn = np.zeros_like(verts)
        np.add.at(vn, faces[:, 0], fn)
        np.add.at(vn, faces[:, 1], fn)
        np.add.at(vn, faces[:, 2], fn)
        return vn / np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-8)

    def find_canonical_imu_vertices(body_mdl) -> list[int]:
        with torch.inference_mode():
            z_b, z_r = torch.zeros(1, 63), torch.zeros(1, 3)
            tv, tj = _smpl_forward_chunked(body_mdl, z_b, z_r, z_r, chunk=1)
        v, j = tv[0].numpy(), tj[0].numpy()

        def nearest_surface(target_xyz: np.ndarray, tol_xy: float, dir_vec: np.ndarray):
            dir_u = dir_vec / np.linalg.norm(dir_vec)
            d_perp = np.linalg.norm((v - target_xyz) - np.outer((v - target_xyz) @ dir_u, dir_u), axis=-1)
            cand = np.flatnonzero(d_perp < tol_xy)
            if len(cand) == 0:
                return int(np.argmin(np.linalg.norm(v - target_xyz, axis=-1)))
            return int(cand[np.argmax((v[cand] - target_xyz) @ dir_u)])

        return [
            nearest_surface(j[0] + np.array([0.0, 0.03, 0.0]), 0.05, np.array([0.0, 0.0, 1.0])),
            nearest_surface(0.32 * j[4] + 0.68 * j[7], 0.045, np.array([0.18, 0.0, 0.98])),
            nearest_surface(0.32 * j[5] + 0.68 * j[8], 0.045, np.array([-0.18, 0.0, 0.98])),
            nearest_surface(j[15] + np.array([0.0, 0.09, 0.0]), 0.055, np.array([0.0, 0.95, 0.31])),
            nearest_surface(0.24 * j[18] + 0.76 * j[20], 0.04, np.array([0.0, 0.85, 0.52])),
            nearest_surface(0.24 * j[19] + 0.76 * j[21], 0.04, np.array([0.0, 0.85, 0.52])),
        ]

    def add_dashed_silhouette(rgb: np.ndarray, obj_alpha: np.ndarray, dash_px: int = 10, gap_px: int = 6) -> np.ndarray:
        pil_m = Image.fromarray(((obj_alpha > 0.15).astype(np.uint8) * 255))
        dil = np.asarray(pil_m.filter(ImageFilter.MaxFilter(5))) > 127
        ero = np.asarray(pil_m.filter(ImageFilter.MinFilter(3))) > 127
        yy, xx = np.nonzero(dil & (~ero))
        if len(yy) == 0:
            return rgb
        keep = ((xx + yy) % (dash_px + gap_px)) < dash_px
        out = rgb.copy()
        col = np.array([0.48, 0.42, 0.60], dtype=np.float32)
        out[yy[keep], xx[keep]] = 0.78 * col + 0.22 * out[yy[keep], xx[keep]]
        return out

    def add_soft_ground_shadow(bg: np.ndarray, hum_alpha: np.ndarray, obj_alpha: np.ndarray) -> np.ndarray:
        yy, xx = np.nonzero(np.maximum(hum_alpha, obj_alpha * 0.7) > 0.15)
        if len(yy) == 0:
            return bg
        y_bot, x_lo, x_hi = int(yy.max()), int(xx.min()), int(xx.max())
        cx, rx, ry = 0.5 * (x_lo + x_hi), max(0.54 * (x_hi - x_lo), 40.0), 22.0
        H, W = bg.shape[:2]
        gy, gx = np.ogrid[:H, :W]
        sh = np.exp(-2.2 * (((gx - cx) / rx) ** 2 + ((gy - (y_bot - 6)) / ry) ** 2)).astype(np.float32) * 0.13
        return bg * (1.0 - sh[..., None]) + np.array([0.62, 0.66, 0.73], dtype=np.float32) * sh[..., None]

    KF_DIR.mkdir(parents=True, exist_ok=True)
    puck_v, puck_f = make_uv_sphere(0.019)
    halo_v, halo_f = make_torus(0.029, 0.0056)

    meta = body_metadata("omomo")
    body = load_body_model(str(ROOT / meta["body_model_path"])).eval()
    bfaces = body.f.cpu().numpy()
    imu_vids = find_canonical_imu_vertices(body)
    geo_root = str(ROOT / meta["object_geo_root"])
    d = torch.load(ROOT / "process/IMUHOI++cano/processed_split_data_OMOMO_full/test/3813.pt",
                   map_location="cpu", weights_only=False)
    obj_name = str(d["obj_name"])
    kfs = [15, 31, 58, 223, 240, 264]
    pose, trans = d["pose"][kfs].float(), d["trans"][kfs].float()
    with torch.inference_mode():
        gv, gj = _smpl_forward_chunked(body, pose[:, 3:66], pose[:, :3], trans, chunk=8)
    gr = d["obj_rot"][kfs].float()
    if gr.shape[-1] == 6:
        gr = rotation_6d_to_matrix(gr)
    sc = d["obj_scale"][kfs].float() if "obj_scale" in d else None
    go, ofaces = load_object_geometry(obj_name, gr, d["obj_trans"][kfs].float(), sc,
                                      obj_geo_root=geo_root, device="cpu", max_faces=25000)
    ofaces_np = np.asarray(ofaces)
    gv_np, gj_np, go_np = gv.numpy(), gj.numpy(), go.numpy()
    Y_t = heading_rotation_matrix(axis_angle_to_matrix(pose[:, :3])).numpy()

    centered_b, centered_o, all_pts = [], [], []
    for i in range(len(kfs)):
        pelv = gj_np[i, 0].copy()
        cb = (gv_np[i] - pelv) @ Y_t[i]
        co = (go_np[i] - pelv) @ Y_t[i]
        fy = float(min(cb[:, 1].min(), co[:, 1].min()))
        cb[:, 1] -= fy
        co[:, 1] -= fy
        cx, cz = 0.38 * float(co[:, 0].mean()), 0.38 * float(co[:, 2].mean())
        cb[:, 0] -= cx
        co[:, 0] -= cx
        cb[:, 2] -= cz
        co[:, 2] -= cz
        centered_b.append(cb)
        centered_o.append(co)
        all_pts.append(np.concatenate([cb, co], axis=0))

    yaw_rad = math.radians(38.0)
    front = np.array([math.sin(yaw_rad), 0.0, math.cos(yaw_rad)], dtype=np.float64)
    el = math.radians(10.5)
    outward = front * math.cos(el) + np.array([0.0, math.sin(el), 0.0])
    right = np.array([front[2], 0.0, -front[0]])
    up = np.cross(right, -outward)

    pts_cat = np.concatenate(all_pts, axis=0)
    u, v = pts_cat @ right, pts_cat @ up
    v_lo, v_hi = float(v.min()) - 0.06, float(v.max()) + 0.06
    u_lo, u_hi = float(u.min()) - 0.05, float(u.max()) + 0.05
    centre = right * ((u_lo + u_hi) * 0.5) + up * ((v_lo + v_hi) * 0.5)

    W_PX, H_PX = 660, 960
    viewer = HeadlessRenderer(size=(W_PX, H_PX))
    viewer.auto_set_floor = False
    viewer.auto_set_camera_target = False
    viewer.run_animations = False
    viewer.scene.origin.enabled = False
    fov_deg = 27.0
    tan_v = math.tan(math.radians(fov_deg * 0.5))
    tan_h = tan_v * (W_PX / H_PX)
    dist = max(((v_hi - v_lo) * 0.5) / tan_v, ((u_hi - u_lo) * 0.5) / tan_h) * 1.05 + 0.45

    to_light = 0.45 * front - 0.25 * right + np.array([0.0, 0.95, 0.0])
    to_light /= np.linalg.norm(to_light)
    fill_to = 0.55 * front + 0.40 * right + np.array([0.0, 0.45, 0.0])
    fill_to /= np.linalg.norm(fill_to)
    el0, az0 = spherical_coordinates_from_direction(-fill_to, degrees=True)
    l0 = viewer.scene.lights[0]
    l0.shadow_enabled = False
    l0.position = (centre + 15.0 * fill_to).astype(np.float32)
    if getattr(l0, "_debug_lines", None) is not None:
        l0._debug_lines.enabled = False
    l0.elevation, l0.azimuth, l0.strength = float(el0), float(az0), 0.46
    el1, az1 = spherical_coordinates_from_direction(-to_light, degrees=True)
    l1 = viewer.scene.lights[1]
    l1.shadow_enabled = False
    l1.position = (centre + 16.0 * to_light).astype(np.float32)
    if getattr(l1, "_debug_lines", None) is not None:
        l1._debug_lines.enabled = False
    l1.elevation, l1.azimuth, l1.strength = float(el1), float(az1), 0.94

    viewer.scene.camera.is_ortho = False
    viewer.scene.camera.fov = fov_deg
    viewer.scene.camera.target = centre.astype(np.float32)
    viewer.scene.camera.position = (centre + outward * dist).astype(np.float32)
    viewer.shadows_enabled = False
    viewer.scene.floor.enabled = False

    strip_imgs, bboxes = [], []
    for i in range(len(kfs)):
        no = StableMeshes(centered_o[i][None], ofaces_np, name="obj", color=(0.76, 0.70, 0.85, 1.0))
        no.material.ambient, no.material.diffuse = 0.52, 0.30
        viewer.scene.add(no)
        viewer._init_scene()
        viewer.render(0, 0, export=True, transparent_background=True)
        o_rgba = np.asarray(viewer.get_current_frame_as_image(alpha=True)).astype(np.float32) / 255.0
        viewer.scene.remove(no)

        nb = StableMeshes(centered_b[i][None], bfaces, name="hum", color=(0.64, 0.80, 0.96, 1.0))
        nb.material.ambient, nb.material.diffuse = 0.43, 0.45
        viewer.scene.add(nb)
        viewer._init_scene()
        viewer.render(0, 0, export=True, transparent_background=True)
        b_rgba = np.asarray(viewer.get_current_frame_as_image(alpha=True)).astype(np.float32) / 255.0
        viewer.scene.remove(nb)

        vnorms = compute_vertex_normals(centered_b[i], bfaces)
        imu_nodes = []
        for k_imu, vid in enumerate(imu_vids):
            n_surf = vnorms[vid] / max(np.linalg.norm(vnorms[vid]), 1e-6)
            p_imu = centered_b[i][vid] + 0.013 * n_surf
            R_ring = rot_from_y_to_normal(n_surf)
            npuck = StableMeshes((puck_v + p_imu[None])[None], puck_f, name=f"p_{k_imu}", color=(0.17, 0.19, 0.23, 1.0))
            npuck.material.ambient, npuck.material.diffuse = 0.45, 0.45
            nhalo = StableMeshes(((halo_v @ R_ring.T) + p_imu[None])[None], halo_f, name=f"h_{k_imu}", color=(0.30, 0.80, 0.22, 1.0))
            nhalo.material.ambient, nhalo.material.diffuse = 0.68, 0.32
            imu_nodes += [npuck, nhalo]
        viewer.scene.add(*imu_nodes)
        viewer._init_scene()
        viewer.render(0, 0, export=True, transparent_background=True)
        m_rgba = np.asarray(viewer.get_current_frame_as_image(alpha=True)).astype(np.float32) / 255.0
        viewer.scene.remove(*imu_nodes)

        bg = add_soft_ground_shadow(np.ones_like(b_rgba[..., :3]), b_rgba[..., 3], o_rgba[..., 3])
        ao = o_rgba[..., 3:4] * 0.30
        c1 = add_dashed_silhouette(o_rgba[..., :3] * ao + bg * (1.0 - ao), o_rgba[..., 3])
        ab = b_rgba[..., 3:4] * 0.87
        c2 = b_rgba[..., :3] * ab + c1 * (1.0 - ab)
        front_obj = o_rgba[..., 3:4] * 0.14
        c2 = o_rgba[..., :3] * front_obj + c2 * (1.0 - front_obj)
        am = m_rgba[..., 3:4]
        c3 = m_rgba[..., :3] * am + c2 * (1.0 - am)

        yy, xx = np.nonzero(np.maximum.reduce([b_rgba[..., 3], o_rgba[..., 3], m_rgba[..., 3]]) > 0.05)
        bboxes.append((int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())))
        strip_imgs.append(Image.fromarray((np.clip(c3, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)))

    y0_all = max(0, min(b[1] for b in bboxes) - 18)
    y1_all = min(H_PX, max(b[3] for b in bboxes) + 28)
    half_w = max((b[2] - b[0]) for b in bboxes) // 2 + 20
    for i, im_pil in enumerate(strip_imgs):
        cx_i = (bboxes[i][0] + bboxes[i][2]) // 2
        x0_i = max(0, cx_i - half_w)
        x1_i = min(W_PX, x0_i + 2 * half_w)
        im_pil.crop((x0_i, y0_all, x1_i, y1_all)).save(KF_DIR / f"yaw_crop_kf{i}.png")

    (KF_DIR / "meta.json").write_text(json.dumps({"stem": "3813", "obj_name": obj_name, "keyframes": kfs}, indent=2) + "\n")
    viewer.window.close()


def compose_transition_supervision_figure(out_stem: Path) -> None:
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")

    # Full-figure overlay axes in physical inches [0..WIDTH, 0..HEIGHT]
    ov = fig.add_axes([0, 0, 1, 1], frameon=False)
    ov.set_xlim(0.0, WIDTH)
    ov.set_ylim(0.0, HEIGHT)
    ov.set_axis_off()

    # --- 0. Clean academic top header (black text on white, no box) + right-aligned mini legend ---
    hdr_y = HEIGHT - 0.125
    ov.text(0.045, hdr_y, r"Heading-aligned pose feature $\mathbf{b}_t$",
            fontsize=6.4, fontweight="bold", color=INK, ha="left", va="center", zorder=3)

    lx1 = 1.84
    ov.scatter([lx1], [hdr_y + 0.004], s=22, facecolor="#2c3038", edgecolor="#4ccc38", linewidth=1.25, zorder=4)
    ov.text(lx1 + 0.068, hdr_y, "6 body IMUs", fontsize=5.7, color=INK, ha="left", va="center")

    lx2 = 2.55
    ov.add_patch(Rectangle((lx2, hdr_y - 0.044), 0.122, 0.090,
                           facecolor="#ebe6f2", edgecolor="#7b6d96", linewidth=0.72, linestyle=(0, (2.2, 1.4)), zorder=3))
    ov.text(lx2 + 0.155, hdr_y, "object (unseen)", fontsize=5.7, color=INK2, ha="left", va="center")

    # --- 1. Six heading-aligned 3D human-object lifecycle keyframes ---
    t_start = 0.285
    t_end = 0.785
    dk = 0.172  # \Delta k preparatory horizon

    kf_specs = [
        dict(idx=0, title="Stoop",   sub="pre-onset",           col=AMBER,     u=0.198, arrow="down_reach"),
        dict(idx=1, title="Onset",   sub=r"$t_{\mathrm{start}}$", col=BLUE,      u=t_start, arrow=None),
        dict(idx=2, title="Carry",   sub="active hold",         col="#3d79bd", u=0.455, arrow=None),
        dict(idx=3, title="Lower",   sub="pre-release",         col=AMBER,     u=0.698, arrow="down_lower"),
        dict(idx=4, title="Release", sub=r"$t_{\mathrm{end}}$",   col=CORAL,     u=t_end, arrow=None),
        dict(idx=5, title="Retract", sub="post-rel.",           col=MUTED,     u=0.908, arrow="up_retract"),
    ]

    kf_left, kf_right = 0.045, WIDTH - 0.045
    slot_w = (kf_right - kf_left) / 6.0
    kf_y0, kf_h = 1.32, 0.96

    kf_centers_x = []
    for sp in kf_specs:
        i = sp["idx"]
        sx = kf_left + i * slot_w
        cx = sx + 0.5 * slot_w
        kf_centers_x.append(cx)

        ax_k = fig.add_axes([(sx + 0.008) / WIDTH, kf_y0 / HEIGHT, (slot_w - 0.016) / WIDTH, kf_h / HEIGHT], frameon=False)
        ax_k.set_axis_off()
        im = mpimg.imread(KF_DIR / f"yaw_crop_kf{i}.png")
        ax_k.imshow(im, interpolation="none")

        if sp["arrow"] == "down_reach":
            ax_k.annotate("", xy=(0.24, 0.25), xytext=(0.14, 0.54), xycoords="axes fraction",
                          arrowprops=dict(arrowstyle="->,head_width=0.20,head_length=0.22",
                                          color=AMBER, lw=1.02, connectionstyle="arc3,rad=0.22"))
        elif sp["arrow"] == "down_lower":
            ax_k.annotate("", xy=(0.14, 0.30), xytext=(0.10, 0.59), xycoords="axes fraction",
                          arrowprops=dict(arrowstyle="->,head_width=0.20,head_length=0.22",
                                          color=AMBER, lw=1.02, connectionstyle="arc3,rad=0.16"))
        elif sp["arrow"] == "up_retract":
            ax_k.annotate("", xy=(0.16, 0.63), xytext=(0.16, 0.35), xycoords="axes fraction",
                          arrowprops=dict(arrowstyle="->,head_width=0.20,head_length=0.22",
                                          color=INK2, lw=0.92))

        bar_y = kf_y0 - 0.018
        ov.plot([sx + 0.045, sx + slot_w - 0.045], [bar_y, bar_y],
                color=sp["col"], linewidth=1.8, solid_capstyle="round", zorder=4)
        ov.text(cx, bar_y - 0.026, sp["title"], fontsize=6.05, fontweight="bold",
                color=INK, ha="center", va="top")
        ov.text(cx, bar_y - 0.128, sp["sub"], fontsize=5.35,
                color=sp["col"] if sp["col"] != MUTED else INK2, ha="center", va="top")

    # --- Shared horizontal timeline geometry ---
    tl_x0, tl_x1 = 0.855, WIDTH - 0.068
    tl_w = tl_x1 - tl_x0
    lbl_x = tl_x0 - 0.125
    u_grid = np.linspace(0.0, 1.0, 700)

    def u_to_x(u_val: float) -> float:
        return tl_x0 + u_val * tl_w

    # --- 2. Thin Physical Interaction State & Object-IMU Reference Strip ---
    phys_y0, phys_h = 0.765, 0.205
    ax_p = fig.add_axes([tl_x0 / WIDTH, phys_y0 / HEIGHT, tl_w / WIDTH, phys_h / HEIGHT])
    ax_p.set_xlim(0.0, 1.0)
    ax_p.set_ylim(0.0, 1.0)
    ax_p.set_xticks([])
    ax_p.set_yticks([])

    ax_p.axvspan(0.0, t_start, facecolor=REST_FILL, edgecolor="none", zorder=0)
    ax_p.axvspan(t_start, t_end, facecolor=HOLD_FILL, edgecolor="none", zorder=0)
    ax_p.axvspan(t_end, 1.0, facecolor=REST_FILL, edgecolor="none", zorder=0)
    for sp_v in ax_p.spines.values():
        sp_v.set_edgecolor("#c6c9cf")
        sp_v.set_linewidth(0.6)

    acc_o = (
        0.58 * np.exp(-0.5 * ((u_grid - (t_start + 0.045)) / 0.032) ** 2)
        + 0.14 * ((u_grid >= t_start) & (u_grid <= t_end)).astype(float)
        * (0.6 + 0.4 * np.sin(2.0 * np.pi * (u_grid - t_start) / 0.24) ** 2)
        + 0.52 * np.exp(-0.5 * ((u_grid - (t_end - 0.03)) / 0.030) ** 2)
        + 0.26 * np.exp(-(np.maximum(u_grid - t_end, 0.0)) / 0.035)
        * np.abs(np.sin(2.0 * np.pi * (u_grid - t_end) / 0.045))
        * (u_grid >= t_end).astype(float)
    )
    ax_p.plot(u_grid, 0.12 + 0.72 * np.clip(acc_o, 0.0, 1.0), color="#5c626d", lw=0.92, zorder=3)
    ax_p.text(0.142, 0.57, r"$\mathbf{a}_O\!\approx\!\mathbf{0}$ (rest)", fontsize=5.1, color=INK2, ha="center", va="center", zorder=4)
    ax_p.text(0.535, 0.64, r"Active contact ($c_t\!=\!1$)", fontsize=5.35, fontweight="bold", color=BLUE_DARK, ha="center", va="center", zorder=4)
    ax_p.text(0.895, 0.58, "settling", fontsize=5.0, color=INK2, ha="center", va="center", zorder=4)

    ov.text(lbl_x, phys_y0 + 0.5 * phys_h, "Physical\nstate & IMU",
            fontsize=5.45, color=INK2, ha="right", va="center", linespacing=1.12)

    # Dashed leader lines from each 3D pose keyframe down to the top of the physical timeline
    for cx, sp in zip(kf_centers_x, kf_specs):
        tx = u_to_x(sp["u"])
        con = ConnectionPatch(
            xyA=(cx, kf_y0 - 0.252), coordsA=ov.transData,
            xyB=(tx, phys_y0 + phys_h + 0.008), coordsB=ov.transData,
            color=sp["col"] if sp["col"] != MUTED else "#7d828c",
            linewidth=0.70, linestyle=(0, (2.2, 1.6)), alpha=0.88, zorder=3,
        )
        fig.add_artist(con)
        ov.scatter([tx], [phys_y0 + phys_h + 0.008], s=8, color=sp["col"] if sp["col"] != MUTED else "#7d828c", zorder=5)

    # --- 3. Compact Single-Track Dashed Container for Both Auxiliary Heads ---
    box_y0, box_y1 = 0.028, 0.705
    ov.add_patch(FancyBboxPatch(
        (0.035, box_y0), WIDTH - 0.070, box_y1 - box_y0,
        boxstyle="round,pad=0.010,rounding_size=0.050",
        facecolor="#fafbfd", edgecolor="#8b919c", linewidth=0.82, linestyle=(0, (3.2, 2.0)), zorder=1,
    ))
    ov.text(0.082, box_y1 - 0.030,
            r"Training-only transition supervision on $\mathbf{b}_t$  (unused at inference)",
            fontsize=5.6, style="italic", fontweight="bold", color="#4e545e", ha="left", va="top", zorder=4)

    sup_y0, sup_h = 0.195, 0.370
    ax_s = fig.add_axes([tl_x0 / WIDTH, sup_y0 / HEIGHT, tl_w / WIDTH, sup_h / HEIGHT])
    ax_s.set_facecolor("white")
    ax_s.set_xlim(0.0, 1.0)
    ax_s.set_ylim(0.0, 1.32)
    ax_s.set_yticks([0.0, 1.0])
    ax_s.set_yticklabels(["0", "1"], fontsize=4.9, color=INK2)
    ax_s.tick_params(axis="y", length=1.6, width=0.55, pad=1.2, colors=INK2)

    for u_ev in (t_start - dk, t_start, t_end - dk, t_end):
        ax_s.axvline(u_ev, color="#d5d8de", lw=0.55, ls=(0, (1.8, 1.6)), zorder=1)

    # (A) Anticipation head: preparatory windows [t_start - \Delta k, t_start) and [t_end - \Delta k, t_end)
    ant_gt = (((u_grid >= (t_start - dk)) & (u_grid < t_start))
              | ((u_grid >= (t_end - dk)) & (u_grid < t_end))).astype(float)
    ax_s.fill_between(u_grid, 0.0, ant_gt * 0.90, color=AMBER_FILL, step="mid", zorder=1)
    ax_s.step(u_grid, ant_gt * 0.90, where="mid", color="#c9933b", lw=0.80, ls=(0, (2.2, 1.4)), zorder=2)

    def smooth_ant_pulse(u_arr, u0, u1):
        rise = 1.0 / (1.0 + np.exp(-(u_arr - (u0 + 0.016)) / 0.012))
        fall = 1.0 - 1.0 / (1.0 + np.exp(-(u_arr - (u1 - 0.010)) / 0.009))
        return 0.02 + 0.86 * rise * fall

    ant_pred = np.maximum(smooth_ant_pulse(u_grid, t_start - dk, t_start),
                          smooth_ant_pulse(u_grid, t_end - dk, t_end))
    ax_s.plot(u_grid, ant_pred, color=AMBER, lw=1.30, zorder=3)

    for w_u0, w_u1, w_lbl in [
        (t_start - dk, t_start, "stoop &\nreach"),
        (t_end - dk, t_end, "decel. &\nlower"),
    ]:
        wm = 0.5 * (w_u0 + w_u1)
        ax_s.annotate("", xy=(w_u1 - 0.006, 1.08), xytext=(w_u0 + 0.006, 1.08),
                      arrowprops=dict(arrowstyle="<->,head_width=0.14,head_length=0.17", color=AMBER, lw=0.78), zorder=5)
        ax_s.text(wm, 1.11, r"$\Delta k$", fontsize=5.45, fontweight="bold", color=AMBER, ha="center", va="bottom", zorder=5)
        ax_s.text(wm, 0.42, w_lbl, fontsize=4.75, color="#8a5004", ha="center", va="center", linespacing=1.02, zorder=5)

    # (B) Endpoint head: onset & release boundary heatmaps right at t_start and t_end
    sig = 0.019
    e_start = np.exp(-0.5 * ((u_grid - t_start) / sig) ** 2)
    e_end = np.exp(-0.5 * ((u_grid - t_end) / sig) ** 2)

    ax_s.fill_between(u_grid, 0.0, 1.02 * e_start, color=BLUE, alpha=0.22, lw=0, zorder=3)
    ax_s.plot(u_grid, 1.02 * e_start, color=BLUE, lw=1.35, zorder=5)
    ax_s.fill_between(u_grid, 0.0, 1.02 * e_end, color=CORAL, alpha=0.22, lw=0, zorder=3)
    ax_s.plot(u_grid, 1.02 * e_end, color=CORAL, lw=1.35, zorder=5)

    ax_s.text(t_start + 0.026, 0.88, r"$\hat{e}^{\mathrm{start}}_t$", fontsize=5.65, fontweight="bold",
              color=BLUE_DARK, ha="left", va="center", zorder=6)
    ax_s.text(t_end + 0.026, 0.88, r"$\hat{e}^{\mathrm{end}}_t$", fontsize=5.65, fontweight="bold",
              color=CORAL, ha="left", va="center", zorder=6)

    ax_s.set_xticks([0.0, t_start - dk, t_start, t_end - dk, t_end])
    ax_s.set_xticklabels([r"$t_0$", r"$t_{\mathrm{start}}\!-\!\Delta k$", r"$t_{\mathrm{start}}$",
                          r"$t_{\mathrm{end}}\!-\!\Delta k$", r"$t_{\mathrm{end}}$"],
                         fontsize=5.25, color=INK)
    ax_s.tick_params(axis="x", length=2.0, width=0.58, pad=1.4, colors=INK2)

    for side in ("top", "right"):
        ax_s.spines[side].set_visible(False)
    ax_s.spines["left"].set_color("#aeb3bc")
    ax_s.spines["bottom"].set_color("#aeb3bc")
    ax_s.spines["left"].set_linewidth(0.6)
    ax_s.spines["bottom"].set_linewidth(0.6)

    # Left two-item academic label with non-overlapping color swatches
    cy = sup_y0 + 0.5 * sup_h
    ov.text(lbl_x, cy + 0.092, "1) Endpoint", fontsize=5.4, fontweight="bold", color=INK,
            ha="right", va="center")
    ov.plot([0.115, 0.175], [cy + 0.010, cy + 0.010], color=BLUE, lw=1.65, solid_capstyle="round", zorder=5)
    ov.plot([0.220, 0.280], [cy + 0.010, cy + 0.010], color=CORAL, lw=1.65, solid_capstyle="round", zorder=5)
    ov.text(lbl_x, cy + 0.010, r"peaks ($\hat{\mathbf{e}}_t$)", fontsize=4.95, color=INK2,
            ha="right", va="center")

    ov.text(lbl_x, cy - 0.088, "2) Anticipation", fontsize=5.4, fontweight="bold", color=INK,
            ha="right", va="center")
    ov.plot([0.125, 0.220], [cy - 0.170, cy - 0.170], color=AMBER, lw=1.65, solid_capstyle="round", zorder=5)
    ov.text(lbl_x, cy - 0.170, r"windows ($\hat{\mathbf{a}}_t$)", fontsize=4.95, color=INK2,
            ha="right", va="center")

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), dpi=600, facecolor="white")
    fig.savefig(out_stem.with_suffix(".png"), dpi=450, facecolor="white")
    plt.close(fig)

    for target in (ROOT / "experiments/Figures/transition_supervision.pdf",
                   ROOT / "latex/Figures/transition_supervision.pdf"):
        if target.parent.is_dir():
            shutil.copy2(out_stem.with_suffix(".pdf"), target)
            print(f"[FigTransition] Synced -> {target}")
    print(f"[FigTransition] Saved -> {out_stem.with_suffix('.pdf')} ({WIDTH:.2f} x {HEIGHT:.2f} in)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerender", action="store_true", help="Re-render 3D pose keyframes from OMOMO test split.")
    args, _ = parser.parse_known_args()

    if args.rerender or not (KF_DIR / "yaw_crop_kf5.png").is_file():
        rerender_keyframes()
    compose_transition_supervision_figure(OUT_STEM)


if __name__ == "__main__":
    main()
