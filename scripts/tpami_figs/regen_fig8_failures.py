#!/usr/bin/env python3
"""Regenerate Fig. 9 (interaction_modes.pdf): 5-panel studio comparison between 3-branch IMU-HOI (frozen HP) and IMU-HOI++."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
STUDIO_DIR = ROOT / "experiments/13_interaction_mode_strata/failure_cases_3b"
PRED_DIR = ROOT / "outputs/qualitative_fig8_failures"
OUT_STEM = ROOT / "experiments/13_interaction_mode_strata/interaction_modes"

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["font.size"] = 6.8

WIDTH = 7.16  # IEEE TPAMI \textwidth (in)
INK, INK2, PANEL_BORDER = "#0b0b0b", "#4a4946", "#c6c9cf"

PALETTE = {
    "imuhoi3b": {"human": (0.95, 0.68, 0.12, 1.0), "object": (0.76, 0.46, 0.02, 1.0)},
    "ours":     {"human": (0.20, 0.53, 0.88, 1.0), "object": (0.07, 0.29, 0.62, 1.0)},
    "gt":       {"human": (0.64, 0.67, 0.72, 1.0), "object": (0.40, 0.43, 0.49, 1.0)},
}
GT_GHOST_OPACITY = 0.56
MARKER_TRUE_COL = (0.05, 0.76, 0.36, 1.0)
MARKER_FALSE_COL = (0.91, 0.15, 0.17, 1.0)

SELECTED_6 = [
    dict(id="a_wrong_hand",     title="(a) Wrong-hand gluing",
         ds="omomo",  stem="515",                                              start=94,  end=132, anchor="own_root",     yaw=24.0, force_yaw=24.0, mode="contact"),
    dict(id="b_release_stick",  title="(b) Release-hand sticking",
         ds="omomo",  stem="5475",                                             start=79,  end=131, anchor="own_root",     yaw=24.0, mode="contact"),
    dict(id="c_biman_collapse", title="(c) Bimanual collapse",
         ds="omomo",  stem="3887",                                             start=9,   end=65,  anchor="own_root",     yaw=24.0, mode="contact"),
    dict(id="d_post_release",   title="(d) Stationary-object drag",
         ds="hodome", stem="subject02_box",                                    start=50,  end=110, anchor="window_start", yaw=26.0, mode="release"),
    dict(id="e_fast_swing",     title="(e) Fast-swing lever-arm flip",
         ds="imhd",   stem="20230825__20230825_songzn_bat__bat_lefthand_swing", start=498, end=533, anchor="own_root",     yaw=20.0, mode="contact"),
]


def make_uv_sphere(radius: float = 0.046, rings: int = 10, sectors: int = 14):
    verts, faces = [], []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        for s in range(sectors):
            theta = 2.0 * math.pi * s / sectors
            verts.append([
                radius * math.sin(phi) * math.cos(theta),
                radius * math.cos(phi),
                radius * math.sin(phi) * math.sin(theta),
            ])
    for r in range(rings):
        for s in range(sectors):
            sn = (s + 1) % sectors
            i0, i1 = r * sectors + s, r * sectors + sn
            i2, i3 = (r + 1) * sectors + s, (r + 1) * sectors + sn
            faces += [[i0, i2, i1], [i1, i2, i3]]
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def rerender_studio_strips() -> list[dict]:
    import torch
    from PIL import Image

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts/qual_render"))
    from aitviewer.configuration import CONFIG as AIT
    AIT.update_conf({"z_up": False})
    from aitviewer.headless import HeadlessRenderer
    from aitviewer.scene.light import spherical_coordinates_from_direction

    from common import body_metadata
    from eval_IMUHOI import _to_smpl24_joint_positions
    from process.preprocess import load_object_geometry
    from utils.human_pose import load_body_model
    from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle, rotation_6d_to_matrix
    from vis_IMUHOI import StableMeshes, _smpl_forward_chunked

    sphere_v, sphere_f = make_uv_sphere(0.046)
    STUDIO_DIR.mkdir(parents=True, exist_ok=True)
    viewer = HeadlessRenderer(size=(3200, 1170))
    body_cache: dict = {}

    def set_studio_floor(floor_y: float, side: float = 800.0, tile_size: float = 0.55) -> None:
        viewer.auto_set_floor = False
        viewer.auto_set_camera_target = False
        viewer.run_animations = False
        viewer.shadows_enabled = True
        viewer.scene.origin.enabled = False
        viewer.scene.background_color = (0.942, 0.949, 0.960, 1.0)
        floor = viewer.scene.floor
        floor.enabled = True
        floor.tiling = True
        floor.c1 = np.array([0.968, 0.973, 0.982, 1.0], dtype=np.float32)
        floor.c2 = np.array([0.902, 0.914, 0.932, 1.0], dtype=np.float32)
        floor.n_tiles = int(round(side / tile_size))
        floor.side_length = side
        v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        verts, norms, uvs = floor._get_renderable_data(v1, v2, side)
        verts[:, 1] = float(floor_y)
        floor.vertices, floor.normals, floor.uvs = verts, norms, uvs
        floor.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        if hasattr(floor, "vbo_vertices"):
            floor.vbo_vertices.write(floor.vertices.astype("f4").tobytes())
        floor.material.ambient = 0.34
        floor.material.diffuse = 0.28
        viewer.scene.camera.far = max(2000.0, 2.0 * side)

    def configure_studio_lights(front: np.ndarray, right: np.ndarray, center: np.ndarray) -> None:
        to_light = 0.36 * front - 0.20 * right + np.array([0.0, 1.08, 0.0], dtype=np.float64)
        to_light = to_light / np.linalg.norm(to_light)
        fill_to = 0.55 * front + 0.35 * right + np.array([0.0, 0.65, 0.0], dtype=np.float64)
        fill_to = fill_to / np.linalg.norm(fill_to)
        el0, az0 = spherical_coordinates_from_direction(-fill_to, degrees=True)
        l0 = viewer.scene.lights[0]
        l0.shadow_enabled = False
        l0.position = (center + 15.0 * fill_to).astype(np.float32)
        if getattr(l0, "_debug_lines", None) is not None:
            l0._debug_lines.enabled = False
        l0.elevation, l0.azimuth, l0.strength = float(el0), float(az0), 0.32

        el1, az1 = spherical_coordinates_from_direction(-to_light, degrees=True)
        l1 = viewer.scene.lights[1]
        l1.shadow_enabled = True
        l1.position = (center + 18.0 * to_light).astype(np.float32)
        if getattr(l1, "_debug_lines", None) is not None:
            l1._debug_lines.enabled = False
        l1.elevation, l1.azimuth, l1.strength = float(el1), float(az1), 1.18
        l1.shadow_map_size, l1.shadow_map_near, l1.shadow_map_far = 10.0, 2.0, 40.0

    def build_meshes(ds: str, payload: dict, frames: list[int], is_gt: bool):
        if ds not in body_cache:
            meta = body_metadata(ds)
            body = load_body_model(str(ROOT / meta["body_model_path"])).eval()
            body_cache[ds] = (body, body.f.cpu().numpy(), str(ROOT / meta["object_geo_root"]))
        body, bfaces, geo_root = body_cache[ds]
        obj_name, sc_all = payload["obj_name"], payload["gt_obj_scale"]
        b_verts, o_verts, palms_out, ofaces_np = [], [], [], None
        for f in frames:
            sc = sc_all[f:f + 1].float() if sc_all is not None else None
            if is_gt:
                gp, gt = payload["gt_pose"][f:f + 1].float(), payload["gt_trans"][f:f + 1].float()
                with torch.inference_mode():
                    gv, gj = _smpl_forward_chunked(body, gp[:, 3:66], gp[:, :3], gt, chunk=4)
                gr = payload["gt_obj_rot"][f:f + 1].float()
                if gr.shape[-1] == 6:
                    gr = rotation_6d_to_matrix(gr)
                go, ofaces = load_object_geometry(obj_name, gr, payload["gt_obj_trans"][f:f + 1].float(),
                                                  sc, obj_geo_root=geo_root, device="cpu", max_faces=35000)
                b_verts.append(gv[0].numpy())
                o_verts.append(go[0].numpy())
                palms_out.append(gj[0, [20, 21]].numpy())
            else:
                aa = matrix_to_axis_angle(payload["local_rot"][f:f + 1, :22].double()).float().reshape(1, 22, 3)
                rt = payload["root_trans"][f:f + 1].float()
                with torch.inference_mode():
                    pv, _ = _smpl_forward_chunked(body, aa[:, 1:].reshape(1, 63), aa[:, 0], rt, chunk=4)
                po, ofaces = load_object_geometry(obj_name, payload["obj_rot"][f:f + 1].float(),
                                                  payload["obj_trans"][f:f + 1].float(),
                                                  sc, obj_geo_root=geo_root, device="cpu", max_faces=35000)
                b_verts.append(pv[0].numpy())
                o_verts.append(po[0].numpy())
                palms_out.append(payload["palms"][f].numpy())
            if ofaces_np is None:
                ofaces_np = np.asarray(ofaces)
        return np.stack(b_verts, 0), bfaces, np.stack(o_verts, 0), ofaces_np, np.stack(palms_out, 0)

    records = []
    for cand in SELECTED_6:
        ds, stem, s, e = cand["ds"], cand["stem"], cand["start"], cand["end"]
        frames = [int(round(v)) for v in np.linspace(s + 2, e - 3, 3)]
        p_ours = torch.load(PRED_DIR / f"{ds}__{stem}__ours_b2.pt", map_location="cpu", weights_only=False)
        p_base = torch.load(PRED_DIR / f"{ds}__{stem}__imuhoi3b.pt", map_location="cpu", weights_only=False)

        if ds not in body_cache:
            meta = body_metadata(ds)
            body = load_body_model(str(ROOT / meta["body_model_path"])).eval()
            body_cache[ds] = (body, body.f.cpu().numpy(), str(ROOT / meta["object_geo_root"]))
        with torch.inference_mode():
            _, gj_win = _smpl_forward_chunked(body_cache[ds][0], p_ours["gt_pose"][s:e, 3:66].float(),
                                              p_ours["gt_pose"][s:e, :3].float(),
                                              p_ours["gt_trans"][s:e].float(), chunk=32)
            gt_palms_win = _to_smpl24_joint_positions(gj_win)[:, 22:24].numpy()

        def window_stats(p_m):
            obj_f = (p_m["obj_trans"][s:e] - p_m["gt_obj_trans"][s:e]).norm(dim=-1).numpy() * 100.0
            gt_c = p_m["gt_contact"][s:e].numpy().astype(bool)
            err_lr = np.linalg.norm(
                (p_m["obj_trans"][s:e].numpy()[:, None, :] - p_m["palms"][s:e].numpy())
                - (p_m["gt_obj_trans"][s:e].numpy()[:, None, :] - gt_palms_win),
                axis=-1,
            ) * 100.0
            vals = [err_lr[gt_c[:, h], h] for h in (0, 1) if gt_c[:, h].any()]
            return {
                "obj_cm": round(float(obj_f.mean()), 1),
                "hoi_cm": round(float(np.concatenate(vals).mean()), 1) if vals else None,
            }

        gt_geo = build_meshes(ds, p_ours, frames, is_gt=True)
        ours_geo = build_meshes(ds, p_ours, frames, is_gt=False)
        base_geo = build_meshes(ds, p_base, frames, is_gt=False)

        fwd = axis_angle_to_matrix(p_ours["gt_pose"][frames, :3])[:, :, 2].numpy().astype(np.float64).mean(0)
        fwd[1] = 0.0
        fwd = fwd / max(np.linalg.norm(fwd), 1e-6)
        err_vec = ((p_base["obj_trans"][frames] - p_base["root_trans"][frames])
                   - (p_ours["gt_obj_trans"][frames] - p_ours["gt_trans"][frames])).numpy().mean(0)
        err_vec[1] = 0.0

        if cand.get("force_yaw") is not None:
            right0 = np.array([fwd[2], 0.0, -fwd[0]])
            rel_obj = gt_geo[2].mean((0, 1)) - gt_geo[0].mean((0, 1))
            best_yaw = abs(float(cand["force_yaw"])) if float(np.dot(rel_obj, right0)) >= 0 else -abs(float(cand["force_yaw"]))
        else:
            best_yaw, best_score = cand["yaw"], -1.0
            for test_yaw in np.linspace(-52.0, 52.0, 43):
                ar = math.radians(float(test_yaw))
                fr = np.array([math.cos(ar) * fwd[0] + math.sin(ar) * fwd[2], 0.0,
                               -math.sin(ar) * fwd[0] + math.cos(ar) * fwd[2]])
                rt = np.array([fr[2], 0.0, -fr[0]])
                sc = abs(float(np.dot(err_vec, rt))) + 0.06 * math.cos(math.radians(abs(test_yaw) - 22.0))
                if sc > best_score:
                    best_score, best_yaw = sc, float(test_yaw)

        ar = math.radians(best_yaw)
        front = np.array([math.cos(ar) * fwd[0] + math.sin(ar) * fwd[2], 0.0,
                          -math.sin(ar) * fwd[0] + math.cos(ar) * fwd[2]])
        el = math.radians(16.5)
        outward = front * math.cos(el) + np.array([0.0, math.sin(el), 0.0])
        right = np.array([front[2], 0.0, -front[0]])
        up = np.cross(right, -outward)
        floor_y = float(min(gt_geo[0][..., 1].min(), gt_geo[2][..., 1].min() + 0.04))

        def pack_strip(pred_geo, p_pred):
            gb, gf, go, gof, _ = gt_geo
            pb, pf, po, pof, ppalms = pred_geo
            gb_c, go_c, pb_c, po_c, pp_c = gb.copy(), go.copy(), pb.copy(), po.copy(), ppalms.copy()
            gt_r0 = np.array([p_ours["gt_trans"][s, 0].item(), floor_y, p_ours["gt_trans"][s, 2].item()])
            pr_r0 = np.array([p_pred["root_trans"][s, 0].item(), floor_y, p_pred["root_trans"][s, 2].item()])
            lo_u, hi_u = [], []
            for i, f in enumerate(frames):
                if cand["anchor"] == "own_root":
                    g_sh = np.array([p_ours["gt_trans"][f, 0].item(), floor_y, p_ours["gt_trans"][f, 2].item()])
                    p_sh = np.array([p_pred["root_trans"][f, 0].item(), floor_y, p_pred["root_trans"][f, 2].item()])
                else:
                    g_sh, p_sh = gt_r0, pr_r0
                gb_c[i] -= g_sh
                go_c[i] -= g_sh
                pb_c[i] -= p_sh
                po_c[i] -= p_sh
                pp_c[i] -= p_sh
                u_i = np.concatenate([gb_c[i], go_c[i], pb_c[i], po_c[i]], axis=0) @ right
                lo_u.append(float(u_i.min()))
                hi_u.append(float(u_i.max()))
            cur_x = -lo_u[0]
            for i in range(len(frames)):
                if i > 0:
                    cur_x += hi_u[i - 1] - lo_u[i] + 0.20
                dx = right * cur_x
                gb_c[i] += dx
                go_c[i] += dx
                pb_c[i] += dx
                po_c[i] += dx
                pp_c[i] += dx
            return (gb_c, gf, go_c, gof), (pb_c, pf, po_c, pof, pp_c)

        gt_pk_b, base_pk = pack_strip(base_geo, p_base)
        gt_pk_o, ours_pk = pack_strip(ours_geo, p_ours)

        fov_deg = 34.0
        w_px, h_px = viewer.window_size
        tan_half_v = math.tan(math.radians(fov_deg * 0.5))
        tan_half_h = tan_half_v * (w_px / h_px)

        def cam_req(gt_pk, pr_pk):
            pts = np.concatenate([gt_pk[0].reshape(-1, 3), gt_pk[2].reshape(-1, 3),
                                  pr_pk[0].reshape(-1, 3), pr_pk[2].reshape(-1, 3)], axis=0)
            u, v, w = pts @ right, pts @ up, pts @ outward
            v_lo, v_hi = float(v.min()) - 0.11, float(v.max()) + 0.06
            u_lo, u_hi = float(u.min()) - 0.10, float(u.max()) + 0.12
            centre = right * ((u_lo + u_hi) * 0.5) + up * ((v_lo + v_hi) * 0.5) + outward * float((w.min() + w.max()) * 0.5)
            dist = max(((v_hi - v_lo) * 0.5) / tan_half_v, ((u_hi - u_lo) * 0.5) / tan_half_h) * 1.06 + float((w.max() - w.min()) * 0.5)
            return centre, dist

        c_b, d_b = cam_req(gt_pk_b, base_pk)
        c_o, d_o = cam_req(gt_pk_o, ours_pk)
        shared_dist = float(max(d_b, d_o, 3.2))

        def render_3layer(gt_pk, pr_pk, p_pred, centre, method_key: str, th_contact: float, out_name: str):
            viewer.scene.camera.is_ortho = False
            viewer.scene.camera.fov = fov_deg
            viewer.scene.camera.target = centre.astype(np.float32)
            viewer.scene.camera.position = (centre + outward * shared_dist).astype(np.float32)

            def make_pred_nodes():
                nodes = []
                c_probs, gt_con = p_pred.get("pred_contact_prob"), p_pred["gt_contact"]
                hc, oc = PALETTE[method_key]["human"], PALETTE[method_key]["object"]
                for i, f in enumerate(frames):
                    nb = StableMeshes(pr_pk[0][i:i + 1], pr_pk[1], name=f"pr_b_{i}", color=hc)
                    nb.material.ambient, nb.material.diffuse = 0.27, 0.45
                    no = StableMeshes(pr_pk[2][i:i + 1], pr_pk[3], name=f"pr_o_{i}", color=oc)
                    no.material.ambient, no.material.diffuse = 0.25, 0.50
                    nodes += [nb, no]
                    if c_probs is not None:
                        for h_i in (0, 1):
                            if float(c_probs[f, h_i].item()) >= th_contact:
                                scol = MARKER_TRUE_COL if bool(gt_con[f, h_i].item()) else MARKER_FALSE_COL
                                sv = (sphere_v + pr_pk[4][i, h_i][None, :])[None, :, :]
                                ns = StableMeshes(sv, sphere_f, name=f"palm_{i}_{h_i}", color=scol)
                                ns.material.ambient, ns.material.diffuse = 0.46, 0.46
                                nodes.append(ns)
                return nodes

            def make_gt_nodes():
                nodes = []
                for i in range(len(frames)):
                    nb = StableMeshes(gt_pk[0][i:i + 1], gt_pk[1], name=f"gt_b_{i}", color=PALETTE["gt"]["human"])
                    nb.material.ambient, nb.material.diffuse = 0.38, 0.28
                    no = StableMeshes(gt_pk[2][i:i + 1], gt_pk[3], name=f"gt_o_{i}", color=PALETTE["gt"]["object"])
                    no.material.ambient, no.material.diffuse = 0.34, 0.32
                    nodes += [nb, no]
                return nodes

            set_studio_floor(floor_y=-0.003)
            configure_studio_lights(front, right, centre)
            p1 = make_pred_nodes()
            viewer.scene.add(*p1)
            viewer._init_scene()
            viewer.render(0, 0, export=True, transparent_background=False)
            bg_studio = np.asarray(viewer.get_current_frame_as_image(alpha=False)).astype(np.float32) / 255.0
            viewer.scene.remove(*p1)

            viewer.shadows_enabled = False
            viewer.scene.floor.enabled = False
            g1 = make_gt_nodes()
            viewer.scene.add(*g1)
            viewer._init_scene()
            viewer.render(0, 0, export=True, transparent_background=True)
            gt_rgba = np.asarray(viewer.get_current_frame_as_image(alpha=True)).astype(np.float32) / 255.0
            viewer.scene.remove(*g1)

            p2 = make_pred_nodes()
            viewer.scene.add(*p2)
            viewer._init_scene()
            viewer.render(0, 0, export=True, transparent_background=True)
            pr_rgba = np.asarray(viewer.get_current_frame_as_image(alpha=True)).astype(np.float32) / 255.0
            viewer.scene.remove(*p2)

            a_gt = gt_rgba[..., 3:4] * GT_GHOST_OPACITY
            mid = gt_rgba[..., :3] * a_gt + bg_studio * (1.0 - a_gt)
            a_pr = pr_rgba[..., 3:4]
            final_rgb = pr_rgba[..., :3] * a_pr + mid * (1.0 - a_pr)
            Image.fromarray((np.clip(final_rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(STUDIO_DIR / out_name)
            return out_name

        b_img = render_3layer(gt_pk_b, base_pk, p_base, c_b, "imuhoi3b", 0.45, f"{cand['id']}__studio_3b.png")
        o_img = render_3layer(gt_pk_o, ours_pk, p_ours, c_o, "ours",     0.15, f"{cand['id']}__studio_ours.png")
        records.append({
            **cand,
            "frames": frames,
            "base_img": b_img,
            "ours_img": o_img,
            "stats": {"imuhoi3b": window_stats(p_base), "ours": window_stats(p_ours)},
        })

    viewer.window.close()
    (STUDIO_DIR / "studio_records.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


PDF_DPI = 600


def detect_pair_fg_bbox(base_path: Path, ours_path: Path) -> tuple[int, int, int, int]:
    """Find tight shadow-inclusive foreground bounding box shared across IMU-HOI and IMU-HOI++ strips."""
    xs0, xs1, ys0, ys1 = 10**9, 0, 10**9, 0
    for p in (base_path, ours_path):
        with Image.open(p) as im_raw:
            im = np.asarray(im_raw.convert("RGB"), dtype=np.float32)
        h, w, _ = im.shape
        margin_w = max(64, int(round(w * 0.14)))
        bg_strip = np.concatenate([im[:, :margin_w, :], im[:, w - margin_w:, :]], axis=1)
        bg_min = bg_strip.min(axis=1, keepdims=True)
        bg_max = bg_strip.max(axis=1, keepdims=True)
        fg = np.any((im < bg_min - 12.0) | (im > bg_max + 12.0), axis=-1)
        ys, xs = np.where(fg)
        if xs.size == 0:
            xs0, xs1, ys0, ys1 = min(xs0, int(w * 0.2)), max(xs1, int(w * 0.8)), min(ys0, int(h * 0.1)), max(ys1, int(h * 0.95))
        else:
            xs0 = min(xs0, int(xs.min()))
            xs1 = max(xs1, int(xs.max()))
            ys0 = min(ys0, int(ys.min()))
            ys1 = max(ys1, int(ys.max()))
    return xs0, ys0, xs1, ys1


def load_tight_studio_img(
    img_path: Path,
    bbox: tuple[int, int, int, int],
    target_asp: float,
    target_w_px: int,
    target_h_px: int,
    pad_x: int = 68,
    pad_top: int = 40,
    pad_bot: int = 34,
) -> np.ndarray:
    """Crop tightly around shared pair foreground at fixed aspect ratio and Lanczos-resize to native print pixels."""
    x0, y0, x1, y1 = bbox
    with Image.open(img_path) as im_raw:
        im_rgb = im_raw.convert("RGB")
        w, h = im_rgb.size
        cx = 0.5 * (x0 + x1)
        req_w = (x1 - x0) + 2 * pad_x
        req_h = (y1 - y0) + pad_top + pad_bot
        if req_w / req_h < target_asp:
            crop_h = min(float(h), float(req_h))
            crop_w = crop_h * target_asp
        else:
            crop_w = min(float(w), float(req_w))
            crop_h = crop_w / target_asp
            if crop_h > h:
                crop_h = float(h)
                crop_w = crop_h * target_asp
        cy_adj = 0.5 * ((y0 - pad_top) + (y1 + pad_bot))
        ly = max(0.0, min(h - crop_h, cy_adj - 0.5 * crop_h))
        lx = max(0.0, min(w - crop_w, cx - 0.5 * crop_w))
        box = (int(round(lx)), int(round(ly)), int(round(lx + crop_w)), int(round(ly + crop_h)))
        cropped = im_rgb.crop(box)
        resized = cropped.resize((target_w_px, target_h_px), Image.Resampling.LANCZOS)
        return np.asarray(resized)


def draw_studio_panel(
    fig,
    x0: float,
    y0: float,
    w: float,
    img_h: float,
    footer_h: float,
    total_h: float,
    img_path: Path,
    bbox: tuple[int, int, int, int],
    target_asp: float,
    err_txt: str,
    is_ours: bool,
    metric_fs: float = 5.65,
) -> None:
    panel_h = img_h + footer_h
    ax_img = fig.add_axes([x0 / WIDTH, (y0 + footer_h) / total_h, w / WIDTH, img_h / total_h])
    pw_px = max(1, int(round(w * PDF_DPI)))
    ph_px = max(1, int(round(img_h * PDF_DPI)))
    ax_img.imshow(
        load_tight_studio_img(img_path, bbox, target_asp, pw_px, ph_px),
        interpolation="none",
        aspect="auto",
    )
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    for sp in ax_img.spines.values():
        sp.set_visible(False)

    ax_box = fig.add_axes([x0 / WIDTH, y0 / total_h, w / WIDTH, panel_h / total_h], facecolor="none", zorder=5)
    ax_box.set_xlim(0.0, 1.0)
    ax_box.set_ylim(0.0, 1.0)
    ax_box.set_xticks([])
    ax_box.set_yticks([])
    for sp in ax_box.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(PANEL_BORDER)
        sp.set_linewidth(0.65)
    f_frac = footer_h / panel_h
    ax_box.axhspan(0.0, f_frac, facecolor="#fafbfc", edgecolor="none", zorder=1)
    ax_box.axhline(f_frac, color="#e1e4e8", linewidth=0.45, zorder=2)
    ax_box.text(
        0.50, f_frac * 0.48, err_txt,
        fontsize=metric_fs,
        fontweight=("bold" if is_ours else "normal"),
        color=INK,
        va="center", ha="center",
        zorder=3,
    )


def compose_studio_matrix(records: list[dict], out_stem: Path) -> None:
    n_cols = len(records)
    legend_h = 0.19
    top_pad, bot_pad = 0.02, 0.02
    left_label_w = 0.145
    right_pad = 0.015
    col_gap = 0.055 if n_cols >= 5 else 0.070

    hdr_h = 0.145
    target_asp = 1.67
    panel_w = (WIDTH - left_label_w - right_pad - (n_cols - 1) * col_gap) / float(n_cols)
    img_h = panel_w / target_asp
    footer_h = 0.128
    panel_h = img_h + footer_h
    pair_gap = 0.036
    total_h = top_pad + legend_h + hdr_h + 2 * panel_h + pair_gap + bot_pad

    bboxes = [
        detect_pair_fg_bbox(STUDIO_DIR / rec["base_img"], STUDIO_DIR / rec["ours_img"])
        for rec in records
    ]

    fig = plt.figure(figsize=(WIDTH, total_h), facecolor="white")
    leg_handles = [
        Patch(facecolor="#e8a317", edgecolor="none", label="IMU-HOI"),
        Patch(facecolor="#2a78d6", edgecolor="none", label="IMU-HOI++"),
        Patch(facecolor="#a4aab4", edgecolor="none", label="Ground truth (ghost)"),
        Line2D([], [], marker="o", linestyle="", color="#0dc25c", markersize=4.4, label="True active-hand contact"),
        Line2D([], [], marker="o", linestyle="", color="#e8262b", markersize=4.4, label="False / wrong-hand contact"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper left",
        bbox_to_anchor=((left_label_w - 0.02) / WIDTH, 1.0 - top_pad / total_h + 0.004),
        ncol=5, frameon=False, fontsize=6.10, handlelength=1.05, handleheight=0.72,
        handletextpad=0.34, columnspacing=1.28,
    )

    y_top = total_h - top_pad - legend_h
    metric_fs = 5.60 if n_cols >= 5 else 5.85
    title_fs = 5.95 if n_cols >= 5 else 6.65

    for idx, (rec, bbox) in enumerate(zip(records, bboxes)):
        x0 = left_label_w + idx * (panel_w + col_gap)
        for s_i, (m_key, img_key) in enumerate([("imuhoi3b", "base_img"), ("ours", "ours_img")]):
            yp = y_top - hdr_h - panel_h - s_i * (panel_h + pair_gap)
            st = rec["stats"][m_key]
            obj_str = "<0.1" if st["obj_cm"] < 0.05 else f"{st['obj_cm']:.1f}"
            err_txt = (
                f"Obj {obj_str} cm / HOI \u2013"
                if (rec["mode"] == "release" or st["hoi_cm"] is None)
                else f"Obj {obj_str} / HOI {st['hoi_cm']:.1f} cm"
            )
            draw_studio_panel(
                fig, x0, yp, panel_w, img_h, footer_h, total_h,
                STUDIO_DIR / rec[img_key], bbox, target_asp, err_txt,
                is_ours=(m_key == "ours"), metric_fs=metric_fs,
            )

    ov = fig.add_axes([0, 0, 1, 1], frameon=False)
    ov.set_xlim(0, WIDTH)
    ov.set_ylim(0, total_h)
    ov.set_axis_off()

    ov.text(
        WIDTH - right_pad, total_h - top_pad - legend_h * 0.56,
        "earlier \u2192 later",
        fontsize=6.05, color=INK2, ha="right", va="center",
    )

    y_p0 = y_top - hdr_h - panel_h
    y_p1 = y_p0 - pair_gap - panel_h
    xl = left_label_w * 0.45
    ov.text(xl, y_p0 + footer_h + img_h * 0.5, "IMU-HOI",
            rotation=90, fontsize=6.15, color=INK2, ha="center", va="center")
    ov.text(xl, y_p1 + footer_h + img_h * 0.5, "IMU-HOI++",
            rotation=90, fontsize=6.45, fontweight="bold", color=INK, ha="center", va="center")

    for idx, rec in enumerate(records):
        x0 = left_label_w + idx * (panel_w + col_gap)
        ov.text(x0, y_top - 0.018, rec["title"], fontsize=title_fs, fontweight="bold", color=INK, va="top", ha="left")

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), dpi=PDF_DPI, facecolor="white")
    fig.savefig(out_stem.with_suffix(".png"), dpi=450, facecolor="white")
    plt.close(fig)

    for target in (ROOT / "experiments/Figures/interaction_modes.pdf", ROOT / "latex/Figures/interaction_modes.pdf"):
        if target.parent.is_dir():
            shutil.copy2(out_stem.with_suffix(".pdf"), target)
            print(f"[Fig8] Synced -> {target}")
    print(f"[Fig8] Saved -> {out_stem.with_suffix('.pdf')} ({WIDTH:.2f} x {total_h:.2f} in)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerender", action="store_true", help="Re-render 3D studio strips from outputs/qualitative_fig8_failures.")
    args, _ = parser.parse_known_args()

    rec_json = STUDIO_DIR / "studio_records.json"
    if args.rerender or not rec_json.is_file():
        records = rerender_studio_strips()
    else:
        records = json.loads(rec_json.read_text())
    compose_studio_matrix(records, OUT_STEM)


if __name__ == "__main__":
    main()
