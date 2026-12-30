#!/usr/bin/env python3
"""Re-render Fig. 2 (qualitative_overlay.pdf) with translucent studio chessboard floor & human/object shadows."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
IMHDFIX_S2R_QUAL = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix/outputs/imhdfix_20261202/s2r/paper/qualitative")
QUAL_OUT = ROOT / "outputs/qualitative_20261129"
CAND_CSV = ROOT / "experiments/11_qualitative_selection/candidates_20261129.csv"

os.environ["QUAL_OUT"] = str(QUAL_OUT)
os.environ["QUAL_CANDIDATES"] = str(CAND_CSV)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/qual_render"))

import compose_paper_figure as cpf  # noqa: E402
import render_overlay as ro  # noqa: E402
from render_qualitative import geometry  # noqa: E402

TPAMI_PALETTE = {
    "dip18":      {"human": [0.56, 0.46, 0.88, 0.78], "object": [0.33, 0.21, 0.68, 0.94]},
    "tip":        {"human": [0.93, 0.42, 0.41, 0.78], "object": [0.72, 0.16, 0.16, 0.94]},
    "transpose":  {"human": [0.22, 0.72, 0.50, 0.78], "object": [0.07, 0.46, 0.28, 0.94]},
    "globalpose": {"human": [0.95, 0.52, 0.30, 0.78], "object": [0.74, 0.29, 0.08, 0.94]},
    "imuhoi":     {"human": [0.95, 0.68, 0.12, 0.80], "object": [0.76, 0.46, 0.02, 0.94]},
    "ours":       {"human": [0.20, 0.53, 0.88, 0.82], "object": [0.07, 0.29, 0.62, 0.95]},
    "gt":         {"human": [0.58, 0.61, 0.66, 0.78], "object": [0.27, 0.30, 0.35, 0.94]},
}
ro.PALETTE.update(TPAMI_PALETTE)

cpf.LABELS = {
    "dip18": "DIP*",
    "tip": "TIP*",
    "transpose": "TransPose*",
    "globalpose": "GlobalPose*",
    "imuhoi": "IMU-HOI",
    "ours": "IMU-HOI++",
    "gt": "GT",
}
cpf.DATASETS = {
    "omomo": "OMOMO",
    "imhd": "IMHD\u00b2",
    "behave": "BEHAVE",
    "hodome": "HODome",
    "pahoi": "PAHOI",
}

PICKS = [("omomo", "1"), ("imhd", "2"), ("behave", "1"), ("hodome", "3"), ("pahoi", "2")]
DEST_NAME = "overlay_tpami_floor"
UNDERGROUND_FLOOR_ALPHA = 0.46  # Floor opacity over underground drifted objects


def load_prediction(ds: str, seq_name: str, method: str) -> dict:
    if ds == "imhd" and (IMHDFIX_S2R_QUAL / "predictions/imhd" / seq_name / f"{method}.pt").is_file():
        p = IMHDFIX_S2R_QUAL / "predictions/imhd" / seq_name / f"{method}.pt"
    else:
        p = QUAL_OUT / "predictions" / ds / seq_name / f"{method}.pt"
    return torch.load(p, map_location="cpu")


def set_floor_geometry_and_style(viewer, floor_y: float, side: float = 1200.0, tile_size: float = 0.60) -> None:
    viewer.auto_set_floor = False
    viewer.auto_set_camera_target = False
    viewer.run_animations = False
    viewer.shadows_enabled = True
    viewer.scene.origin.enabled = False
    viewer.scene.background_color = (0.935, 0.943, 0.956, 1.0)

    floor = viewer.scene.floor
    floor.enabled = True
    floor.tiling = True
    # ChessboardPlane uses c1/c2 and n_tiles; write floor_y directly into vertices so shadow-map coords match world coords.
    floor.c1 = np.array([0.965, 0.971, 0.980, 1.0], dtype=np.float32)
    floor.c2 = np.array([0.895, 0.908, 0.928, 1.0], dtype=np.float32)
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
    floor.material.ambient = 0.33
    floor.material.diffuse = 0.28
    viewer.scene.camera.far = max(2500.0, 2.0 * side)


def configure_row_lights(viewer, front: np.ndarray, right: np.ndarray, spacing: float, n_kf: int) -> np.ndarray:
    """Align the shadow-casting directional light to the row's viewing frame so every row casts crisp downward shadows."""
    from aitviewer.scene.light import spherical_coordinates_from_direction

    center = right * (spacing * (n_kf - 1) * 0.5) + np.array([0.0, 0.85, 0.0], dtype=np.float64)
    # High overhead + slightly front-left of viewer -> shadows fall softly backward-right onto the floor under feet & object.
    to_light = 0.36 * front - 0.20 * right + np.array([0.0, 1.05, 0.0], dtype=np.float64)
    to_light = to_light / np.linalg.norm(to_light)
    light_dir = -to_light

    # Fill light (no shadow) from opposite front-right so shaded mesh sides remain readable
    fill_to = 0.55 * front + 0.35 * right + np.array([0.0, 0.65, 0.0], dtype=np.float64)
    fill_to = fill_to / np.linalg.norm(fill_to)
    el0, az0 = spherical_coordinates_from_direction(-fill_to, degrees=True)
    l0 = viewer.scene.lights[0]
    l0.shadow_enabled = False
    l0.position = (center + 15.0 * fill_to).astype(np.float32)
    if getattr(l0, "_debug_lines", None) is not None:
        l0._debug_lines.enabled = False
    l0.elevation = float(el0)
    l0.azimuth = float(az0)
    l0.strength = 0.30

    # Key shadow-casting light
    el1, az1 = spherical_coordinates_from_direction(light_dir, degrees=True)
    l1 = viewer.scene.lights[1]
    l1.shadow_enabled = True
    l1.position = (center + 18.0 * to_light).astype(np.float32)
    if getattr(l1, "_debug_lines", None) is not None:
        l1._debug_lines.enabled = False
    l1.elevation = float(el1)
    l1.azimuth = float(az1)
    l1.strength = 1.18
    l1.shadow_map_size = 11.0
    l1.shadow_map_near = 2.0
    l1.shadow_map_far = 40.0
    return light_dir


def compute_panel_floors(ds: str, geos: dict[str, tuple]) -> dict[str, float]:
    """Align floor to each method's sequence lowest foot point; on HODome also respect GT table support."""
    gt_obj_min = float(geos["gt"][2][..., 1].min()) if "gt" in geos else 0.0
    floors: dict[str, float] = {}
    for m, g in geos.items():
        foot_min = float(g[0][..., 1].min())
        obj_min = float(g[2][..., 1].min())
        support_y = foot_min
        if ds == "hodome" and obj_min >= gt_obj_min - 0.03:
            # GT and Ours set the round table on the ground whose leg tip is ~10-12 cm below foot_min
            support_y = min(foot_min, obj_min)
        floors[m] = support_y - 0.003
    return floors


def augment_points_with_floor_pad(geos: dict[str, tuple], floors: dict[str, float], light_dir: np.ndarray) -> dict[str, tuple]:
    """Include floor shadow landing footprint under the body so tight_cameras leaves a clean visible floor strip."""
    aug = {}
    # Project unit vertical drop along light_dir onto horizontal floor
    horiz_shift = light_dir.copy()
    if abs(horiz_shift[1]) > 1e-4:
        horiz_shift = horiz_shift / abs(horiz_shift[1])
    horiz_shift[1] = 0.0
    for m, g in geos.items():
        body_v = g[0]
        fy = floors[m]
        # Sample lowest body vertices per keyframe + a modest shadow margin on the floor
        low_pts = []
        for i in range(body_v.shape[0]):
            bv = body_v[i]
            low_mask = bv[:, 1] <= (bv[:, 1].min() + 0.20)
            pts = bv[low_mask].copy()
            pts_floor = pts.copy()
            pts_floor[:, 1] = fy - 0.04
            pts_shadow = pts_floor + horiz_shift * 0.24
            low_pts.extend([pts_floor, pts_shadow])
        pad = np.concatenate(low_pts, axis=0)[None, :, :]
        # Broadcast/pad into object point cloud copy used solely for camera fitting
        obj_flat = g[2].reshape(1, -1, 3)
        aug[m] = (g[0], g[1], np.concatenate([obj_flat, pad], axis=1), g[3])
    return aug


def render_panel_with_translucent_floor(viewer, geo, method: str, frames: list[int], floor_y: float, camera_tuple) -> Image.Image:
    target, direction, distance = camera_tuple
    set_floor_geometry_and_style(viewer, floor_y)
    group = ro.add_overlay(viewer, geo, method, frames)
    viewer.scene.camera.target = target
    viewer.scene.camera.position = target + direction * distance
    img_floor = np.asarray(viewer.get_frame().convert("RGB"), dtype=np.float32)
    viewer.scene.remove(group)

    obj_min = float(geo[2][..., 1].min())
    if obj_min >= floor_y - 0.008:
        return Image.fromarray(np.clip(img_floor, 0, 255).astype(np.uint8))

    # Underground object pass: render human-only without floor and human+object without floor on pure white
    old_shadows = viewer.shadows_enabled
    viewer.shadows_enabled = False
    viewer.scene.floor.enabled = False
    viewer.scene.background_color = (1.0, 1.0, 1.0, 1.0)

    # Human-only (plus any above-floor object keyframes) mask so above-floor pixels never become translucent
    from aitviewer.scene.node import Node
    from vis_IMUHOI import StableMeshes

    grp_above = Node(name="above")
    for i, f in enumerate(frames):
        h_node = StableMeshes(geo[0][i : i + 1], geo[1], name=f"h_{f}", color=tuple(ro.PALETTE[method]["human"]))
        h_node.material.ambient = 0.26
        h_node.material.diffuse = 0.41
        grp_above.add(h_node)
        if float(geo[2][i, :, 1].min()) >= floor_y - 0.008:
            o_node = StableMeshes(geo[2][i : i + 1], geo[3], name=f"o_{f}", color=tuple(ro.PALETTE[method]["object"]))
            o_node.material.ambient = 0.24
            grp_above.add(o_node)
    viewer.scene.add(grp_above)
    viewer.scene.camera.target = target
    viewer.scene.camera.position = target + direction * distance
    img_above = np.asarray(viewer.get_frame().convert("RGB"), dtype=np.float32)
    viewer.scene.remove(grp_above)

    grp_all = ro.add_overlay(viewer, geo, method, frames)
    viewer.scene.camera.target = target
    viewer.scene.camera.position = target + direction * distance
    img_all = np.asarray(viewer.get_frame().convert("RGB"), dtype=np.float32)
    viewer.scene.remove(grp_all)

    viewer.shadows_enabled = old_shadows

    mask_above = np.any(img_above < 253.5, axis=-1)
    mask_all = np.any(img_all < 253.5, axis=-1)
    mask_below = mask_all & (~mask_above)

    out = img_floor.copy()
    if np.any(mask_below):
        out[mask_below] = UNDERGROUND_FLOOR_ALPHA * img_floor[mask_below] + (1.0 - UNDERGROUND_FLOOR_ALPHA) * img_all[mask_below]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1176)
    ap.add_argument("--height", type=int, default=864)
    ap.add_argument("--fov", type=float, default=35.0)
    ap.add_argument("--elevation", type=float, default=18.0)
    ap.add_argument("--yaw", type=float, default=15.0)
    ap.add_argument("--spacing", type=float, default=0.85)
    ap.add_argument("--margin", type=float, default=0.065)
    ap.add_argument("--share_ratio", type=float, default=1.12)
    ap.add_argument("--anchor", default="own_root")
    args = ap.parse_args()
    args.share_ratio = float(args.share_ratio)

    ro.gpu_gate()
    torch.set_num_threads(4)
    from aitviewer.configuration import CONFIG as C
    C.update_conf({"z_up": False})
    from aitviewer.headless import HeadlessRenderer

    cand_rows = list(csv.DictReader(CAND_CSV.open()))
    dest_root = QUAL_OUT / DEST_NAME
    dest_root.mkdir(parents=True, exist_ok=True)

    viewer = HeadlessRenderer(size=(args.width, args.height))
    viewer.scene.camera.fov = args.fov
    models: dict = {}

    for idx, (ds, rk) in enumerate(PICKS):
        row = next(r for r in cand_rows if r["dataset"] == ds and str(r["rank"]) == str(rk))
        seq_name = row["seq_name"]
        frames = [int(x) for x in row["keyframes"].split(";")]
        if len(frames) > 4:
            frames = [frames[i] for i in np.linspace(0, len(frames) - 1, 4).round().astype(int)]

        payloads = {m: load_prediction(ds, seq_name, m) for m in ro.ORDER}
        front, right = ro.facing(payloads["gt"], frames, args.yaw)
        geos = {m: ro.anchored(geometry(payloads[m], frames, models), payloads[m], payloads["gt"], frames, right, args) for m in ro.ORDER}

        light_dir = configure_row_lights(viewer, front, right, args.spacing, len(frames))
        floors = compute_panel_floors(ds, geos)
        cam_geos = augment_points_with_floor_pad(geos, floors, light_dir)
        reserve_bottom = 0.14 if idx == len(PICKS) - 1 else 0.0
        cameras, shared_frame = ro.tight_cameras(cam_geos, front, args, reserve_bottom=reserve_bottom)

        folder = dest_root / ds / f"{rk}_{seq_name}"
        folder.mkdir(parents=True, exist_ok=True)
        for m in ro.ORDER:
            img = render_panel_with_translucent_floor(viewer, geos[m], m, frames, floors[m], cameras[m])
            img.save(folder / f"{m}.png")

        ro.review_sheet(folder, ro.ORDER, f"{ds.upper()} rank {rk} {seq_name} ({row['obj_name']})")
        (folder / "overlay.json").write_text(
            json.dumps({"dataset": ds, "rank": rk, "seq_name": seq_name, "frames": frames, "floors": floors, "shared_frame": shared_frame}, indent=2) + "\n"
        )
        print(f"[Fig2] Rendered {ds}:{rk} ({seq_name}) | shared={shared_frame}", flush=True)

    viewer.window.close()

    out_stem = ROOT / "experiments/11_qualitative_selection/qualitative_overlay"
    sys.argv = [
        "compose_paper_figure.py",
        "--picks", *[f"{ds}:{rk}" for ds, rk in PICKS],
        "--overlay-dir", DEST_NAME,
        "--no-record",
        "--output", str(out_stem),
    ]
    cpf.main()

    for target in (ROOT / "experiments/Figures/qualitative_overlay.pdf", ROOT / "latex/Figures/qualitative_overlay.pdf"):
        if target.parent.is_dir():
            shutil.copy2(out_stem.with_suffix(".pdf"), target)
            print(f"[Fig2] Copied -> {target}")


if __name__ == "__main__":
    main()
