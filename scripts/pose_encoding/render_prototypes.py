#!/usr/bin/env python3
"""Render example frames of the regions of the pose-encoding map (GT body and object).

    python scripts/pose_encoding/render_prototypes.py                # OMOMO, two frames per contact class

Selection (no manual picking): among the frames of the map (the ``config`` sample of ``analyze_separability.py``), a
class is represented by the frames closest to the centroid of its own frames in the standardized PCA-32 space of the
pose encoding; the second frame is the closest one whose object differs from the first.
Rendering: ground-truth SMPL-X body and object mesh of that frame, front-oblique view of the person, white background.
The body takes the colour of its class in the map.

Output: ``experiments/15_pose_encoding_map/figures/prototypes/<ds>_<class>_<k>.png`` and ``prototypes_<ds>.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pe_common as C  # noqa: E402

sys.path.insert(0, str(C.ROOT))
BODY_MODEL = "datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz"
DATA = {"omomo": ("process/IMUHOI++cano/processed_split_data_OMOMO_full/test", "datasets/OMOMO/captured_objects")}
OBJECT_COLOR = (0.30, 0.31, 0.33, 1.0)


def select(ds: str, per_class: int):
    d = C.load_cache(ds)
    samples = np.load(C.CACHE / "samples.npz")
    idx, y = samples[f"{ds}/config/idx"], samples[f"{ds}/config/y"].astype(int)
    classes = json.loads((C.EXP / "results/separability.json").read_text())[ds]["config"]["classes"]
    Z = C.reduce(d["feat_b"][idx])
    picks = []
    for c, name in enumerate(classes):
        members = np.flatnonzero(y == c)
        dist = np.linalg.norm(Z[members] - Z[members].mean(0), axis=1)
        chosen, objects = [], set()
        for j in members[np.argsort(dist)]:
            seq = int(d["seq"][idx[j]])
            obj = str(d["objects"][seq])
            if obj in objects:
                continue
            objects.add(obj)
            chosen.append({"class": name, "rank": len(chosen), "stem": str(d["stems"][seq]), "frame": int(d["t"][idx[j]]),
                           "sequence": str(d["seq_names"][seq]), "object": obj, "subject": str(d["subjects"][seq]),
                           "centroid_rank": int(np.searchsorted(np.sort(dist), np.linalg.norm(Z[j] - Z[members].mean(0))))})
            if len(chosen) == per_class:
                break
        picks += chosen
    return picks


def hex_rgba(value: str, alpha=1.0):
    return tuple(int(value.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (alpha,)


def geometry(ds: str, pick: dict, body):
    from process.preprocess import load_object_geometry
    from vis_IMUHOI import _smpl_forward_chunked

    data_dir, geo_root = DATA[ds]
    data = torch.load(C.ROOT / data_dir / f"{pick['stem']}.pt", map_location="cpu", weights_only=False)
    f = pick["frame"]
    pose = torch.as_tensor(data["pose"])[f:f + 1].float()
    trans = torch.as_tensor(data["trans"])[f:f + 1].float()
    with torch.inference_mode():
        verts, joints = _smpl_forward_chunked(body, pose[:, 3:66], pose[:, :3], trans, chunk=32)
    gt_joints = torch.as_tensor(data["position_global_full_gt_world"])[f, :22].float()
    error = float((joints[0, :22] - gt_joints).norm(dim=-1).max())
    if error > 0.02:
        raise ValueError(f"{pick['stem']} frame {f}: body model joints differ from the stored joints by {error:.3f} m")
    scale = data.get("obj_scale")
    obj, faces = load_object_geometry(str(data["obj_name"]), torch.as_tensor(data["obj_rot"])[f:f + 1].float(),
                                      torch.as_tensor(data["obj_trans"])[f:f + 1].float(),
                                      None if scale is None else torch.as_tensor(scale)[f:f + 1].float(),
                                      obj_geo_root=str(C.ROOT / geo_root), device="cpu", max_faces=8000)
    if obj is None or len(faces) == 0:
        raise RuntimeError(f"missing object mesh for {data['obj_name']}")
    from utils.rotation_conversions import axis_angle_to_matrix

    forward = axis_angle_to_matrix(pose[:, :3])[0, :, 2].numpy().astype(np.float64)   # anatomical +Z of the pelvis
    forward[1] = 0.0
    forward /= np.linalg.norm(forward)
    return verts.numpy(), body.f.cpu().numpy(), obj.numpy(), np.asarray(faces), forward


def camera(points, forward, yaw, elevation, fov, aspect):
    a = math.radians(yaw)
    front = np.array([math.cos(a) * forward[0] + math.sin(a) * forward[2], 0.0,
                      -math.sin(a) * forward[0] + math.cos(a) * forward[2]])
    el = math.radians(elevation)
    outward = front * math.cos(el) + np.array([0.0, math.sin(el), 0.0])
    right = np.array([front[2], 0.0, -front[0]])
    up = np.cross(outward, right)
    low, high = points.min(0), points.max(0)
    target = (low + high) / 2
    delta = points - target
    tangent = math.tan(math.radians(fov / 2))
    extent = np.maximum(np.abs(delta @ right) / (tangent * aspect), np.abs(delta @ up) / tangent)
    distance = float(np.max(delta @ outward + extent * 1.10)) + 0.10
    return target, outward, max(distance, 1.2)


def trim(image: Image.Image, pad: int = 6) -> Image.Image:
    arr = np.asarray(image.convert("RGB")).astype(np.int16)
    ink = np.abs(arr - 255).sum(-1) > 12
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    if len(rows) == 0:
        return image
    box = (max(cols[0] - pad, 0), max(rows[0] - pad, 0), min(cols[-1] + pad + 1, arr.shape[1]), min(rows[-1] + pad + 1, arr.shape[0]))
    return image.crop(box)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="omomo", choices=list(DATA))
    ap.add_argument("--per_class", type=int, default=2)
    ap.add_argument("--yaw", type=float, default=28.0)
    ap.add_argument("--elevation", type=float, default=10.0)
    ap.add_argument("--fov", type=float, default=30.0)
    ap.add_argument("--size", type=int, nargs=2, default=(720, 900))
    args = ap.parse_args()
    ds = args.dataset
    picks = select(ds, args.per_class)
    for p in picks:
        print(f"[select] {p['class']:11s} #{p['rank']} {p['sequence']} frame {p['frame']} ({p['object']}, {p['subject']}), "
              f"centroid rank {p['centroid_rank']}", flush=True)

    from aitviewer.configuration import CONFIG as AIT

    AIT.update_conf({"z_up": False})
    from aitviewer.headless import HeadlessRenderer
    from utils.human_pose import load_body_model
    from vis_IMUHOI import StableMeshes

    torch.set_num_threads(4)
    body = load_body_model(str(C.ROOT / BODY_MODEL)).eval()
    viewer = HeadlessRenderer(size=tuple(args.size))
    viewer.auto_set_floor = False
    viewer.auto_set_camera_target = False
    viewer.run_animations = False
    viewer.shadows_enabled = False
    viewer.scene.origin.enabled = False
    viewer.scene.floor.enabled = False
    viewer.scene.background_color = (1.0, 1.0, 1.0, 1.0)
    viewer.scene.camera.fov = args.fov
    out = C.EXP / "figures/prototypes"
    out.mkdir(parents=True, exist_ok=True)
    # One camera distance for every frame, so that all bodies are drawn at the same scale.
    aspect = args.size[0] / args.size[1]
    geos = [geometry(ds, p, body) for p in picks]
    cameras = [camera(np.concatenate([g[0][0], g[2][0]]), g[4], args.yaw, args.elevation, args.fov, aspect) for g in geos]
    distance = max(c[2] for c in cameras)
    for p, (verts, faces, obj, obj_faces, forward), (target, direction, _) in zip(picks, geos, cameras):
        color = hex_rgba(C.CONFIG_COLORS[C.CONFIG.index(p["class"])])
        human = StableMeshes(verts, faces, name="human", color=color)
        human.material.ambient, human.material.diffuse = 0.34, 0.50
        thing = StableMeshes(obj, obj_faces, name="object", color=OBJECT_COLOR)
        thing.material.ambient = 0.30
        viewer.scene.add(human, thing)
        viewer.scene.camera.target = target
        viewer.scene.camera.position = target + direction * distance
        name = f"{ds}_{p['class'].replace(' ', '_')}_{p['rank']}.png"
        trim(viewer.get_frame().convert("RGB")).save(out / name)
        viewer.scene.remove(human, thing)
        p["image"] = name
        p["camera_distance_m"] = distance
        print(f"[render] {name}", flush=True)
    viewer.window.close()
    (C.EXP / f"figures/prototypes_{ds}.json").write_text(json.dumps(picks, indent=1))


if __name__ == "__main__":
    main()
