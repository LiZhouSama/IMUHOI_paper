"""Prepare 1 Hz keyframe crops of failed visual-GT takes for VLM semantic labelling.

Each crop is resized to exactly 1000 x 1000 px so that VLM pixel coordinates equal normalised [0, 1000] coordinates.
A faint 100 px grid with border labels and the projected Xsens palms (L = blue, R = red) are drawn.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
sys.path.insert(0, str(REPO / "demo"))
sys.path.insert(0, str(REPO))

from visual_gt.camera_calib import IMAGE_H, IMAGE_W, CameraCalibration  # noqa: E402
from visual_gt.inputs import resolve_take  # noqa: E402
from visual_gt.visualize import _undistorted_frames  # noqa: E402

OUT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/vlm")
OBJ_LEN = {"mob": 1.45, "badmin": 0.68}
SIDE = 1000


def draw(img: np.ndarray, palms_uv: np.ndarray) -> np.ndarray:
    out = img.copy()
    over = out.copy()
    for v in range(100, SIDE, 100):
        cv2.line(over, (v, 0), (v, SIDE - 1), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(over, (0, v), (SIDE - 1, v), (255, 255, 255), 1, cv2.LINE_AA)
    out = cv2.addWeighted(over, 0.25, out, 0.75, 0)
    for v in range(100, SIDE, 100):
        for pos in ((v - 14, 16), (v - 14, SIDE - 6)):
            cv2.putText(out, str(v), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, str(v), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        for pos in ((2, v + 5), (SIDE - 38, v + 5)):
            cv2.putText(out, str(v), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, str(v), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
    for (u, v), name, col in zip(palms_uv, ("L", "R"), ((255, 120, 0), (0, 0, 255))):   # BGR
        if 0 <= u < SIDE and 0 <= v < SIDE:
            c = (int(round(u)), int(round(v)))
            cv2.circle(out, c, 7, col, 2, cv2.LINE_AA)
            cv2.putText(out, name, (c[0] + 9, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, name, (c[0] + 9, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    return out


def prep(query: str, step: int) -> None:
    take = resolve_take(query)
    calib = CameraCalibration.from_json(REPO / "demo/captures/visual_gt_poses/.cache" / take.stem / "camera_calib.json")
    src = torch.load(str(take.pt_path), map_location="cpu")
    joints = src["position_global_full_gt_world"].numpy().astype(np.float64)
    T = joints.shape[0]
    frames = np.arange(0, T, step)
    folder = OUT / take.stem
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(take=take.stem, seq_name=take.seq_name, obj_cls=take.obj_cls, side=SIDE, frames={})
    f_px = calib.K[0, 0]
    for f, image in _undistorted_frames(take, calib, frames):
        uv = calib.project(joints[f], frame=f)
        cam = calib.R_cw @ (joints[f, 0] + calib.world_offset[f]) + calib.t_cw_frames[f] * 0 + calib.t_cw
        depth = max(float((calib.R_cw @ (joints[f, 0] + calib.world_offset[f]) + calib.t_cw)[2]), 1.0)
        reach = OBJ_LEN.get(take.obj_cls, 1.0) * f_px / depth
        lo, hi = uv.min(0) - 0.9 * reach, uv.max(0) + 0.9 * reach
        lo[1] = min(lo[1], uv[:, 1].min() - 0.4 * reach)
        side = float(max(hi - lo))
        side = min(side, IMAGE_H * 1.0)
        center = 0.5 * (lo + hi)
        x0 = float(np.clip(center[0] - side / 2, 0, IMAGE_W - side))
        y0 = float(np.clip(center[1] - side / 2, 0, IMAGE_H - side))
        crop = image[int(y0):int(y0 + side), int(x0):int(x0 + side)]
        crop = cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        scale = SIDE / side
        palms = (uv[22:24] - np.array([x0, y0])) * scale
        out = draw(crop[..., ::-1].copy(), palms)
        name = f"f{f:05d}.jpg"
        cv2.imwrite(str(folder / name), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        meta["frames"][int(f)] = dict(file=name, x0=x0, y0=y0, side=side)
    (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(take.stem, len(meta["frames"]), "crops ->", folder)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", nargs="+", default=["mob_003", "badmin_002"])
    ap.add_argument("--step", type=int, default=30)
    a = ap.parse_args()
    for q in a.takes:
        prep(q, a.step)
