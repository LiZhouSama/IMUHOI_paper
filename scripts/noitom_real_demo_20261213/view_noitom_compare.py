#!/usr/bin/env python3
"""Interactive aitviewer side-by-side 3D comparison for CVPR Noitom real-world captures.

Usage (from IMUHOI root in WSL SAGE env):
  python scripts/noitom_real_demo_20261213/view_noitom_compare.py --capture shoe004
  python scripts/noitom_real_demo_20261213/view_noitom_compare.py --capture 1204_1 --models egoimu_cvpr_offline imuhoipp_omomo_noitom_online imuhoipp_pahoi_noitom_online
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from aitviewer.renderables.meshes import Meshes
from aitviewer.viewer import Viewer

IMUHOI_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(IMUHOI_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_imuhoipp_and_render import BodyModelCache, CAPTURES, OUT_ROOT, load_obj_mesh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", default="shoe004", choices=list(CAPTURES.keys()))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["egoimu_cvpr_offline", "imuhoipp_omomo_noitom_online", "imuhoipp_pahoi_noitom_online"],
    )
    parser.add_argument("--spacing", type=float, default=1.6, help="Horizontal X spacing (m) between side-by-side models.")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bm_cache = BodyModelCache(device)
    obj_base_v, obj_f = load_obj_mesh(CAPTURES[args.capture])

    viewer = Viewer(title=f"Noitom Real Demo: {args.capture}")
    viewer.scene.floor.tiling = False
    viewer.scene.floor.material.color = (132 / 255, 150 / 255, 183 / 255, 1.0)
    viewer.scene.background_color = (0.55, 0.56, 0.58, 1.0)

    human_colors = [
        (0.75, 0.75, 0.75, 1.0),  # CVPR EgoIMU (cool grey)
        (0.88, 0.65, 0.39, 1.0),  # IMU-HOI++ OMOMO (warm peach)
        (0.55, 0.78, 0.62, 1.0),  # IMU-HOI++ PAHOI/other (soft green)
    ]
    obj_colors = [
        (0.45, 0.45, 0.55, 1.0),
        (0.64, 0.35, 0.85, 1.0),
        (0.22, 0.58, 0.85, 1.0),
    ]

    preds = [
        torch.load(str(OUT_ROOT / "preds" / tag / f"{args.capture}.pt"), map_location="cpu", weights_only=False)
        for tag in args.models
    ]
    T = min(int(p["T"]) for p in preds)
    idxs = list(range(T))
    mid = (len(args.models) - 1) / 2.0

    for i, (tag, p) in enumerate(zip(args.models, preds)):
        x_shift = np.array([(i - mid) * args.spacing, 0.0, 0.0], dtype=np.float32)
        hverts, hfaces = bm_cache.verts_at(p, idxs)
        hverts = hverts + x_shift[None, None, :]
        R_obj = p["obj_rot_rel"][:T].numpy()
        t_obj = p["obj_trans"][:T].numpy() + x_shift[None, :]
        overts = np.einsum("tij,vj->tvi", R_obj, obj_base_v) + t_obj[:, None, :]

        viewer.scene.add(
            Meshes(hverts, hfaces, name=f"Human-{tag}", color=human_colors[i % len(human_colors)], is_selectable=False)
        )
        viewer.scene.add(
            Meshes(overts, obj_f, name=f"Obj-{tag}", color=obj_colors[i % len(obj_colors)], is_selectable=False)
        )

    viewer.run()


if __name__ == "__main__":
    main()
