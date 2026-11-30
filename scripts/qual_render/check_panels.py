#!/usr/bin/env python3
"""Two checks of rendered overlay panels (CPU only; no rendering, no inference).

    QUAL_OUT=outputs/qualitative_20261129 QUAL_CANDIDATES=experiments/11_qualitative_selection/candidates_20261129.csv \
    python scripts/qual_render/check_panels.py [--picks omomo:1 imhd:2 behave:1 hodome:3 pahoi:2]

1. Background: every panel must show one floor colour up to its top edge (no strip where the far edge of the
   floor meets the background).  The floor colour is the most frequent colour of the panel; both top corners
   have to match it.  Rows of the top quarter whose median colour differs are listed, since meshes that reach
   the top of a panel also trigger this; they are not an error by themselves.
2. Framing (rows given with --picks): every body and object vertex of the keyframes is projected with the
   camera stored in ``overlay.json``; all of them have to fall inside the frame, so no mesh is cut by a panel.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse
import json
import math
import types

import numpy as np
from PIL import Image

from common import OUT, candidates


def background(overlay):
    flagged, colours, count = [], set(), 0
    for folder in sorted(p for p in overlay.glob('*/*') if (p / 'overlay.json').is_file()):
        for png in sorted(folder.glob('*.png')):
            if png.stem in ('row', 'review'):
                continue
            pixels = np.asarray(Image.open(png).convert('RGB')).astype(int)
            values, counts = np.unique(pixels.reshape(-1, 3), axis=0, return_counts=True)
            floor = values[counts.argmax()]
            colours.add(tuple(int(v) for v in floor))
            corners = max(np.abs(pixels[:8, :8] - floor).max(), np.abs(pixels[:8, -8:] - floor).max())
            rows_off = int((np.abs(np.median(pixels[:pixels.shape[0] // 4], axis=1) - floor).max(1) > 4).sum())
            count += 1
            if corners > 4:
                flagged.append(str(png.relative_to(overlay)))
            elif rows_off:
                print(f'  content reaches the top quarter ({rows_off} rows): {png.relative_to(overlay)}')
    print(f'background: {count} panels, floor colours {sorted(colours)}, top corners off the floor colour: {len(flagged)} {flagged}')
    return not flagged


def framing(overlay, picks):
    import torch
    import render_overlay as ro
    from render_qualitative import geometry
    torch.set_num_threads(4)
    models, ok = {}, True
    for row in candidates():
        if picks.get(row['dataset']) != row['rank']:
            continue
        meta = json.loads((overlay / row['dataset'] / f"{row['rank']}_{row['seq_name']}" / 'overlay.json').read_text())
        settings = meta['settings']
        args = types.SimpleNamespace(**settings)
        front, right = np.array(meta['front']), np.array(meta['shift_axis'])
        folder = OUT / 'predictions' / row['dataset'] / row['seq_name']
        gt = torch.load(folder / 'gt.pt', map_location='cpu')
        worst = 0.0
        for method, camera in meta['cameras'].items():
            payload = torch.load(folder / f'{method}.pt', map_location='cpu')
            geo = ro.anchored(geometry(payload, meta['frames'], models), payload, gt, meta['frames'], right, args)
            points = np.concatenate([geo[0].reshape(-1, 3), geo[2].reshape(-1, 3)])
            direction = np.array(camera['direction'])
            relative = points - (np.array(camera['target']) + direction * camera['distance'])
            depth = -(relative @ direction)
            tan_y = math.tan(math.radians(settings['fov'] / 2))
            tan_x = tan_y * settings['width'] / settings['height']
            x = (relative @ np.array([front[2], 0, -front[0]])) / (depth * tan_x)
            y = (relative @ np.cross(direction, np.array([front[2], 0, -front[0]]))) / (depth * tan_y)
            worst = max(worst, float(np.abs(x).max()), float(np.abs(y).max()))
            ok &= bool(depth.min() > 0 and np.abs(x).max() < 1 and np.abs(y).max() < 1)
        print(f"framing: {row['dataset']} rank {row['rank']}: largest |normalized image coordinate| {worst:.3f} (1 = panel border)")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--overlay-dir', default='overlay')
    parser.add_argument('--picks', nargs='+', help='dataset:rank rows whose framing is checked')
    args = parser.parse_args()
    overlay = OUT / args.overlay_dir
    ok = background(overlay)
    if args.picks:
        ok &= framing(overlay, dict(p.split(':') for p in args.picks))
    print('OK' if ok else 'FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
