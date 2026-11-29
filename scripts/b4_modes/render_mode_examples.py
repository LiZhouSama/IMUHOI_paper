#!/usr/bin/env python3
"""Render one strip of key frames per example of the interaction-mode figure (IMUHOI++ over ground truth).

For every example of ``selection.json`` (dataset, sequence, hand-contact segment of the B4 partition):
  1. a window inside the segment is chosen whose IMUHOI++ Obj / HOI Err is closest to the median hand-contact
     segment of the example's motion mode on that dataset (segments of >= 45 scored frames), among the windows with
     the requested hand configuration (and, for swing, with fast object rotation); the plan also reports whether
     the window lies inside the interquartile range of these segments;
  2. K key frames are spread evenly over the window;
  3. the predicted body and object are drawn in front of the ground truth (pale gray): the two are rendered
     separately and the prediction is composited over the ground truth, so the ground truth shows only where the
     prediction does not cover it and a perfect estimate leaves no gray visible.
Prediction and ground truth of a key frame are shifted by the same vector: the ground-truth root is moved to a common
line and the key frames are packed from left to right in time order.  The offset between the prediction and the
ground truth in a strip is therefore the true error in the world frame (root drift included).
The camera is orthographic with one scale for all strips, so bodies have the same size everywhere.

    python scripts/b4_modes/render_mode_examples.py --selection <selection.json> [--only <id> ...]

Output: ``<out>/<id>.png`` (trimmed to its content) and ``<out>/strips.json`` (window, key frames, errors of the
window and of the stratum, pixels per metre).  Predictions come from ``export_mode_examples.py``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/qual_render"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from partition_io import FRAME_NPZ, join  # noqa: E402

EXP = ROOT / "experiments/13_interaction_mode_strata"
PRED = ROOT / "outputs/IMUHOI++/RNN_cano/b4_mode_examples_20261126/predictions"
# Categorical colors of the other figures of the paper, in their fixed order (every strip is also labelled).
MODE_COLOR = {"lift_carry": "#2a78d6", "push_drag": "#eb6834", "tilted_drag": "#1baf7a", "swing": "#eda100"}
OBJECT_COLOR = (0.26, 0.27, 0.30, 1.0)
GT_BODY_COLOR = (0.80, 0.80, 0.78, 1.0)
GT_OBJECT_COLOR = (0.62, 0.62, 0.61, 1.0)
MAX_WINDOW = {"lift_carry": 150, "push_drag": 150, "tilted_drag": 150, "swing": 40}  # frames at 30 fps


def rgba(value: str, alpha: float = 1.0):
    return tuple(int(value.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (alpha,)


def stratum_reference() -> dict:
    """(dataset, stratum) -> pooled IMUHOI++ Obj / HOI Err of the stratum."""
    with open(EXP / "results/strata_errors.csv") as fh:
        return {(r["dataset"], r["stratum"]): (float(r["obj"]), float(r["hoi"]))
                for r in csv.DictReader(fh) if r["row"] == "full" and r["aggregation"] == "pooled"}


def segment_quartiles(ds: str, sequences: dict, min_frames: int = 45) -> dict:
    """mode -> quartiles [3, 2] (25 / 50 / 75 %; Obj, HOI) of the hand-contact segments of one dataset."""
    values = {}
    with open(EXP / "partition/segments.csv") as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] != ds or r["kind"] != "hand" or r["mode"] not in MAX_WINDOW:
                continue
            rec = sequences[r["stem"]]
            a, b = int(r["start"]), min(int(r["end"]), len(rec["obj_err_cm"]))
            if b - a < min_frames:
                continue
            obj, hoi = window_errors(rec, a, b)
            if np.isfinite(hoi):
                values.setdefault(r["mode"], []).append((obj, hoi))
    return {mode: np.percentile(np.asarray(v), [25, 50, 75], axis=0) for mode, v in values.items()}


def window_errors(rec: dict, a: int, b: int) -> tuple[float, float]:
    gt = rec["gt_contact"][a:b].astype(bool)
    hoi = np.concatenate([rec["hoi_rel_err_cm"][a:b][gt[:, k], k] for k in (0, 1)])
    return float(rec["obj_err_cm"][a:b].mean()), float(hoi.mean()) if hoi.size else float("nan")


def choose_window(ex: dict, rec: dict, codes: dict, ref: tuple[float, float], stride: int = 5) -> dict:
    """Window of the segment that represents its motion mode: error closest to ``ref`` (the median segment)."""
    n = len(rec["obj_err_cm"])
    a, b = int(ex["start"]), min(int(ex["end"]), n)
    length = min(b - a, MAX_WINDOW[ex["mode"]])
    ftype = rec["ftype"]
    both = ftype == codes["ftype"].index("both")
    single = np.isin(ftype, [codes["ftype"].index("left"), codes["ftype"].index("right")])
    hands = both if ex["hands"] == "both" else single
    candidates = []
    for s in range(a, b - length + 1, stride):
        obj, hoi = window_errors(rec, s, s + length)
        if not np.isfinite(hoi):
            continue
        candidates.append(dict(start=s, end=s + length, obj_cm=obj, hoi_cm=hoi,
                               hands_share=float(hands[s:s + length].mean()),
                               fast_rot_share=float(rec["fast_rot"][s:s + length].mean()),
                               score=max(abs(obj / ref[0] - 1.0), abs(hoi / ref[1] - 1.0))))
    if not candidates:
        raise ValueError(f"{ex['id']}: no window with hand contact")
    # Requested hand configuration first, then (swing) fast rotation; thresholds relax if nothing qualifies.
    for hands_min, fast_min in ((0.9, 0.5), (0.75, 0.35), (0.5, 0.2), (0.0, 0.0)):
        ok = [c for c in candidates if c["hands_share"] >= hands_min
              and (ex["mode"] != "swing" or c["fast_rot_share"] >= fast_min)]
        if ok:
            best = min(ok, key=lambda c: c["score"])
            best["relaxed"] = hands_min < 0.9
            return best
    raise AssertionError


def facing(gt: dict, frames: list[int], yaw: float):
    """Horizontal viewing direction (from the person towards the camera) and the screen-right axis."""
    front = gt["local_rot"][frames, 0, :, 2].numpy().astype(np.float64).mean(0)  # anatomical +Z of the pelvis
    front[1] = 0.0
    if np.linalg.norm(front) < 1e-5:
        front = np.array([0.0, 0.0, 1.0])
    front /= np.linalg.norm(front)
    a = math.radians(yaw)
    front = np.array([math.cos(a) * front[0] + math.sin(a) * front[2], 0.0,
                      -math.sin(a) * front[0] + math.cos(a) * front[2]])
    right = np.array([front[2], 0.0, -front[0]])
    return front, right


def lay_out(geos: dict, gt: dict, frames: list[int], right: np.ndarray, gap: float) -> dict:
    """Move the ground-truth root of every key frame onto one line and pack the key frames along ``right``."""
    lo, hi = [], []
    for i, f in enumerate(frames):
        root = gt["root_trans"][f].numpy().astype(np.float64).copy()
        root[1] = 0.0
        pts = np.concatenate([g[k][i] - root for g in geos.values() for k in (0, 2)])
        lo.append(float((pts @ right).min()))
        hi.append(float((pts @ right).max()))
    out = {m: [g[0].astype(np.float64).copy(), g[1], g[2].astype(np.float64).copy(), g[3]] for m, g in geos.items()}
    x = -lo[0]
    for i, f in enumerate(frames):
        if i:
            x += hi[i - 1] - lo[i] + gap
        root = gt["root_trans"][f].numpy().astype(np.float64).copy()
        root[1] = 0.0
        shift = right * x - root
        for g in out.values():
            g[0][i] += shift
            g[2][i] += shift
    return out


def screen_axes(front: np.ndarray, elevation: float):
    el = math.radians(elevation)
    outward = front * math.cos(el) + np.array([0.0, math.sin(el), 0.0])
    right = np.array([front[2], 0.0, -front[0]])
    up = np.cross(right, -outward)
    return outward, right, up


def shot(viewer, nodes) -> np.ndarray:
    """Render ``nodes`` alone on a transparent background: float RGBA in [0, 1], color not premultiplied."""
    viewer.scene.add(*nodes)
    viewer._init_scene()
    viewer.render(0, 0, export=True, transparent_background=True)
    rgba_image = np.asarray(viewer.get_current_frame_as_image(alpha=True)).astype(np.float32) / 255.0
    viewer.scene.remove(*nodes)
    return rgba_image


def over(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """``top`` over ``bottom`` over white; both float RGBA with straight alpha."""
    a_top, a_bottom = top[..., 3:4], bottom[..., 3:4]
    under = bottom[..., :3] * a_bottom + (1.0 - a_bottom)
    return top[..., :3] * a_top + under * (1.0 - a_top)


def trim(rgb: np.ndarray, pad: int = 8) -> Image.Image:
    ink = (1.0 - rgb).sum(-1) > 0.03
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    image = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
    if len(rows) == 0:
        return image
    return image.crop((max(cols[0] - pad, 0), max(rows[0] - pad, 0),
                       min(cols[-1] + pad + 1, rgb.shape[1]), min(rows[-1] + pad + 1, rgb.shape[0])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", type=Path, default=EXP / "figure_pilot/selection.json")
    ap.add_argument("--out", type=Path, default=EXP / "figure_pilot/strips")
    ap.add_argument("--only", nargs="+", help="example ids")
    ap.add_argument("--keyframes", type=int, default=3)
    ap.add_argument("--plan_only", action="store_true", help="print the windows and stop")
    ap.add_argument("--yaw", type=float, default=20.0,
                    help="rotation of the view around the vertical, from the front of the person towards their left "
                         "(default for examples without their own \"yaw\")")
    ap.add_argument("--elevation", type=float, default=10.0)
    ap.add_argument("--gap", type=float, default=0.12, help="free space between neighbouring key frames (m)")
    ap.add_argument("--half_height", type=float, default=1.30, help="half of the visible height (m), all strips")
    ap.add_argument("--size", type=int, nargs=2, default=(3400, 1000), help="canvas in pixels (before trimming)")
    ap.add_argument("--gt", choices=["behind", "none"], default="behind",
                    help="behind = ground truth in pale gray wherever the prediction does not cover it")
    ap.add_argument("--gt_parts", choices=["body+object", "object"], default="body+object")
    ap.add_argument("--body_color", help="one hex color for every predicted body instead of the color of the mode")
    ap.add_argument("--suffix", default="", help="appended to the output file names (variants)")
    args = ap.parse_args()

    selection = json.loads(args.selection.read_text())
    examples = [e for e in selection["examples"] if not args.only or e["id"] in args.only]
    ref = stratum_reference()
    joined, quartiles = {}, {}
    plans = []
    for ex in examples:
        ds = ex["dataset"]
        if ds not in joined:
            joined[ds] = join(ds, FRAME_NPZ["full"][ds])
            quartiles[ds] = segment_quartiles(ds, joined[ds]["sequences"])
        rec = joined[ds]["sequences"][ex["stem"]]
        q = quartiles[ds][ex["mode"]]  # [25 / 50 / 75 %, Obj / HOI]
        win = choose_window(ex, rec, joined[ds]["codes"], (float(q[1, 0]), float(q[1, 1])))
        win["in_iqr"] = bool(q[0, 0] <= win["obj_cm"] <= q[2, 0] and q[0, 1] <= win["hoi_cm"] <= q[2, 1])
        frames = [int(round(v)) for v in win["start"] + np.linspace(0.06, 0.94, args.keyframes) * (win["end"] - win["start"] - 1)]
        seg_obj, seg_hoi = window_errors(rec, int(ex["start"]), min(int(ex["end"]), len(rec["obj_err_cm"])))
        plans.append(dict(ex, window=win, frames=frames, object=rec["meta"]["obj_name"],
                          segment_obj_cm=seg_obj, segment_hoi_cm=seg_hoi, segment_quartiles=q.tolist(),
                          stratum_obj_cm=ref[(ds, ex["mode"])][0], stratum_hoi_cm=ref[(ds, ex["mode"])][1]))
        print(f"[plan] {ex['id']:22s} {ds}/{ex['stem'][:30]} window [{win['start']}, {win['end']}) frames {frames} "
              f"Obj {win['obj_cm']:.1f} HOI {win['hoi_cm']:.1f} | median segment {q[1, 0]:.1f} / {q[1, 1]:.1f}, "
              f"IQR Obj {q[0, 0]:.1f}-{q[2, 0]:.1f} HOI {q[0, 1]:.1f}-{q[2, 1]:.1f} -> "
              f"{'inside' if win['in_iqr'] else 'OUTSIDE'} | hands {win['hands_share']:.2f}"
              + (f", fast rotation {win['fast_rot_share']:.2f}" if ex["mode"] == "swing" else ""), flush=True)

    if args.plan_only:
        return
    from aitviewer.configuration import CONFIG as AIT

    AIT.update_conf({"z_up": False})
    from aitviewer.headless import HeadlessRenderer
    from render_qualitative import geometry
    from vis_IMUHOI import StableMeshes

    torch.set_num_threads(4)
    viewer = HeadlessRenderer(size=tuple(args.size))
    viewer.auto_set_floor = False
    viewer.auto_set_camera_target = False
    viewer.run_animations = False
    viewer.shadows_enabled = False
    viewer.scene.origin.enabled = False
    viewer.scene.floor.enabled = False
    viewer.scene.background_color = (1.0, 1.0, 1.0, 1.0)
    camera = viewer.scene.camera
    camera.is_ortho = True
    camera.ortho_size = args.half_height
    aspect = args.size[0] / args.size[1]
    px_per_m = args.size[1] / (2.0 * args.half_height)
    args.out.mkdir(parents=True, exist_ok=True)
    body_models, report = {}, []
    for plan in plans:
        folder = PRED / plan["dataset"] / plan["stem"]
        payloads = {m: torch.load(folder / f"{m}.pt", map_location="cpu", weights_only=False) for m in ("ours", "gt")}
        frames = plan["frames"]
        yaw = float(plan.get("yaw", args.yaw))  # an example may ask for its own view (selection.json)
        front, right = facing(payloads["gt"], frames, yaw)
        geos = lay_out({m: geometry(payloads[m], frames, body_models) for m in ("ours", "gt")},
                       payloads["gt"], frames, right, args.gap)
        outward, right, up = screen_axes(front, args.elevation)
        pts = np.concatenate([g[k].reshape(-1, 3) for g in geos.values() for k in (0, 2)])
        u, v, w = pts @ right, pts @ up, pts @ outward
        centre = right * (u.min() + u.max()) / 2 + up * (v.min() + v.max()) / 2 + outward * (w.min() + w.max()) / 2
        if (v.max() - v.min()) / 2 > args.half_height or (u.max() - u.min()) / 2 > args.half_height * aspect:
            raise ValueError(f"{plan['id']}: content of {u.max() - u.min():.2f} x {v.max() - v.min():.2f} m does not "
                             "fit the canvas; raise --half_height or --size")
        truth = []
        if args.gt != "none":
            parts = ((0, 1, GT_BODY_COLOR), (2, 3, GT_OBJECT_COLOR)) if args.gt_parts == "body+object" \
                else ((2, 3, GT_OBJECT_COLOR),)
            for vi, fi, color in parts:
                for i in range(len(frames)):
                    node = StableMeshes(geos["gt"][vi][i:i + 1], geos["gt"][fi], name=f"gt {vi} {i}", color=color)
                    node.material.ambient, node.material.diffuse = 0.40, 0.22  # the scene doubles the ambient term
                    truth.append(node)
        estimate = []
        body_color = rgba(args.body_color or MODE_COLOR[plan["mode"]])
        for i in range(len(frames)):
            human = StableMeshes(geos["ours"][0][i:i + 1], geos["ours"][1], name=f"human {i}", color=body_color)
            human.material.ambient, human.material.diffuse = 0.34, 0.50
            thing = StableMeshes(geos["ours"][2][i:i + 1], geos["ours"][3], name=f"object {i}", color=OBJECT_COLOR)
            thing.material.ambient = 0.30
            estimate += [human, thing]
        camera.target = centre
        camera.position = centre + outward * 20.0
        top = shot(viewer, estimate)
        bottom = shot(viewer, truth) if truth else np.zeros_like(top)
        image = trim(over(top, bottom))
        name = f"{plan['id']}{args.suffix}.png"
        image.save(args.out / name)
        plan.update(image=name, px_per_m=px_per_m, size_px=list(image.size),
                    front=front.tolist(), yaw=yaw, elevation=args.elevation, gt=args.gt)
        report.append(plan)
        print(f"[render] {name} {image.size}", flush=True)
    viewer.window.close()
    # Keep the entries of examples that were not rendered in this call (--only).
    index = args.out / f"strips{args.suffix}.json"
    merged = {r["id"]: r for r in json.loads(index.read_text())} if index.exists() else {}
    merged.update({r["id"]: r for r in report})
    order = [e["id"] for e in selection["examples"]]
    index.write_text(json.dumps(sorted(merged.values(), key=lambda r: order.index(r["id"]) if r["id"] in order else len(order)), indent=1))


if __name__ == "__main__":
    main()
