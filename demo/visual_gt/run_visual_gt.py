"""Command line entry: object trajectory of recorded takes from RGB video, Xsens motion and CAD mesh.

    PYTHONPATH=<repo>/demo:<repo> /home/l/anaconda3/envs/SAGE/bin/python -m visual_gt.run_visual_gt \\
        --take monitor_001 [--stride 3] [--work-scale 0.25] [--render-mp4] [--force]

Results are written to ``<out-dir>/<obj_cls>/<seq_name>__<take_id>_*``. Stages 1 and 2 are cached per take in
``<out-dir>/.cache/<seq_name>__<take_id>/`` as ``camera_calib.json`` and ``obs_stride<S>.npz``. The observation cache is
tied to the calibration, the mesh and the working scale it was computed with, and is recomputed when one of them
changes. ``save_observations`` of Stage 2 writes it, so read it with ``load_observations`` and not with ``numpy.load``.

A run that covers only part of a take adds ``_f<start>-<end>`` to its file names and leaves full results untouched.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import trimesh

from . import PIPELINE_VERSION
from .camera_calib import CameraCalibration, calibrate_take
from .inputs import (OUTPUT_ROOT, HumanMotion, TakeEntry, build_human_motion, load_strict_visual_inputs_with_audit,
                     resolve_mesh_path, resolve_take)
from .object_masks_depth import ObjectObservations, load_observations, observe_object, save_observations
from .pose_optimizer import recover_object_pose
from .visualize import (_plain, artifact_paths, keyframe_quality, render_calib_audit_sheet, render_overlay_video,
                        render_visual_audit_sheet, save_visual_gt_outputs, write_summary)

LOG = logging.getLogger("visual_gt")
WSL_DRIVER_DIR = "/usr/lib/wsl/lib"


@dataclass(frozen=True)
class RunOptions:
    """Settings shared by all takes of one call. ``end_frame`` is exclusive, ``None`` means the end of the take."""

    out_dir: Path = OUTPUT_ROOT
    stride: int = 3
    work_scale: float = 0.25
    start_frame: int = 0
    end_frame: Optional[int] = None
    render_mp4: bool = False
    force: bool = False
    fix_tb100_rot: bool = False


# ---------------------------------------------------------------------------------------------
# Cached stages
# ---------------------------------------------------------------------------------------------

def _write_atomically(path: Path, write: Callable[[Path], None]) -> None:
    """An interrupted run must not leave a truncated cache behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name("." + path.name + ".partial")
    write(partial)
    os.replace(str(partial), str(path))


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def load_or_calibrate(take: TakeEntry, motion: HumanMotion, device: torch.device, cache: Path, plates: Path,
                      force: bool) -> Tuple[CameraCalibration, bool]:
    """Stage 1. Returns the camera and whether it came from the cache."""
    path = cache / "camera_calib.json"
    if path.is_file() and not force:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("pipeline_version") == PIPELINE_VERSION and len(data["world_offset"]) == motion.num_frames:
            return CameraCalibration.from_json(path), True
    calib = calibrate_take(take, motion, device, plates)
    text = json.dumps(dict(_plain(calib.to_json()), pipeline_version=PIPELINE_VERSION, take=take.stem), indent=1)
    _write_atomically(path, lambda p: p.write_text(text, encoding="utf-8"))
    # The first run also continues from the file, so later runs from the cache repeat it exactly.
    return CameraCalibration.from_json(path), False


def load_or_observe(take: TakeEntry, motion: HumanMotion, calib: CameraCalibration, frames: np.ndarray, mesh_path: Path,
                    mesh_scale: float, options: RunOptions, device: torch.device, cache: Path, plates: Path,
                    tag: str) -> Tuple[ObjectObservations, bool]:
    """Stage 2. Returns the observations and whether they came from the cache."""
    path = cache / ("obs_stride%d%s.npz" % (options.stride, tag))
    key = dict(camera=_sha1(cache / "camera_calib.json"), mesh=_sha1(mesh_path), mesh_scale=mesh_scale,
               work_scale=options.work_scale)
    if not options.force:
        obs = load_observations(path, motion, calib, frames, device)
        if obs is not None and obs.diagnostics.get("cache_key") == key:
            return obs, True
    mesh = trimesh.load(str(mesh_path), process=False, force="mesh")
    surface = np.asarray(trimesh.sample.sample_surface(mesh, 20000, seed=0)[0]) * mesh_scale
    obs = observe_object(take, motion, calib, frames, surface, device, plates, options.work_scale)
    obs.diagnostics["cache_key"] = key
    _write_atomically(path, lambda p: save_observations(p, obs))
    stored = load_observations(path, motion, calib, frames, device)
    if stored is None:
        raise RuntimeError("The observation cache %s cannot be read back" % path)
    return stored, False


# ---------------------------------------------------------------------------------------------
# One take
# ---------------------------------------------------------------------------------------------

def process_take(take: TakeEntry, options: RunOptions, device: torch.device) -> Dict[str, Path]:
    """Run all stages on one take and return the written files."""
    out_dir = Path(options.out_dir)
    cache, plates = out_dir / ".cache" / take.stem, out_dir / ".cache"
    begin = time.perf_counter()
    seconds: Dict[str, Any] = {}
    cached: List[str] = []

    def report(stage: str, title: str, since: float, text: str, from_cache: bool = False) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds[stage] = round(time.perf_counter() - since, 2)
        if from_cache:
            cached.append(stage)
        LOG.info("  %-22s %7.1f s%s  %s", title, seconds[stage], "  (cache)" if from_cache else "", text)

    number = lambda value, pattern: "n/a" if value is None else pattern % value

    LOG.info("%s  (%s)", take.stem, take.obj_cls)
    clock = time.perf_counter()
    inputs, audit = load_strict_visual_inputs_with_audit(take.pt_path, allow_tb100_rot=options.fix_tb100_rot)
    motion = build_human_motion(inputs, device)
    mesh_path, mesh_scale, T = resolve_mesh_path(inputs["obj_mesh_path"]), inputs["obj_mesh_scale"], motion.num_frames
    start, end = options.start_frame, T if options.end_frame is None else min(options.end_frame, T)
    if not 0 <= start < end:
        raise ValueError("Frame range [%d, %d) is empty or outside the %d frames of %s" % (start, end, T, take.stem))
    frames = np.arange(start, end, options.stride)
    range_tag = "" if (start, end) == (0, T) else "_f%05d-%05d" % (start, end)
    out_tag = range_tag + ("_tb100rot" if options.fix_tb100_rot else "")
    paths = artifact_paths(out_dir, take, out_tag)
    mode_note = " (TB100 obj_rot fixed, 0 translation keys read)" if options.fix_tb100_rot else ""
    report("stage0_inputs", "0 inputs", clock,
           "%d frames, %d keyframes; %d allow-listed tensors read, %d other entries skipped%s"
           % (T, len(frames), len(audit.storages_read), len(audit.skipped_keys), mode_note))

    clock = time.perf_counter()
    calib, hit = load_or_calibrate(take, motion, device, cache, plates, options.force)
    d = calib.diagnostics
    report("stage1_camera", "1 camera", clock, "f %.0f px, reprojection %s median, silhouette IoU %s, camera height %.2f m"
           % (calib.K[0, 0], number(d.get("reproj_median_px"), "%.1f px"), number(d.get("human_mask_iou_mean"), "%.2f"),
              calib.camera_center[1]), hit)

    clock = time.perf_counter()
    obs, hit = load_or_observe(take, motion, calib, frames, mesh_path, mesh_scale, options, device, cache, plates, range_tag)
    d = obs.diagnostics
    report("stage2_masks_depth", "2 masks and depth", clock,
           "%d held, %d rest, %d without object mask; body depth residual %s"
           % (d.get("held_keyframes", 0), d.get("rest_keyframes", 0), int((obs.mask_conf <= 0).sum()),
              number(d.get("depth_human_residual_median_m"), "%.3f m")), hit)

    clock = time.perf_counter()
    fixed_rot = inputs["obj_rot"].numpy() if options.fix_tb100_rot else None
    traj = recover_object_pose(mesh_path, mesh_scale, obs, calib, motion, device, fixed_rot=fixed_rot)
    iou, err = keyframe_quality(traj)
    ok, seen = np.isfinite(iou), np.isfinite(err)
    report("stage3_pose", "3 object pose", clock, "visible IoU %s mean, %s median; depth residual %s; %d anchors"
           % (number(iou[ok].mean() if ok.any() else None, "%.3f"), number(np.median(iou[ok]) if ok.any() else None, "%.3f"),
              number(100.0 * np.median(err[seen]) if seen.any() else None, "%.1f cm"), traj.diagnostics.get("num_anchors", 0)))

    # The poses are stored before any drawing starts. The summary is completed at the end.
    clock = time.perf_counter()
    written = save_visual_gt_outputs(out_dir, take, inputs, audit, calib, obs, traj, dict(seconds, from_cache=cached), out_tag)
    written["calib_audit"] = render_calib_audit_sheet(paths["calib_audit"], take, motion, calib, device)
    written["visual_audit"] = render_visual_audit_sheet(paths["visual_audit"], take, mesh_path, mesh_scale, motion, calib,
                                                        obs, traj, device)
    if options.render_mp4:
        written["overlay"] = render_overlay_video(paths["overlay"], take, mesh_path, mesh_scale, motion, calib, obs, traj, device)
    report("stage4_outputs", "4 outputs", clock, "%d files" % len(written))
    seconds["total"] = round(time.perf_counter() - begin, 2)
    write_summary(paths["summary"], take, inputs, audit, calib, obs, traj, dict(seconds, from_cache=cached), written)
    for name, path in written.items():
        LOG.info("    %-13s %s", name, path)
    if range_tag:
        LOG.info("    Only frames [%d, %d) were solved. All other poses hold the nearest keyframe.", start, end)
    peak = " (peak GPU memory %.1f GB)" % (torch.cuda.max_memory_allocated(device) / 2 ** 30) if device.type == "cuda" else ""
    LOG.info("  finished in %.1f s%s", seconds["total"], peak)
    return written


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m visual_gt.run_visual_gt",
                                     description="Recover object 6DoF trajectories from video without any object IMU.")
    parser.add_argument("--take", help="seq_name (monitor_001) or take_id of one take")
    parser.add_argument("--takes", nargs="+", default=[], help="several takes, processed one after the other")
    parser.add_argument("--stride", type=int, default=3, help="capture frames between keyframes (default 3 = 10 Hz)")
    parser.add_argument("--work-scale", type=float, default=0.25, help="mask and depth resolution relative to 1920x1080")
    parser.add_argument("--start-frame", type=int, default=0, help="first capture frame")
    parser.add_argument("--end-frame", type=int, default=None, help="end of the range, exclusive (default: whole take)")
    parser.add_argument("--render-mp4", action="store_true", help="also write the overlay video")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--force", action="store_true", help="recompute the cached Stages 1 and 2")
    parser.add_argument("--fix-tb100-rot", action="store_true",
                        help="fix object 3D rotation to calibrated TB100 obj_rot and solve 3DoF translation only")
    args = parser.parse_args(argv)
    args.queries = list(dict.fromkeys(([args.take] if args.take else []) + args.takes))
    if not args.queries:
        parser.error("name at least one take with --take or --takes")
    if args.stride < 1:
        parser.error("--stride must be at least 1")
    if not 0.0 < args.work_scale <= 1.0:
        parser.error("--work-scale must lie in (0, 1]")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not LOG.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        LOG.addHandler(handler)
        LOG.setLevel(logging.INFO)
        LOG.propagate = False
    takes = [resolve_take(q) for q in args.queries]        # unknown names fail before any work starts
    options = RunOptions(out_dir=args.out_dir, stride=args.stride, work_scale=args.work_scale, start_frame=args.start_frame,
                         end_frame=args.end_frame, render_mp4=args.render_mp4, force=args.force,
                         fix_tb100_rot=args.fix_tb100_rot)
    failed = []
    for take in takes:
        try:
            process_take(take, options, torch.device(args.device))
        except Exception:                                   # one bad take must not stop the remaining ones
            LOG.exception("%s failed", take.stem)
            failed.append(take.stem)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    if failed:
        LOG.info("%d of %d takes failed: %s", len(failed), len(takes), ", ".join(failed))
    return 1 if failed else 0


def _restart_with_driver_path() -> None:
    """Make ``libcuda.so`` visible to cuDNN when the interpreter is called without an activated conda environment.

    cuDNN opens the library by its bare name and WSL keeps it outside the default search path, which aborts the process
    at the first convolution. The dynamic linker reads LD_LIBRARY_PATH only at start-up, hence the restart.
    """
    paths = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    if os.path.exists(WSL_DRIVER_DIR + "/libcuda.so") and WSL_DRIVER_DIR not in paths:
        os.environ["LD_LIBRARY_PATH"] = ":".join([WSL_DRIVER_DIR] + paths)
        os.execv(sys.executable, [sys.executable, "-m", "visual_gt.run_visual_gt"] + sys.argv[1:])


if __name__ == "__main__":
    _restart_with_driver_path()
    sys.exit(main())
