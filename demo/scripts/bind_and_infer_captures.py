"""Bind newly built OBJ meshes to captured takes and run strict causal online IMUHOI++ inference."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_ROOT = REPO_ROOT / "demo"
for p in (str(DEMO_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.config import CAPTURES_DIR, PROFILES_DIR, UPLOADED_MESHES_DIR, resolve_mesh_file
from backend.inference.imuhoi_runner import (
    DEFAULT_ONLINE_CHUNK,
    DEFAULT_ONLINE_LOOKAHEAD,
    DEFAULT_ONLINE_WINDOW,
    load_unified_b2_model,
    run_imuhoi_inference_on_pt,
)
from backend.kinematics.calibration import ProfileStore
from backend.recording.recorder import atomic_json

# Explicit yaw/dt signature fallback for misnamed takes (e.g., mob_001 was first recorded under the name chair_006)
KNOWN_OBJ_PREFIXES = ("badmin", "bag", "box", "chair", "mob", "monitor")

# Verified per-session calibration yaw (deg) -> object class mapping from 2026-12-22/23 captures
YAW_TO_OBJECT = [
    (68.61, -1.31, "box"),
    (94.44, -11.59, "badmin"),
    (67.66, -25.32, "bag"),
    (83.68, -4.60, "chair"),
    (27.36, 14.33, "mob"),
    (105.05, -4.96, "monitor"),
]


def infer_object_class(take_dir: Path, meta: dict, cal: dict) -> Tuple[str, str]:
    """Determine true object class from calibration signature first, then seq_name prefix."""
    yaw = cal.get("world_yaw_deg")
    dt = cal.get("sync_dt_ms")
    seq_name = str(meta.get("seq_name") or take_dir.name)
    prefix = seq_name.split("_")[0].lower()

    cal_match: Optional[str] = None
    if yaw is not None and dt is not None:
        try:
            yf, df = float(yaw), float(dt)
            for ref_y, ref_d, obj_cls in YAW_TO_OBJECT:
                if abs(yf - ref_y) < 0.05 and abs(df - ref_d) < 0.05:
                    cal_match = obj_cls
                    break
        except (TypeError, ValueError):
            pass

    if cal_match is not None:
        note = ""
        if prefix in KNOWN_OBJ_PREFIXES and prefix != cal_match:
            note = f"reassigned from '{seq_name}' by calibration match (yaw={yaw}, dt={dt})"
        return cal_match, note

    if prefix in KNOWN_OBJ_PREFIXES:
        return prefix, ""
    raise ValueError(f"Cannot infer object class for {take_dir.name} (seq_name={seq_name!r})")


def atomic_torch_save(payload: dict, path: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_bind_", suffix=".part", dir=str(path.parent))
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, str(path))
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def _variant_profile_id(obj_cls: str, pt_stem: str, profiles: Dict[str, dict]) -> str:
    """Profile of one export: ``<seq>_center.pt`` / ``<seq>_handle.pt`` keep their own origin variant.

    The variant exports carry their own lever arm and ``obj_trans_init``; binding them to the base mesh would
    silently mismatch the mesh origin and the data.
    """
    for suffix in ("_center", "_handle"):
        if pt_stem.endswith(suffix) and f"{obj_cls}{suffix}" in profiles:
            return f"{obj_cls}{suffix}"
    return obj_cls


def bind_mesh_to_take(take_dir: Path, obj_cls: str, profiles: Dict[str, dict]) -> List[Path]:
    """Update calibration.json, session_meta.json, and non-infer .pt exports with mesh_path & profile."""
    profile_dict = profiles[obj_cls]
    mesh_rel = f"demo/profiles/meshes/{obj_cls}.obj"
    assert resolve_mesh_file(mesh_rel) is not None, f"Mesh not resolved: {mesh_rel}"

    cal_path = take_dir / "calibration.json"
    meta_path = take_dir / "session_meta.json"

    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    cal["mesh_path"] = mesh_rel
    cal["mesh_scale"] = 1.0
    cal["profile_id"] = obj_cls
    cal["default_touch_offset_obj_m"] = profile_dict.get("default_touch_offset_obj_m", [0.0, 0.0, 0.0])
    atomic_json(cal_path, cal)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["mesh_path"] = mesh_rel
    meta["profile_id"] = obj_cls
    meta["obj_name"] = obj_cls
    atomic_json(meta_path, meta)

    exports_dir = take_dir / "exports"
    pt_files = sorted(
        p for p in exports_dir.glob("*.pt")
        if not p.name.startswith(".") and not p.stem.endswith("_infer")
    )
    for pt_path in pt_files:
        seq = torch.load(str(pt_path), map_location="cpu")
        pid = _variant_profile_id(obj_cls, pt_path.stem, profiles)
        pt_mesh = str(profiles[pid].get("mesh_path") or mesh_rel) if pid != obj_cls else mesh_rel
        seq["obj_name"] = obj_cls
        seq["obj_mesh_path"] = pt_mesh
        seq["obj_mesh_scale"] = 1.0
        if isinstance(seq.get("calibration"), dict):
            seq["calibration"]["mesh_path"] = pt_mesh
            seq["calibration"]["mesh_scale"] = 1.0
            seq["calibration"]["profile_id"] = pid
        atomic_torch_save(seq, pt_path)

    return pt_files


def main() -> None:
    store = ProfileStore(PROFILES_DIR)
    profiles = {name: store.get(name).to_dict() for name in KNOWN_OBJ_PREFIXES}
    for name in ("badmin_center", "badmin_handle"):
        variant = store.get(name).to_dict()
        if variant.get("profile_id") == name and variant.get("mesh_path"):
            profiles[name] = variant

    takes = sorted(p for p in CAPTURES_DIR.iterdir() if p.is_dir() and p.name != "videos" and (p / "session_meta.json").is_file())
    print(f"Found {len(takes)} captured takes under {CAPTURES_DIR}", flush=True)

    # Step 1: Bind OBJ meshes to all takes
    work_items: List[Tuple[Path, str, Path, str]] = []
    for td in takes:
        meta = json.loads((td / "session_meta.json").read_text(encoding="utf-8"))
        cal = json.loads((td / "calibration.json").read_text(encoding="utf-8"))
        obj_cls, note = infer_object_class(td, meta, cal)
        pts = bind_mesh_to_take(td, obj_cls, profiles)
        for pt in pts:
            work_items.append((td, obj_cls, pt, note))
        if note:
            print(f"  [NOTE] {td.name}: {note} -> {obj_cls}.obj", flush=True)
    print(f"Bound OBJ meshes to {len(work_items)} exported .pt sequences.", flush=True)

    # Step 2: Load Unified 5-DS + B2-Gate 135D model once on CUDA:0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Loading Unified 5-DS + B2-Gate 135D IMUHOI++ model on {device}...", flush=True)
    t_load = time.monotonic()
    model, _ = load_unified_b2_model(device)
    print(f"Model loaded in {time.monotonic() - t_load:.2f}s.", flush=True)

    # Step 3: Run strict causal online inference (W=60, D=10) on all sequences
    results = []
    t_all = time.monotonic()
    for idx, (td, obj_cls, pt_path, note) in enumerate(work_items, 1):
        out_path = pt_path.with_name(f"{pt_path.stem}_infer.pt")
        res = run_imuhoi_inference_on_pt(
            model=model,
            pt_path=pt_path,
            out_path=out_path,
            device=device,
            online_window=DEFAULT_ONLINE_WINDOW,
            online_lookahead=DEFAULT_ONLINE_LOOKAHEAD,
            online_chunk=DEFAULT_ONLINE_CHUNK,
        )
        # Inspect summary stats from saved infer.pt + source pt
        src = torch.load(str(pt_path), map_location="cpu")
        inf = torch.load(str(out_path), map_location="cpu")
        pred_obj = inf["pred_obj_trans"].numpy()  # [T, 3]
        pred_contact = inf["pred_contact"].numpy()  # [T, 3] -> [lhand, rhand, obj_move]
        gt_trans = src["trans"].numpy()
        pr_trans = inf["root_trans"].numpy()
        root_err_cm = float(np.linalg.norm(pr_trans - gt_trans, axis=-1).mean() * 100.0)
        obj_disp_m = float(np.linalg.norm(pred_obj - pred_obj[0], axis=-1).max())
        obj_path_m = float(np.linalg.norm(np.diff(pred_obj, axis=0), axis=-1).sum())
        move_pct = float((pred_contact[:, 2] > 0.5).mean() * 100.0)
        hand_pct = float(((pred_contact[:, 0] > 0.5) | (pred_contact[:, 1] > 0.5)).mean() * 100.0)
        T = int(res["num_frames"])
        dt_s = float(res["elapsed_s"])
        fps = T / max(dt_s, 1e-6)
        row = {
            "idx": idx,
            "take_id": td.name,
            "pt_file": pt_path.name,
            "infer_file": out_path.name,
            "obj_cls": obj_cls,
            "num_frames": T,
            "duration_s": round(T / 30.0, 1),
            "infer_s": round(dt_s, 2),
            "infer_fps": round(fps, 1),
            "root_err_cm": round(root_err_cm, 2),
            "obj_max_disp_m": round(obj_disp_m, 2),
            "obj_path_m": round(obj_path_m, 2),
            "hand_contact_pct": round(hand_pct, 1),
            "obj_move_pct": round(move_pct, 1),
            "note": note,
        }
        results.append(row)
        print(
            f"[{idx:>2}/{len(work_items)}] {pt_path.stem:<12} ({obj_cls:<7}) T={T:>4} "
            f"| {dt_s:>4.2f}s ({fps:>5.0f}fps) | root={root_err_cm:>4.1f}cm "
            f"| obj_disp={obj_disp_m:>4.2f}m path={obj_path_m:>5.1f}m | hand={hand_pct:>4.1f}% move={move_pct:>4.1f}%",
            flush=True,
        )

    out_summary = CAPTURES_DIR / "online_inference_summary.json"
    atomic_json(out_summary, {"total_takes": len(results), "total_elapsed_s": round(time.monotonic() - t_all, 2), "takes": results})
    print(f"\nALL {len(results)} TAKES COMPLETED in {time.monotonic() - t_all:.1f}s -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
