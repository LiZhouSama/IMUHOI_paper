"""Shared configuration, canonical constants, and filesystem/network helpers for IMUHOI Studio."""

from __future__ import annotations

import os
import re
import socket
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union


REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEMO_ROOT: Path = REPO_ROOT / "demo"
CAPTURES_DIR: Path = DEMO_ROOT / "captures"
PROFILES_DIR: Path = DEMO_ROOT / "profiles" / "objects"
UPLOADED_MESHES_DIR: Path = DEMO_ROOT / "profiles" / "meshes"
FRONTEND_DIST_DIR: Path = DEMO_ROOT / "frontend" / "dist"

SMPLH_NEUTRAL_PATH: Path = REPO_ROOT / "datasets" / "smpl_models" / "smplh" / "neutral" / "model.npz"

# Network endpoints (loopback by default; override via env or CLI --allow-remote for LAN use)
HTTP_HOST: str = os.environ.get("IMUHOI_HTTP_HOST", "127.0.0.1")
HTTP_PORT: int = 8765
WS_HOST: str = os.environ.get("IMUHOI_WS_HOST", "127.0.0.1")
WS_PORT: int = 8766
RELAY_TCP_HOST: str = os.environ.get("IMUHOI_RELAY_TCP_HOST", "127.0.0.1")
RELAY_TCP_PORT: int = 17900
XSENS_UDP_HOST: str = os.environ.get("IMUHOI_XSENS_UDP_HOST", "0.0.0.0")
XSENS_UDP_PORT: int = 9763

# Canonical 6-IMU and SMPL-H joint index mappings
XSENS_6IMU_SEGMENT_IDS: Tuple[int, ...] = (1, 21, 17, 7, 14, 10)
XSENS_6IMU_NAMES: Tuple[str, ...] = (
    "Pelvis",
    "LeftLowerLeg",
    "RightLowerLeg",
    "Head",
    "LeftForearm",
    "RightForearm",
)
XSENS_HAND_SEGMENT_IDS: Tuple[int, ...] = (11, 15)  # 11=RightHand, 15=LeftHand
XSENS_17_TRACKER_IDS: Tuple[int, ...] = (
    1,
    5,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    20,
    21,
    22,
)
XSENS_17_TRACKER_NAMES: Tuple[str, ...] = (
    "Pelvis",
    "T8",
    "Head",
    "RightShoulder",
    "RightUpperArm",
    "RightForearm",
    "RightHand",
    "LeftShoulder",
    "LeftUpperArm",
    "LeftForearm",
    "LeftHand",
    "RightUpperLeg",
    "RightLowerLeg",
    "RightFoot",
    "LeftUpperLeg",
    "LeftLowerLeg",
    "LeftFoot",
)
XSENS_17_SPARSE6_MASK: Tuple[bool, ...] = tuple(
    sid in XSENS_6IMU_SEGMENT_IDS for sid in XSENS_17_TRACKER_IDS
)
SMPL24_SENSOR_ROT_INDICES: Tuple[int, ...] = (0, 4, 5, 15, 18, 19)
SMPL24_SENSOR_POS_INDICES: Tuple[int, ...] = (0, 7, 8, 15, 20, 21)
# MVN segments whose origins are the SMPL24_SENSOR_POS_INDICES points (pelvis, ankles, head, wrists).
XSENS_6IMU_POINT_SEGMENT_IDS: Tuple[int, ...] = (1, 22, 18, 7, 15, 11)
# Offset from those points, where the training data takes the body accelerations, to the strapped MXTP23
# sensors. Metres in the calibrated SMPL segment frame (+Y runs up the shin). Mean rigid-body fit over the
# 33 takes of 2026-12-22/23. The shin sensors sit just below the knee, so their own acceleration during
# walking is only about half of the ankle acceleration the model was trained on.
HUMAN_LEVER_ARMS_M: Tuple[Tuple[float, float, float], ...] = (
    (-0.018, 0.076, -0.132),
    (0.055, 0.379, -0.003),
    (-0.035, 0.358, 0.020),
    (-0.083, 0.121, -0.048),
    (-0.077, 0.029, 0.033),
    (0.095, 0.032, 0.031),
)
SMPLH_PALM_INDICES: Tuple[int, ...] = (25, 40)  # 25=left_middle1, 40=right_middle1

# Sampling rates & physical constants
TARGET_FPS: float = 30.0
XSENS_FPS: float = 60.0
TB100_GRAVITY_MPS2: float = 9.794

# Production IMUHOI++ (Unified 5-DS Joint + Route B2-Gate 135D) defaults
DEFAULT_INFER_CONFIG: str = (
    "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/configs/colab/u_noitom_ot_full.yaml"
)
DEFAULT_HP_CKPT: str = (
    "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/unified/noitom/hp/"
    "human_pose_12041850_unified_noitom_hp/best.pt"
)
DEFAULT_VC_CKPT: str = (
    "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/unified/noitom/ot_full/"
    "object_trans_v2_12042032_unified_noitom_ot_full/final_velocity_contact.pt"
)
DEFAULT_OT_CKPT: str = (
    "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/unified/noitom/ot_full/"
    "object_trans_v2_12042032_unified_noitom_ot_full/final_object_trans.pt"
)
_PORTABLE_B2_CKPT: Path = DEMO_ROOT / "checkpoints" / "unified_joint_5ds_b2_leaky.pt"
_LEGACY_B2_CKPT: str = (
    "/mnt/c/Users/Lizhou/.gemini/antigravity/brain/b2e797e5-4012-464a-bf88-8c899b443f6e/"
    "scratch/b2_gate_t1_ckpts/unified_joint_5ds_b2_leaky.pt"
)
DEFAULT_B2_CKPT: str = (
    str(_PORTABLE_B2_CKPT) if _PORTABLE_B2_CKPT.is_file() else _LEGACY_B2_CKPT
)

# Mesh search roots in display priority order
MESH_SEARCH_ROOTS: Tuple[Tuple[str, Path], ...] = (
    ("badminton", REPO_ROOT / "outputs" / "badminton_eval_20261217" / "data"),
    ("uploaded", UPLOADED_MESHES_DIR),
    ("OMOMO", REPO_ROOT / "datasets" / "OMOMO" / "captured_objects"),
    ("BEHAVE", REPO_ROOT / "datasets" / "BEHAVE" / "objects"),
    ("IMHD", REPO_ROOT / "datasets" / "IMHD" / "IMHD Dataset" / "object_templates"),
    ("HODome", REPO_ROOT / "datasets" / "HODome" / "scaned_object"),
)

SUPPORTED_MESH_EXTS = (".obj", ".glb", ".gltf", ".stl")
UPLOADED_MESH_EXTS = (".obj", ".glb", ".gltf", ".stl", ".ply")


def ensure_runtime_dirs() -> None:
    """Create studio runtime directories if they do not yet exist."""
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADED_MESHES_DIR.mkdir(parents=True, exist_ok=True)


def resolve_repo_path(path_value: Union[str, Path]) -> Path:
    """Resolve a repo-relative or absolute path into an absolute Path."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def _clean_mesh_display_name(mesh_path: Path, root: Path, category: str) -> str:
    stem = mesh_path.stem
    try:
        rel = mesh_path.relative_to(root)
    except ValueError:
        return stem
    if len(rel.parts) >= 2:
        parent = rel.parts[0]
        if parent.lower() not in stem.lower():
            return f"{parent} / {stem}"
    if category == "OMOMO":
        stem = re.sub(r"_cleaned_simplified$", "", stem)
    return stem


def discover_object_meshes() -> List[Dict[str, object]]:
    """Scan known dataset, badminton, and uploaded directories for 3D object meshes."""
    discovered: List[Dict[str, object]] = []
    seen_ids = set()

    for category, root in MESH_SEARCH_ROOTS:
        if not root.exists() or not root.is_dir():
            continue
        allowed_exts = UPLOADED_MESH_EXTS if category == "uploaded" else SUPPORTED_MESH_EXTS
        candidates: List[Path] = []
        try:
            for item in root.rglob("*"):
                if item.is_file() and item.suffix.lower() in allowed_exts:
                    candidates.append(item)
        except OSError:
            continue

        candidates.sort(key=lambda p: str(p).lower())
        for mesh_file in candidates:
            try:
                rel_id = mesh_file.relative_to(REPO_ROOT).as_posix()
            except ValueError:
                try:
                    rel_id = mesh_file.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
                except ValueError:
                    rel_id = mesh_file.as_posix()
            if rel_id in seen_ids:
                continue
            seen_ids.add(rel_id)
            try:
                size_bytes = int(mesh_file.stat().st_size)
            except OSError:
                size_bytes = 0
            discovered.append(
                {
                    "id": rel_id,
                    "name": _clean_mesh_display_name(mesh_file, root, category),
                    "category": category,
                    "path": rel_id,
                    "abs_path": str(mesh_file.resolve()),
                    "ext": mesh_file.suffix.lower(),
                    "size_bytes": size_bytes,
                }
            )

    return discovered


def resolve_mesh_file(path_or_id: str) -> Optional[Path]:
    """Safely resolve a mesh path/id within allowed repository mesh roots."""
    if not path_or_id:
        return None
    raw = Path(path_or_id)
    candidate = raw.resolve() if raw.is_absolute() else (REPO_ROOT / raw).resolve()
    if not candidate.is_file():
        return None
    if candidate.suffix.lower() not in UPLOADED_MESH_EXTS:
        return None
    allowed_roots = [root.resolve() for _, root in MESH_SEARCH_ROOTS if root.exists()]
    allowed_roots.append(UPLOADED_MESHES_DIR.resolve())
    for allowed in allowed_roots:
        try:
            candidate.relative_to(allowed)
            return candidate
        except ValueError:
            continue
    return None


def get_wsl_eth0_ip() -> str:
    """Return the current WSL eth0 IPv4 address (or '127.0.0.1' fallback)."""
    for cmd in (
        ["ip", "-4", "-o", "addr", "show", "eth0"],
        ["ip", "-4", "-o", "addr", "show", "scope", "global"],
    ):
        try:
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=1.5)
            text = out.decode("utf-8", errors="replace")
            match = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+)/", text)
            if match:
                ip = match.group(1)
                if not ip.startswith("127."):
                    return ip
        except Exception:
            pass

    sock = None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.5)
        sock.connect(("192.0.2.1", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return str(ip)
    except Exception:
        pass
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    return "127.0.0.1"
