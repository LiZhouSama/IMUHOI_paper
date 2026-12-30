from __future__ import annotations

from collections import deque
import logging
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple, Union

import numpy as np

from ..config import (
    DEFAULT_B2_CKPT,
    DEFAULT_HP_CKPT,
    DEFAULT_INFER_CONFIG,
    DEFAULT_OT_CKPT,
    DEFAULT_VC_CKPT,
    REPO_ROOT,
    SMPLH_NEUTRAL_PATH,
    TARGET_FPS,
)

logger = logging.getLogger("imuhoi.demo.inference")

MIN_GPU_FREE_VRAM_MB = 2048.0
DEFAULT_ONLINE_WINDOW = 60
DEFAULT_ONLINE_LOOKAHEAD = 10
DEFAULT_ONLINE_CHUNK = 16
MAX_QUEUED_JOBS = 16
MAX_COMPLETED_JOBS = 50


def _resolve_repo_path(path_like: Union[str, Path]) -> Path:
    p = Path(path_like)
    if p.is_absolute():
        return p
    return (Path(REPO_ROOT) / p).resolve()


def _ensure_repo_on_syspath() -> None:
    repo_str = str(Path(REPO_ROOT).resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def _install_numpy_pickle_compat() -> None:
    """Allow loading checkpoints or .pt files pickled under NumPy 2.x inside NumPy 1.x."""
    try:
        major = int(str(np.__version__).split(".")[0])
    except Exception:
        major = 1
    if major < 2:
        import numpy.core  # noqa: F401
        import numpy.core.multiarray  # noqa: F401
        import numpy.core.numeric  # noqa: F401
        import numpy.core.umath  # noqa: F401

        for mod_name, mod_obj in list(sys.modules.items()):
            if mod_name == "numpy.core" or mod_name.startswith("numpy.core."):
                alias = "numpy._core" + mod_name[len("numpy.core") :]
                sys.modules.setdefault(alias, mod_obj)


def _torch_load_compat(path: Union[str, Path], map_location: Any) -> Any:
    import torch

    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    _install_numpy_pickle_compat()
    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=map_location)


def _atomic_torch_save(payload: Dict[str, Any], out_path: Path) -> None:
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tmp_infer_", suffix=".part", dir=str(out_path.parent)
    )
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, str(out_path))
    except Exception:
        try:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
        except OSError:
            pass
        raise


def _query_gpus_via_nvidia_smi() -> List[Dict[str, Any]]:
    """Query GPU index, uuid, name, free/total VRAM (MiB) without initializing CUDA."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        gpus: List[Dict[str, Any]] = []
        for raw_line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in raw_line.split(",")]
            if len(parts) < 5:
                continue
            try:
                gpus.append(
                    {
                        "physical_index": int(parts[0]),
                        "index": int(parts[0]),
                        "uuid": parts[1],
                        "name": parts[2],
                        "free_mb": float(parts[3]),
                        "total_mb": float(parts[4]),
                    }
                )
            except ValueError:
                continue
        return gpus
    except Exception:
        return []


def _filter_gpus_by_cuda_visible_devices(
    phys_gpus: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Remap nvidia-smi physical GPUs to logical CUDA indices honoring CUDA_VISIBLE_DEVICES."""
    env_val = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env_val is None:
        return phys_gpus
    stripped = env_val.strip()
    if not stripped:
        return []
    visible: List[Dict[str, Any]] = []
    by_idx = {str(g["physical_index"]): g for g in phys_gpus}
    by_uuid = {str(g.get("uuid", "")): g for g in phys_gpus if g.get("uuid")}
    for token in [t.strip() for t in stripped.split(",") if t.strip()]:
        if token.startswith("-"):
            break
        matched = by_idx.get(token) or by_uuid.get(token)
        if matched is None:
            for u, g in by_uuid.items():
                if u.startswith(token):
                    matched = g
                    break
        if matched is not None:
            remapped = dict(matched)
            remapped["index"] = len(visible)
            visible.append(remapped)
    return visible


def _query_gpus_via_torch_cuda() -> List[Dict[str, Any]]:
    """Rank CUDA-visible logical devices directly via torch.cuda.mem_get_info(i)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        count = int(torch.cuda.device_count())
        if count <= 0:
            return []
        candidates: List[Dict[str, Any]] = []
        for idx in range(count):
            name = str(torch.cuda.get_device_name(idx))
            try:
                free_b, total_b = torch.cuda.mem_get_info(idx)
                free_mb = float(free_b) / (1024.0 * 1024.0)
                total_mb = float(total_b) / (1024.0 * 1024.0)
            except Exception:
                free_mb = 0.0
                total_mb = 0.0
            candidates.append(
                {
                    "index": idx,
                    "name": name,
                    "free_mb": free_mb,
                    "total_mb": total_mb,
                }
            )
        return candidates
    except Exception:
        return []


def select_inference_device(
    min_free_vram_mb: float = MIN_GPU_FREE_VRAM_MB,
    verify_torch_cuda: bool = False,
) -> Dict[str, Any]:
    """Select the CUDA-visible GPU with the most free VRAM, or fall back cleanly to CPU."""
    candidates: List[Dict[str, Any]] = []
    if verify_torch_cuda:
        candidates = _query_gpus_via_torch_cuda()
        if not candidates:
            # Fallback to CUDA_VISIBLE_DEVICES-remapped nvidia-smi only if torch reports GPUs
            try:
                import torch

                if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                    remapped = _filter_gpus_by_cuda_visible_devices(
                        _query_gpus_via_nvidia_smi()
                    )
                    candidates = [
                        g
                        for g in remapped
                        if 0 <= int(g["index"]) < int(torch.cuda.device_count())
                    ]
            except Exception:
                candidates = []
    else:
        candidates = _filter_gpus_by_cuda_visible_devices(_query_gpus_via_nvidia_smi())

    best_gpu: Optional[Dict[str, Any]] = (
        max(candidates, key=lambda g: float(g["free_mb"])) if candidates else None
    )

    if best_gpu is not None and float(best_gpu["free_mb"]) >= float(min_free_vram_mb):
        return {
            "device": f"cuda:{int(best_gpu['index'])}",
            "gpu_index": int(best_gpu["index"]),
            "gpu_name": str(best_gpu["name"]),
            "free_vram_mb": round(float(best_gpu["free_mb"]), 1),
            "free_vram_gb": round(float(best_gpu["free_mb"]) / 1024.0, 2),
            "total_vram_mb": round(float(best_gpu["total_mb"]), 1),
            "fallback_reason": None,
        }

    reason = "CUDA GPU unavailable"
    gpu_name = "CPU"
    free_mb = 0.0
    total_mb = 0.0
    if best_gpu is not None:
        gpu_name = f"{best_gpu['name']} (CPU fallback)"
        free_mb = float(best_gpu["free_mb"])
        total_mb = float(best_gpu["total_mb"])
        if free_mb < float(min_free_vram_mb):
            reason = (
                f"Free VRAM {free_mb:.0f} MiB < {min_free_vram_mb:.0f} MiB; "
                "using CPU fallback"
            )
        else:
            reason = "PyTorch CUDA unavailable; using CPU fallback"

    return {
        "device": "cpu",
        "gpu_index": None,
        "gpu_name": gpu_name,
        "free_vram_mb": round(free_mb, 1),
        "free_vram_gb": round(free_mb / 1024.0, 2),
        "total_vram_mb": round(total_mb, 1),
        "fallback_reason": reason,
    }


def _strip_net_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {
        (k[4:] if k.startswith("net.") else k): v for k, v in state_dict.items()
    }


def _extract_state_dict(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Checkpoint does not contain a state dictionary.")
    for key in (
        "ema_state_dict",
        "module_state_dict",
        "object_trans_state_dict",
        "model_state_dict",
        "state_dict",
    ):
        val = raw.get(key)
        if isinstance(val, dict):
            return val
    return raw


def _rotmats_to_quats_xyzw(rotmats: np.ndarray) -> np.ndarray:
    """Convert [..., 3, 3] rotation matrices to Three.js [..., 4] xyzw float32 quaternions."""
    from scipy.spatial.transform import Rotation

    arr = np.asarray(rotmats, dtype=np.float64)
    lead_shape = arr.shape[:-2]
    flat = arr.reshape(-1, 3, 3)
    # Re-orthonormalize via SVD on any matrices that drifted slightly
    u, _, vt = np.linalg.svd(flat)
    r_clean = np.matmul(u, vt)
    det = np.linalg.det(r_clean)
    neg = det < 0.0
    if np.any(neg):
        u[neg, :, -1] *= -1.0
        r_clean = np.matmul(u, vt)
    quats = Rotation.from_matrix(r_clean).as_quat()  # xyzw
    norms = np.linalg.norm(quats, axis=-1, keepdims=True)
    quats = quats / np.maximum(norms, 1e-12)
    # Canonicalize hemisphere w >= 0 for smooth interpolation
    flip = quats[:, 3] < 0.0
    quats[flip] = -quats[flip]
    return quats.reshape(lead_shape + (4,)).astype(np.float32)


def load_unified_b2_model(
    device: Any,
    infer_config: Union[str, Path] = DEFAULT_INFER_CONFIG,
    hp_ckpt: Union[str, Path] = DEFAULT_HP_CKPT,
    vc_ckpt: Union[str, Path] = DEFAULT_VC_CKPT,
    ot_ckpt: Union[str, Path] = DEFAULT_OT_CKPT,
    b2_ckpt: Union[str, Path] = DEFAULT_B2_CKPT,
    smplh_path: Union[str, Path] = SMPLH_NEUTRAL_PATH,
) -> Tuple[Any, Any]:
    """Load Unified 5-DS Joint IMU-HOI++ + Route B2-Gate 135D (tau=5s) faithfully."""
    os.environ.pop("IMUHOI_NOISE_MODEL", None)
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    _ensure_repo_on_syspath()
    _install_numpy_pickle_compat()

    import torch
    from configs import load_config
    from model.rnn.imuhoi_model import load_model

    dev = torch.device(device)
    cfg_p = _resolve_repo_path(infer_config)
    hp_p = _resolve_repo_path(hp_ckpt)
    vc_p = _resolve_repo_path(vc_ckpt)
    ot_p = _resolve_repo_path(ot_ckpt)
    b2_p = _resolve_repo_path(b2_ckpt)
    smplh_p = _resolve_repo_path(smplh_path)

    for label, path in (
        ("config", cfg_p),
        ("human_pose", hp_p),
        ("velocity_contact", vc_p),
        ("object_trans", ot_p),
        ("b2_gate", b2_p),
        ("smplh_neutral", smplh_p),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required {label} file missing: {path}")

    cfg = load_config(str(cfg_p))
    cfg.device = str(dev)
    cfg.gpus = [dev.index if dev.index is not None else 0] if dev.type == "cuda" else []
    cfg.body_model_path = str(smplh_p)
    if isinstance(cfg.get("body_model_paths"), dict):
        cfg.body_model_paths["smplh"] = str(smplh_p)
    cfg.enable_ot_refine = True
    cfg.refine_coord_frame = "b2_gate"
    cfg.refine_leaky_tau_sec = 5.0

    # Do NOT pass object_trans to load_model so _align_config_refine_coord_frame
    # does not downgrade refine_coord_frame from 'b2_gate' back to 'world'.
    model = load_model(
        cfg,
        dev,
        no_trans=False,
        module_paths={
            "human_pose": str(hp_p),
            "velocity_contact": str(vc_p),
        },
        object_trans_arch="v2",
        velocity_contact_arch="v5",
    )

    ot_mod = model.object_trans_module
    raw_ot = _torch_load_compat(ot_p, map_location=dev)
    ot_sd = _extract_state_dict(raw_ot)
    ot_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ot_sd.items()}

    b2_ck = _torch_load_compat(b2_p, map_location=dev)
    pos_sd = _strip_net_prefix(b2_ck["pos_head"])
    vel_raw = b2_ck["vel_head"] if "vel_head" in b2_ck else b2_ck["vel_heads"]["b2_full135"]
    vel_sd = _strip_net_prefix(vel_raw)
    gamma = float(b2_ck["gamma"])

    ot_sd_merged = {
        k: v
        for k, v in ot_sd.items()
        if not k.startswith("refine_head.")
        and k not in ("_refine_coord_frame_code", "_refine_leaky_gamma")
    }
    for k, v in pos_sd.items():
        ot_sd_merged[f"refine_pos_head.{k}"] = v
    for k, v in vel_sd.items():
        ot_sd_merged[f"refine_vel_head.{k}"] = v
    ot_sd_merged["_refine_coord_frame_code"] = torch.tensor(
        3, dtype=torch.int64, device=dev
    )
    ot_sd_merged["_refine_leaky_gamma"] = torch.tensor(
        gamma, dtype=torch.float32, device=dev
    )
    ot_mod.load_state_dict(ot_sd_merged, strict=True)
    ot_mod.refine_leaky_gamma = gamma
    if hasattr(ot_mod, "_b2_toeplitz_cache"):
        ot_mod._b2_toeplitz_cache.clear()

    if int(ot_mod._ot_ablation_code.item()) != 210:
        raise RuntimeError(
            f"Expected OT ablation code 210, got {int(ot_mod._ot_ablation_code.item())}"
        )
    if getattr(ot_mod, "refine_coord_frame", None) != "b2_gate":
        raise RuntimeError(
            f"Expected refine_coord_frame='b2_gate', got {getattr(ot_mod, 'refine_coord_frame', None)!r}"
        )
    if int(ot_mod._refine_coord_frame_code.item()) != 3:
        raise RuntimeError(
            f"Expected _refine_coord_frame_code=3, got {int(ot_mod._refine_coord_frame_code.item())}"
        )

    if dev.type == "cuda":
        # Prevent PyTorch OpenMP from spawning 6-12 CPU threads that thrash the GIL
        # and starve SensorHub/WebSocket threads on laptops during real-time capture.
        try:
            if torch.get_num_threads() > 2:
                torch.set_num_threads(2)
        except Exception:
            pass

    model.eval()
    return model, cfg


def build_inference_data_dict(
    seq: Dict[str, Any],
    device: Any,
) -> Tuple[Dict[str, Any], bool]:
    """Build strict 7-IMU + t=0 initial state input dictionary (zero GT for t > 0)."""
    _ensure_repo_on_syspath()
    import torch
    from pytorch3d.transforms import matrix_to_rotation_6d

    from configs import (
        FRAME_RATE,
        _REDUCED_INDICES,
        _REDUCED_POSE_NAMES,
        _SENSOR_POS_INDICES,
        _VEL_SELECTION_INDICES,
    )
    from dataset.dataset_IMUHOI import _compute_joint_velocity_root
    from utils.utils import _central_diff

    dev = torch.device(device)

    if "human_imu" not in seq or seq["human_imu"] is None:
        raise ValueError("Exported .pt is missing required 'human_imu' tensor.")

    human_imu = torch.as_tensor(seq["human_imu"], dtype=torch.float32)
    if human_imu.dim() == 4 and human_imu.shape[0] == 1:
        human_imu = human_imu[0]
    if human_imu.dim() != 3 or human_imu.shape[1:] != (6, 9):
        raise ValueError(
            f"Unexpected human_imu shape {tuple(human_imu.shape)}; expected [T, 6, 9]."
        )
    T = int(human_imu.shape[0])
    if T <= 0:
        raise ValueError("Cannot run inference on an empty sequence (T == 0).")

    raw_has_obj = seq.get("has_object")
    if isinstance(raw_has_obj, torch.Tensor):
        has_object = bool(raw_has_obj.reshape(-1)[0].item())
    elif raw_has_obj is None:
        has_object = seq.get("obj_imu") is not None
    else:
        has_object = bool(raw_has_obj)

    raw_obj_imu = seq.get("obj_imu")
    if raw_obj_imu is not None:
        obj_imu = torch.as_tensor(raw_obj_imu, dtype=torch.float32)
        if obj_imu.dim() == 3 and obj_imu.shape[0] == 1:
            obj_imu = obj_imu[0]
        if obj_imu.dim() != 2 or obj_imu.shape[1] != 9:
            raise ValueError(
                f"Unexpected obj_imu shape {tuple(obj_imu.shape)}; expected [T, 9]."
            )
        if obj_imu.shape[0] != T:
            min_t = min(T, int(obj_imu.shape[0]))
            human_imu = human_imu[:min_t]
            obj_imu = obj_imu[:min_t]
            T = min_t
    else:
        has_object = False
        obj_imu = torch.zeros((T, 9), dtype=torch.float32)
        # Identity 6D orientation in [3:9] so rotation_6d_to_matrix is well-defined
        obj_imu[:, 3] = 1.0
        obj_imu[:, 7] = 1.0

    # --- t=0 root translation ---
    if seq.get("trans_init") is not None:
        trans_init = torch.as_tensor(seq["trans_init"], dtype=torch.float32).reshape(1, 3)
    elif seq.get("trans") is not None:
        trans_all = torch.as_tensor(seq["trans"], dtype=torch.float32)
        trans_init = trans_all[0:1].reshape(1, 3)
    else:
        trans_init = torch.zeros((1, 3), dtype=torch.float32)

    # --- t=0 object translation ---
    obj_trans_seq: Optional[torch.Tensor] = None
    for key in ("obj_trans", "obj_trans_gt_palm", "obj_trans_gt_butt"):
        if seq.get(key) is not None:
            cand = torch.as_tensor(seq[key], dtype=torch.float32)
            if cand.dim() == 2 and cand.shape[-1] == 3 and cand.shape[0] >= 1:
                obj_trans_seq = cand
                break

    if seq.get("obj_trans_init") is not None:
        obj_trans_init = torch.as_tensor(
            seq["obj_trans_init"], dtype=torch.float32
        ).reshape(1, 3)
    elif obj_trans_seq is not None:
        obj_trans_init = obj_trans_seq[0:1].reshape(1, 3)
    else:
        obj_trans_init = torch.zeros((1, 3), dtype=torch.float32)

    # --- t=0 pose (p_init) & velocities (v_init, hand_vel_glb_init) ---
    pos_22: Optional[torch.Tensor] = None
    rot_22: Optional[torch.Tensor] = None
    if seq.get("position_global_full_gt_world") is not None:
        pos_raw = torch.as_tensor(
            seq["position_global_full_gt_world"], dtype=torch.float32
        )
        if pos_raw.dim() == 3 and pos_raw.shape[1] >= 22:
            pos_22 = pos_raw[:, :22, :]
    if seq.get("rotation_global") is not None:
        rot_raw = torch.as_tensor(seq["rotation_global"], dtype=torch.float32)
        if rot_raw.dim() == 4 and rot_raw.shape[1] >= 22:
            rot_22 = rot_raw[:, :22, :, :]

    if seq.get("p_init") is not None:
        p_init = torch.as_tensor(seq["p_init"], dtype=torch.float32).reshape(
            1, len(_REDUCED_POSE_NAMES), 6
        )
    elif rot_22 is not None:
        rot_0 = rot_22[0:1]
        ori_glb_reduced_0 = rot_0[:, _REDUCED_INDICES]
        ori_root_reduced_0 = rot_0[:, :1].transpose(-1, -2).matmul(ori_glb_reduced_0)
        p_init = matrix_to_rotation_6d(
            ori_root_reduced_0.reshape(-1, 3, 3)
        ).reshape(1, len(_REDUCED_POSE_NAMES), 6)
    else:
        ident_6d = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
        p_init = ident_6d.view(1, 1, 6).repeat(1, len(_REDUCED_POSE_NAMES), 1)

    if seq.get("v_init") is not None and seq.get("hand_vel_glb_init") is not None:
        v_init = torch.as_tensor(seq["v_init"], dtype=torch.float32).reshape(1, 6, 3)
        hand_vel_glb_init = torch.as_tensor(
            seq["hand_vel_glb_init"], dtype=torch.float32
        ).reshape(1, 2, 3)
    elif T >= 2 and pos_22 is not None and rot_22 is not None:
        vel_root_0 = _compute_joint_velocity_root(
            rot_22[:2], pos_22[:2], FRAME_RATE
        )[0]
        vel_sel = (
            _VEL_SELECTION_INDICES.tolist()
            if isinstance(_VEL_SELECTION_INDICES, torch.Tensor)
            else list(_VEL_SELECTION_INDICES)
        )
        v_init = vel_root_0[vel_sel].unsqueeze(0)
        sensor_vel_glb_0 = _central_diff(
            pos_22[:2, _SENSOR_POS_INDICES, :], 1.0 / FRAME_RATE
        )[0]
        hand_vel_glb_init = sensor_vel_glb_0[-2:].unsqueeze(0)
    else:
        v_init = torch.zeros((1, 6, 3), dtype=torch.float32)
        hand_vel_glb_init = torch.zeros((1, 2, 3), dtype=torch.float32)

    # --- t=0 object velocity ---
    if seq.get("obj_vel_init") is not None:
        obj_vel_init = torch.as_tensor(
            seq["obj_vel_init"], dtype=torch.float32
        ).reshape(1, 3)
    elif has_object and obj_trans_seq is not None and obj_trans_seq.shape[0] >= 2:
        obj_vel_init = _central_diff(
            obj_trans_seq[:2], 1.0 / FRAME_RATE
        )[0].unsqueeze(0)
    else:
        obj_vel_init = torch.zeros((1, 3), dtype=torch.float32)

    # --- t=0 contact state [lhand, rhand, obj_move] ---
    if seq.get("contact_init") is not None:
        c_raw = torch.as_tensor(seq["contact_init"], dtype=torch.float32).reshape(-1)
        if c_raw.numel() >= 3:
            contact_init = c_raw[:3].reshape(1, 3)
        else:
            padded_c = torch.zeros(3, dtype=torch.float32)
            padded_c[: c_raw.numel()] = c_raw
            contact_init = padded_c.reshape(1, 3)
    else:
        def _first_flag(keys: Tuple[str, ...]) -> float:
            for k in keys:
                val = seq.get(k)
                if val is not None:
                    t_val = torch.as_tensor(val).reshape(-1)
                    if t_val.numel() > 0:
                        return float(bool(t_val[0].item()))
            return 0.0

        c_l = _first_flag(("lhand_contact",))
        c_r = _first_flag(("rhand_contact",))
        c_m = _first_flag(("obj_contact", "obj_move_gt"))
        contact_init = torch.tensor([[c_l, c_r, c_m]], dtype=torch.float32)

    body_model_type = str(seq.get("body_model_type", "smplh") or "smplh")

    data_dict: Dict[str, Any] = {
        "human_imu": human_imu.unsqueeze(0).to(dev),
        "obj_imu": obj_imu.unsqueeze(0).to(dev),
        "v_init": v_init.to(dev),
        "p_init": p_init.to(dev),
        "trans_init": trans_init.to(dev),
        "obj_trans_init": obj_trans_init.to(dev),
        "obj_vel_init": obj_vel_init.to(dev),
        "hand_vel_glb_init": hand_vel_glb_init.to(dev),
        "contact_init": contact_init.to(dev),
        "has_object": torch.tensor([has_object], dtype=torch.bool, device=dev),
        "body_model_type": body_model_type,
    }
    return data_dict, has_object


def _pad_tail_for_lookahead(
    data_dict: Dict[str, Any],
    lookahead: int,
) -> Dict[str, Any]:
    """Repeat-pad final frame by `lookahead` frames so online inference outputs all T frames.

    Because online window for t < T - lookahead never reads frames >= T, outputs on
    [0, T - lookahead) remain strictly causal and bit-for-bit identical to unpadded runs.
    """
    import torch

    if lookahead <= 0:
        return data_dict
    padded = dict(data_dict)
    h = data_dict["human_imu"]  # [1, T, 6, 9]
    o = data_dict["obj_imu"]    # [1, T, 9]
    h_tail = h[:, -1:, :, :].repeat(1, lookahead, 1, 1)
    o_tail = o[:, -1:, :].repeat(1, lookahead, 1)
    padded["human_imu"] = torch.cat([h, h_tail], dim=1)
    padded["obj_imu"] = torch.cat([o, o_tail], dim=1)
    return padded


def run_imuhoi_inference_on_pt(
    model: Any,
    pt_path: Union[str, Path],
    out_path: Union[str, Path],
    device: Any,
    online_window: int = DEFAULT_ONLINE_WINDOW,
    online_lookahead: int = DEFAULT_ONLINE_LOOKAHEAD,
    online_chunk: int = DEFAULT_ONLINE_CHUNK,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Run strict 7-IMU + t=0 IMU-HOI++ inference on an exported .pt and save overlay .pt."""
    _ensure_repo_on_syspath()
    import torch
    from pytorch3d.transforms import rotation_6d_to_matrix

    from configs import FRAME_RATE, _REDUCED_POSE_NAMES, _SENSOR_ROT_INDICES
    from eval_IMUHOI import _build_published_object_trans
    from utils.rotation_conversions import (
        matrix_to_axis_angle as canonical_matrix_to_axis_angle,
    )

    pt_p = Path(pt_path)
    out_p = Path(out_path)
    if not pt_p.is_file():
        raise FileNotFoundError(f"Input exported .pt not found: {pt_p}")

    if progress_callback is not None:
        progress_callback(0.15, f"Loading sequence {pt_p.name}...")

    seq = _torch_load_compat(pt_p, map_location="cpu")
    if not isinstance(seq, dict):
        raise ValueError(f"Expected dict inside {pt_p}, got {type(seq).__name__}")

    if seq.get("inference_ready", True) is False:
        seq_warns = seq.get("warnings")
        reason = (
            seq.get("inference_warning")
            or seq.get("inference_ready_reason")
            or seq.get("crop_warning")
            or (str(seq_warns[-1]) if isinstance(seq_warns, list) and seq_warns else None)
            or "Sequence is marked inference_ready=False (initial object state is not verified for 7-IMU inference)."
        )
        raise ValueError(f"Inference blocked: {reason}")

    data_dict, has_object = build_inference_data_dict(seq, device=device)
    T_raw = int(data_dict["human_imu"].shape[1])
    padded_data = _pad_tail_for_lookahead(data_dict, online_lookahead)

    def _on_online_progress(done_frames: int, total_frames: int) -> None:
        if progress_callback is not None and total_frames > 0:
            frac = min(1.0, max(0.0, float(done_frames) / float(total_frames)))
            progress_callback(
                0.20 + 0.70 * frac,
                f"Running IMU-HOI++ online inference ({done_frames}/{total_frames} frames)...",
            )

    if progress_callback is not None:
        progress_callback(
            0.20, f"Running IMU-HOI++ online inference on {T_raw} frames..."
        )

    t0 = time.monotonic()
    with torch.inference_mode():
        outputs = model.inference(
            padded_data,
            gt_targets=None,
            use_object_data=has_object,
            compute_fk=False,
            refine_human=has_object,
            inference_mode="online",
            online_window=int(online_window),
            online_lookahead=int(online_lookahead),
            online_chunk=int(online_chunk),
            online_progress_callback=_on_online_progress,
        )
    elapsed_s = time.monotonic() - t0

    if progress_callback is not None:
        progress_callback(0.92, "Converting predictions to SMPL-H 52-joint playback bundle...")

    p_pred = outputs["p_pred"][0]
    T_pub = min(T_raw, int(p_pred.shape[0]))
    p_pred = p_pred[:T_pub]
    root_trans = outputs["root_trans_pred"][0, :T_pub]

    # Reconstruct full 24-joint local rotations from refined p_pred + FK sensor orientations
    hm = model.human_pose_module
    with torch.inference_mode():
        ori_6d = hm.fk_orientation_6d(padded_data["human_imu"])[0, :T_pub]
        ori_mat = rotation_6d_to_matrix(ori_6d.reshape(-1, 6)).reshape(T_pub, 6, 3, 3)
        full_glb = hm._reduced_glb_6d_to_full_glb_mat(
            p_pred.reshape(T_pub, len(_REDUCED_POSE_NAMES), 6),
            ori_mat[:, : len(_SENSOR_ROT_INDICES)],
        )
        local_rot = hm._global2local(full_glb, hm._chain_parents())  # [T_pub, 24, 3, 3]
        pose_aa = (
            canonical_matrix_to_axis_angle(local_rot.reshape(-1, 3, 3).double())
            .float()
            .reshape(T_pub, 24, 3)
        )

    # Map body 22 joints into SMPL-H 52-joint local_quats_xyzw (fingers = identity [0,0,0,1])
    body22_quats = _rotmats_to_quats_xyzw(
        local_rot[:, :22].detach().cpu().numpy()
    )  # [T_pub, 22, 4]
    local_quats_52 = np.zeros((T_pub, 52, 4), dtype=np.float32)
    local_quats_52[:, :, 3] = 1.0
    local_quats_52[:, :22, :] = body22_quats

    def _opt_tensor(key: str) -> Optional[torch.Tensor]:
        val = outputs.get(key)
        if isinstance(val, torch.Tensor) and val.dim() >= 2:
            return val[0, :T_pub]
        return None

    pred_obj_trans_cpu: Optional[torch.Tensor] = None
    raw_obj_cpu: Optional[torch.Tensor] = None
    obj_rot_cpu: Optional[torch.Tensor] = None
    obj_rot_xyzw_cpu: Optional[torch.Tensor] = None
    pred_contact_cpu: Optional[torch.Tensor] = None

    c_prob = _opt_tensor("pred_hand_contact_prob")
    if c_prob is not None:
        pred_contact_cpu = c_prob.detach().cpu().float()
    else:
        pred_contact_cpu = torch.zeros((T_pub, 3), dtype=torch.float32)

    if has_object and "pred_obj_trans" in outputs and outputs["pred_obj_trans"] is not None:
        raw_obj = outputs["pred_obj_trans"][0, :T_pub]
        s1_palms = _opt_tensor("stage1_pred_palm_glb_pos")
        pred_palms = _opt_tensor("pred_palm_glb_pos")
        if s1_palms is not None and pred_palms is not None:
            pub_obj = _build_published_object_trans(
                raw_obj,
                s1_palms,
                pred_palms,
                _opt_tensor("pred_lhand_obj_trans"),
                _opt_tensor("pred_rhand_obj_trans"),
                _opt_tensor("pred_imu_obj_trans"),
                _opt_tensor("pred_static_obj_trans"),
                _opt_tensor("gating_weights"),
            )
        else:
            pub_obj = raw_obj

        obj_imu_pub = padded_data["obj_imu"][0, :T_pub]
        obj_rot = rotation_6d_to_matrix(obj_imu_pub[:, 3:9].reshape(-1, 6)).reshape(
            T_pub, 3, 3
        )
        pred_obj_trans_cpu = pub_obj.detach().cpu().float()
        raw_obj_cpu = raw_obj.detach().cpu().float()
        obj_rot_cpu = obj_rot.detach().cpu().float()
        obj_rot_xyzw_cpu = torch.from_numpy(
            _rotmats_to_quats_xyzw(obj_rot_cpu.numpy())
        )

    pred_joints24 = _opt_tensor("pred_joints_global")
    pred_palms_t = _opt_tensor("pred_palm_glb_pos")
    gating_t = _opt_tensor("gating_weights")
    obj_vel_t = _opt_tensor("pred_obj_vel")

    root_trans_cpu = root_trans.detach().cpu().float()
    pose_aa_cpu = pose_aa.detach().cpu().float()

    payload: Dict[str, Any] = {
        "source_pt": pt_p.name,
        "model_name": "IMU-HOI++ Unified 5-DS Joint + Route B2-Gate 135D",
        "inference_mode": "online",
        "online_window": int(online_window),
        "online_lookahead": int(online_lookahead),
        "T_input": int(T_raw),
        "T_strict_online": int(max(T_raw - int(online_lookahead), 0)),
        "num_frames": int(T_pub),
        "fps": float(FRAME_RATE if FRAME_RATE else TARGET_FPS),
        "elapsed_s": round(float(elapsed_s), 3),
        "device": str(device),
        "has_object": bool(has_object),
        # Primary keys consumed by load_playback_bundle:
        "local_quats_xyzw": torch.from_numpy(local_quats_52),  # [T, 52, 4] f32
        "root_trans": root_trans_cpu,                          # [T, 3] f32
        "pred_obj_trans": pred_obj_trans_cpu,                  # [T, 3] f32 or None
        "pred_contact": pred_contact_cpu,                      # [T, 3] f32
        # Canonical / diagnostic keys:
        "pred_pose_24": pose_aa_cpu,                           # [T, 24, 3] f32
        "pred_trans": root_trans_cpu,                          # [T, 3] f32
        "pred_root_orient": pose_aa_cpu[:, 0, :],              # [T, 3] f32
        "pred_pose_body": pose_aa_cpu[:, 1:22, :].reshape(T_pub, 63),
        "pred_joints_24": pred_joints24.detach().cpu().float() if pred_joints24 is not None else None,
        "pred_palms": pred_palms_t.detach().cpu().float() if pred_palms_t is not None else None,
        "pred_obj_trans_raw": raw_obj_cpu,
        "pred_obj_rot": obj_rot_cpu,
        "pred_obj_rot_xyzw": obj_rot_xyzw_cpu,
        "pred_gating_weights": gating_t.detach().cpu().float() if gating_t is not None else None,
        "pred_obj_vel": obj_vel_t.detach().cpu().float() if obj_vel_t is not None else None,
    }

    _atomic_torch_save(payload, out_p)

    if progress_callback is not None:
        progress_callback(1.0, f"Inference complete ({T_pub} frames in {elapsed_s:.2f}s)")

    return {
        "infer_file": out_p.name,
        "infer_path": str(out_p),
        "num_frames": int(T_pub),
        "elapsed_s": round(float(elapsed_s), 3),
        "device": str(device),
        "has_object": bool(has_object),
    }


class InferenceManager:
    """Lazy-loading thread-safe background runner for IMU-HOI++ offline take inference."""

    def __init__(
        self,
        infer_config: Union[str, Path] = DEFAULT_INFER_CONFIG,
        hp_ckpt: Union[str, Path] = DEFAULT_HP_CKPT,
        vc_ckpt: Union[str, Path] = DEFAULT_VC_CKPT,
        ot_ckpt: Union[str, Path] = DEFAULT_OT_CKPT,
        b2_ckpt: Union[str, Path] = DEFAULT_B2_CKPT,
        smplh_path: Union[str, Path] = SMPLH_NEUTRAL_PATH,
        min_free_vram_mb: float = MIN_GPU_FREE_VRAM_MB,
    ) -> None:
        self._infer_config = _resolve_repo_path(infer_config)
        self._hp_ckpt = _resolve_repo_path(hp_ckpt)
        self._vc_ckpt = _resolve_repo_path(vc_ckpt)
        self._ot_ckpt = _resolve_repo_path(ot_ckpt)
        self._b2_ckpt = _resolve_repo_path(b2_ckpt)
        self._smplh_path = _resolve_repo_path(smplh_path)
        self._min_free_vram_mb = float(min_free_vram_mb)

        self._jobs_lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._job_queue: "queue.Queue[Tuple[str, Path, Path]]" = queue.Queue(
            maxsize=MAX_QUEUED_JOBS
        )
        self._worker_lock = threading.Lock()
        self._worker_thread: Optional[threading.Thread] = None

        self._model_lock = threading.Lock()
        self._model: Optional[Any] = None
        self._cfg: Optional[Any] = None
        self._device_str: Optional[str] = None
        self._dev_info_cache: Optional[Dict[str, Any]] = None
        self._dev_info_cache_ts: float = 0.0

    def is_available(self) -> Dict[str, Any]:
        """Check config/checkpoint availability and GPU free VRAM without loading weights."""
        required = {
            "config": self._infer_config,
            "hp_ckpt": self._hp_ckpt,
            "vc_ckpt": self._vc_ckpt,
            "ot_ckpt": self._ot_ckpt,
            "b2_ckpt": self._b2_ckpt,
            "smplh_neutral": self._smplh_path,
        }
        missing = [
            f"{name}: {path}" for name, path in required.items() if not path.is_file()
        ]
        now_mono = time.monotonic()
        if (
            self._dev_info_cache is not None
            and (now_mono - self._dev_info_cache_ts) < 10.0
        ):
            dev_info = self._dev_info_cache
        else:
            dev_info = select_inference_device(
                min_free_vram_mb=self._min_free_vram_mb,
                verify_torch_cuda=False,
            )
            self._dev_info_cache = dev_info
            self._dev_info_cache_ts = now_mono
        available = len(missing) == 0
        reason: Optional[str] = None
        if not available:
            reason = f"Missing model artifacts ({len(missing)}): {missing[0]}"
        elif dev_info.get("fallback_reason"):
            reason = str(dev_info["fallback_reason"])

        return {
            "available": available,
            "model_loaded": self._model is not None,
            "device": self._device_str or dev_info["device"],
            "gpu_name": dev_info["gpu_name"],
            "free_vram_mb": dev_info["free_vram_mb"],
            "free_vram_gb": dev_info["free_vram_gb"],
            "total_vram_mb": dev_info["total_vram_mb"],
            "missing_files": missing,
            "reason": reason,
        }

    def _ensure_model_loaded(
        self,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[Any, str]:
        if self._model is not None and self._device_str is not None:
            return self._model, self._device_str

        dev_info = select_inference_device(
            min_free_vram_mb=self._min_free_vram_mb,
            verify_torch_cuda=True,
        )
        dev_str = str(dev_info["device"])
        if progress_cb is not None:
            progress_cb(
                0.08,
                f"Loading IMU-HOI++ Unified 5-DS + B2-Gate on {dev_str} ({dev_info['gpu_name']})...",
            )
        logger.info(
            "Lazy-loading IMU-HOI++ Unified B2-Gate model on %s (%s, free %.1f MiB)",
            dev_str,
            dev_info["gpu_name"],
            dev_info["free_vram_mb"],
        )
        model, cfg = load_unified_b2_model(
            device=dev_str,
            infer_config=self._infer_config,
            hp_ckpt=self._hp_ckpt,
            vc_ckpt=self._vc_ckpt,
            ot_ckpt=self._ot_ckpt,
            b2_ckpt=self._b2_ckpt,
            smplh_path=self._smplh_path,
        )
        self._model = model
        self._cfg = cfg
        self._device_str = dev_str
        return model, dev_str

    def _resolve_pt_path(self, take_dir: Union[str, Path], pt_file: str) -> Path:
        raw_name = str(pt_file or "").strip()
        if (
            not raw_name
            or raw_name.startswith(".")
            or "/" in raw_name
            or "\\" in raw_name
            or ".." in raw_name
        ):
            raise ValueError(f"Invalid export .pt filename: {pt_file!r}")
        exports_dir = (Path(take_dir) / "exports").resolve()
        cand = (exports_dir / raw_name).resolve()
        try:
            cand.relative_to(exports_dir)
        except ValueError as exc:
            raise ValueError(
                f"Export .pt path escapes take exports directory: {pt_file!r}"
            ) from exc
        if cand.suffix.lower() != ".pt":
            raise ValueError(f"Expected a .pt file, got: {raw_name!r}")
        if not cand.is_file():
            raise FileNotFoundError(
                f"Exported .pt '{raw_name}' not found in '{exports_dir}'"
            )
        return cand

    def _evict_completed_jobs_locked(self) -> None:
        completed = [
            (float(j.get("updated_at", j.get("created_at", 0.0))), jid)
            for jid, j in self._jobs.items()
            if j.get("status") in ("done", "error")
        ]
        if len(completed) <= MAX_COMPLETED_JOBS:
            return
        completed.sort(key=lambda item: item[0])
        for _, jid in completed[: len(completed) - MAX_COMPLETED_JOBS]:
            self._jobs.pop(jid, None)

    def _update_job(self, job_id: str, **fields: Any) -> None:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.update(fields)
            job["updated_at"] = time.time()
            if job.get("status") in ("done", "error"):
                self._evict_completed_jobs_locked()

    def _ensure_worker_started(self) -> None:
        with self._worker_lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="imuhoi-infer-worker",
                daemon=True,
            )
            self._worker_thread.start()

    def _worker_loop(self) -> None:
        while True:
            job_id, pt_path, out_path = self._job_queue.get()
            try:
                self._run_job_thread(job_id, pt_path, out_path)
            finally:
                self._job_queue.task_done()

    def start_job(self, take_dir: str, pt_file: str) -> Dict[str, Any]:
        """Enqueue an IMU-HOI++ inference job on `<take_dir>/exports/<pt_file>`."""
        take_p = Path(take_dir)
        pt_p = self._resolve_pt_path(take_p, pt_file)
        if pt_p.stem.endswith("_infer"):
            raise ValueError(
                f"'{pt_p.name}' is already an inference output file; select a sequence .pt instead."
            )

        # Fast-reject sequences explicitly marked inference_ready=False before queuing GPU work
        seq_peek = _torch_load_compat(pt_p, map_location="cpu")
        if isinstance(seq_peek, dict) and seq_peek.get("inference_ready", True) is False:
            seq_warns = seq_peek.get("warnings")
            reason = (
                seq_peek.get("inference_warning")
                or seq_peek.get("inference_ready_reason")
                or seq_peek.get("crop_warning")
                or (str(seq_warns[-1]) if isinstance(seq_warns, list) and seq_warns else None)
                or "Sequence is marked inference_ready=False (initial object anchor is unverified)."
            )
            raise ValueError(f"Inference blocked: {reason}")

        out_path = take_p / "exports" / f"{pt_p.stem}_infer.pt"
        job_id = f"inf_{uuid.uuid4().hex[:12]}"
        now = time.time()
        job_record: Dict[str, Any] = {
            "job_id": job_id,
            "take_id": take_p.name,
            "pt_file": pt_p.name,
            "status": "queued",
            "progress": 0.0,
            "message": "Queued for IMU-HOI++ inference...",
            "infer_file": None,
            "infer_path": None,
            "elapsed_s": None,
            "device": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        self._ensure_worker_started()
        with self._jobs_lock:
            self._jobs[job_id] = job_record
            self._evict_completed_jobs_locked()
        try:
            self._job_queue.put_nowait((job_id, pt_p, out_path))
        except queue.Full:
            with self._jobs_lock:
                self._jobs.pop(job_id, None)
            raise RuntimeError(
                f"Inference queue is full ({MAX_QUEUED_JOBS} pending jobs); please wait."
            )
        return dict(job_record)

    def _run_job_thread(self, job_id: str, pt_path: Path, out_path: Path) -> None:
        try:
            with self._model_lock:
                self._update_job(
                    job_id,
                    status="loading",
                    progress=0.05,
                    message="Preparing IMU-HOI++ model...",
                )
                model, dev_str = self._ensure_model_loaded(
                    progress_cb=lambda prog, msg: self._update_job(
                        job_id, status="loading", progress=float(prog), message=msg
                    )
                )
                self._update_job(
                    job_id,
                    status="running",
                    device=dev_str,
                    progress=0.14,
                    message=f"Starting inference on {dev_str}...",
                )

                def _on_progress(prog: float, msg: str) -> None:
                    self._update_job(
                        job_id,
                        status="running",
                        progress=round(float(prog), 4),
                        message=msg,
                    )

                result = run_imuhoi_inference_on_pt(
                    model=model,
                    pt_path=pt_path,
                    out_path=out_path,
                    device=dev_str,
                    progress_callback=_on_progress,
                )

            self._update_job(
                job_id,
                status="done",
                progress=1.0,
                message=f"Saved {result['infer_file']} ({result['num_frames']} frames in {result['elapsed_s']:.2f}s)",
                infer_file=result["infer_file"],
                infer_path=result["infer_path"],
                elapsed_s=result["elapsed_s"],
                device=result["device"],
                error=None,
            )
        except Exception as exc:
            logger.exception("IMU-HOI++ inference job %s failed", job_id)
            self._update_job(
                job_id,
                status="error",
                message=f"Inference failed: {exc}",
                error=str(exc),
            )

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def has_active_job_for(
        self, take_id: str, pt_file: Optional[str] = None
    ) -> bool:
        with self._jobs_lock:
            for job in self._jobs.values():
                if job.get("status") not in ("queued", "loading", "running"):
                    continue
                if job.get("take_id") != take_id:
                    continue
                if pt_file is None or job.get("pt_file") == pt_file:
                    return True
        return False

    def get_or_load_model(
        self,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[Any, str]:
        with self._model_lock:
            return self._ensure_model_loaded(progress_cb=progress_cb)

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._jobs_lock:
            return [
                dict(v)
                for v in sorted(
                    self._jobs.values(),
                    key=lambda item: float(item.get("created_at", 0.0)),
                    reverse=True,
                )
            ]


def build_root_normalized_human_imu_frame(
    acc_world_6: np.ndarray,
    ori_world_6: np.ndarray,
) -> np.ndarray:
    """Build single-frame root-normalized human_imu [6, 9] matching IMUDataset._build_human_imu_root."""
    acc = np.asarray(acc_world_6, dtype=np.float64).reshape(6, 3)
    ori = np.asarray(ori_world_6, dtype=np.float64).reshape(6, 3, 3)
    r0 = ori[0]
    a0 = acc[0]
    acc_norm = np.empty((6, 3), dtype=np.float64)
    acc_norm[0] = r0.T @ a0
    acc_norm[1:] = (acc[1:] - a0[None, :]) @ r0

    ori_norm = np.empty((6, 3, 3), dtype=np.float64)
    ori_norm[0] = r0
    ori_norm[1:] = np.matmul(r0.T[None, :, :], ori[1:])
    # PyTorch3D 6D rotation convention: first two rows of each 3x3 matrix
    rot6d = ori_norm[:, :2, :].reshape(6, 6)
    return np.concatenate([acc_norm, rot6d], axis=-1).astype(np.float32)


def build_world_obj_imu_frame(
    acc_world_obj: np.ndarray,
    ori_world_obj: np.ndarray,
) -> np.ndarray:
    """Build single-frame world-frame obj_imu [9] = [acc_world_obj (3), rot6d(R_WO) (6)]."""
    acc = np.asarray(acc_world_obj, dtype=np.float64).reshape(3)
    ori = np.asarray(ori_world_obj, dtype=np.float64).reshape(3, 3)
    rot6d = ori[:2, :].reshape(6)
    return np.concatenate([acc, rot6d], axis=0).astype(np.float32)


def build_p_init_from_global_rotmats(global_rotmats_24: np.ndarray) -> np.ndarray:
    """Compute t=0 root-relative 6D reduced pose [10, 6] from SMPL-24 global rotations."""
    _ensure_repo_on_syspath()
    from configs import _REDUCED_INDICES

    rot = np.asarray(global_rotmats_24, dtype=np.float64)[:22]  # [22, 3, 3]
    r0_t = rot[0].T
    red_idx = list(_REDUCED_INDICES)
    rel = np.matmul(r0_t[None, :, :], rot[red_idx])  # [10, 3, 3]
    return rel[:, :2, :].reshape(len(red_idx), 6).astype(np.float32)


class LiveOnlineInferenceEngine:
    """True O(W) constant-time real-time streaming IMU-HOI++ inference engine (W=60, D=10).

    Reuses ``InferenceManager``'s lazy-loaded Unified 5-DS Joint + Route B2-Gate 135D
    model, applies causal 2nd-order 9 Hz Butterworth low-pass filtering on incoming
    accelerations, runs a strictly bounded rolling history window on GPU/CPU in a
    dedicated background thread (never blocking SensorHub or SessionRecorder), and
    emits 10-frame-delayed predictions paired with the exact delayed Xsens GT frame.
    """

    def __init__(
        self,
        inference_mgr: InferenceManager,
        online_window: int = DEFAULT_ONLINE_WINDOW,
        online_lookahead: int = DEFAULT_ONLINE_LOOKAHEAD,
        cutoff_hz: float = 9.0,
        fps: float = TARGET_FPS,
    ) -> None:
        self._mgr = inference_mgr
        self.online_window = int(online_window)
        self.online_lookahead = int(online_lookahead)
        self.warmup_target = self.online_lookahead + 1
        self.cutoff_hz = float(cutoff_hz)
        self.fps = float(fps)

        # Rolling history margin: SavGol hp_init_smoothing uses half_width=7 and
        # obj_vel_diff_frames=3 before start_h-1, so W+16 guarantees full context.
        self._hist_keep = self.online_window + 16
        self._in_keep = self.online_window + self.online_lookahead + 8

        from scipy.signal import butter, sosfilt_zi

        wn = min(0.95, max(0.05, self.cutoff_hz / (0.5 * self.fps)))
        self._sos = butter(2, wn, btype="low", output="sos")
        self._sos_zi_unit = sosfilt_zi(self._sos)  # [n_sections, 2]

        self._lock = threading.RLock()
        self._active: bool = False
        self._session_gen: int = 0
        self._status: str = "idle"
        self._error: Optional[str] = None
        self._device_str: Optional[str] = None
        self._human_imu_source: str = "real"
        self._use_object: bool = True

        self._warmup_frames: int = 0
        self._frames_emitted: int = 0
        self._step_ms: Optional[float] = None
        self._pred_human: Optional[Dict[str, Any]] = None
        self._pred_obj_pos: Optional[List[float]] = None
        self._pred_obj_quat_xyzw: Optional[List[float]] = None
        self._pred_contact: Optional[List[float]] = None
        self._gt_human_delayed: Optional[Dict[str, Any]] = None

        # Initial t=0 state (copied into GPU tensors on start/reset)
        self._init_spec: Optional[Dict[str, Any]] = None

        # Worker thread + bounded queue (drop oldest if GPU falls behind; maxsize=2 avoids stale backlog)
        self._queue: "queue.Queue[Tuple[int, str, Any]]" = queue.Queue(maxsize=2)
        self._worker_lock = threading.Lock()
        self._worker_thread: Optional[threading.Thread] = None

        # Worker-owned rolling state (mutated ONLY on worker thread)
        self._w_gen: int = -1
        self._w_in_human: Optional[Any] = None
        self._w_in_obj: Optional[Any] = None
        self._w_in_offset: int = 0
        self._w_n_in: int = 0
        self._w_n_pub: int = 0
        self._w_real_pub: int = 0
        self._w_hist: Optional[Dict[str, Any]] = None
        self._w_hist_offset: int = 0
        self._w_hist_len: int = 0
        self._w_b2_state: Optional[Any] = None
        self._w_b2_gamma: float = 1.0
        self._w_init_tensors: Optional[Dict[str, Any]] = None
        self._w_graph_calls: Optional[Dict[str, Any]] = None
        self._w_prewarmed_modes: set = set()
        self._w_rest_joints_24: Optional[np.ndarray] = None
        self._w_joint_offsets_24: Optional[np.ndarray] = None
        self._w_chain_parents: Optional[List[int]] = None
        self._w_pub_obj_prev: Optional[np.ndarray] = None
        self._w_gt_fifo: Deque[Tuple[Optional[Dict[str, Any]], Optional[List[float]]]] = deque()
        self._w_zi_human: Optional[np.ndarray] = None
        self._w_zi_obj: Optional[np.ndarray] = None

    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="imuhoi-live-infer",
                daemon=True,
            )
            self._worker_thread.start()

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

    def preload(self) -> Dict[str, Any]:
        """Non-blocking background GPU model preload into 'armed' standby (never runs frames)."""
        self._ensure_worker()
        with self._lock:
            if self._active:
                return self.get_snapshot()
            if self._mgr._model is not None:
                if self._session_gen == 0:
                    self._session_gen = 1
                self._status = "armed"
                self._device_str = self._mgr._device_str
                self._error = None
                return self.get_snapshot()
            if self._status == "loading":
                return self.get_snapshot()
            self._session_gen += 1
            gen = self._session_gen
            self._active = False
            self._status = "loading"
            self._error = None
            self._warmup_frames = 0
            self._frames_emitted = 0
            self._step_ms = None
            self._pred_human = None
            self._pred_obj_pos = None
            self._pred_obj_quat_xyzw = None
            self._pred_contact = None
            self._gt_human_delayed = None
            self._drain_queue()
            self._queue.put_nowait((gen, "preload", None))
            return self.get_snapshot()

    def start(
        self,
        init_spec: Dict[str, Any],
        human_imu_source: str = "real",
        use_object: bool = True,
    ) -> Dict[str, Any]:
        """Start (or restart) live streaming inference with explicit t=0 anchor state."""
        self._ensure_worker()
        with self._lock:
            self._session_gen += 1
            gen = self._session_gen
            self._active = True
            self._human_imu_source = str(human_imu_source or "real")
            self._use_object = bool(use_object)
            self._init_spec = dict(init_spec)
            self._error = None
            self._warmup_frames = 0
            self._frames_emitted = 0
            self._step_ms = None
            self._pred_human = None
            self._pred_obj_pos = None
            self._pred_obj_quat_xyzw = None
            self._pred_contact = None
            self._gt_human_delayed = None
            self._status = (
                "warming_up" if self._mgr._model is not None else "loading"
            )
            self._device_str = self._mgr._device_str
            self._drain_queue()
            self._queue.put_nowait((gen, "init", dict(init_spec)))
            return self.get_snapshot()

    def reset(self, init_spec: Dict[str, Any]) -> Dict[str, Any]:
        """Re-anchor t=0 initial pose & object anchor without unloading GPU weights."""
        with self._lock:
            if not self._active:
                raise RuntimeError("Live inference is not active.")
            self._session_gen += 1
            gen = self._session_gen
            self._init_spec = dict(init_spec)
            self._error = None
            self._warmup_frames = 0
            self._frames_emitted = 0
            self._step_ms = None
            self._pred_human = None
            self._pred_obj_pos = None
            self._pred_obj_quat_xyzw = None
            self._pred_contact = None
            self._gt_human_delayed = None
            self._status = (
                "warming_up" if self._mgr._model is not None else "loading"
            )
            self._drain_queue()
            self._queue.put_nowait((gen, "init", dict(init_spec)))
            return self.get_snapshot()

    def stop(self, keep_armed: bool = False) -> Dict[str, Any]:
        """Stop live streaming inference cleanly (keeps GPU model resident for fast restart)."""
        with self._lock:
            was_started = self._active or self._session_gen > 0
            if was_started:
                self._session_gen += 1
            gen = self._session_gen
            self._active = False
            if keep_armed and self._mgr._model is not None:
                self._status = "armed"
                self._device_str = self._mgr._device_str
            else:
                self._status = "idle"
            self._error = None
            self._warmup_frames = 0
            self._frames_emitted = 0
            self._step_ms = None
            self._pred_human = None
            self._pred_obj_pos = None
            self._pred_obj_quat_xyzw = None
            self._pred_contact = None
            self._gt_human_delayed = None
            self._drain_queue()
            if was_started:
                try:
                    self._queue.put_nowait((gen, "stop", None))
                except queue.Full:
                    pass
            return self.get_snapshot()

    def is_active(self) -> bool:
        with self._lock:
            return bool(self._active)

    def has_ever_started(self) -> bool:
        with self._lock:
            return self._session_gen > 0

    def get_config(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active": bool(self._active),
                "human_imu_source": self._human_imu_source,
                "use_object": bool(self._use_object),
            }

    def push_frame(
        self,
        acc_human_world: Optional[np.ndarray] = None,
        ori_human_world: Optional[np.ndarray] = None,
        acc_obj_world: Optional[np.ndarray] = None,
        ori_obj_world: Optional[np.ndarray] = None,
        gt_human: Optional[Dict[str, Any]] = None,
        obj_quat_xyzw: Optional[List[float]] = None,
        human_imu_prebuilt: Optional[np.ndarray] = None,
        obj_imu_prebuilt: Optional[np.ndarray] = None,
    ) -> bool:
        """Non-blocking frame push (drops oldest queued frame if GPU falls behind)."""
        with self._lock:
            if not self._active or self._status == "loading":
                return False
            gen = self._session_gen

        payload = {
            "acc_human_world": None if acc_human_world is None else np.asarray(acc_human_world, dtype=np.float64).copy(),
            "ori_human_world": None if ori_human_world is None else np.asarray(ori_human_world, dtype=np.float64).copy(),
            "acc_obj_world": None if acc_obj_world is None else np.asarray(acc_obj_world, dtype=np.float64).copy(),
            "ori_obj_world": None if ori_obj_world is None else np.asarray(ori_obj_world, dtype=np.float64).copy(),
            "human_imu_prebuilt": None if human_imu_prebuilt is None else np.asarray(human_imu_prebuilt, dtype=np.float32).copy(),
            "obj_imu_prebuilt": None if obj_imu_prebuilt is None else np.asarray(obj_imu_prebuilt, dtype=np.float32).copy(),
            "gt_human": gt_human,
            "obj_quat_xyzw": list(obj_quat_xyzw) if obj_quat_xyzw is not None else None,
        }
        try:
            self._queue.put_nowait((gen, "frame", payload))
            return True
        except queue.Full:
            # Drop oldest pending frame (never drop an 'init' control item)
            try:
                old_gen, old_kind, old_data = self._queue.get_nowait()
                self._queue.task_done()
                if old_kind == "init" and old_gen == gen:
                    self._queue.put_nowait((old_gen, old_kind, old_data))
                    return False
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait((gen, "frame", payload))
                return True
            except queue.Full:
                return False

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active": bool(self._active),
                "status": self._status,
                "error": self._error,
                "lookahead_frames": self.online_lookahead,
                "warmup_frames": int(self._warmup_frames),
                "warmup_target": int(self.warmup_target),
                "frames_emitted": int(self._frames_emitted),
                "step_ms": round(float(self._step_ms), 2) if self._step_ms is not None else None,
                "device": self._device_str,
                "human_imu_source": self._human_imu_source,
                "pred_human": self._pred_human,
                "pred_obj_pos": self._pred_obj_pos,
                "pred_obj_quat_xyzw": self._pred_obj_quat_xyzw,
                "pred_contact": self._pred_contact,
                "gt_human_delayed": self._gt_human_delayed,
            }

    # ---------------- Worker Thread Implementation ----------------

    def _clear_worker_buffers(self) -> None:
        self._w_in_human = None
        self._w_in_obj = None
        self._w_in_offset = 0
        self._w_n_in = 0
        self._w_n_pub = 0
        self._w_real_pub = 0
        self._w_hist = None
        self._w_hist_offset = 0
        self._w_hist_len = 0
        self._w_b2_state = None
        self._w_b2_gamma = 1.0
        self._w_init_tensors = None
        self._w_graph_calls = None
        self._w_rest_joints_24 = None
        self._w_joint_offsets_24 = None
        self._w_chain_parents = None
        self._w_pub_obj_prev = None
        self._w_gt_fifo.clear()
        self._w_zi_human = None
        self._w_zi_obj = None

    def _worker_loop(self) -> None:
        while True:
            gen, kind, payload = self._queue.get()
            try:
                if kind == "stop":
                    self._clear_worker_buffers()
                    self._w_gen = gen
                    continue

                if kind == "preload":
                    with self._lock:
                        if gen != self._session_gen or self._active:
                            continue
                    self._handle_preload(gen)
                    continue

                with self._lock:
                    if gen != self._session_gen or not self._active:
                        continue

                if kind == "init":
                    self._handle_init(gen, payload)
                elif kind == "frame":
                    if self._w_gen != gen:
                        continue
                    self._handle_frame(gen, payload)
            except Exception as exc:
                logger.exception("LiveOnlineInferenceEngine worker error")
                with self._lock:
                    if gen == self._session_gen:
                        self._status = "error"
                        self._error = str(exc)
            finally:
                self._queue.task_done()

    @staticmethod
    def _tile_warmup_frame(
        pub_frame: Dict[str, Any],
        warmup_raw: Dict[str, Any],
        win_len: int,
        count: int,
    ) -> Dict[str, Any]:
        """Repeat temporal [1, 1, ...] tensors from t=0 warmup to seed a stationary W-frame prefix."""
        import torch

        out: Dict[str, Any] = {}
        for k, v in pub_frame.items():
            raw_v = warmup_raw.get(k) if isinstance(warmup_raw, dict) else None
            if (
                isinstance(v, torch.Tensor)
                and v.dim() >= 2
                and int(v.shape[1]) == 1
                and isinstance(raw_v, torch.Tensor)
                and raw_v.dim() >= 2
                and int(raw_v.shape[1]) == win_len
            ):
                reps = [1] * v.dim()
                reps[1] = count
                out[k] = v.repeat(*reps).contiguous()
            elif isinstance(v, dict) and isinstance(raw_v, dict):
                out[k] = LiveOnlineInferenceEngine._tile_warmup_frame(v, raw_v, win_len, count)
            else:
                out[k] = v
        return out

    def _prewarm_cuda_graphs(self, model: Any, dev: Any, use_object: bool = True) -> None:
        """Pre-capture fixed-(W+D) CUDA graphs once in standby so Frame 1 runs at full graph speed."""
        if dev.type != "cuda" or not hasattr(model, "_online_window_calls"):
            return
        mode_key = (str(dev), bool(use_object), self.online_window, self.online_lookahead)
        if mode_key in self._w_prewarmed_modes:
            return
        _ensure_repo_on_syspath()
        import torch
        from configs import FRAME_RATE
        from model.rnn.online import (
            concat_time_dicts,
            slice_time_dict,
            update_data_inits_from_history,
        )

        W = self.online_window
        D = self.online_lookahead
        win_len = W + D
        if W <= 1:
            return

        # Save any active worker state and restore afterward (safe during preload or init)
        saved = (
            self._w_hist,
            self._w_hist_len,
            self._w_b2_state,
            self._w_b2_gamma,
            self._w_graph_calls,
        )
        try:
            with self._mgr._model_lock, torch.inference_mode():
                gcalls = model._online_window_calls()
                self._w_graph_calls = gcalls

                ident6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
                dummy_h = torch.zeros((1, win_len + 2, 6, 9), dtype=torch.float32, device=dev)
                dummy_h[..., 3:9] = ident6
                dummy_o = torch.zeros((1, win_len + 2, 9), dtype=torch.float32, device=dev)
                dummy_o[..., 3:9] = ident6
                p_init = ident6.view(1, 1, 6).repeat(1, 10, 1).contiguous()
                base_inits = {
                    "v_init": torch.zeros((1, 6, 3), dtype=torch.float32, device=dev),
                    "p_init": p_init,
                    "trans_init": torch.tensor([[0.0, 0.95, 0.0]], dtype=torch.float32, device=dev),
                    "obj_trans_init": torch.tensor([[0.2, 0.9, 0.3]], dtype=torch.float32, device=dev),
                    "obj_vel_init": torch.zeros((1, 3), dtype=torch.float32, device=dev),
                    "hand_vel_glb_init": torch.zeros((1, 2, 3), dtype=torch.float32, device=dev),
                    "contact_init": torch.zeros((1, 3), dtype=torch.float32, device=dev),
                    "has_object": torch.tensor([bool(use_object)], dtype=torch.bool, device=dev),
                    "body_model_type": "smplh",
                }
                wu_len = self.warmup_target
                wu_data = dict(base_inits, human_imu=dummy_h[:, :wu_len], obj_imu=dummy_o[:, :wu_len])
                wu_raw = model.forward(
                    wu_data,
                    use_object_data=bool(use_object),
                    compute_fk=False,
                    refine_human=bool(use_object),
                )
                pub0 = slice_time_dict(wu_raw, 0, 1, 1, wu_len)
                self._w_hist = self._tile_warmup_frame(pub0, wu_raw, wu_len, W)
                self._w_hist_len = W
                self._w_b2_state, self._w_b2_gamma = model._init_b2_leaky_state(
                    self._w_hist, W, bool(use_object), bool(use_object)
                )

                # Two identical-signature steps: step 1 warms lazy caches, step 2 captures CUDA graphs.
                for step_idx in range(2):
                    start = 1 + step_idx
                    target = W + step_idx
                    end = target + D + 1
                    w_data = dict(
                        base_inits,
                        human_imu=dummy_h[:, start:end],
                        obj_imu=dummy_o[:, start:end],
                    )
                    w_data = update_data_inits_from_history(
                        w_data,
                        model._stage1_history_for_inits(self._w_hist),
                        index=start - 1,
                        contact_index=start,
                        trans_index=start,
                        obj_vel_diff_frames=int(
                            getattr(model.cfg, "online_obj_vel_init_diff_frames", 0) or 0
                        ),
                        hp_init_smoothing=getattr(
                            model.human_pose_module, "smooth_history_init", None
                        ),
                        fps=float(getattr(model.cfg, "frame_rate", FRAME_RATE)),
                    )
                    pf = self._step_single_window(
                        model=model,
                        window_data=w_data,
                        window_len=win_len,
                        target_local=W - 1,
                        start_h=start,
                        target_h=target,
                        run_ot=bool(use_object),
                        refine_human=bool(use_object),
                        use_cuda_graph=True,
                    )
                    self._w_hist = concat_time_dicts([self._w_hist, pf])
                    self._w_hist_len += 1
                torch.cuda.synchronize(dev)
                self._w_prewarmed_modes.add(mode_key)
                logger.info(
                    "Pre-captured LiveOnlineInferenceEngine CUDA graphs (W=%d, D=%d, use_object=%s)",
                    W,
                    D,
                    use_object,
                )
        except Exception:
            logger.debug("CUDA graph prewarm skipped; will capture on demand", exc_info=True)
        finally:
            (
                self._w_hist,
                self._w_hist_len,
                self._w_b2_state,
                self._w_b2_gamma,
                self._w_graph_calls,
            ) = saved

    def _handle_preload(self, gen: int) -> None:
        import torch

        model, dev_str = self._mgr.get_or_load_model()
        dev = torch.device(dev_str)
        if dev.type == "cuda":
            self._prewarm_cuda_graphs(model, dev, use_object=True)
            self._prewarm_cuda_graphs(model, dev, use_object=False)
        with self._lock:
            if gen != self._session_gen or self._active:
                return
            self._device_str = dev_str
            self._status = "armed"
            self._error = None

    def _handle_init(self, gen: int, init_spec: Dict[str, Any]) -> None:
        import torch

        self._clear_worker_buffers()
        model, dev_str = self._mgr.get_or_load_model()
        with self._lock:
            if gen != self._session_gen or not self._active:
                return
            self._device_str = dev_str
            self._status = "warming_up"
            self._error = None
            use_object = bool(self._use_object)

        dev = torch.device(dev_str)
        p_init = torch.as_tensor(init_spec["p_init"], dtype=torch.float32, device=dev).reshape(1, -1, 6)
        v_init = torch.as_tensor(
            init_spec.get("v_init", np.zeros((6, 3), dtype=np.float32)),
            dtype=torch.float32,
            device=dev,
        ).reshape(1, 6, 3)
        trans_init = torch.as_tensor(
            init_spec["trans_init"], dtype=torch.float32, device=dev
        ).reshape(1, 3)
        obj_trans_init = torch.as_tensor(
            init_spec.get("obj_trans_init", np.zeros(3, dtype=np.float32)),
            dtype=torch.float32,
            device=dev,
        ).reshape(1, 3)
        obj_vel_init = torch.as_tensor(
            init_spec.get("obj_vel_init", np.zeros(3, dtype=np.float32)),
            dtype=torch.float32,
            device=dev,
        ).reshape(1, 3)
        hand_vel_glb_init = torch.as_tensor(
            init_spec.get("hand_vel_glb_init", np.zeros((2, 3), dtype=np.float32)),
            dtype=torch.float32,
            device=dev,
        ).reshape(1, 2, 3)
        contact_init = torch.as_tensor(
            init_spec.get("contact_init", np.zeros(3, dtype=np.float32)),
            dtype=torch.float32,
            device=dev,
        ).reshape(1, 3)

        self._w_init_tensors = {
            "p_init": p_init,
            "v_init": v_init,
            "trans_init": trans_init,
            "obj_trans_init": obj_trans_init,
            "obj_vel_init": obj_vel_init,
            "hand_vel_glb_init": hand_vel_glb_init,
            "contact_init": contact_init,
            "has_object": torch.tensor([use_object], dtype=torch.bool, device=dev),
            "body_model_type": "smplh",
            "use_object": use_object,
        }
        if dev.type == "cuda" and hasattr(model, "_online_window_calls"):
            try:
                self._prewarm_cuda_graphs(model, dev, use_object=use_object)
                self._w_graph_calls = model._online_window_calls()
            except Exception:
                self._w_graph_calls = None
        hm = getattr(model, "human_pose_module", None)
        if hm is not None and hasattr(hm, "_smpl24_rest_joints") and hasattr(hm, "_chain_parents"):
            try:
                parents = list(hm._chain_parents())
                rest = (
                    hm._smpl24_rest_joints("smplh", torch.device("cpu"), torch.float32)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                offsets = rest.copy()
                for j_idx in range(1, len(parents)):
                    offsets[j_idx] = rest[j_idx] - rest[parents[j_idx]]
                self._w_chain_parents = parents
                self._w_rest_joints_24 = rest
                self._w_joint_offsets_24 = offsets
            except Exception:
                self._w_chain_parents = None
                self._w_rest_joints_24 = None
                self._w_joint_offsets_24 = None
        self._w_pub_obj_prev = None
        self._w_gen = gen

    def _preprocess_frame_to_7imu(
        self, payload: Dict[str, Any]
    ) -> Tuple[np.ndarray, np.ndarray]:
        from scipy.signal import sosfilt

        if payload["human_imu_prebuilt"] is not None:
            h_raw = np.asarray(payload["human_imu_prebuilt"], dtype=np.float64).reshape(6, 9)
            acc_h = h_raw[:, :3]
            if self._w_zi_human is None:
                self._w_zi_human = self._sos_zi_unit[:, :, None, None] * acc_h[None, None, :, :]
            acc_h_f, self._w_zi_human = sosfilt(
                self._sos, acc_h[None, :, :], axis=0, zi=self._w_zi_human
            )
            human_imu = np.concatenate([acc_h_f[0], h_raw[:, 3:9]], axis=-1).astype(np.float32)
        else:
            acc_h = np.asarray(payload["acc_human_world"], dtype=np.float64).reshape(6, 3)
            ori_h = np.asarray(payload["ori_human_world"], dtype=np.float64).reshape(6, 3, 3)
            if self._w_zi_human is None:
                self._w_zi_human = self._sos_zi_unit[:, :, None, None] * acc_h[None, None, :, :]
            acc_h_f, self._w_zi_human = sosfilt(
                self._sos, acc_h[None, :, :], axis=0, zi=self._w_zi_human
            )
            human_imu = build_root_normalized_human_imu_frame(acc_h_f[0], ori_h)

        if payload["obj_imu_prebuilt"] is not None:
            o_raw = np.asarray(payload["obj_imu_prebuilt"], dtype=np.float64).reshape(9)
            acc_o = o_raw[:3]
            if self._w_zi_obj is None:
                self._w_zi_obj = self._sos_zi_unit[:, :, None] * acc_o[None, None, :]
            acc_o_f, self._w_zi_obj = sosfilt(
                self._sos, acc_o[None, :], axis=0, zi=self._w_zi_obj
            )
            obj_imu = np.concatenate([acc_o_f[0], o_raw[3:9]], axis=0).astype(np.float32)
        elif payload["acc_obj_world"] is not None and payload["ori_obj_world"] is not None:
            acc_o = np.asarray(payload["acc_obj_world"], dtype=np.float64).reshape(3)
            ori_o = np.asarray(payload["ori_obj_world"], dtype=np.float64).reshape(3, 3)
            if self._w_zi_obj is None:
                self._w_zi_obj = self._sos_zi_unit[:, :, None] * acc_o[None, None, :]
            acc_o_f, self._w_zi_obj = sosfilt(
                self._sos, acc_o[None, :], axis=0, zi=self._w_zi_obj
            )
            obj_imu = build_world_obj_imu_frame(acc_o_f[0], ori_o)
        else:
            obj_imu = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)

        return human_imu, obj_imu

    @staticmethod
    def _rot6d_to_mat_np(d6: np.ndarray) -> np.ndarray:
        """Exact NumPy equivalent of pytorch3d.transforms.rotation_6d_to_matrix."""
        arr = np.asarray(d6, dtype=np.float64)
        a1 = arr[..., 0:3]
        a2 = arr[..., 3:6]
        b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-12)
        dot = np.sum(b1 * a2, axis=-1, keepdims=True)
        b2 = a2 - dot * b1
        b2 = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-12)
        b3 = np.cross(b1, b2, axis=-1)
        return np.stack((b1, b2, b3), axis=-2)

    def _extract_published_outputs(
        self,
        model: Any,
        pub_frame: Dict[str, Any],
        window_human_imu: Any,
        target_local: int,
        run_ot: bool,
        refine_human: bool,
    ) -> Tuple[Dict[str, Any], Optional[List[float]], List[float]]:
        """Convert single published frame [1, 1] into Three.js SMPL-H quats + obj pos + contact.

        Runs exact SMPL-24 rigid FK and B2-Gate published object fusion on CPU NumPy
        (< 0.2 ms) instead of launching ~150 tiny GPU kernels on WSL2 WDDM.
        """
        import torch
        from configs import (
            _IGNORED_INDICES,
            _REDUCED_INDICES,
            _REDUCED_POSE_NAMES,
            _SENSOR_ROT_INDICES,
        )

        hm = model.human_pose_module
        p_pred_t = pub_frame["p_pred"]                # [1, 1, 60]
        root_trans_t = pub_frame["root_trans_pred"]   # [1, 1, 3]

        if int(getattr(hm, "smoothing_half_width", 0) or 0) > 0:
            ori_6d_t = hm.fk_orientation_6d(window_human_imu)[0, target_local]
        else:
            ori_6d_t = window_human_imu[0, target_local, :, -6:]

        # Pack all tiny published-frame tensors into ONE GPU->CPU transfer to avoid
        # 10+ separate synchronous WDDM D2H stalls per frame on WSL2.
        n_red = len(_REDUCED_POSE_NAMES)
        n_ori = len(_SENSOR_ROT_INDICES)
        gpu_parts: List[Any] = [
            p_pred_t[0, 0].reshape(-1),
            ori_6d_t[:n_ori].reshape(-1),
            root_trans_t[0, 0].reshape(-1),
        ]
        spans: Dict[str, Tuple[int, int]] = {}
        cursor = 0

        def _add_part(name: str, tensor: Any) -> None:
            nonlocal cursor
            flat = tensor.reshape(-1)
            ln = int(flat.numel())
            gpu_parts.append(flat)
            spans[name] = (cursor, cursor + ln)
            cursor += ln

        # Register the 3 mandatory tensors in spans cleanly
        gpu_parts = []
        _add_part("p_pred", p_pred_t[0, 0])
        _add_part("ori_6d", ori_6d_t[:n_ori])
        _add_part("root", root_trans_t[0, 0])

        c_prob = pub_frame.get("pred_hand_contact_prob")
        if isinstance(c_prob, torch.Tensor) and c_prob.numel() >= 3:
            _add_part("c_prob", c_prob[0, 0, :3])

        has_obj_tensor = run_ot and isinstance(pub_frame.get("pred_obj_trans"), torch.Tensor)
        want_b2_fusion = False
        if has_obj_tensor:
            _add_part("raw_obj", pub_frame["pred_obj_trans"][0, 0])
            if (
                refine_human
                and self._w_joint_offsets_24 is not None
                and isinstance(pub_frame.get("stage1_pred_palm_glb_pos"), torch.Tensor)
            ):
                want_b2_fusion = True
                _add_part("s1_palms", pub_frame["stage1_pred_palm_glb_pos"][0, 0])
                for opt_k in (
                    "pred_lhand_obj_trans",
                    "pred_rhand_obj_trans",
                    "pred_imu_obj_trans",
                    "pred_static_obj_trans",
                    "gating_weights",
                ):
                    v = pub_frame.get(opt_k)
                    if isinstance(v, torch.Tensor) and v.dim() >= 2:
                        _add_part(opt_k, v[0, 0])

        packed_np = torch.cat(gpu_parts, dim=0).detach().float().cpu().numpy()

        def _take(name: str) -> Optional[np.ndarray]:
            sp = spans.get(name)
            if sp is None:
                return None
            return packed_np[sp[0] : sp[1]]

        p_pred_np = _take("p_pred").reshape(n_red, 6)
        ori_6d_np = _take("ori_6d").reshape(n_ori, 6)
        root_np = _take("root").astype(np.float64)

        ori_mat = self._rot6d_to_mat_np(ori_6d_np)     # [6, 3, 3]
        red_mat = self._rot6d_to_mat_np(p_pred_np)     # [10, 3, 3]
        r0 = ori_mat[0]
        red_glb = np.matmul(r0[None, :, :], red_mat)
        ori_glb = ori_mat.copy()
        ori_glb[1:] = np.matmul(r0[None, :, :], ori_mat[1:])

        parents = self._w_chain_parents or list(hm._chain_parents())
        full_glb = np.broadcast_to(np.eye(3, dtype=np.float64), (24, 3, 3)).copy()
        full_glb[list(_REDUCED_INDICES)] = red_glb
        full_glb[list(_SENSOR_ROT_INDICES)] = ori_glb
        ignored_list = list(_IGNORED_INDICES)
        ignored_parents = [parents[i] for i in ignored_list]
        full_glb[ignored_list] = full_glb[ignored_parents]

        # Exact equivalent of HumanPoseModule._global2local
        local_rot = np.empty((24, 3, 3), dtype=np.float64)
        local_rot[0] = full_glb[0]
        for j_idx in range(1, 24):
            p_idx = parents[j_idx]
            local_rot[j_idx] = full_glb[p_idx].T @ full_glb[j_idx]
        local_rot[ignored_list] = np.eye(3, dtype=np.float64)

        body22_q = _rotmats_to_quats_xyzw(local_rot[:22])  # [22, 4]
        q52 = np.zeros((52, 4), dtype=np.float32)
        q52[:, 3] = 1.0
        q52[:22, :] = body22_q

        pred_human = {
            "root_trans": [round(float(root_np[0]), 4), round(float(root_np[1]), 4), round(float(root_np[2]), 4)],
            "local_quats_xyzw": [round(float(x), 5) for x in q52.reshape(-1).tolist()],
        }

        c_np = _take("c_prob")
        if c_np is not None and c_np.size >= 3:
            pred_contact = [round(float(c_np[0]), 4), round(float(c_np[1]), 4), round(float(c_np[2]), 4)]
        else:
            pred_contact = [0.0, 0.0, 0.0]

        pred_obj_pos: Optional[List[float]] = None
        if has_obj_tensor:
            raw_obj_np = _take("raw_obj").astype(np.float64)
            pub_obj_np = raw_obj_np
            if want_b2_fusion:
                # Exact 24-joint rigid FK matching HumanPoseModule._fk_from_smpl24_rest
                offsets = self._w_joint_offsets_24
                r_fk = np.empty((24, 3, 3), dtype=np.float64)
                pos_fk = np.empty((24, 3), dtype=np.float64)
                r_fk[0] = local_rot[0]
                pos_fk[0] = offsets[0]
                for j_idx in range(1, 24):
                    p_idx = parents[j_idx]
                    pos_fk[j_idx] = pos_fk[p_idx] + r_fk[p_idx] @ offsets[j_idx]
                    r_fk[j_idx] = r_fk[p_idx] @ local_rot[j_idx]
                pred_palms = pos_fk[22:24] + root_np[None, :]  # [2, 3]
                s1_palms = _take("s1_palms").reshape(2, 3).astype(np.float64)

                lhand_fk = _take("pred_lhand_obj_trans")
                rhand_fk = _take("pred_rhand_obj_trans")
                imu_pos = _take("pred_imu_obj_trans")
                static_pos = _take("pred_static_obj_trans")
                gw = _take("gating_weights")
                if (
                    lhand_fk is not None
                    and rhand_fk is not None
                    and imu_pos is not None
                    and static_pos is not None
                    and gw is not None
                    and gw.shape[-1] in (3, 4)
                    and not np.allclose(s1_palms, pred_palms, rtol=1e-5, atol=1e-8)
                ):
                    lhand_fk64 = lhand_fk.astype(np.float64)
                    rhand_fk64 = rhand_fk.astype(np.float64)
                    imu_pos64 = imu_pos.astype(np.float64)
                    static_pos64 = static_pos.astype(np.float64)
                    gw64 = gw.astype(np.float64)
                    corr_l = pred_palms[0] + (lhand_fk64 - s1_palms[0])
                    corr_r = pred_palms[1] + (rhand_fk64 - s1_palms[1])
                    prev = static_pos64 if self._w_pub_obj_prev is None else self._w_pub_obj_prev
                    imu_cand = prev + (imu_pos64 - static_pos64)
                    if gw64.shape[-1] == 4:
                        pub_obj_np = (
                            gw64[0] * corr_l
                            + gw64[1] * corr_r
                            + gw64[2] * imu_cand
                            + gw64[3] * prev
                        )
                    else:
                        pub_obj_np = gw64[0] * corr_l + gw64[1] * corr_r + gw64[2] * imu_cand
                    self._w_pub_obj_prev = pub_obj_np.copy()
                else:
                    self._w_pub_obj_prev = raw_obj_np.copy()
            else:
                self._w_pub_obj_prev = raw_obj_np.copy()

            if np.isfinite(pub_obj_np).all():
                pred_obj_pos = [
                    round(float(pub_obj_np[0]), 4),
                    round(float(pub_obj_np[1]), 4),
                    round(float(pub_obj_np[2]), 4),
                ]

        return pred_human, pred_obj_pos, pred_contact

    def _step_single_window(
        self,
        model: Any,
        window_data: Dict[str, Any],
        window_len: int,
        target_local: int,
        start_h: int,
        target_h: int,
        run_ot: bool,
        refine_human: bool,
        use_cuda_graph: bool = False,
    ) -> Dict[str, Any]:
        """Execute one exact causal O(W) sliding-window step matching IMUHOIModel._inference_online_sequence."""
        from model.rnn.online import (
            concat_time_dicts,
            detached_copy,
            select_time_context,
            slice_time_dict,
        )

        gcalls = self._w_graph_calls if use_cuda_graph else None
        hp_call = gcalls["human_pose"] if gcalls else model.human_pose_module.forward
        vc_call = gcalls["velocity_contact"] if gcalls else model.velocity_contact_module.forward
        ot_call = gcalls["object_trans"] if gcalls else model.object_trans_module.forward

        # 1) HumanPose forward on [1, window_len]
        hp_in = model._build_hp_input_dict(window_data)
        hp_raw = hp_call(hp_in)
        hp_frame = slice_time_dict(hp_raw, target_local, target_local + 1, 1, window_len)
        hp_frame = model._finalize_hp_online_frame(hp_frame, self._w_hist)

        published_raw = model._stage1_history_for_inits(self._w_hist)
        hp_future = slice_time_dict(hp_raw, target_local + 1, window_len, 1, window_len)
        if start_h < target_h:
            hp_prefix = slice_time_dict(
                {k: published_raw[k] for k in hp_frame if k in published_raw},
                start_h,
                target_h,
                1,
                self._w_hist_len,
            )
            hp_context = concat_time_dicts([hp_prefix, hp_frame, hp_future])
        else:
            hp_context = concat_time_dicts([hp_frame, hp_future])

        # 2) VelocityContact forward on [1, window_len]
        vc_in = {
            "human_imu": window_data["human_imu"],
            "obj_imu": window_data["obj_imu"],
            "hand_vel_glb_init": window_data["hand_vel_glb_init"],
            "obj_vel_init": window_data["obj_vel_init"],
            "obj_trans_init": window_data["obj_trans_init"],
            "contact_init": model._vc_window_contact_init(window_data),
            "hp_out": hp_context,
        }
        vc_out_raw = vc_call(vc_in, hp_out=hp_context)
        vc_out_raw = model._apply_vc_segment_contact_if_enabled(
            vc_out_raw, window_data.get("contact_init")
        )
        vc_out_raw = model._apply_vc_oracle(vc_out_raw, window_data)
        vc_current_future = slice_time_dict(
            vc_out_raw, target_local, window_len, 1, window_len
        )
        prefix = (
            select_time_context(self._w_hist, start_h, target_h)
            if start_h < target_h
            else {}
        )
        vc_context = model._merge_stage_context(prefix, vc_current_future)

        results: Dict[str, Any] = {}
        results.update(hp_context)
        results.update(vc_context)

        # 3) ObjectTrans + B2-Gate leaky integrator (fast_known_prefix, scan_end=target_local+1)
        if run_ot:
            has_object = window_data["has_object"]
            lb_prior_quantiles = model._predict_lb_prior(
                hp_context, vc_context, window_data["obj_imu"]
            )
            if lb_prior_quantiles is None and model._online_lb_stats_enabled():
                lb_prior_quantiles = model._compute_online_lb_stats(self._w_hist)

            obj_prefix = prefix.get("pred_obj_trans") if isinstance(prefix, dict) else None
            gate_prefix = prefix.get("gating_weights") if isinstance(prefix, dict) else None
            if (
                obj_prefix is not None
                and hasattr(obj_prefix, "shape")
                and int(obj_prefix.shape[1]) > 0
            ):
                ot_obj_trans_init = obj_prefix[:, 0]
            else:
                ot_obj_trans_init = window_data["obj_trans_init"]

            ot_extra: Dict[str, Any] = {}
            if getattr(model.object_trans_module, "SUPPORTS_FAST_KNOWN_PREFIX", False):
                ot_extra["fast_known_prefix"] = True
                ot_extra["scan_end"] = target_local + 1
            seg_keys = getattr(
                model.object_trans_module, "SEGMENT_STATE_OUTPUT_KEYS", None
            )
            if seg_keys and isinstance(prefix, dict):
                ot_extra["known_segment_state_prefix"] = {
                    k: prefix.get(k) for k in seg_keys
                }

            ot_out = ot_call(
                model._resolve_ot_hand_positions(hp_context),
                vc_context["pred_hand_contact_prob"],
                ot_obj_trans_init,
                obj_imu=window_data["obj_imu"],
                human_imu=window_data["human_imu"],
                obj_vel_input=vc_context["pred_obj_vel"],
                contact_init=window_data.get("contact_init"),
                has_object_mask=has_object,
                human_pose_input=hp_context.get("p_pred"),
                root_trans_input=hp_context.get("root_trans_pred"),
                lb_prior_quantiles=lb_prior_quantiles,
                enable_refine=refine_human,
                known_obj_trans_prefix=obj_prefix,
                known_gating_weights_prefix=gate_prefix,
                feedback_control=None,
                **ot_extra,
            )
            if self._w_b2_state is not None:
                ot_out, self._w_b2_state = model._apply_b2_leaky_online_step(
                    ot_out,
                    hp_context,
                    prefix,
                    target_local,
                    self._w_b2_state,
                    self._w_b2_gamma,
                )
            results.update(ot_out)
            if refine_human:
                model._promote_refined_human_outputs(
                    results, ot_out, window_data, derive=False
                )

        results["has_object"] = window_data["has_object"]
        frame_out = slice_time_dict(results, target_local, target_local + 1, 1, window_len)
        return detached_copy(frame_out) if gcalls is not None else frame_out

    def _handle_frame(self, gen: int, payload: Dict[str, Any]) -> None:
        _ensure_repo_on_syspath()
        import torch
        from configs import FRAME_RATE
        from model.rnn.online import (
            concat_time_dicts,
            slice_time_dict,
            update_data_inits_from_history,
        )

        if self._w_init_tensors is None:
            return

        human_imu_np, obj_imu_np = self._preprocess_frame_to_7imu(payload)
        self._w_gt_fifo.append((payload["gt_human"], payload["obj_quat_xyzw"]))

        dev = self._w_init_tensors["p_init"].device
        h_t = torch.from_numpy(human_imu_np).to(dev).view(1, 1, 6, 9)
        o_t = torch.from_numpy(obj_imu_np).to(dev).view(1, 1, 9)

        if self._w_in_human is None:
            self._w_in_human = h_t
            self._w_in_obj = o_t
            self._w_in_offset = 0
        else:
            self._w_in_human = torch.cat((self._w_in_human, h_t), dim=1)
            self._w_in_obj = torch.cat((self._w_in_obj, o_t), dim=1)
            cur_in_len = int(self._w_in_human.shape[1])
            if cur_in_len > self._in_keep:
                trim_in = cur_in_len - self._in_keep
                self._w_in_human = self._w_in_human[:, trim_in:].contiguous()
                self._w_in_obj = self._w_in_obj[:, trim_in:].contiguous()
                self._w_in_offset += trim_in

        self._w_n_in += 1

        # Warmup phase: wait until D + 1 = 11 frames accumulated
        if self._w_n_in < self.warmup_target:
            with self._lock:
                if gen == self._session_gen and self._active:
                    self._warmup_frames = self._w_n_in
                    self._status = "warming_up"
            return

        t0 = time.perf_counter()
        use_object = bool(self._w_init_tensors["use_object"])
        run_ot = use_object
        refine_human = use_object
        target = self._w_n_pub

        with self._mgr._model_lock:
            model = self._mgr._model
            if model is None:
                model, _ = self._mgr._ensure_model_loaded()

            with torch.inference_mode():
                if target == 0:
                    # First published frame (warmup block [0..D], length = 11)
                    win_len = self.warmup_target
                    warmup_data = {
                        "human_imu": self._w_in_human[:, :win_len],
                        "obj_imu": self._w_in_obj[:, :win_len],
                        "v_init": self._w_init_tensors["v_init"],
                        "p_init": self._w_init_tensors["p_init"],
                        "trans_init": self._w_init_tensors["trans_init"],
                        "obj_trans_init": self._w_init_tensors["obj_trans_init"],
                        "obj_vel_init": self._w_init_tensors["obj_vel_init"],
                        "hand_vel_glb_init": self._w_init_tensors["hand_vel_glb_init"],
                        "contact_init": self._w_init_tensors["contact_init"],
                        "has_object": self._w_init_tensors["has_object"],
                        "body_model_type": "smplh",
                    }
                    warmup_raw = model.forward(
                        warmup_data,
                        use_object_data=run_ot,
                        compute_fk=False,
                        refine_human=refine_human,
                    )
                    pub_frame = slice_time_dict(warmup_raw, 0, 1, 1, win_len)
                    if self._w_graph_calls is not None and self.online_window > 1:
                        # Seed a stationary (W-1)-frame prefix at t=0 so Frame 1 immediately
                        # reaches fixed window_len = W + D and replays the pre-captured CUDA
                        # graphs (~22-25 ms) instead of stalling 5-10 s in eager mode.
                        pad_n = self.online_window - 1
                        h0_stat = self._w_in_human[:, 0:1].clone()
                        h0_stat[..., :3].zero_()
                        o0_stat = self._w_in_obj[:, 0:1].clone()
                        o0_stat[..., :3].zero_()
                        self._w_in_human = torch.cat(
                            (h0_stat.repeat(1, pad_n, 1, 1), self._w_in_human), dim=1
                        ).contiguous()
                        self._w_in_obj = torch.cat(
                            (o0_stat.repeat(1, pad_n, 1), self._w_in_obj), dim=1
                        ).contiguous()
                        self._w_in_offset = 0
                        self._w_n_in += pad_n
                        self._w_hist = self._tile_warmup_frame(
                            pub_frame, warmup_raw, win_len, self.online_window
                        )
                        self._w_hist_offset = 0
                        self._w_hist_len = self.online_window
                        self._w_b2_state, self._w_b2_gamma = model._init_b2_leaky_state(
                            self._w_hist, self.online_window, refine_human, run_ot
                        )
                        # Advance logical timeline so next frame targets index W (start=1, window_len=W+D)
                        self._w_n_pub = self.online_window - 1
                    else:
                        self._w_hist = pub_frame
                        self._w_hist_offset = 0
                        self._w_hist_len = 1
                        self._w_b2_state, self._w_b2_gamma = model._init_b2_leaky_state(
                            self._w_hist, 1, refine_human, run_ot
                        )
                    pred_human, pred_obj_pos, pred_contact = self._extract_published_outputs(
                        model, pub_frame, warmup_data["human_imu"], 0, run_ot, refine_human
                    )
                else:
                    # Single sliding-window O(W) step publishing `target`
                    start = max(0, target - (self.online_window - 1))
                    end = target + self.online_lookahead + 1
                    window_len = end - start
                    target_local = target - start

                    in_s = start - self._w_in_offset
                    in_e = end - self._w_in_offset
                    window_data: Dict[str, Any] = {
                        "human_imu": self._w_in_human[:, in_s:in_e],
                        "obj_imu": self._w_in_obj[:, in_s:in_e],
                        "v_init": self._w_init_tensors["v_init"],
                        "p_init": self._w_init_tensors["p_init"],
                        "trans_init": self._w_init_tensors["trans_init"],
                        "obj_trans_init": self._w_init_tensors["obj_trans_init"],
                        "obj_vel_init": self._w_init_tensors["obj_vel_init"],
                        "hand_vel_glb_init": self._w_init_tensors["hand_vel_glb_init"],
                        "contact_init": self._w_init_tensors["contact_init"],
                        "has_object": self._w_init_tensors["has_object"],
                        "body_model_type": "smplh",
                    }
                    start_h = start - self._w_hist_offset
                    target_h = target - self._w_hist_offset

                    if start > 0:
                        window_data = update_data_inits_from_history(
                            window_data,
                            model._stage1_history_for_inits(self._w_hist),
                            index=start_h - 1,
                            contact_index=start_h,
                            trans_index=start_h,
                            obj_vel_diff_frames=int(
                                getattr(model.cfg, "online_obj_vel_init_diff_frames", 0) or 0
                            ),
                            hp_init_smoothing=getattr(
                                model.human_pose_module, "smooth_history_init", None
                            ),
                            fps=float(getattr(model.cfg, "frame_rate", FRAME_RATE)),
                        )

                    pub_frame = self._step_single_window(
                        model=model,
                        window_data=window_data,
                        window_len=window_len,
                        target_local=target_local,
                        start_h=start_h,
                        target_h=target_h,
                        run_ot=run_ot,
                        refine_human=refine_human,
                        use_cuda_graph=(
                            start > 0
                            and self._w_graph_calls is not None
                            and window_len == self.online_window + self.online_lookahead
                        ),
                    )
                    # Append single published frame & enforce bounded rolling history length
                    self._w_hist = concat_time_dicts([self._w_hist, pub_frame])
                    self._w_hist_len += 1
                    if self._w_hist_len > self._hist_keep:
                        trim_h = self._w_hist_len - self._hist_keep
                        self._w_hist = slice_time_dict(
                            self._w_hist, trim_h, self._w_hist_len, 1, self._w_hist_len
                        )
                        self._w_hist_offset += trim_h
                        self._w_hist_len = self._hist_keep

                    pred_human, pred_obj_pos, pred_contact = self._extract_published_outputs(
                        model,
                        pub_frame,
                        window_data["human_imu"],
                        target_local,
                        run_ot,
                        refine_human,
                    )

        step_ms = (time.perf_counter() - t0) * 1000.0
        self._w_n_pub += 1
        self._w_real_pub += 1
        gt_delayed, delayed_obj_quat = (
            self._w_gt_fifo.popleft() if self._w_gt_fifo else (None, None)
        )

        with self._lock:
            if gen != self._session_gen or not self._active:
                return
            self._warmup_frames = self.warmup_target
            self._frames_emitted = self._w_real_pub
            self._step_ms = step_ms
            self._status = "running"
            self._error = None
            self._pred_human = pred_human
            self._pred_obj_pos = pred_obj_pos
            self._pred_obj_quat_xyzw = delayed_obj_quat if run_ot else None
            self._pred_contact = pred_contact
            self._gt_human_delayed = gt_delayed
