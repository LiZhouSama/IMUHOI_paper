"""Allow-listed capture inputs, take lookup, video decoding and SMPL-H reconstruction.

Zero-IMU contract
-----------------
``load_strict_visual_inputs`` is the only function in this package that opens a capture ``.pt``.
A ``torch.save`` archive stores every tensor payload as a separate zip member. The loader parses the
pickled structure with inert tensor references and then reads only the zip members that belong to
allow-listed keys. Object-IMU, anchor, contact and calibration payloads are never read from disk.

The opt-in ``allow_tb100_rot`` adds exactly one entry, the calibrated object rotation ``obj_rot``. It carries no
translation: every position, velocity, acceleration and contact entry stays unread in this mode as well.
"""

from __future__ import annotations

import json
import pickle
import subprocess
import zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_ROOT = REPO_ROOT / "demo"
MANIFEST_PATH = DEMO_ROOT / "captures" / "videos" / "capture_trimmed" / "alignment_manifest.json"
OUTPUT_ROOT = DEMO_ROOT / "captures" / "visual_gt_poses"
SMPLH_NEUTRAL_PATH = REPO_ROOT / "datasets" / "smpl_models" / "smplh" / "neutral" / "model.npz"

PT_FPS = 30.0
VIDEO_FPS = 60.0

# ---------------------------------------------------------------------------------------------
# Strict allow-list
# ---------------------------------------------------------------------------------------------

ALLOWED_TENSOR_KEYS: Tuple[str, ...] = (
    "local_quats_xyzw",               # [T, 52, 4] Xsens SMPL-H local rotations
    "trans",                          # [T, 3] SMPL-H root translation
    "position_global_full_gt_world",  # [T, 24, 3] joints 0-21 plus left and right palm
    "rotation_global",                # [T, 24, 3, 3] global joint rotations
)
ALLOWED_META_KEYS: Tuple[str, ...] = (
    "num_frames", "fps", "seq_name", "obj_name", "obj_mesh_path", "obj_mesh_scale",
)
ALLOWED_KEYS: Tuple[str, ...] = ALLOWED_TENSOR_KEYS + ALLOWED_META_KEYS
TB100_ROT_KEY = "obj_rot"             # [T, 3, 3] R_WO of the native mesh frame {O}, read on request only

_STORAGE_DTYPES = {
    "DoubleStorage": np.float64, "FloatStorage": np.float32, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class StrictInputError(RuntimeError):
    """Raised when a capture file violates the allow-list contract."""


class _StorageRef:
    """Handle of an unread storage. Holds the zip member name, never the payload."""

    __slots__ = ("dtype_name", "key", "numel")

    def __init__(self, dtype_name: str, key: str, numel: int):
        self.dtype_name, self.key, self.numel = dtype_name, key, int(numel)


class _TensorRef:
    """Unread tensor described by its storage handle, offset, shape and strides."""

    __slots__ = ("storage", "offset", "shape", "stride")

    def __init__(self, storage: _StorageRef, offset: int, shape: Sequence[int], stride: Sequence[int]):
        self.storage, self.offset = storage, int(offset)
        self.shape, self.stride = tuple(int(v) for v in shape), tuple(int(v) for v in stride)


class _Inert:
    """Side-effect-free stand-in for every class outside the tensor protocol."""

    def __init__(self, *args: Any, **kwargs: Any):
        pass

    def __setstate__(self, state: Any) -> None:
        pass

    def __call__(self, *args: Any, **kwargs: Any) -> "_Inert":
        return self


def _rebuild_ref(storage: _StorageRef, offset: int, size: Sequence[int], stride: Sequence[int], *_: Any) -> _TensorRef:
    return _TensorRef(storage, offset, size, stride)


class _StructureUnpickler(pickle.Unpickler):
    """Parses the archive structure without reading payloads or importing foreign code."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2"):
            return _rebuild_ref
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module in ("torch", "torch.storage") and name.endswith("Storage"):
            return name
        return _Inert

    def persistent_load(self, pid: Any) -> _StorageRef:
        _, storage_type, key, _, numel = pid
        return _StorageRef(storage_type if isinstance(storage_type, str) else "unsupported", str(key), numel)


@dataclass
class StrictLoadAudit:
    """Evidence of what was read. ``storages_read`` lists zip members, one per allow-listed tensor."""

    pt_path: str
    storages_read: Dict[str, str] = field(default_factory=dict)
    skipped_keys: List[str] = field(default_factory=list)


def _materialize(zf: zipfile.ZipFile, prefix: str, ref: _TensorRef) -> torch.Tensor:
    if ref.storage.dtype_name not in _STORAGE_DTYPES:
        raise StrictInputError("Unsupported storage type %r" % ref.storage.dtype_name)
    dtype = np.dtype(_STORAGE_DTYPES[ref.storage.dtype_name])
    buf = np.frombuffer(zf.read("%s/data/%s" % (prefix, ref.storage.key)), dtype=dtype)
    strides = tuple(s * dtype.itemsize for s in ref.stride)
    view = np.lib.stride_tricks.as_strided(buf[ref.offset:], shape=ref.shape, strides=strides, writeable=False)
    return torch.from_numpy(np.array(view, copy=True))


def _check_rotations(key: str, R: torch.Tensor) -> None:
    """Every ``R [T, 3, 3]`` must be a proper rotation. Non-finite values are rejected before."""
    R = R.double()
    drift = (R.transpose(1, 2) @ R - torch.eye(3, dtype=torch.float64)).flatten(1).norm(dim=1)
    if not bool(((drift < 1e-3) & (torch.det(R) > 0.99)).all()):
        raise StrictInputError("%s contains matrices outside SO(3)" % key)


def load_strict_visual_inputs_with_audit(pt_path: Union[str, Path],
                                         allow_tb100_rot: bool = False) -> Tuple[Dict[str, Any], StrictLoadAudit]:
    """Load allow-listed entries and return the audit trail of touched storages.

    ``allow_tb100_rot`` also reads ``obj_rot`` and nothing else.
    """
    tensor_keys = ALLOWED_TENSOR_KEYS + ((TB100_ROT_KEY,) if allow_tb100_rot else ())
    allowed_keys = tensor_keys + ALLOWED_META_KEYS
    path = Path(pt_path)
    if path.stem.endswith("_infer"):
        raise StrictInputError("Inference outputs are outside the visual contract: %s" % path.name)
    if not zipfile.is_zipfile(str(path)):
        raise StrictInputError("Expected a zip-format torch archive: %s" % path)

    audit = StrictLoadAudit(pt_path=str(path))
    out: Dict[str, Any] = {}
    with zipfile.ZipFile(str(path)) as zf:
        members = [n for n in zf.namelist() if n.endswith("/data.pkl")]
        if len(members) != 1:
            raise StrictInputError("Malformed torch archive: %s" % path)
        prefix = members[0][: -len("/data.pkl")]
        with zf.open(members[0]) as handle:
            structure = _StructureUnpickler(handle).load()
        if not isinstance(structure, dict):
            raise StrictInputError("Expected a dict capture export")
        audit.skipped_keys = sorted(str(k) for k in structure if k not in allowed_keys)
        refs = {k: structure[k] for k in allowed_keys if k in structure}
        del structure

        missing = [k for k in allowed_keys if k not in refs]
        if missing:
            raise StrictInputError("Capture %s lacks %s" % (path.name, missing))
        for key in tensor_keys:
            if not isinstance(refs[key], _TensorRef):
                raise StrictInputError("%s is not a tensor" % key)
            out[key] = _materialize(zf, prefix, refs[key]).float()
            audit.storages_read[key] = refs[key].storage.key
        for key in ALLOWED_META_KEYS:
            value = refs[key]
            if isinstance(value, _TensorRef):
                audit.storages_read[key] = value.storage.key
                value = _materialize(zf, prefix, value).item()
            if not isinstance(value, (str, int, float)):
                raise StrictInputError("%s has unsupported type %s" % (key, type(value).__name__))
            out[key] = value

    T = int(out["num_frames"])
    expected = {"local_quats_xyzw": (T, 52, 4), "trans": (T, 3),
                "position_global_full_gt_world": (T, 24, 3), "rotation_global": (T, 24, 3, 3), TB100_ROT_KEY: (T, 3, 3)}
    for key in tensor_keys:
        if tuple(out[key].shape) != expected[key]:
            raise StrictInputError("%s has shape %s, expected %s" % (key, tuple(out[key].shape), expected[key]))
        if not bool(torch.isfinite(out[key]).all()):
            raise StrictInputError("%s contains non-finite values" % key)
    if allow_tb100_rot:
        _check_rotations(TB100_ROT_KEY, out[TB100_ROT_KEY])
    out["num_frames"], out["fps"] = T, float(out["fps"])
    out["obj_mesh_scale"] = float(out["obj_mesh_scale"])
    return out, audit


def load_strict_visual_inputs(pt_path: Union[str, Path], allow_tb100_rot: bool = False) -> Dict[str, Any]:
    """Return only the allow-listed human tensors and mesh metadata of a capture export, plus ``obj_rot`` on request."""
    return load_strict_visual_inputs_with_audit(pt_path, allow_tb100_rot)[0]


# ---------------------------------------------------------------------------------------------
# Take lookup
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TakeEntry:
    """Files and timing of one synchronised take. ``video_*`` seconds refer to the raw source video."""

    seq_name: str
    take_id: str
    obj_cls: str
    num_frames: int
    pt_path: Path
    trimmed_mp4: Path
    source_video: Path
    source_start_s: float
    source_end_s: float

    @property
    def stem(self) -> str:
        return "%s__%s" % (self.seq_name, self.take_id)


def _entry_from_row(row: Dict[str, Any]) -> TakeEntry:
    return TakeEntry(
        seq_name=str(row["seq_name"]), take_id=str(row["take_id"]), obj_cls=str(row["obj_cls"]),
        num_frames=int(row["num_frames"]), pt_path=REPO_ROOT / row["pt_path"],
        trimmed_mp4=REPO_ROOT / row["trimmed_video"], source_video=REPO_ROOT / row["source_video_path"],
        source_start_s=float(row["t_vid_start_s"]), source_end_s=float(row["t_vid_end_s"]),
    )


def list_takes(manifest_path: Path = MANIFEST_PATH) -> List[TakeEntry]:
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return [_entry_from_row(row) for row in data["takes"]]


def resolve_take(query: str, manifest_path: Path = MANIFEST_PATH) -> TakeEntry:
    """Find a take by ``seq_name`` or ``take_id``."""
    matches = [t for t in list_takes(manifest_path) if query in (t.seq_name, t.take_id)]
    if len(matches) != 1:
        raise ValueError("Take %r matches %d manifest entries" % (query, len(matches)))
    return matches[0]


def resolve_mesh_path(mesh_ref: str) -> Path:
    path = Path(mesh_ref)
    path = path if path.is_absolute() else REPO_ROOT / path
    if not path.is_file():
        raise FileNotFoundError("Object mesh not found: %s" % path)
    return path


# ---------------------------------------------------------------------------------------------
# Video decoding (addressed by capture frame index)
# ---------------------------------------------------------------------------------------------

def pt_to_video_index(frame_idx: Union[int, np.ndarray], time_offset_s: float = 0.0) -> Union[int, np.ndarray]:
    """Map a 30 Hz capture frame to the 60 Hz frame index of the trimmed CFR video."""
    idx = np.rint((np.asarray(frame_idx, dtype=np.float64) / PT_FPS + time_offset_s) * VIDEO_FPS).astype(np.int64)
    return int(idx) if np.ndim(frame_idx) == 0 else idx


def probe_frame_count(video: Path) -> int:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
        "-of", "default=nokey=1:noprint_wrappers=1", str(video)])
    return int(out.decode().split()[0])


def iter_video_frames(
    video: Path,
    frame_indices: Sequence[int],
    time_offset_s: float = 0.0,
    size: Tuple[int, int] = (1920, 1080),
) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield ``(capture_frame, RGB uint8 image)`` in ascending order from one sequential decode.

    Requests outside the encoded range hold the nearest valid frame.
    """
    frames = sorted(set(int(i) for i in frame_indices))
    if not frames:
        return
    n_video = probe_frame_count(video)
    wanted = np.clip(pt_to_video_index(np.asarray(frames), time_offset_s), 0, n_video - 1)
    unique = np.unique(wanted)
    steps = np.diff(unique)
    if len(unique) > 1 and np.all(steps == steps[0]):
        expr = "between(n,%d,%d)*not(mod(n-%d,%d))" % (unique[0], unique[-1], unique[0], steps[0])
    else:
        expr = "+".join("eq(n,%d)" % n for n in unique)
    w, h = size
    cmd = ["ffmpeg", "-v", "error", "-threads", "8", "-i", str(video),
           "-vf", "select='%s',scale=%d:%d:flags=area" % (expr, w, h), "-vsync", "0",
           "-frames:v", str(len(unique)), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 2)
    assert proc.stdout is not None
    cursor = 0
    try:
        for n in unique:
            buf = proc.stdout.read(w * h * 3)
            if len(buf) != w * h * 3:
                raise RuntimeError("Short decode of %s at 60 Hz frame %d" % (video.name, n))
            image = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            while cursor < len(frames) and wanted[cursor] == n:
                yield frames[cursor], image.copy()
                cursor += 1
    finally:
        proc.stdout.close()
        proc.terminate()
        proc.wait()


def read_video_frames(video: Path, frame_indices: Sequence[int], time_offset_s: float = 0.0,
                      size: Tuple[int, int] = (1920, 1080)) -> Dict[int, np.ndarray]:
    return dict(iter_video_frames(video, frame_indices, time_offset_s, size))


def grab_source_frames(video: Path, times_s: Sequence[float], size: Tuple[int, int] = (1920, 1080),
                       workers: int = 6) -> np.ndarray:
    """Decode sparse frames of a long raw video with parallel keyframe seeks. Returns ``[N, H, W, 3]``."""
    w, h = size

    def one(t: float) -> Optional[np.ndarray]:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-threads", "2", "-ss", "%.4f" % max(0.0, t), "-i", str(video),
             "-frames:v", "1", "-vf", "scale=%d:%d:flags=area" % (w, h), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE, check=True).stdout
        return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3) if len(raw) == w * h * 3 else None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = [f for f in pool.map(one, times_s) if f is not None]
    if not frames:
        raise RuntimeError("No frame decoded from %s" % video)
    return np.stack(frames)


def probe_duration_s(video: Path) -> float:
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                   "-of", "default=nokey=1:noprint_wrappers=1", str(video)])
    return float(out.decode().split()[0])


def temporal_median(frames: np.ndarray, rows: int = 120) -> np.ndarray:
    """Pixel-wise median over ``[N, H, W, 3]`` evaluated in row blocks to bound memory."""
    out = np.empty(frames.shape[1:], dtype=np.uint8)
    for r in range(0, frames.shape[1], rows):
        out[r:r + rows] = np.median(frames[:, r:r + rows], axis=0)
    return out


def load_video_median_plate(source_video: Path, cache_dir: Path, num_samples: int = 60) -> np.ndarray:
    """Temporal median of the raw static-tripod video, cached once per source video (RGB)."""
    import cv2

    cache = Path(cache_dir) / ("%s_median_plate.png" % Path(source_video).stem)
    if cache.is_file():
        return cv2.cvtColor(cv2.imread(str(cache)), cv2.COLOR_BGR2RGB)
    duration = probe_duration_s(source_video)
    plate = temporal_median(grab_source_frames(source_video, np.linspace(2.0, duration - 2.0, num_samples)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cache), cv2.cvtColor(plate, cv2.COLOR_RGB2BGR))
    return plate


# ---------------------------------------------------------------------------------------------
# SMPL-H reconstruction
# ---------------------------------------------------------------------------------------------

def quats_to_axis_angle(local_quats_xyzw: np.ndarray) -> np.ndarray:
    """``[T, 52, 4]`` xyzw quaternions to ``[T, 52, 3]`` rotation vectors. Zero quaternions map to identity."""
    q = np.asarray(local_quats_xyzw, dtype=np.float64).reshape(-1, 4)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(norm > 1e-8, q / np.maximum(norm, 1e-8), np.array([0.0, 0.0, 0.0, 1.0]))
    return Rotation.from_quat(q).as_rotvec().reshape(local_quats_xyzw.shape[0], -1, 3).astype(np.float32)


@dataclass
class HumanMotion:
    """Xsens SMPL-H motion in the Y-up capture world."""

    verts: np.ndarray      # [T, 6890, 3]
    faces: np.ndarray      # [F, 3]
    joints52: np.ndarray   # [T, 52, 3] SMPL-H joints including fingers
    joints24: np.ndarray   # [T, 24, 3] capture joints (0-21 body, 22-23 palms)
    rot24: np.ndarray      # [T, 24, 3, 3]

    @property
    def num_frames(self) -> int:
        return int(self.verts.shape[0])


def build_human_motion(inputs: Dict[str, Any], device: torch.device, batch_size: int = 256) -> HumanMotion:
    """Pose the neutral SMPL-H body exactly as ``demo/scripts/render_online_vis.py`` does."""
    from human_body_prior.body_model.body_model import BodyModel

    aa = quats_to_axis_angle(inputs["local_quats_xyzw"].numpy())
    trans = inputs["trans"].numpy().astype(np.float32)
    T = aa.shape[0]
    body = BodyModel(bm_fname=str(SMPLH_NEUTRAL_PATH), num_betas=16).to(device).eval()
    verts = np.empty((T, 6890, 3), dtype=np.float32)
    joints = np.empty((T, 52, 3), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, T, batch_size):
            a = torch.from_numpy(aa[s:s + batch_size]).to(device)
            n = a.shape[0]
            out = body(root_orient=a[:, 0], pose_body=a[:, 1:22].reshape(n, 63), pose_hand=a[:, 22:].reshape(n, 90),
                       trans=torch.from_numpy(trans[s:s + batch_size]).to(device))
            verts[s:s + n] = out.v.cpu().numpy()
            joints[s:s + n] = out.Jtr[:, :52].cpu().numpy()
    faces = body.f.cpu().numpy().astype(np.int64)
    joints24 = inputs["position_global_full_gt_world"].numpy()
    fk_err = float(np.abs(joints[:, :22] - joints24[:, :22]).max())
    if fk_err > 5e-3:
        raise StrictInputError("SMPL-H FK disagrees with exported joints by %.4f m" % fk_err)
    return HumanMotion(verts=verts, faces=faces, joints52=joints, joints24=joints24,
                       rot24=inputs["rotation_global"].numpy())
