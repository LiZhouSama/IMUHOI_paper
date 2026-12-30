from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "datasets/smpl_models/smplh/neutral/model.npz"
JOINT_NAMES = (
    "pelvis left_hip right_hip spine1 left_knee right_knee spine2 left_ankle "
    "right_ankle spine3 left_foot right_foot neck left_collar right_collar head "
    "left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist"
).split() + [
    "%s_%s%d" % (side, finger, k)
    for side in ("left", "right")
    for finger in ("index", "middle", "pinky", "ring", "thumb")
    for k in (1, 2, 3)
]


def resolve_model_path(model_path):
    path = Path(model_path or DEFAULT_MODEL).expanduser()
    for candidate in (path, ROOT / path):
        if candidate.is_dir():
            candidate = candidate / "model.npz"
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("SMPL-H neutral NPZ missing: %s" % path)


@lru_cache(maxsize=3)
def _load_arrays(path, modified_ns):
    # Numeric arrays only. Never unpickle a user-supplied model.
    with np.load(path, allow_pickle=False) as model:
        vertices = np.asarray(model["v_template"], dtype=np.float32)
        faces = np.asarray(model["f"], dtype=np.int32)
        regressor = np.asarray(model["J_regressor"], dtype=np.float64)
        parents = np.asarray(model["kintree_table"][0], dtype=np.int64).copy()
        weights = np.asarray(model["weights"], dtype=np.float32)
    parents[0] = -1
    if (parents.shape != (52,) or np.any(parents[1:] < 0)
            or np.any(parents[1:] >= np.arange(1, 52))
            or regressor.shape != (52, len(vertices)) or weights.shape != regressor.T.shape
            or vertices.shape[1:] != (3,) or faces.shape[1:] != (3,)
            or np.any(faces < 0) or np.any(faces >= len(vertices))):
        raise ValueError("Expected a topologically ordered 52-joint SMPL-H model")
    joints = (regressor @ vertices).astype(np.float32)
    if (not np.isfinite(joints).all() or not np.isfinite(weights).all()
            or np.any(weights < 0) or np.any(weights.max(axis=1) <= 0)):
        raise ValueError("Invalid SMPL-H rest joints or skinning weights")
    indices = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    top = np.take_along_axis(weights, indices, axis=1)
    top /= top.sum(axis=1, keepdims=True)
    return dict(vertices=vertices, faces=faces, joints_rest=joints, parents=parents,
                skin_indices=indices.astype(np.uint16), skin_weights=top)


def template_arrays(model_path):
    path = resolve_model_path(model_path)
    return _load_arrays(path, path.stat().st_mtime_ns)


def load_smplh_template(model_path: str = DEFAULT_MODEL) -> dict:
    """Return JSON-native buffers. Typed arrays are kept cached for FK."""
    data = {key: value.tolist() for key, value in template_arrays(model_path).items()}
    data.update(palm_indices=[25, 40], sensor_joint_indices=[0, 4, 5, 15, 18, 19],
                joint_names=list(JOINT_NAMES))
    return data
