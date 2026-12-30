"""Stage 2: visible object masks and metric monocular depth on keyframes.

The camera is static, so the object is the only thing besides the subject that changes the room. Masks follow
from this in three steps.

1. Exposure. Phone video applies local tone mapping. A robust low-frequency log-gain field maps every keyframe to
   one reference before any comparison with the background.
2. Rest phases. The object is always next to a hand while it moves, so the room without it is what a pixel shows while
   no hand is near. A resting object toggles its image region between that plate and a second lasting appearance. The
   take is then split into carried and resting spans by three facts: the object exists once, it changes its state only
   when a hand is at the place, and light and shadow are no object.
3. Masks. SAM segments one rest mask per rest phase and one crop around the hands per carrying keyframe. Prompts are
   plate differences outside the subject. An appearance model of the object ranks regions and SAM proposals.

The subject is removed with an image-based instance mask. The rendered SMPL-H body supplies metric depth and
occlusion order, but its outline deviates from the real outline by centimetres and it covers objects that are
carried in front of the torso.

Depth Anything V2 predicts inverse depth up to an affine map. The static room ties all keyframes to one common map,
and the rendered body depth over the whole walking range fixes the metric scale.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .camera_calib import IMAGE_H, IMAGE_W, CameraCalibration, rasterize_depth, scale_intrinsics
from .inputs import HumanMotion, TakeEntry, iter_video_frames, load_video_median_plate

LOG = logging.getLogger("visual_gt")

SAM_MODEL = "facebook/sam-vit-base"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Base-hf"
CACHE_VERSION = 2

KIND_NONE, KIND_HELD, KIND_REST = 0, 1, 2


@dataclass
class ObjectObservations:
    """Per-keyframe evidence at working resolution ``(H, W)``."""

    frames: np.ndarray           # [K] capture frame indices
    K_work: np.ndarray           # [3, 3]
    obj_soft: np.ndarray         # [K, H, W] uint8 object coverage, 255 = fully covered pixel
    mask_conf: np.ndarray        # [K] in [0, 1], 0 = object not observed
    kind: np.ndarray             # [K] KIND_HELD (in the hands, possibly hidden), KIND_REST or KIND_NONE (whereabouts unknown)
    rest_id: np.ndarray          # [K] rest phase of the object, -1 while carried or unknown
    person_mask: np.ndarray      # [K, H, W] bool, image-based subject
    human_depth_m: np.ndarray    # [K, H, W] float32 rendered SMPL-H depth, 0 = background
    depth_m: np.ndarray          # [K, H, W] float32 metric-aligned monocular depth
    palms_uv: np.ndarray         # [K, 2, 2] projected Xsens palms in working pixels
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def image_size(self) -> Tuple[int, int]:
        return int(self.obj_soft.shape[1]), int(self.obj_soft.shape[2])

    @property
    def obj_mask(self) -> np.ndarray:
        return self.obj_soft >= 128

    @property
    def human_mask(self) -> np.ndarray:
        """Rendered SMPL-H silhouette."""
        return self.human_depth_m > 0

    @property
    def human_occ_mask(self) -> np.ndarray:
        """Pixels that show the subject. Whatever lies behind them is unobservable."""
        return self.person_mask & ~self.obj_mask


# ---------------------------------------------------------------------------------------------
# Small image helpers
# ---------------------------------------------------------------------------------------------

def _nanmedian(x: torch.Tensor, valid: torch.Tensor, dim: int = 0) -> torch.Tensor:
    return torch.nanmedian(torch.where(valid, x, torch.full_like(x, float("nan"))), dim=dim).values


def _temporal_median(x: torch.Tensor, valid: torch.Tensor, max_samples: int = 160, rows: int = 45) -> torch.Tensor:
    """Median over the first axis of ``[K, H, W, C]`` or ``[K, H, W]`` where ``valid [K, H, W]``, NaN if never valid.

    Row blocks and temporal subsampling bound the temporary memory of the sort.
    """
    step = max(1, int(np.ceil(x.shape[0] / max_samples)))
    x, valid = x[::step], valid[::step]
    out = []
    for r in range(0, x.shape[1], rows):
        block, ok = x[:, r:r + rows].float(), valid[:, r:r + rows]
        out.append(_nanmedian(block, ok[..., None].expand_as(block) if block.dim() == 4 else ok))
    return torch.cat(out)


def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    return F.max_pool2d(mask[:, None].float(), 2 * radius + 1, 1, radius)[:, 0] > 0


def _erode(mask: torch.Tensor, radius: int) -> torch.Tensor:
    return ~_dilate(~mask, radius)


def _gauss_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Unnormalised separable Gaussian over the last two axes."""
    def kernel(n: int) -> torch.Tensor:
        i = torch.arange(n, device=x.device, dtype=x.dtype)
        return torch.exp(-0.5 * ((i[:, None] - i[None]) / sigma) ** 2)

    return kernel(x.shape[-2]) @ x @ kernel(x.shape[-1])


def _components(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """8-connected labels and pixel areas, label 0 is background."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA].copy()
    area[0] = 0
    return labels, area


def _poles(mask: np.ndarray, count: int) -> List[Tuple[int, int]]:
    """Well separated interior points ``(x, y)``: repeated maxima of the distance transform."""
    m = mask.astype(np.uint8).copy()
    out: List[Tuple[int, int]] = []
    for _ in range(count):
        d = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        y, x = np.unravel_index(int(d.argmax()), d.shape)
        if d[y, x] < 1.0:
            break
        out.append((int(x), int(y)))
        cv2.circle(m, (int(x), int(y)), max(2, int(1.2 * d[y, x])), 0, -1)
    return out


def _to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """sRGB ``[..., 3]`` in [0, 255] to CIE LAB."""
    c = (rgb / 255.0).clamp(0.0, 1.0)
    lin = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = torch.tensor([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169],
                      [0.019334, 0.119193, 0.950227]], device=rgb.device, dtype=rgb.dtype)
    xyz = lin @ m.T / torch.tensor([0.950456, 1.0, 1.088754], device=rgb.device, dtype=rgb.dtype)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-6) ** (1.0 / 3.0), 7.787 * xyz + 16.0 / 116.0)
    return torch.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], -1)


def _lab_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = a - b
    return torch.sqrt(0.49 * d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def _lab_change(a: torch.Tensor, b: torch.Tensor, gain: Tuple[float, float] = (0.75, 1.08)) -> torch.Tensor:
    """LAB distance that ignores a grey change of illumination.

    A factor ``g`` on the light scales ``(L + 16, a, b)`` by ``g ** (1 / 3)``. The best factor within ``gain`` is removed from
    each pixel, so a shadow (down to 40 % of the light) or a brighter exposure does not count as a change of the scene.
    """
    offset = torch.tensor([16.0, 0.0, 0.0], device=a.device, dtype=a.dtype)
    p, q = a + offset, b + offset
    scale = ((p * q).sum(-1) / (q * q).sum(-1).clamp(min=1e-6)).clamp(*gain)
    return _lab_distance(p, scale[..., None] * q)


def _load_pretrained(cls: Any, name: str) -> Any:
    """Weights from the local Hugging Face cache. The hub is contacted only if they are missing."""
    try:
        return cls.from_pretrained(name, local_files_only=True)
    except OSError:
        return cls.from_pretrained(name)


# ---------------------------------------------------------------------------------------------
# Decoding, body rendering and instance segmentation
# ---------------------------------------------------------------------------------------------

class KeyframeStore:
    """Undistorted full-resolution keyframes, JPEG-coded in memory (about 0.5 MB each)."""

    def __init__(self, take: TakeEntry, calib: CameraCalibration, frames: Sequence[int]):
        self.frames = [int(f) for f in frames]
        self._slot = {f: i for i, f in enumerate(self.frames)}
        map1, map2 = calib.undistort_maps()
        self._codes: List[np.ndarray] = []
        for _, image in iter_video_frames(take.trimmed_mp4, self.frames, calib.time_offset_s):
            image = cv2.remap(image, map1, map2, cv2.INTER_LINEAR)
            self._codes.append(cv2.imencode(".jpg", image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1])

    def __len__(self) -> int:
        return len(self.frames)

    def full(self, index: int) -> np.ndarray:
        return cv2.imdecode(self._codes[index], cv2.IMREAD_COLOR)[..., ::-1]

    def by_frame(self, frame: int) -> np.ndarray:
        return self.full(self._slot[int(frame)])


def render_human_depth(motion: HumanMotion, calib: CameraCalibration, frames: np.ndarray, K_work: np.ndarray,
                       size: Tuple[int, int], device: torch.device, chunk: int = 32) -> np.ndarray:
    """Metric z-buffer ``[K, H, W]`` of the posed SMPL-H body."""
    faces = torch.from_numpy(motion.faces).to(device)
    K = torch.from_numpy(K_work).float().to(device)[None]
    R = torch.from_numpy(calib.R_cw).float().to(device)[None]
    t = torch.from_numpy(calib.t_cw_frames[frames]).float()
    out = np.empty((len(frames),) + tuple(size), dtype=np.float32)
    for s in range(0, len(frames), chunk):
        verts = torch.from_numpy(motion.verts[frames[s:s + chunk]]).to(device)
        out[s:s + chunk] = rasterize_depth(verts, faces, K, R, t[s:s + chunk].to(device), size).cpu().numpy()
    return out


def segment_subject(images: np.ndarray, body_mask: np.ndarray, device: torch.device) -> np.ndarray:
    """Coverage ``[K, H, W]`` uint8 of the person instance that best overlaps the rendered body."""
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1, box_score_thresh=0.4,
                                     box_detections_per_img=12, min_size=600, max_size=1067).to(device).eval()
    size = body_mask.shape[1:]
    out = np.zeros(body_mask.shape, dtype=np.uint8)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        for i, image in enumerate(images):
            pred = model([torch.from_numpy(image).to(device).permute(2, 0, 1).float() / 255.0])[0]
            masks = pred["masks"][pred["labels"] == 1]
            if len(masks) == 0:
                continue
            masks = F.interpolate(masks.float(), size, mode="area")[:, 0]
            body = torch.from_numpy(body_mask[i]).to(device)
            inter = ((masks > 0.5) & body).flatten(1).sum(1).float()
            union = ((masks > 0.5) | body).flatten(1).sum(1).clamp(min=1)
            iou = inter / union
            best = int(iou.argmax())
            if float(iou[best]) > 0.2:
                out[i] = (masks[best] * 255.0).round().byte().cpu().numpy()
    del model
    return out


# ---------------------------------------------------------------------------------------------
# Monocular depth
# ---------------------------------------------------------------------------------------------

def predict_relative_depth(images: np.ndarray, size: Tuple[int, int], device: torch.device,
                           net_size: Tuple[int, int] = (392, 700), batch: int = 4) -> torch.Tensor:
    """Relative inverse depth ``[K, H, W]`` (larger is closer) from Depth Anything V2."""
    from transformers import DepthAnythingForDepthEstimation

    model = _load_pretrained(DepthAnythingForDepthEstimation, DEPTH_MODEL).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in range(0, len(images), batch):
            x = torch.from_numpy(images[s:s + batch]).to(device).permute(0, 3, 1, 2).float() / 255.0
            x = (F.interpolate(x, net_size, mode="bicubic", align_corners=False).clamp(0.0, 1.0) - mean) / std
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                d = model(pixel_values=x).predicted_depth
            out.append(F.interpolate(d.float()[:, None], size, mode="area")[:, 0])
    del model
    return torch.cat(out)


def _robust_affine(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, iters: int = 12) -> Tuple[torch.Tensor, torch.Tensor]:
    """Huber regression ``y = a x + b`` for every row of ``[B, N]``. The scale follows the residual MAD."""
    r_w = w.clone()
    a = b = None
    for _ in range(iters):
        s = r_w.sum(1).clamp(min=1e-6)
        mx, my = (r_w * x).sum(1) / s, (r_w * y).sum(1) / s
        cx, cy = x - mx[:, None], y - my[:, None]
        a = (r_w * cx * cy).sum(1) / (r_w * cx * cx).sum(1).clamp(min=1e-9)
        b = my - a * mx
        r = (y - a[:, None] * x - b[:, None]).abs()
        mad = _nanmedian(r, w > 0, dim=1).clamp(min=1e-6)
        r_w = w * (1.5 * mad[:, None] / r.clamp(min=1e-9)).clamp(max=1.0)
    return a, b


def calibrate_metric_depth(d_rel: torch.Tensor, human_depth: torch.Tensor, person: torch.Tensor,
                           keyframe_dt: float, smooth_s: float = 0.6) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Convert relative inverse depth to metres: ``1 / D = a_t d_rel + b_t``.

    A single frame constrains the two parameters poorly because the body spans a few decimetres of depth. The static
    room therefore maps all frames to one reference first (large depth range). One global pair ``(a, b)`` is then
    regressed on the body over all frames, and the per-frame body residual enters ``b_t`` after temporal smoothing.
    """
    K = d_rel.shape[0]
    room = ~_dilate(person | (human_depth > 0), 6)
    ys = torch.arange(2, d_rel.shape[1], 5, device=d_rel.device)
    xs = torch.arange(2, d_rel.shape[2], 5, device=d_rel.device)
    grid = d_rel[:, ys][:, :, xs].reshape(K, -1)
    valid = room[:, ys][:, :, xs].reshape(K, -1)
    alpha, beta = torch.ones(K, device=d_rel.device), torch.zeros(K, device=d_rel.device)
    for _ in range(3):
        ref = torch.nan_to_num(_nanmedian((grid - beta[:, None]) / alpha[:, None], valid))
        alpha, beta = _robust_affine(ref[None].expand(K, -1), grid, valid.float())
        alpha = alpha.clamp(min=1e-3)

    body = _erode(human_depth > 0, 2) & _erode(person, 2)
    norm = (d_rel - beta[:, None, None]) / alpha[:, None, None]
    gen = torch.Generator(device="cpu").manual_seed(0)
    xs_, ys_, owner = [], [], []
    for k in range(K):
        idx = body[k].flatten().nonzero()[:, 0]
        if len(idx) < 40:
            continue
        idx = idx[torch.randperm(len(idx), generator=gen)[:300].to(idx.device)]
        xs_.append(norm[k].flatten()[idx])
        ys_.append(1.0 / human_depth[k].flatten()[idx])
        owner.append(torch.full((len(idx),), k, device=idx.device))
    if not xs_:
        raise RuntimeError("The rendered body never overlaps the detected subject")
    x, y, own = torch.cat(xs_), torch.cat(ys_), torch.cat(owner)
    a, b = _robust_affine(x[None], y[None], torch.ones_like(x)[None])
    if float(a) <= 0:
        raise RuntimeError("Monocular depth is anti-correlated with the body depth")

    residual = y - a * x - b
    offset, weight = torch.zeros(K, device=x.device), torch.zeros(K, device=x.device)
    for k in own.unique().tolist():
        offset[k], weight[k] = residual[own == k].median(), 1.0
    i = torch.arange(K, device=x.device).float() * keyframe_dt
    kernel = torch.exp(-0.5 * ((i[:, None] - i[None]) / smooth_s) ** 2)
    offset = kernel @ (offset * weight) / (kernel @ weight).clamp(min=1e-6)

    a_t, b_t = a / alpha, b - a * beta / alpha + offset
    depth = 1.0 / (a_t[:, None, None] * d_rel + b_t[:, None, None]).clamp(min=1.0 / 15.0, max=1.0 / 0.3)
    err_global = (1.0 / (a * x + b).clamp(min=1.0 / 15.0) - 1.0 / y).abs()
    err = (1.0 / (a * x + b + offset[own]).clamp(min=1.0 / 15.0) - 1.0 / y).abs()
    diag = dict(depth_human_residual_median_m=float(err.median()), depth_human_residual_p90_m=float(err.quantile(0.9)),
                depth_human_residual_median_global_fit_m=float(err_global.median()),
                depth_scale_a=float(a), depth_shift_b=float(b),
                depth_human_range_m=[float(1.0 / y.max()), float(1.0 / y.min())])
    return depth, diag


# ---------------------------------------------------------------------------------------------
# Exposure normalisation
# ---------------------------------------------------------------------------------------------

def normalise_exposure(rgb: torch.Tensor, near_person: torch.Tensor, ref: torch.Tensor, chunk: int = 48) -> torch.Tensor:
    """Map frames ``[K, H, W, 3]`` to the tone of ``ref``.

    The log gain is a quadratic in image position and reference luminance plus a smooth residual field. Cauchy
    weights keep moved objects and shadows out of both fits.
    """
    device, (H, W), ds = rgb.device, ref.shape[:2], 4
    y, x = torch.meshgrid(torch.linspace(-1, 1, H, device=device), torch.linspace(-1, 1, W, device=device), indexing="ij")
    lum = torch.log(ref.mean(-1) + 8.0) - 4.5
    basis = torch.stack([torch.ones_like(x), x, y, x * x, x * y, y * y, lum, lum * lum, lum * x, lum * y], dim=-1)
    f = basis[::ds, ::ds]
    h, w = f.shape[:2]
    f = f.reshape(-1, basis.shape[-1])
    log_ref = torch.log(ref + 8.0)[::ds, ::ds].reshape(-1, 3)
    ridge = 1e-3 * torch.eye(f.shape[1], device=device)
    out = torch.empty_like(rgb)
    for s in range(0, len(rgb), chunk):
        lx = torch.log(rgb[s:s + chunk] + 8.0)
        n = len(lx)
        target = lx[:, ::ds, ::ds].reshape(n, -1, 3) - log_ref
        valid = (~near_person[s:s + chunk])[:, ::ds, ::ds].reshape(n, -1).float()
        wt, coef, res = valid, None, None
        for _ in range(6):
            g = f[None] * wt[..., None]
            coef = torch.linalg.solve(g.transpose(1, 2) @ f + ridge, g.transpose(1, 2) @ target)
            res = target - f @ coef
            wt = valid / (1.0 + (res.abs().mean(-1) / 0.03) ** 2)
        smooth = None
        for _ in range(3):
            q = wt.view(n, 1, h, w)
            smooth = _gauss_blur(res.transpose(1, 2).reshape(n, 3, h, w) * q, 7.0) / (_gauss_blur(q, 7.0) + 1e-2)
            wt = valid / (1.0 + ((res - smooth.flatten(2).transpose(1, 2)).abs().mean(-1) / 0.025) ** 2)
        gain = basis @ coef.unsqueeze(1) \
            + F.interpolate(smooth, (H, W), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        out[s:s + chunk] = (torch.exp(lx - gain) - 8.0).clamp(0.0, 255.0)
    return out


# ---------------------------------------------------------------------------------------------
# Object size prior
# ---------------------------------------------------------------------------------------------

def projected_area_range(surface_points: np.ndarray, num_views: int = 96, cells: int = 48) -> Tuple[float, float]:
    """5th and 95th percentile of the orthographic silhouette area (square metres) over viewing directions."""
    i = np.arange(num_views) + 0.5
    phi, theta = np.arccos(1.0 - i / num_views), np.pi * (1.0 + 5.0 ** 0.5) * i
    axes = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    pts = surface_points - surface_points.mean(axis=0)
    size = 2.0 * np.linalg.norm(pts, axis=1).max() / cells
    areas = []
    for z in axes:
        u = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        q = np.floor(np.stack([pts @ u, pts @ np.cross(z, u)], axis=1) / size).astype(int)
        areas.append(len(np.unique(q[:, 0] * 10000 + q[:, 1])) * size * size)
    return float(np.percentile(areas, 5)), float(np.percentile(areas, 95))


# ---------------------------------------------------------------------------------------------
# Rest phases
# ---------------------------------------------------------------------------------------------

@dataclass
class RestCandidate:
    """Image region with two lasting appearances, one of which may be the resting object."""

    region: np.ndarray          # [H, W] bool
    present_lab: torch.Tensor   # [H, W, 3] room with the object
    empty_lab: torch.Tensor     # [H, W, 3] room without it
    score: np.ndarray           # [K] in [-1, 1]: +1 resting object, -1 empty room, 0 hidden or neither
    elsewhere: np.ndarray       # [K] in [0, 1]: foreground next to the hands that the region does not explain
    hand_gap: np.ndarray        # [K] metres in the image plane between the region and the closer palm


@dataclass
class RestPhase:
    """Keyframes ``[start, stop)`` in which the object lies still at one place."""

    start: int
    stop: int
    region: np.ndarray          # [H, W] bool
    empty_lab: torch.Tensor     # [H, W, 3]
    visible: np.ndarray         # [K] bool, keyframes of the phase that show at least a third of the region


def decode_rest_states(score: np.ndarray, elsewhere: np.ndarray, hand_gap: np.ndarray, reach_m: float,
                       conflict: float = 1.5, change_cost: float = 4.0, slack: int = 3) -> np.ndarray:
    """Whereabouts of the object ``[K]``: 0 = carried, ``i + 1`` = at rest at candidate ``i``. Inputs are ``[N, K]``.

    Viterbi decoding over exclusive states, because the object exists once. Foreground next to the hands speaks against
    every rest place that does not explain it. An object does not move by itself, so a phase starts and ends only while a
    palm is within ``reach_m`` of the place (within ``slack`` keyframes) and never jumps to another place.
    ``change_cost`` is the evidence, in fully visible keyframes, that a change of state has to earn.
    """
    N, K = score.shape
    gain = np.concatenate([np.zeros((1, K)), score - conflict * elsewhere])
    padded = np.pad(hand_gap, ((0, 0), (slack, slack)), mode="edge")
    closest = np.min([padded[:, i:i + K] for i in range(2 * slack + 1)], axis=0)
    # The small slope places a change that nobody sees at the moment when the hand is closest.
    cost = np.where(closest <= reach_m, change_cost + 0.5 * hand_gap / reach_m, np.inf)
    total, back = gain[:, 0].copy(), np.tile(np.arange(N + 1), (K, 1))
    for k in range(1, K):
        leave, enter = total[1:] - cost[:, k], total[0] - cost[:, k]
        best = total.copy()
        if leave.max() > total[0]:
            best[0], back[k, 0] = leave.max(), leave.argmax() + 1
        better = np.where(enter > total[1:])[0]
        best[better + 1], back[k, better + 1] = enter[better], 0
        total = best + gain[:, k]
    path = np.empty(K, dtype=np.int64)
    path[-1] = int(total.argmax())
    for k in range(K - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    return path


def _run_lengths(flags: np.ndarray) -> List[Tuple[int, int]]:
    """Half-open index runs where ``flags`` is true."""
    edge = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    return list(zip(np.where(edge == 1)[0].tolist(), np.where(edge == -1)[0].tolist()))


def _outline_contrast(alt: torch.Tensor, base: torch.Tensor, region: np.ndarray) -> Tuple[float, float]:
    """LAB step across the outline of ``region`` for the two appearances that ``region`` can take."""
    r = region.astype(np.uint8)
    inner = region & (cv2.erode(r, np.ones((3, 3), np.uint8)) == 0)
    k = np.ones((3, 3), np.uint8)
    outer = (cv2.dilate(r, k, iterations=2) > 0) & ~(cv2.dilate(r, k) > 0)
    oy, ox = np.where(outer)
    iy, ix = np.where(inner)
    nearest = ((oy[:, None] - iy[None]) ** 2 + (ox[:, None] - ix[None]) ** 2).argmin(axis=1)
    out = []
    for state in (alt, base):
        inside = state[iy[nearest], ix[nearest]]
        out.append(float(_lab_distance(inside, base[oy, ox]).median()))
    return out[0], out[1]


# ---------------------------------------------------------------------------------------------
# Appearance model
# ---------------------------------------------------------------------------------------------

class ColourModel:
    """Posterior of "object" given LAB colour, estimated from confident masks against their surroundings."""

    BINS = (12, 16, 16)

    def __init__(self, device: torch.device):
        self.obj = torch.zeros(self.BINS, device=device)
        self.rest = torch.zeros(self.BINS, device=device)
        self.table: Optional[torch.Tensor] = None

    def _index(self, lab: torch.Tensor) -> torch.Tensor:
        b = self.BINS
        l = (lab[..., 0] / 100.0 * b[0]).long().clamp(0, b[0] - 1)
        u = ((lab[..., 1] + 64.0) / 128.0 * b[1]).long().clamp(0, b[1] - 1)
        v = ((lab[..., 2] + 64.0) / 128.0 * b[2]).long().clamp(0, b[2] - 1)
        return (l * b[1] + u) * b[2] + v

    def add(self, lab: torch.Tensor, obj: torch.Tensor, other: torch.Tensor) -> None:
        for table, mask in ((self.obj, obj), (self.rest, other)):
            if int(mask.sum()) > 0:
                hist = torch.bincount(self._index(lab[mask]), minlength=table.numel()).float()
                table += (hist / hist.sum()).view(self.BINS)

    def fit(self) -> bool:
        if float(self.obj.sum()) <= 0:
            return False
        def smooth(t: torch.Tensor) -> torch.Tensor:
            t = t / t.sum().clamp(min=1e-6)
            for axis in range(3):
                pad = [0, 0, 0, 0, 0, 0]
                pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = 1
                q = F.pad(t[None, None], pad, mode="replicate")[0, 0]
                t = 0.25 * q.narrow(axis, 0, t.shape[axis]) + 0.5 * t + 0.25 * q.narrow(axis, 2, t.shape[axis])
            return t
        p, q = smooth(self.obj), smooth(self.rest)
        self.table = ((p + 1e-5) / (p + q + 2e-5)).flatten()
        return True

    def __call__(self, lab: torch.Tensor) -> torch.Tensor:
        if self.table is None:
            return torch.full(lab.shape[:-1], 0.5, device=lab.device)
        return self.table[self._index(lab)]


# ---------------------------------------------------------------------------------------------
# SAM
# ---------------------------------------------------------------------------------------------

@dataclass
class Crop:
    """Square working-resolution window ``[y0:y0+side, x0:x0+side]`` that is encoded at SAM resolution."""

    x0: int
    y0: int
    side: int

    @staticmethod
    def around(center: Sequence[float], side: float, size: Tuple[int, int]) -> "Crop":
        H, W = size
        s = int(np.clip(round(side), 40, min(H, W)))
        return Crop(int(np.clip(round(center[0] - s / 2), 0, W - s)), int(np.clip(round(center[1] - s / 2), 0, H - s)), s)

    def view(self, image: np.ndarray) -> np.ndarray:
        return image[self.y0:self.y0 + self.side, self.x0:self.x0 + self.side]


class SamSegmenter:
    """SAM on crops of full-resolution keyframes. Encodes once, decodes for any number of prompt sets."""

    SIZE = 1024

    def __init__(self, device: torch.device, work_scale: float):
        from transformers import SamModel, SamProcessor

        self.device, self.scale = device, work_scale
        self.model = _load_pretrained(SamModel, SAM_MODEL).to(device).eval()
        stats = _load_pretrained(SamProcessor, SAM_MODEL).image_processor
        self.mean = torch.tensor(stats.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(stats.image_std, device=device).view(1, 3, 1, 1)

    def encode(self, images: Sequence[np.ndarray], crops: Sequence[Crop]) -> torch.Tensor:
        batch = []
        for image, c in zip(images, crops):
            r = 1.0 / self.scale
            x0, y0, x1, y1 = [int(round(v * r)) for v in (c.x0, c.y0, c.x0 + c.side, c.y0 + c.side)]
            patch = cv2.resize(image[y0:y1, x0:x1], (self.SIZE, self.SIZE), interpolation=cv2.INTER_CUBIC)
            batch.append(torch.from_numpy(patch))
        x = torch.stack(batch).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            return self.model.get_image_embeddings((x - self.mean) / self.std).half()

    def decode(self, embedding: torch.Tensor, crop: Crop, positive: Sequence[Tuple[float, float]],
               negative: Sequence[Tuple[float, float]], box: Optional[Sequence[float]] = None
               ) -> Tuple[torch.Tensor, np.ndarray]:
        """Three proposals: 4x supersampled probabilities ``[3, 4 side, 4 side]`` and predicted IoU."""
        r = self.SIZE / float(crop.side)
        pts = [[(x - crop.x0 + 0.5) * r, (y - crop.y0 + 0.5) * r] for x, y in list(positive) + list(negative)]
        kwargs: Dict[str, Any] = dict(
            input_points=torch.tensor([[pts]], device=self.device, dtype=torch.float32),
            input_labels=torch.tensor([[[1] * len(positive) + [0] * len(negative)]], device=self.device))
        if box is not None:
            b = [(box[0] - crop.x0) * r, (box[1] - crop.y0) * r, (box[2] - crop.x0) * r, (box[3] - crop.y0) * r]
            kwargs["input_boxes"] = torch.tensor([[b]], device=self.device, dtype=torch.float32)
        with torch.no_grad():
            out = self.model(image_embeddings=embedding.float(), multimask_output=True, **kwargs)
        prob = F.interpolate(out.pred_masks[0, 0][None].float(), (4 * crop.side, 4 * crop.side), mode="bilinear",
                             align_corners=False)[0].sigmoid()
        return prob, out.iou_scores[0, 0].float().cpu().numpy()


# ---------------------------------------------------------------------------------------------
# Mask extraction
# ---------------------------------------------------------------------------------------------

class ObjectMasker:
    """Turns plate differences into SAM prompts and ranks SAM proposals with the evidence of each keyframe."""

    def __init__(self, store: KeyframeStore, rgb: torch.Tensor, person_soft: torch.Tensor, depth: torch.Tensor,
                 palms_uv: np.ndarray, palms_z: np.ndarray, focal: float, diameter: float,
                 area_range: Tuple[float, float], plate_hint: torch.Tensor, keyframe_dt: float, work_scale: float):
        self.store, self.palms_uv, self.palms_z = store, palms_uv, palms_z
        self.focal, self.diameter, self.area_range = focal, diameter, area_range
        self.dt, self.device = keyframe_dt, rgb.device
        self.K, self.H, self.W = rgb.shape[:3]
        self.person_soft = person_soft
        self.person = person_soft > 0.5
        self.near_person = _dilate(person_soft > 0.3, 6)
        self._open = ~_dilate(person_soft > 0.3, 2)
        self.sam = SamSegmenter(rgb.device, work_scale)
        self.colour = ColourModel(rgb.device)
        z = np.clip(palms_z.mean(1), 0.5, 12.0)
        self.metre_px = focal / z                                                # [K] pixels per metre at the hands
        yy, xx = torch.meshgrid(torch.arange(self.H, device=self.device), torch.arange(self.W, device=self.device),
                                indexing="ij")
        self._grid = torch.stack([xx, yy], dim=-1).float()

        # A carried object stays within reach of the hands. Where a pixel is often enough out of their reach, only those
        # keyframes enter the plate, which keeps an object that is held in front of the same spot for long out of it.
        clear = ~self.near_person
        away = clear & ~torch.stack([self.hand_distance(k) < self.reach() for k in range(self.K)])
        clear = torch.where(away.sum(0) >= max(10, 0.05 * self.K), away, clear)
        covered = ((~self.near_person).float().mean(0) < 0.1)[..., None]
        ref = torch.where(covered, plate_hint, torch.nan_to_num(_temporal_median(rgb, clear)))
        flat = normalise_exposure(rgb, self.near_person, ref)
        ref = torch.where(covered, ref, torch.nan_to_num(_temporal_median(flat, clear)))
        del flat, away
        self.rgb = normalise_exposure(rgb, self.near_person, ref).half()
        self.lab = torch.cat([_to_lab(F.avg_pool2d(F.pad(c.float().permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate"),
                                                   3, 1).permute(0, 2, 3, 1)).half() for c in self.rgb.split(32)])
        self.plate = torch.where(covered, _to_lab(ref), torch.nan_to_num(_temporal_median(self.lab, clear)))
        change = torch.cat([_lab_distance(c.float(), self.plate) for c in self.lab.split(64)])
        spread = 1.4826 * torch.nan_to_num(_temporal_median(change, clear), nan=3.0)
        del change
        self.threshold = (4.0 * spread).clamp(5.0, 14.0)
        self._update_plate_rgb(ref)
        self.depth_plate = torch.nan_to_num(_temporal_median(depth, ~self.near_person, 60), nan=5.0).cpu().numpy()
        torch.cuda.empty_cache()

    # -- evidence ------------------------------------------------------------------------------

    def hand_distance(self, k: int) -> torch.Tensor:
        """Metres in the image plane between each pixel and the closest projected palm."""
        d = [(self._grid - torch.tensor(p, device=self.device, dtype=torch.float32)).norm(dim=-1) for p in self.palms_uv[k]]
        return torch.minimum(d[0], d[1]) / float(self.metre_px[k])

    def foreground(self, k: int) -> torch.Tensor:
        """Plate difference that neither the subject nor a shadow explains."""
        contrast = _lab_distance(self.lab[k].float(), self.plate) > self.threshold
        # A shadow scales all channels alike, so its log ratio is grey and moderate.
        ratio = torch.log(self.rgb[k].float() + 8.0) - torch.log(self.plate_rgb + 8.0)
        mean = ratio.mean(-1)
        grey = (ratio - mean[..., None]).abs().amax(-1) < 0.10
        shadow = (grey & (mean < 0.0) & (mean > np.log(0.62))) | self.shaded(k)
        return contrast & ~shadow & ~self.person[k]

    def shaded(self, k: int) -> torch.Tensor:
        """Plate pixels under a changed illumination. A pixel with the learned colour of the object never counts as one."""
        lab = self.lab[k].float()
        return (_lab_change(lab, self.plate) < self.threshold) & (self.colour(lab) < 0.35)

    def _update_plate_rgb(self, fallback: torch.Tensor) -> None:
        """RGB counterpart of the LAB plate: median over the keyframes that show the plate."""
        near = torch.cat([_lab_distance(c.float(), self.plate) < 2.0 * self.threshold for c in self.lab.split(64)])
        rgb = _temporal_median(self.rgb, near & ~self.near_person)
        self.plate_rgb = torch.where(torch.isfinite(rgb), rgb, fallback)

    def reach(self) -> float:
        """A carried object starts within this image distance (metres) of the projected palms."""
        return 0.35 + 0.5 * self.diameter

    # -- rest phases ---------------------------------------------------------------------------

    def _lasting_changes(self, win: int) -> List[Tuple[np.ndarray, torch.Tensor]]:
        """Regions of plausible size that differ from the plate over ``win`` keyframes, and their appearance ``[P, 3]``."""
        medians, masks = [], []
        for s in range(0, self.K, win):
            v = ~self.near_person[s:s + win]
            med = _temporal_median(self.lab[s:s + win], v)
            jitter = _temporal_median(_lab_distance(self.lab[s:s + win].float(), med), v)
            medians.append(torch.nan_to_num(med))
            stable = (v.sum(0) >= max(2, 0.4 * v.shape[0])) & (torch.nan_to_num(jitter, nan=99.0) < 2.5)
            change = _lab_change(medians[-1], self.plate)
            noise = float(change[stable][::7].quantile(0.9)) if int(stable.sum()) > 200 else 9.0
            mask = (stable & (change > max(4.0, 2.0 * noise))).cpu().numpy().astype(np.uint8)
            masks.append(cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)),
                                          cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
        # Link components of constant shape over time.
        chains: List[Dict[str, Any]] = []
        for j, mask in enumerate(masks):
            labels, area = _components(mask)
            for i in np.where(area >= 24)[0]:
                comp = labels == i
                hit = next((c for c in chains if (comp & c["last"]).sum() > 0.5 * (comp | c["last"]).sum()), None)
                if hit is None:
                    chains.append(dict(count=comp.astype(np.int32), last=comp, wins=[j]))
                else:
                    hit["count"] += comp
                    hit["last"] = comp
                    hit["wins"].append(j)
        out = []
        for c in chains:
            region = c["count"] >= 0.5 * len(c["wins"])
            # The visible object covers at least part of its silhouette area at the local scene depth.
            px_per_m2 = (self.focal / max(float(np.median(self.depth_plate[region])), 0.3)) ** 2
            if 0.5 * self.area_range[0] * px_per_m2 < region.sum() < 2.2 * self.area_range[1] * px_per_m2:
                sel = torch.from_numpy(region).to(self.device)
                out.append((region, torch.stack([medians[j][sel] for j in c["wins"]]).median(0).values))
        return out

    def _rest_score(self, region: np.ndarray, present: torch.Tensor, empty: torch.Tensor) -> np.ndarray:
        """Per keyframe in [-1, 1]: +1 the region shows the object and its surroundings the room, -1 all is empty.

        The surroundings separate a resting object from one that is carried past the same spot, because the outline of
        the carried one does not match. Pixels where both appearances agree are not informative and do not vote.
        """
        r, k3 = region.astype(np.uint8), np.ones((3, 3), np.uint8)
        around = (cv2.dilate(r, k3, iterations=6) > 0) & ~(cv2.dilate(r, k3, iterations=2) > 0)
        sel, ring = torch.from_numpy(region).to(self.device), torch.from_numpy(around).to(self.device)
        p, e = present[sel], empty[sel]
        contrast = _lab_change(p, e)
        useful = contrast > 4.0
        px, free = self.lab[:, sel].float(), ~self.person[:, sel] & useful
        to_p, to_e, limit = _lab_change(px, p), _lab_change(px, e), (0.5 * contrast + 1.0).clamp(min=4.0)
        n = free.sum(1).clamp(min=1).float()
        yes, no = ((to_p < to_e) & (to_p < limit) & free).sum(1) / n, ((to_e < to_p) & (to_e < limit) & free).sum(1) / n
        open_ring = self._open[:, ring]
        spoiled = ((_lab_change(self.lab[:, ring].float(), empty[ring]) > self.threshold[ring]) & open_ring).sum(1)
        spoiled = spoiled / open_ring.sum(1).clamp(min=1).float() * (open_ring.float().mean(1) > 0.15)
        share = free.sum(1) / useful.sum().clamp(min=1).float()
        vote = yes - no - 2.0 * (spoiled - 0.1).clamp(min=0.0) * (yes > no)
        return ((share / 0.35).clamp(max=1.0) * vote.clamp(-1.0, 1.0)).cpu().numpy().astype(np.float64)

    def _carried_elsewhere(self, near_hands: np.ndarray, region: np.ndarray) -> np.ndarray:
        """Largest foreground component next to the hands outside ``region``, relative to the typical silhouette."""
        keep = (cv2.dilate(region.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0).astype(np.uint8)
        typical = 0.5 * (self.area_range[0] + self.area_range[1]) * self.metre_px ** 2
        area = np.array([_components(m & keep)[1].max() if m.any() else 0 for m in near_hands], dtype=np.float64)
        return np.minimum(1.0, area / np.maximum(typical, 6.0))

    def _hand_gap(self, region: np.ndarray) -> np.ndarray:
        outside = cv2.distanceTransform((~region).astype(np.uint8), cv2.DIST_L2, 5)
        x = np.clip(np.rint(self.palms_uv[..., 0]).astype(int), 0, self.W - 1)
        y = np.clip(np.rint(self.palms_uv[..., 1]).astype(int), 0, self.H - 1)
        return outside[y, x].min(axis=1) / self.metre_px

    def find_rest_phases(self, win: int, min_visible: int, reach_m: float = 0.65) -> List[RestPhase]:
        """Time spans in which the object lies still, in temporal order.

        Only changes that happen within this take and at the hands of the subject count. Clutter that merely looks
        different from the plate, reflections and shadows never become a rest phase.
        """
        near = []
        for k in range(self.K):
            fg = (self.foreground(k) & (self.hand_distance(k) < self.reach())).cpu().numpy().astype(np.uint8)
            near.append(cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        near_hands = np.stack(near)
        pool: List[RestCandidate] = []
        for region, colour in self._lasting_changes(win):
            other = self.plate.clone()
            other[torch.from_numpy(region).to(self.device)] = colour
            edge_other, edge_plate = _outline_contrast(other, self.plate, region)
            elsewhere = gap = None
            # The outline of the region is an image edge only while the object is there. The plate itself shows the object
            # if that lies at one place for most of the take. Both readings compete unless the outline is clear.
            for present, empty, clear in ((other, self.plate, edge_other > 0.67 * edge_plate),
                                          (self.plate, other, edge_plate > 1.5 * edge_other)):
                score = self._rest_score(region, present, empty) if clear else np.zeros(self.K)
                if (score > 0.5).sum() < min_visible:
                    continue
                if elsewhere is None:
                    elsewhere, gap = self._carried_elsewhere(near_hands, region), self._hand_gap(region)
                pool.append(RestCandidate(region, present, empty, score, elsewhere, gap))
        path = np.zeros(self.K, dtype=np.int64)
        while pool:
            path = decode_rest_states(*(np.stack([getattr(c, f) for c in pool]) for f in ("score", "elsewhere", "hand_gap")), reach_m)
            used = [int(i) for i in np.unique(path[path > 0]) - 1]
            support = {i: float(pool[i].score[path == i + 1].sum()) for i in used}
            # Something that never changes within the take is furniture, and one region has only one empty appearance.
            bad = {i for i in used if (path == i + 1).all()}
            bad |= {min((i, j), key=lambda q: support[q]) for i in used for j in used
                    if i < j and pool[i].region is pool[j].region}
            if not bad:
                break
            pool, path = [c for i, c in enumerate(pool) if i not in bad], np.zeros(self.K, dtype=np.int64)
        spans = [(a, b, i) for i in range(len(pool)) for a, b in _run_lengths(path == i + 1)]
        phases: List[RestPhase] = []
        for a, b, i in sorted(spans):
            stop = min([c[0] for c in spans if c[0] >= b], default=self.K)
            phase = self._settle(pool[i], a, b, phases[-1].stop if phases else 0, stop, win, min_visible)
            if phase is not None:
                phases.append(phase)
        return phases

    def _settle(self, c: RestCandidate, start: int, stop: int, first: int, last: int, margin: int,
                min_visible: int) -> Optional[RestPhase]:
        """Fit the limits of a phase to the keyframes that show a motionless object, at most ``margin`` keyframes outwards."""
        core = start + np.where(c.score[start:stop] > 0.5)[0]
        if len(core) < min_visible:
            return None
        zone = cv2.dilate(c.region.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        zone_t, core_t = torch.from_numpy(zone).to(self.device), torch.from_numpy(core).to(self.device)
        still = torch.nan_to_num(_temporal_median(self.lab[core_t], self._open[core_t]))[zone_t]
        free = self._open[:, zone_t]
        moved = ((_lab_change(self.lab[:, zone_t].float(), still) > 5.0) & free).sum(1) / free.sum(1).clamp(min=1).float()
        moved, share = moved.cpu().numpy(), free.float().mean(1).cpu().numpy()
        calm = (moved <= 0.08) | (share < 0.1)
        while start < stop and not calm[start]:
            start += 1
        while stop > start and not calm[stop - 1]:
            stop -= 1
        lo, hi = max(first, start - margin), min(last, stop + margin)
        while start > lo and calm[start - 1] and share[start - 1] >= 0.15:
            start -= 1
        while stop < hi and calm[stop] and share[stop] >= 0.15:
            stop += 1
        visible = np.zeros(self.K, dtype=bool)
        visible[start:stop] = (c.score[start:stop] > 0.3) & (share[start:stop] > 0.33)
        return RestPhase(start, stop, c.region, c.empty_lab, visible) if visible.sum() >= min_visible else None

    # -- carried object ------------------------------------------------------------------------

    def evidence_component(self, k: int) -> Optional[np.ndarray]:
        """Foreground component that best matches a carried object: close to the hands, sizeable, right colour."""
        fg = self.foreground(k)
        dist = self.hand_distance(k)
        fg &= dist < self.reach() + 0.3
        mask = cv2.morphologyEx(fg.cpu().numpy().astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) * (~self.person[k]).cpu().numpy()
        labels, area = _components(mask)
        if area.max() < 10:
            return None
        colour = self.colour(self.lab[k].float()).cpu().numpy()
        dist_np = dist.cpu().numpy()
        scores = np.zeros(len(area))
        for i in np.where(area >= 10)[0]:
            m = labels == i
            near = np.exp(-(max(0.0, float(np.percentile(dist_np[m], 10)) - 0.20) / 0.20) ** 2)
            tint = float(np.clip((colour[m].mean() - 0.15) / 0.5, 0.02, 1.0))
            scores[i] = np.sqrt(area[i]) * near * tint
        best = int(scores.argmax())
        if scores[best] < 0.6:
            return None
        # Arms split the visible object. Fragments of similar colour within one object diameter belong to it.
        keep = labels == best
        cy, cx = [float(v.mean()) for v in np.where(keep)]
        for i in np.where(scores > 0.35 * scores[best])[0]:
            if i != best:
                my, mx = [float(v.mean()) for v in np.where(labels == i)]
                if np.hypot(mx - cx, my - cy) < 0.6 * self.diameter * self.metre_px[k]:
                    keep |= labels == i
        return keep

    # -- segmentation --------------------------------------------------------------------------

    def hand_crop(self, k: int) -> Crop:
        side = max(1.7, 2.0 * (0.3 + self.diameter)) * self.metre_px[k]
        center = self.palms_uv[k].mean(0) - np.array([0.0, 0.12 * side])
        return Crop.around(center, side, (self.H, self.W))

    def segment(self, k: int, embedding: torch.Tensor, crop: Crop, evidence: np.ndarray,
                metre_px: float) -> Tuple[Optional[np.ndarray], float]:
        """Best SAM proposal for the evidence. Returns full-frame coverage (uint8) and a confidence."""
        inside = np.zeros_like(evidence)
        crop.view(inside)[:] = crop.view(evidence)
        if inside.sum() < 8:
            return None, 0.0
        person = self.person[k].cpu().numpy()
        halo = cv2.dilate(inside.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        body = np.zeros_like(person)
        crop.view(body)[:] = crop.view((self.person_soft[k] > 0.7).cpu().numpy() & ~halo)
        # Plate pixels that look unchanged are background, unless the plate itself has the colour of the object.
        same = _lab_distance(self.lab[k].float(), self.plate) < 0.5 * self.threshold
        unchanged = ((same & (self.colour(self.plate) < 0.5)) | self.shaded(k)).cpu().numpy() & ~person
        room = np.zeros_like(person)
        ring = cv2.dilate(inside.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        crop.view(room)[:] = crop.view(unchanged & ring & ~halo)
        pos, neg = _poles(inside, 3), _poles(body, 3) + _poles(room, 2)
        if not pos:
            return None, 0.0
        ys, xs = np.where(inside)
        m = 0.06 * self.diameter * metre_px + 1.0
        box = (max(crop.x0, xs.min() - m), max(crop.y0, ys.min() - m), min(crop.x0 + crop.side, xs.max() + 1 + m),
               min(crop.y0 + crop.side, ys.max() + 1 + m))

        limit = 1.25 * self.area_range[1] * metre_px ** 2
        colour = crop.view(self.colour(self.lab[k].float()).cpu().numpy())
        # The instance mask is coarse. SAM may reclaim subject pixels that have the colour of the object.
        ev, un = crop.view(inside), crop.view(unchanged)
        pe = crop.view(person) & ~(colour > 0.6)
        best: Tuple[float, Optional[np.ndarray], float] = (-1e9, None, 0.0)
        for use_box in (False, True):
            prob, iou = self.sam.decode(embedding, crop, pos, neg, box if use_box else None)
            soft = F.avg_pool2d(prob[None], 4)[0].cpu().numpy()                 # [3, side, side]
            for j in range(3):
                q = self._clean(soft[j], ev, pe, un, crop.view(person), colour, metre_px)
                hard = q > 0.5
                n = int(hard.sum())
                if n < 8:
                    continue
                raw = soft[j] > 0.5
                stolen = float((hard & crop.view(person) & ~ev).sum()) / n
                recall = float((hard & ev).sum()) / float(ev.sum())
                explained = float((raw & (ev | ~(un | pe))).sum()) / float(raw.sum())
                oversize = max(0.0, n / max(limit, 1.0) - 1.0)
                score = float(iou[j]) + recall + explained + 0.5 * float(colour[hard].mean()) - 2.0 * oversize \
                    - 0.8 * max(0.0, stolen - 0.25)
                if score > best[0]:
                    conf = float(np.clip(iou[j], 0, 1)) * np.sqrt(max(recall, 1e-3)) * np.clip(explained, 0, 1) \
                        * np.clip(1.0 - oversize, 0, 1)
                    best = (score, q, float(conf))
        if best[1] is None:
            return None, 0.0
        full = np.zeros((self.H, self.W), dtype=np.uint8)
        crop.view(full)[:] = np.round(255.0 * best[1]).astype(np.uint8)
        return full, best[2]

    @staticmethod
    def _clean(prob: np.ndarray, evidence: np.ndarray, blocked: np.ndarray, unchanged: np.ndarray,
               person: np.ndarray, colour: np.ndarray, metre_px: float) -> np.ndarray:
        """Drop subject and room pixels, slivers on clothing and pieces without evidence or object colour."""
        q = np.where((blocked & ~evidence) | unchanged, 0.0, prob)
        # Pixels reclaimed from the subject must form a compact area, dark collars and belts are thin.
        reclaimed = ((q > 0.5) & person & ~evidence).astype(np.uint8)
        width = max(3, int(round(0.07 * metre_px)))
        solid = cv2.morphologyEx(((q > 0.5) & (evidence | ~person | (reclaimed > 0))).astype(np.uint8), cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width)))
        q = np.where((reclaimed > 0) & (solid == 0), 0.0, q)
        opened = cv2.morphologyEx((q > 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        labels, area = _components(opened)
        main = int(area.argmax())
        keep = np.zeros(len(area), dtype=bool)
        for i in np.where(area > 0)[0]:
            m = labels == i
            hit = float((evidence & m).sum())
            keep[i] = hit >= max(3.0, 0.15 * area[i]) and (i == main or float(colour[m].mean()) > 0.45)
        zone = cv2.dilate(keep[labels].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return np.where(zone, q, 0.0)

    def rest_mask(self, phase: RestPhase) -> Tuple[Optional[np.ndarray], float]:
        """One mask for a rest phase.

        Averaging over all sightings removes the noise from the difference between "present" and "empty", so the
        difference region outlines the object almost by itself. SAM proposals only refine its boundary.
        """
        idx = np.where(phase.visible)[0]
        idx = idx[np.linspace(0, len(idx) - 1, min(60, len(idx))).round().astype(int)]
        sel = torch.from_numpy(idx).to(self.device)
        present = _temporal_median(self.lab[sel], ~self.near_person[sel])
        change = torch.nan_to_num(_lab_change(present, phase.empty_lab)).cpu().numpy()
        ys, xs = np.where(phase.region)
        depth = float(np.median(self.depth_plate[phase.region]))
        metre_px = self.focal / max(depth, 0.5)
        zone = cv2.dilate(phase.region.astype(np.uint8), cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * int(0.25 * self.diameter * metre_px) + 1,) * 2)) > 0
        blob = cv2.morphologyEx(((change > 3.0) & zone).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        blob = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        labels, area = _components(blob)
        overlap = np.bincount(labels[phase.region], minlength=len(area)).astype(float)
        overlap[0] = 0.0
        if overlap.max() < 8:
            return None, 0.0
        diff = labels == int(overlap.argmax())

        ring = cv2.dilate(diff.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        crowd = self.person[:, torch.from_numpy(ring).to(self.device)].float().mean(1).cpu().numpy()
        near = np.where(phase.visible)[0]
        near = near[np.argsort(crowd[near], kind="stable")][:60]
        views = np.unique(np.sort(near)[np.linspace(0, len(near) - 1, min(4, len(near))).round().astype(int)])
        crop = Crop.around((xs.mean(), ys.mean()), max(1.6, 2.4 * self.diameter) * metre_px, (self.H, self.W))
        ys, xs = np.where(diff)
        box = (xs.min() - 1, ys.min() - 1, xs.max() + 2, ys.max() + 2)
        halo = cv2.dilate(diff.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        around = np.zeros_like(diff)
        crop.view(around)[:] = crop.view(ring & ~halo)
        limit = 1.25 * self.area_range[1] * metre_px ** 2
        best, total = [], None
        for k in views:
            emb = self.sam.encode([self.store.full(int(k))], [crop])
            for use_box in (False, True):
                prob, iou = self.sam.decode(emb, crop, _poles(diff, 3), _poles(around, 3), box if use_box else None)
                soft = F.avg_pool2d(prob[None], 4)[0].cpu().numpy()
                d = crop.view(diff)
                for j in range(3):
                    hard = soft[j] > 0.5
                    agree = float((hard & d).sum()) / max(1.0, float((hard | d).sum()))
                    if hard.sum() < limit:
                        best.append((agree, float(iou[j]), soft[j]))
        best.sort(key=lambda item: -item[0])
        full = np.zeros((self.H, self.W), dtype=np.float32)
        if best and best[0][0] > 0.55:
            top = [b for b in best[:4] if b[0] > best[0][0] - 0.08]
            crop.view(full)[:] = np.median(np.stack([b[2] for b in top]), axis=0)
            conf = best[0][0] ** 0.5 * float(np.mean([b[1] for b in top]))
        else:
            full[diff], conf = 1.0, 0.5
        return np.round(255.0 * full).astype(np.uint8), float(np.clip(conf, 0.0, 1.0))

    # -- take level ----------------------------------------------------------------------------

    def run(self, encode_batch: int = 2) -> Dict[str, Any]:
        K = self.K
        soft = np.zeros((K, self.H, self.W), dtype=np.uint8)
        conf, kind, rest_id = np.zeros(K), np.zeros(K, dtype=np.int64), np.full(K, -1, dtype=np.int64)
        win, seen = max(3, int(round(1.0 / self.dt))), max(3, int(round(0.4 / self.dt)))

        t0 = time.time()
        phases = self.find_rest_phases(win, seen)
        for p in phases:
            self.plate = torch.where(torch.from_numpy(p.region).to(self.device)[..., None], p.empty_lab, self.plate)
        if phases:
            self._update_plate_rgb(self.plate_rgb)
        t1 = time.time()

        # Rest phases first: their masks also provide the first appearance samples.
        rest_info: List[Dict[str, Any]] = []
        for p in phases:
            mask, c = self.rest_mask(p)
            if mask is None:
                continue
            hard = torch.from_numpy(mask > 127).to(self.device)
            for k in np.where(p.visible)[0][:: max(1, int(p.visible.sum()) // 12)]:
                self._learn(int(k), hard & ~self.near_person[int(k)])
            kind[p.start:p.stop], rest_id[p.start:p.stop] = KIND_REST, len(rest_info)
            for k in range(p.start, p.stop):
                soft[k] = np.where((~self.person[k]).cpu().numpy(), mask, 0)
                share = float((soft[k] > 127).sum()) / max(1.0, float((mask > 127).sum()))
                conf[k] = c * share if share > 0.25 else 0.0
            rest_info.append(dict(id=len(rest_info), keyframes=[int(p.start), int(p.stop - 1)], conf=round(c, 3),
                                  area_px=int((mask > 127).sum())))
        self.colour.fit()

        # Carrying keyframes: encode once, then decode with and without the learned appearance model.
        todo = np.where(kind != KIND_REST)[0]
        crops = {int(k): self.hand_crop(int(k)) for k in todo}
        emb: Dict[int, torch.Tensor] = {}
        for s in range(0, len(todo), encode_batch):
            ids = [int(k) for k in todo[s:s + encode_batch]]
            e = self.sam.encode([self.store.full(k) for k in ids], [crops[k] for k in ids])
            emb.update({k: e[i:i + 1].cpu() for i, k in enumerate(ids)})
        t2 = time.time()
        results: Dict[int, Tuple[np.ndarray, float]] = {}
        for sweep in range(2):
            results.clear()
            for k in todo:
                k = int(k)
                ev = self.evidence_component(k)
                if ev is None:
                    continue
                m, c = self.segment(k, emb[k].to(self.device), crops[k], ev, float(self.metre_px[k]))
                if m is not None:
                    results[k] = (m, c)
            if sweep == 0 and results:
                bar = np.quantile([c for _, c in results.values()], 0.4)
                for k, (m, c) in results.items():
                    if c >= bar:
                        self._learn(k, torch.from_numpy(m > 127).to(self.device))
                self.colour.fit()
        for k, (m, c) in results.items():
            tint = float(self.colour(self.lab[k].float())[torch.from_numpy(m > 127).to(self.device)].mean()) if (m > 127).any() else 0.0
            soft[k], conf[k], kind[k] = m, c * float(np.clip((tint - 0.2) / 0.4, 0.0, 1.0)), KIND_HELD
        self._reject_jumps(soft, conf, kind)
        drop = conf < 0.15
        soft[drop], conf[drop] = 0, 0.0
        kind[kind != KIND_REST] = KIND_NONE
        kind[(kind != KIND_REST) & (conf > 0)] = KIND_HELD
        self._bridge_hidden(kind)
        LOG.info("  masks: rest search %.1fs, SAM encode %.1fs, decode %.1fs; %d rest phase(s), %d held, %d unseen",
                 t1 - t0, t2 - t1, time.time() - t2, len(rest_info), int((kind == KIND_HELD).sum()), int((conf == 0).sum()))
        return dict(soft=soft, conf=conf.astype(np.float32), kind=kind, rest_id=rest_id, rest=rest_info)

    def _bridge_hidden(self, kind: np.ndarray, longest_s: float = 3.0) -> None:
        """An object that is not at rest and briefly out of sight, usually behind the subject, is still in the hands."""
        known = np.concatenate([[-1], np.where(kind != KIND_NONE)[0], [len(kind)]])
        for a, b in zip(known[:-1], known[1:]):
            if b - a > 1 and (b - a - 1) * self.dt <= longest_s:
                kind[a + 1:b] = KIND_HELD

    def _learn(self, k: int, obj: torch.Tensor) -> None:
        crop = self.hand_crop(k)
        around = _dilate(obj[None], int(0.35 * self.metre_px[k]))[0]
        zone = torch.zeros_like(obj)
        zone[crop.y0:crop.y0 + crop.side, crop.x0:crop.x0 + crop.side] = True
        self.colour.add(self.lab[k].float(), obj, (zone | around) & ~_dilate(obj[None], 2)[0])

    def _reject_jumps(self, soft: np.ndarray, conf: np.ndarray, kind: np.ndarray) -> None:
        """Discount carried masks whose hand-relative position disagrees with the neighbouring keyframes."""
        idx = np.where((kind == KIND_HELD) & (conf > 0))[0]
        if len(idx) < 5:
            return
        pos = np.empty((len(idx), 2))
        for n, k in enumerate(idx):
            m = cv2.moments((soft[k] > 127).astype(np.uint8), binaryImage=True)
            c = np.array([m["m10"], m["m01"]]) / max(m["m00"], 1.0)
            pos[n] = (c - self.palms_uv[k].mean(0)) / self.metre_px[k]
        for n, k in enumerate(idx):
            near = np.abs(idx - k) * self.dt <= 0.5
            near[n] = False
            if near.sum() >= 3:
                jump = np.linalg.norm(pos[n] - np.median(pos[near], axis=0))
                conf[k] *= float(np.exp(-(max(0.0, jump - 0.12) / 0.15) ** 2))


# ---------------------------------------------------------------------------------------------
# Take-level entry point and cache
# ---------------------------------------------------------------------------------------------

def observe_object(take: TakeEntry, motion: HumanMotion, calib: CameraCalibration, frames: np.ndarray,
                   surface_points: np.ndarray, device: torch.device, cache_dir: Path, work_scale: float = 0.25,
                   store: Optional[KeyframeStore] = None) -> ObjectObservations:
    """Run Stage 2 on the keyframes ``frames`` of one take. ``surface_points`` samples the CAD mesh in metres."""
    clock = [time.time()]

    def lap() -> float:
        clock.append(time.time())
        return clock[-1] - clock[-2]

    size = (int(round(IMAGE_H * work_scale)), int(round(IMAGE_W * work_scale)))
    K_work = scale_intrinsics(calib.K, work_scale)
    store = store or KeyframeStore(take, calib, frames)
    half = np.stack([cv2.resize(store.full(i), (IMAGE_W // 2, IMAGE_H // 2), interpolation=cv2.INTER_AREA)
                     for i in range(len(store))])
    t_decode = lap()

    human_depth = render_human_depth(motion, calib, frames, K_work, size, device)
    person_soft = segment_subject(half, human_depth > 0, device)
    t_person = lap()

    d_rel = predict_relative_depth(half, size, device)
    dt = float(np.median(np.diff(frames))) / 30.0 if len(frames) > 1 else 0.1
    person_t = torch.from_numpy(person_soft).to(device).float() / 255.0
    depth, diag = calibrate_metric_depth(d_rel, torch.from_numpy(human_depth).to(device), person_t > 0.5, dt)
    del d_rel
    torch.cuda.empty_cache()
    t_depth = lap()

    joints = motion.joints24[frames].astype(np.float64)
    cam = joints[:, 22:24] @ calib.R_cw.T + calib.t_cw_frames[frames][:, None]
    palms_z = np.maximum(cam[..., 2], 0.3)
    palms_uv = cam[..., :2] / palms_z[..., None] * K_work[0, 0] + K_work[:2, 2]
    small = np.stack([cv2.resize(im, (size[1], size[0]), interpolation=cv2.INTER_AREA) for im in half])
    map1, map2 = calib.undistort_maps()
    plate = cv2.remap(load_video_median_plate(take.source_video, cache_dir), map1, map2, cv2.INTER_LINEAR)
    plate = cv2.resize(plate, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    diameter = float(np.linalg.norm(np.ptp(surface_points, axis=0)))
    masker = ObjectMasker(store, torch.from_numpy(small).to(device).float(), person_t, depth, palms_uv, palms_z,
                          float(K_work[0, 0]), diameter, projected_area_range(surface_points),
                          torch.from_numpy(plate).to(device).float(), dt, work_scale)
    result = masker.run()
    t_mask = lap()
    del masker
    torch.cuda.empty_cache()

    kind = result["kind"]
    diag.update(num_keyframes=int(len(frames)), rest_phases=result["rest"],
                held_keyframes=int((kind == KIND_HELD).sum()), rest_keyframes=int((kind == KIND_REST).sum()),
                unobserved_keyframes=int((result["conf"] == 0).sum()),
                mask_conf_median=float(np.median(result["conf"][result["conf"] > 0])) if (result["conf"] > 0).any() else 0.0,
                seconds=dict(decode=round(t_decode, 1), person=round(t_person, 1), depth=round(t_depth, 1),
                             masks=round(t_mask, 1)))
    LOG.info("  stage 2: decode %.1fs, person %.1fs, depth %.1fs, masks %.1fs; human depth residual %.3f m",
             t_decode, t_person, t_depth, t_mask, diag["depth_human_residual_median_m"])
    return ObjectObservations(
        frames=np.asarray(frames), K_work=K_work, obj_soft=result["soft"], mask_conf=result["conf"], kind=kind,
        rest_id=result["rest_id"], person_mask=person_soft > 127, human_depth_m=human_depth,
        depth_m=depth.cpu().numpy().astype(np.float32), palms_uv=palms_uv, diagnostics=diag)


def _png(image: np.ndarray) -> np.ndarray:
    return cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]


def save_observations(path: Path, obs: ObjectObservations) -> None:
    """Losslessly coded masks and millimetre depth. The rendered body is cheap and not stored."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(
        version=CACHE_VERSION, frames=obs.frames, K_work=obs.K_work, mask_conf=obs.mask_conf, kind=obs.kind,
        rest_id=obs.rest_id, palms_uv=obs.palms_uv, diagnostics=obs.diagnostics,
        obj_soft=[_png(m) for m in obs.obj_soft],
        person_mask=[_png(m.astype(np.uint8) * 255) for m in obs.person_mask],
        depth_mm=[_png(np.clip(d * 1000.0, 0, 65535).astype(np.uint16)) for d in obs.depth_m]), str(path))


def load_observations(path: Path, motion: HumanMotion, calib: CameraCalibration, frames: np.ndarray,
                      device: torch.device) -> Optional[ObjectObservations]:
    """Read a cache written for the same keyframes. Returns ``None`` if it does not match."""
    if not path.is_file():
        return None
    d = torch.load(str(path))
    if d.get("version") != CACHE_VERSION or not np.array_equal(d["frames"], frames):
        return None
    read = lambda codes, flag: np.stack([cv2.imdecode(c, flag) for c in codes])
    soft = read(d["obj_soft"], cv2.IMREAD_GRAYSCALE)
    return ObjectObservations(
        frames=d["frames"], K_work=d["K_work"], obj_soft=soft, mask_conf=d["mask_conf"], kind=d["kind"],
        rest_id=d["rest_id"], person_mask=read(d["person_mask"], cv2.IMREAD_GRAYSCALE) > 127,
        human_depth_m=render_human_depth(motion, calib, frames, d["K_work"], soft.shape[1:], device),
        depth_m=read(d["depth_mm"], cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0, palms_uv=d["palms_uv"],
        diagnostics=d["diagnostics"])
