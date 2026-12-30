#!/usr/bin/env python3
"""C6 #2 Online Evaluation: IMU-only, FK-Latch Only, and Offset-Latch + Rest-Hold baselines.

Evaluates non-learned branch and rule baselines under the exact IMU-HOI++ online protocol
(W=60, D=10, sequence-level sensor noise seed=42, real object IMU on IMHD^2) across all
five benchmarks (OMOMO, IMHD^2, BEHAVE, HODome, PAHOI), analogous to CVPR's IMU / FK / Fusion
branch ablation and directly addressing TPAMI review C6 #2 (R1/R2/R3/AE).

Outputs strictly to outputs/IMUHOI++/c6_branch_latch_20261214/ without touching any other
experiment directories or modifying model/ code.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from pytorch3d.transforms import rotation_6d_to_matrix
from torch.utils.data import DataLoader

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
sys.path.insert(0, str(ROOT))

from configs import FRAME_RATE
from dataset.dataset_IMUHOI import IMUDataset
from eval_IMUHOI import (
    _set_eval_seed,
    _unwrap_model,
    evaluate_model,
    get_default_dataset_config,
)
from eval_batch_online import (
    IMUHOIModelCached,
    _CachedSequenceDataset,
    _batched_online_predict_dataset,
)
from model.rnn.imuhoi_model import load_model
from model.rnn.online import resolve_online_lookahead, resolve_online_window
from utils.dataset_config import (
    get_full_sequence_test_path,
    resolve_dataset_path,
    resolve_evaluation_body_model_path,
)
from utils.object_fusion import build_contact_fusion_weights
from utils.utils import load_config

HPFIX_SPECS = ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs"
SE2_MAIN = ROOT / "outputs/IMUHOI++/RNN_cano/se2_refine_noitom_20261211/main"
SE2_EVAL_ROOT = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals/se2_full"
DEFAULT_OUT_DIR = ROOT / "outputs/IMUHOI++/c6_branch_latch_20261214"


def now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def one(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"No match for glob: {pattern}")
    return hits[-1]


def parse_spec(name: str) -> Dict[str, Optional[str]]:
    p = HPFIX_SPECS / f"{name}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    argv = d["argv"]

    def get(k: str) -> Optional[str]:
        return argv[argv.index(k) + 1] if k in argv else None

    return {
        "config": get("--config"),
        "hp_ckpt": get("--hp_ckpt"),
        "vc_ckpt": get("--vc_ckpt"),
        "ot_ckpt": get("--ot_ckpt"),
    }


def build_dataset_specs() -> Dict[str, Dict[str, str]]:
    specs: Dict[str, Dict[str, str]] = {}
    for ds in ("omomo", "behave", "hodome", "pahoi"):
        s = parse_spec(f"main__full__{ds}")
        specs[ds] = {
            "config": str(s["config"]),
            "hp_ckpt": str(s["hp_ckpt"]),
            "vc_ckpt": str(s["vc_ckpt"]),
            "ot_ckpt": str(SE2_MAIN / ds / "final_object_trans.pt"),
        }
    imhd_cfg = IMHDFIX / "outputs/imhdfix_20261202/configs/eval_main__full__imhd.yaml"
    imhd_hp = IMHDFIX / "outputs/imhdfix_20261202/inputs/hp_imhd/best.pt"
    imhd_full_dir = Path(
        one(str(IMHDFIX / "outputs/imhdfix_20261202/train/ot_full/*/final_velocity_contact.pt"))
    ).parent
    specs["imhd"] = {
        "config": str(imhd_cfg),
        "hp_ckpt": str(imhd_hp),
        "vc_ckpt": str(imhd_full_dir / "final_velocity_contact.pt"),
        "ot_ckpt": str(SE2_MAIN / "imhd/final_object_trans.pt"),
    }
    return specs


class RuleObjectTransModule(nn.Module):
    """Zero-parameter causal rule/branch baselines for ObjectTrans.

    Modes:
      - ``imu_only``:
          Pure inertial velocity integration from p_O(0):
          p_O(t) = p_O(t-1) + v_O(t) * dt (with p_O(0) = p_O_init at sequence start).
      - ``imu_rest``:
          Inertial velocity integration + causal quiescent rest hold (5-frame object-IMU
          rest gate or VC p_m < 0.5).
      - ``fk_latch_only``:
          Pure kinematic contact-onset rigid offset latching on Stage-I palms (hysteresis
          on_th=0.7, off_th=0.3); holds static outside active contact without using v_O(t).
      - ``latch_rest_hard``:
          Non-learned hard-switched rule baseline: causal quiescent rest hold + contact-onset
          rigid hand-object offset latching + unheld-motion IMU velocity propagation.
      - ``latch_rest_soft4way``:
          Non-learned soft 4-way baseline: replaces only the learned grasp-geometry,
          bimanual-closure, and state-feedback networks of V2ObjectTransModule with
          contact-onset rigid offset latching while keeping the exact closed-form 4-way
          contact prior Eq. (8) and causal object-IMU static gate.
      - ``latch_prior_4way``:
          Prior-Fused FK-Latch: contact-onset rigid FK offset latching + IMU velocity +
          static candidate fused directly by the closed-form 4-way contact prior Eq. (8)
          without any hard object-IMU rest override.
    """

    SUPPORTS_FAST_KNOWN_PREFIX = True
    SEGMENT_STATE_OUTPUT_KEYS = ("latch_offset_flat", "latch_active")

    def __init__(
        self,
        cfg: Any,
        mode: str,
        *,
        on_threshold: float = 0.7,
        off_threshold: float = 0.3,
    ):
        super().__init__()
        valid_modes = {
            "imu_only",
            "imu_rest",
            "fk_latch_only",
            "latch_rest_hard",
            "latch_rest_soft4way",
            "latch_prior_4way",
        }
        if mode not in valid_modes:
            raise ValueError(f"Unsupported RuleObjectTransModule mode: {mode!r}")
        self.cfg = cfg
        self.mode = mode
        self.on_threshold = float(on_threshold)
        self.off_threshold = float(off_threshold)
        self.pmove_threshold = float(
            getattr(cfg, "object_trans_static_gate_pmove_threshold", 0.5)
        )
        self.imu_window = max(
            int(getattr(cfg, "object_trans_static_gate_imu_window", 5)), 1
        )
        self.imu_angle_deg = float(
            getattr(cfg, "object_trans_static_gate_imu_angle_deg", 0.6)
        )
        self.imu_acc_thresh = float(
            getattr(cfg, "object_trans_static_gate_imu_acc", 0.35)
        )
        self.fps = float(getattr(cfg, "frame_rate", FRAME_RATE))
        self.fk_filter_enabled = False

    def _imu_rest_flags(self, obj_imu: torch.Tensor, obj_rotm: torch.Tensor) -> torch.Tensor:
        """Exact causal 5-frame object-at-rest detector from ObjectTransModule."""
        _, seq_len = obj_rotm.shape[:2]
        device = obj_rotm.device
        k = self.imu_window
        index = torch.arange(seq_len, device=device)
        ref = (index - k).clamp_min(0)
        rel = obj_rotm.transpose(-1, -2) @ obj_rotm[:, ref]
        cos = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
        angle_deg = torch.rad2deg(torch.acos(cos))
        acc_norm = obj_imu[..., :3].norm(dim=-1)
        padded = torch.cat((acc_norm[:, :1].expand(-1, k), acc_norm), dim=1)
        acc_max = padded.unfold(1, k + 1, 1).max(dim=-1).values
        return (angle_deg < self.imu_angle_deg) & (acc_max < self.imu_acc_thresh)

    def forward(
        self,
        hand_positions: torch.Tensor,
        pred_hand_contact_prob: torch.Tensor,
        obj_trans_init: torch.Tensor,
        obj_imu: Optional[torch.Tensor] = None,
        human_imu: Optional[torch.Tensor] = None,
        obj_vel_input: Optional[torch.Tensor] = None,
        contact_init: Optional[torch.Tensor] = None,
        has_object_mask: Optional[torch.Tensor] = None,
        human_pose_input: Optional[torch.Tensor] = None,
        root_trans_input: Optional[torch.Tensor] = None,
        lb_prior_quantiles: Optional[torch.Tensor] = None,
        enable_refine: bool = False,
        known_obj_trans_prefix: Optional[torch.Tensor] = None,
        known_obj_trans_prefix_mask: Optional[torch.Tensor] = None,
        known_gating_weights_prefix: Optional[torch.Tensor] = None,
        compute_refine: bool = False,
        feedback_control: Any = None,
        known_segment_state_prefix: Optional[Dict[str, Optional[torch.Tensor]]] = None,
        fast_known_prefix: bool = False,
        scan_end: Optional[int] = None,
    ) -> Dict[str, Any]:
        del (
            human_imu,
            contact_init,
            human_pose_input,
            root_trans_input,
            lb_prior_quantiles,
            enable_refine,
            known_obj_trans_prefix_mask,
            compute_refine,
            feedback_control,
        )
        if hand_positions.dim() == 3:
            batch_size, seq_len, _ = hand_positions.shape
            hand_positions = hand_positions.view(batch_size, seq_len, 2, 3)
        else:
            batch_size, seq_len = hand_positions.shape[:2]
        device = hand_positions.device
        dtype = hand_positions.dtype

        probs = pred_hand_contact_prob[..., :3].to(device=device, dtype=dtype)
        if obj_vel_input is None:
            obj_vel = torch.zeros(batch_size, seq_len, 3, device=device, dtype=dtype)
        else:
            obj_vel = obj_vel_input.to(device=device, dtype=dtype)

        if obj_imu is None:
            obj_imu = torch.zeros(batch_size, seq_len, 9, device=device, dtype=dtype)
            obj_imu[..., 3] = 1.0
            obj_imu[..., 7] = 1.0
        else:
            obj_imu = obj_imu.to(device=device, dtype=dtype)

        obj_rot6d = obj_imu[:, :, 3:9]
        obj_rotm = rotation_6d_to_matrix(obj_rot6d.reshape(-1, 6)).reshape(
            batch_size, seq_len, 3, 3
        )
        imu_rest = self._imu_rest_flags(obj_imu, obj_rotm)  # [B, T] bool

        init_pos = obj_trans_init.to(device=device, dtype=dtype)
        if init_pos.dim() == 1:
            init_pos = init_pos.unsqueeze(0).expand(batch_size, -1)

        pred_obj_trans = torch.zeros(batch_size, seq_len, 3, device=device, dtype=dtype)
        pred_lhand = torch.zeros(batch_size, seq_len, 3, device=device, dtype=dtype)
        pred_rhand = torch.zeros(batch_size, seq_len, 3, device=device, dtype=dtype)
        pred_imu = torch.zeros(batch_size, seq_len, 3, device=device, dtype=dtype)
        pred_static = torch.zeros(batch_size, seq_len, 3, device=device, dtype=dtype)
        gating_weights = torch.zeros(batch_size, seq_len, 4, device=device, dtype=dtype)
        latch_offset_flat = torch.zeros(batch_size, seq_len, 6, device=device, dtype=dtype)
        latch_active_out = torch.zeros(batch_size, seq_len, 2, device=device, dtype=dtype)

        prefix_len = 0
        if (
            fast_known_prefix
            and isinstance(known_obj_trans_prefix, torch.Tensor)
            and known_obj_trans_prefix.shape[1] > 0
            and isinstance(known_segment_state_prefix, dict)
            and isinstance(known_segment_state_prefix.get("latch_offset_flat"), torch.Tensor)
            and isinstance(known_segment_state_prefix.get("latch_active"), torch.Tensor)
        ):
            prefix_len = int(known_obj_trans_prefix.shape[1])
            pred_obj_trans[:, :prefix_len] = known_obj_trans_prefix.to(device=device, dtype=dtype)
            latch_offset_flat[:, :prefix_len] = known_segment_state_prefix["latch_offset_flat"][
                :, :prefix_len
            ].to(device=device, dtype=dtype)
            latch_active_out[:, :prefix_len] = known_segment_state_prefix["latch_active"][
                :, :prefix_len
            ].to(device=device, dtype=dtype)
            if (
                isinstance(known_gating_weights_prefix, torch.Tensor)
                and known_gating_weights_prefix.shape[1] >= prefix_len
            ):
                gating_weights[:, :prefix_len] = known_gating_weights_prefix[:, :prefix_len].to(
                    device=device, dtype=dtype
                )
            prev_pos = pred_obj_trans[:, prefix_len - 1]
            prev_offset = latch_offset_flat[:, prefix_len - 1].view(batch_size, 2, 3)
            prev_active = latch_active_out[:, prefix_len - 1] > 0.5
            is_sequence_origin = False
        else:
            prev_pos = init_pos
            prev_offset = torch.einsum(
                "bij,bhj->bhi",
                obj_rotm[:, 0].transpose(-1, -2),
                init_pos[:, None, :] - hand_positions[:, 0],
            )
            prev_active = torch.zeros(batch_size, 2, device=device, dtype=torch.bool)
            is_sequence_origin = True

        stop = seq_len if scan_end is None else min(seq_len, max(int(scan_end), prefix_len))
        dt = 1.0 / self.fps
        w_imu_only = torch.tensor((0.0, 0.0, 1.0, 0.0), device=device, dtype=dtype)
        w_static = torch.tensor((0.0, 0.0, 0.0, 1.0), device=device, dtype=dtype)

        for t in range(prefix_len, stop):
            rot_t = obj_rotm[:, t]  # [B, 3, 3]
            hands_t = hand_positions[:, t]  # [B, 2, 3]
            prob_t = probs[:, t]  # [B, 3]
            p_lr = prob_t[:, :2]  # [B, 2]
            p_m = prob_t[:, 2]  # [B]

            active = torch.where(prev_active, p_lr >= self.off_threshold, p_lr >= self.on_threshold)
            # While inactive (and at the exact 0 -> 1 onset frame), offset tracks
            # R_O(t)^T (prev_pos - h_s(t)); while active (keep = active & prev_active),
            # offset remains strictly frozen in the object frame.
            keep = active & prev_active
            fresh_offset = torch.einsum(
                "bij,bhj->bhi", rot_t.transpose(-1, -2), prev_pos[:, None, :] - hands_t
            )
            offset = torch.where(keep[..., None], prev_offset, fresh_offset)

            fk_cand = hands_t + torch.einsum("bij,bhj->bhi", rot_t, offset)  # [B, 2, 3]
            l_cand = fk_cand[:, 0]
            r_cand = fk_cand[:, 1]
            if is_sequence_origin and t == 0:
                # At global t=0, p_O(0) is the given initial state S_0.
                imu_cand = init_pos
            else:
                imu_cand = prev_pos + obj_vel[:, t] * dt
            static_cand = prev_pos

            if self.mode == "imu_only":
                w = w_imu_only.expand(batch_size, 4)
            elif self.mode == "imu_rest":
                rest_t = imu_rest[:, t] | (p_m < self.pmove_threshold)
                w = torch.where(
                    rest_t.unsqueeze(-1),
                    w_static.expand(batch_size, 4),
                    w_imu_only.expand(batch_size, 4),
                )
            elif self.mode == "fk_latch_only":
                active_f = active.to(dtype)
                raw_hand = active_f * p_lr.clamp_min(1e-6)
                hand_sum = raw_hand.sum(dim=-1, keepdim=True)
                has_hand = active.any(dim=-1, keepdim=True)
                w_lr = torch.where(has_hand, raw_hand / hand_sum.clamp_min(1e-6), torch.zeros_like(raw_hand))
                w_st = (~has_hand).to(dtype)
                w = torch.cat((w_lr, torch.zeros_like(w_st), w_st), dim=-1)
            elif self.mode == "latch_rest_hard":
                any_hand = active.any(dim=-1)
                rest_t = imu_rest[:, t] | ((~any_hand) & (p_m < self.pmove_threshold))
                active_f = active.to(dtype)
                raw_hand = active_f * p_lr.clamp_min(1e-6)
                hand_sum = raw_hand.sum(dim=-1, keepdim=True)
                w_lr_active = raw_hand / hand_sum.clamp_min(1e-6)
                w_hand_mode = torch.cat(
                    (
                        w_lr_active,
                        torch.zeros(batch_size, 2, device=device, dtype=dtype),
                    ),
                    dim=-1,
                )
                w = torch.where(
                    rest_t.unsqueeze(-1),
                    w_static.expand(batch_size, 4),
                    torch.where(
                        any_hand.unsqueeze(-1),
                        w_hand_mode,
                        w_imu_only.expand(batch_size, 4),
                    ),
                )
            elif self.mode == "latch_rest_soft4way":
                w = build_contact_fusion_weights(prob_t)
                w = torch.where(
                    imu_rest[:, t].unsqueeze(-1),
                    w_static.expand(batch_size, 4),
                    w,
                )
            elif self.mode == "latch_prior_4way":
                w = build_contact_fusion_weights(prob_t)
            else:
                raise RuntimeError(f"Unhandled mode {self.mode}")

            pos = (
                w[:, 0:1] * l_cand
                + w[:, 1:2] * r_cand
                + w[:, 2:3] * imu_cand
                + w[:, 3:4] * static_cand
            )

            pred_obj_trans[:, t] = pos
            pred_lhand[:, t] = l_cand
            pred_rhand[:, t] = r_cand
            pred_imu[:, t] = imu_cand
            pred_static[:, t] = static_cand
            gating_weights[:, t] = w
            latch_offset_flat[:, t] = offset.reshape(batch_size, 6)
            latch_active_out[:, t] = active.to(dtype)

            prev_pos = pos
            prev_offset = offset
            prev_active = active

        if has_object_mask is not None:
            if not isinstance(has_object_mask, torch.Tensor):
                mask_t = torch.as_tensor(has_object_mask, device=device, dtype=dtype)
            else:
                mask_t = has_object_mask.to(device=device, dtype=dtype)
            mask_t = mask_t.reshape(batch_size, -1)[:, 0].view(batch_size, 1, 1)
            pred_obj_trans = pred_obj_trans * mask_t
            pred_lhand = pred_lhand * mask_t
            pred_rhand = pred_rhand * mask_t
            pred_imu = pred_imu * mask_t
            pred_static = pred_static * mask_t
            gating_weights = gating_weights * mask_t

        return {
            "pred_obj_trans": pred_obj_trans,
            "pred_lhand_obj_trans": pred_lhand,
            "pred_rhand_obj_trans": pred_rhand,
            "pred_imu_obj_trans": pred_imu,
            "pred_static_obj_trans": pred_static,
            "gating_weights": gating_weights,
            "gating_contact_prob": probs,
            "obj_vel_input": obj_vel,
            "obj_vel_corrected": obj_vel,
            "ot_hand_positions": hand_positions,
            "latch_offset_flat": latch_offset_flat,
            "latch_active": latch_active_out,
            "gating_is_fixed": True,
            "gating_smoothing_applied": False,
        }


VARIANTS: List[Tuple[str, str, Optional[str], Optional[int]]] = [
    # (variant_id, display_name, rule_mode_or_None_for_learned_ot, override_obj_vel_diff_frames)
    ("imu_only_selfvel", "IMU-only (VC recurrent vel init)", "imu_only", 0),
    ("imu_only_diff3", "IMU-only (3-frame pos-diff vel init)", "imu_only", 3),
    ("fk_latch_only", "FK-Latch Only (no IMU vel)", "fk_latch_only", 3),
    ("latch_rest_hard", "Offset-Latch + Rest-Hold + IMU (hard switch)", "latch_rest_hard", 3),
    ("latch_rest_soft4way", "Offset-Latch + Rest-Hold + IMU (4-way prior)", "latch_rest_soft4way", 3),
    ("prior_fused_fk_latch", "Prior-Fused FK-Latch (pure 4-way prior)", "latch_prior_4way", 3),
    ("se2_wo_refine", "IMU-HOI++ w/o Ref. (learned OT, Stage-I HP)", None, 3),
]


def check_nvidia_smi() -> str:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.free,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    print(f"[{now()}] GPU status: {out}", flush=True)
    return out


def evaluate_variant_on_dataset(
    base_model: nn.Module,
    test_dataset: IMUDataset,
    base_config: Any,
    device: torch.device,
    *,
    rule_mode: Optional[str],
    obj_vel_diff_frames: Optional[int],
    online_batch_size: int,
    online_chunk: int,
) -> Dict[str, float]:
    config = copy.deepcopy(base_config)
    config.enable_ot_refine = False
    if obj_vel_diff_frames is not None:
        config.online_obj_vel_init_diff_frames = int(obj_vel_diff_frames)

    orig_ot = base_model.object_trans_module
    orig_cfg = base_model.cfg
    try:
        base_model.cfg = config
        if rule_mode is not None:
            base_model.object_trans_module = RuleObjectTransModule(config, mode=rule_mode).to(device)
            base_model.object_trans_module.eval()
        online_window = resolve_online_window(config, None)
        online_lookahead = resolve_online_lookahead(config, 10)
        with torch.inference_mode():
            pred_cache, sample_cache = _batched_online_predict_dataset(
                base_model,
                test_dataset,
                config,
                device,
                online_batch_size=online_batch_size,
                online_window=online_window,
                online_lookahead=online_lookahead,
                use_object_data=True,
                compute_fk=False,
                refine_human=False,
                sort_desc=True,
                eval_imu_noise=False,
                eval_imu_noise_seed=42,
                online_chunk=online_chunk,
            )
        metric_model = IMUHOIModelCached(base_model, pred_cache, device).eval()
        metric_loader = DataLoader(
            _CachedSequenceDataset(sample_cache),
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            drop_last=False,
        )
        results = evaluate_model(
            metric_model,
            metric_loader,
            config,
            device,
            no_trans=False,
            evaluate_objects=True,
            evaluate_contacts=True,
            run_object_branch=True,
            compare_three=False,
            interaction_human_source="pred",
            ot_refine=False,
            hand_contact_threshold=float(getattr(config, "hand_contact_threshold", 0.5)),
            object_contact_threshold=float(getattr(config, "object_contact_threshold", 0.5)),
            inference_mode="online",
            online_window=online_window,
            online_lookahead=online_lookahead,
            sequence_records=None,
            per_joint_rot_error=False,
            frame_records=None,
        )
        return results
    finally:
        base_model.object_trans_module = orig_ot
        base_model.cfg = orig_cfg
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_se2_full_reference(ds: str) -> Optional[Dict[str, float]]:
    p = SE2_EVAL_ROOT / ds / "eval.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return d.get("results", {}).get(ds)


def write_summary_markdown(
    out_dir: Path,
    datasets: List[str],
    all_metrics: Dict[str, Dict[str, Dict[str, float]]],
) -> None:
    lines: List[str] = [
        "# C6 #2 Non-Learned Branch & Rule Baselines Summary",
        "",
        f"Generated: `{now()}` | Protocol: `batch_online (W=60, D=10, noise seed=42, IMHD² real object IMU)`",
        "",
        "## 1. Five-Dataset Comparison: Obj / HOI / Obj Jitter (`cm / cm / mm·frame⁻²`)",
        "",
        "| Method | " + " | ".join(ds.upper() for ds in datasets) + " | Mean (Obj / HOI / Jit.) |",
        "|---|" + "|".join(["---"] * (len(datasets) + 1)) + "|",
    ]

    row_order = [v[0] for v in VARIANTS] + ["se2_full_ref"]
    row_labels = {v[0]: v[1] for v in VARIANTS}
    row_labels["se2_full_ref"] = "IMU-HOI++ (SE(2) full)"

    for vid in row_order:
        if not any(vid in all_metrics.get(ds, {}) for ds in datasets):
            continue
        cells: List[str] = []
        objs, hois, jits = [], [], []
        for ds in datasets:
            m = all_metrics.get(ds, {}).get(vid)
            if not m:
                cells.append("--")
                continue
            obj = float(m.get("obj_trans_err_fusion", float("nan")))
            hoi = float(m.get("hoi_err_fusion", float("nan")))
            jit = float(m.get("obj_jitter", float("nan")))
            cells.append(f"{obj:.2f} / {hoi:.2f} / {jit:.2f}")
            objs.append(obj)
            hois.append(hoi)
            jits.append(jit)
        if objs and len(objs) == len(datasets):
            mean_cell = f"{np.mean(objs):.2f} / {np.mean(hois):.2f} / {np.mean(jits):.2f}"
        else:
            mean_cell = "--"
        lines.append(f"| {row_labels[vid]} | " + " | ".join(cells) + f" | {mean_cell} |")

    lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets",
        type=str,
        default="omomo,imhd,behave,hodome,pahoi",
        help="Comma-separated datasets to evaluate",
    )
    ap.add_argument(
        "--variants",
        type=str,
        default=None,
        help="Optional comma-separated subset of variant IDs",
    )
    ap.add_argument("--max_sequences", type=int, default=0, help="Smoke test limit per dataset (0 = full)")
    ap.add_argument("--online_batch_size", type=int, default=48)
    ap.add_argument("--online_chunk", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_info = check_nvidia_smi()

    specs = build_dataset_specs()
    datasets = [d.strip().lower() for d in args.datasets.split(",") if d.strip()]
    chosen_variants = (
        [v for v in VARIANTS if v[0] in {x.strip() for x in args.variants.split(",") if x.strip()}]
        if args.variants
        else list(VARIANTS)
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[{now()}] Device: {device} | Datasets: {datasets} | Variants: {[v[0] for v in chosen_variants]}", flush=True)

    results_json_path = out_dir / ("smoke_results.json" if args.max_sequences > 0 else "c6_results.json")
    all_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    if results_json_path.is_file() and args.max_sequences == 0:
        try:
            existing = json.loads(results_json_path.read_text(encoding="utf-8"))
            all_metrics = existing.get("metrics", {})
        except Exception:
            all_metrics = {}

    t_global = time.time()
    for ds in datasets:
        spec = specs[ds]
        for key, path_str in spec.items():
            if not Path(path_str).is_file():
                raise FileNotFoundError(f"[{ds}] Missing {key}: {path_str}")

        print(f"\n[{now()}] === Loading dataset & checkpoints for {ds.upper()} ===", flush=True)
        _set_eval_seed(args.seed)
        config = load_config(spec["config"])
        config.model_arch = "rnn"
        config.object_trans_arch = "v2"
        config.velocity_contact_arch = "v5"
        config.enable_ot_refine = False
        config.online_chunk = int(args.online_chunk)
        if not hasattr(config, "debug"):
            config.debug = False

        default_cfg_map = get_default_dataset_config(config=config)
        dataset_cfg = copy.deepcopy(default_cfg_map[ds])
        data_dir_default = get_full_sequence_test_path(dataset_cfg)
        data_path = resolve_dataset_path(data_dir_default, ROOT)

        sequence_paths = None
        if args.max_sequences > 0:
            pt_files = sorted(data_path.glob("*.pt"))[: int(args.max_sequences)]
            sequence_paths = [str(p) for p in pt_files]

        test_window = config.test.get("window", config.train.get("window", 60))
        test_dataset = IMUDataset(
            data_dir=str(data_path),
            sequence_paths=sequence_paths,
            window_size=test_window,
            debug=False,
            simulate_imu_noise=True,
            simulate_imu_noise_seed=42,
            min_obj_contact_frames=0,
            full_sequence=True,
            resolve_bimanual_contact_conflicts=config.get("resolve_bimanual_contact_conflicts", False),
            require_canonical_skeleton=bool(getattr(config, "require_canonical_skeleton", False)),
        )
        model_body_path, _, _ = resolve_evaluation_body_model_path(
            config, dataset_cfg, test_dataset.sequence_info
        )
        config.body_model_path = model_body_path

        module_paths = {
            "human_pose": spec["hp_ckpt"],
            "velocity_contact": spec["vc_ckpt"],
            "object_trans": spec["ot_ckpt"],
        }
        model = load_model(
            config,
            device,
            no_trans=False,
            module_paths=module_paths,
            object_trans_arch="v2",
            velocity_contact_arch="v5",
        )
        model = _unwrap_model(model)
        model.eval()

        ds_store = all_metrics.setdefault(ds, {})
        if args.max_sequences == 0:
            se2_ref = load_se2_full_reference(ds)
            if se2_ref is not None:
                ds_store["se2_full_ref"] = se2_ref

        for vid, vlabel, rule_mode, diff_frames in chosen_variants:
            if args.max_sequences == 0 and vid in ds_store:
                obj_cached = ds_store[vid].get("obj_trans_err_fusion", float("nan"))
                hoi_cached = ds_store[vid].get("hoi_err_fusion", float("nan"))
                print(
                    f"[{now()}] [{ds}] Skipping already completed {vid}: Obj={obj_cached:.2f}, HOI={hoi_cached:.2f}",
                    flush=True,
                )
                continue

            _set_eval_seed(args.seed)
            t0 = time.time()
            print(f"[{now()}] [{ds}] Running {vid} ({vlabel}) on {len(test_dataset)} seqs ...", flush=True)
            metrics = evaluate_variant_on_dataset(
                model,
                test_dataset,
                config,
                device,
                rule_mode=rule_mode,
                obj_vel_diff_frames=diff_frames,
                online_batch_size=args.online_batch_size,
                online_chunk=args.online_chunk,
            )
            dt_s = time.time() - t0
            ds_store[vid] = metrics
            print(
                f"[{now()}] [{ds}] Done {vid} in {dt_s:.1f}s -> "
                f"Obj={metrics.get('obj_trans_err_fusion', float('nan')):.2f} cm | "
                f"HOI={metrics.get('hoi_err_fusion', float('nan')):.2f} cm | "
                f"Jit={metrics.get('obj_jitter', float('nan')):.2f} mm/f^2",
                flush=True,
            )

            payload = {
                "timestamp": now(),
                "gpu": gpu_info,
                "max_sequences": args.max_sequences,
                "metrics": all_metrics,
            }
            results_json_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if args.max_sequences == 0:
                write_summary_markdown(out_dir, ["omomo", "imhd", "behave", "hodome", "pahoi"], all_metrics)

        del model, test_dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n[{now()}] All requested C6 jobs finished in {time.time() - t_global:.1f}s -> {results_json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
