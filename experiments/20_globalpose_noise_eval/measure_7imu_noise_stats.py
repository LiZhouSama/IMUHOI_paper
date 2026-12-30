#!/usr/bin/env python3
"""Measure empirical 7-IMU error statistics across all 5 test benchmarks (CPU-only).

Compares the effective world-frame acceleration perturbation and local orientation
perturbation across:
  1. ``noitom``   (repository default ``NOITOM_IMU_NOISE_CFG``)
  2. ``gp_paper`` (PNP / GlobalPose paper equations on 7 IMUs)
  3. ``gp_code``  (released ``imu_synthesis.py`` on 7 IMUs, incl. per-frame 0.1 rad white ori)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from process.gp_imu_noise import (
    apply_globalpose_sequence_noise,
    canonical_sequence_noise_key,
    matrix_to_axis_angle_f64,
    unpack_clean_7imu_world,
)
from process.imu_noise import apply_imu_noise, merge_noise_cfg
from utils.utils import _make_noise_generator, _stable_sequence_seed
from configs import FRAME_RATE

CORPORA = {
    "omomo": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/process/IMUHOI++cano/processed_split_data_OMOMO_full/test",
    "imhd": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix/process/IMUHOI++cano/processed_split_data_IMHD/test",
    "behave": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/process/IMUHOI++cano/processed_split_data_BEHAVE/test",
    "hodome": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/process/IMUHOI++cano/processed_split_data_HODOME/test",
    "pahoi": "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
}


def _apply_noitom_copy(seq_data: dict, file_path: str, base_seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    noise_key = canonical_sequence_noise_key(file_path)
    seq_seed = _stable_sequence_seed(base_seed, noise_key)
    cfg = merge_noise_cfg(None)

    himu = seq_data["human_imu"].float()
    oimu = seq_data["obj_imu"].float()
    if oimu.dim() == 3 and oimu.shape[1] == 1:
        oimu = oimu.squeeze(1)

    g0 = _make_noise_generator((int(seq_seed) + 0) % (2**63 - 1), torch.device("cpu"))
    h_acc, h_rot, _ = apply_imu_noise(himu[..., :3], himu[..., 3:9], FRAME_RATE, cfg, generator=g0)
    himu_noisy = torch.cat([h_acc, h_rot], dim=-1)

    g1 = _make_noise_generator((int(seq_seed) + 1) % (2**63 - 1), torch.device("cpu"))
    o_acc, o_rot, _ = apply_imu_noise(oimu[..., :3], oimu[..., 3:9], FRAME_RATE, cfg, generator=g1)
    oimu_noisy = torch.cat([o_acc, o_rot], dim=-1)
    return himu_noisy, oimu_noisy


def _seq_error_metrics(
    acc_clean: torch.Tensor,
    r_clean: torch.Tensor,
    acc_noisy: torch.Tensor,
    r_noisy: torch.Tensor,
) -> dict:
    deg = 180.0 / math.pi
    e_acc = (acc_noisy - acc_clean).to(torch.float64)  # [T, 7, 3]
    dr = torch.matmul(r_clean.to(torch.float64).transpose(-1, -2), r_noisy.to(torch.float64))
    e_rot = matrix_to_axis_angle_f64(dr)  # [T, 7, 3]

    step_dr = torch.matmul(dr[:-1].transpose(-1, -2), dr[1:])
    step_rot = matrix_to_axis_angle_f64(step_dr)

    static_rot = e_rot.mean(dim=0)
    static_acc = e_acc.mean(dim=0)

    def _pack(sl):
        er = e_rot[:, sl]
        ea = e_acc[:, sl]
        sr = static_rot[sl]
        sa = static_acc[sl]
        st = step_rot[:, sl]
        return {
            "ori_mean_angle_deg": float(er.norm(dim=-1).mean().item() * deg),
            "ori_axis_rms_deg": float((er * er).mean().sqrt().item() * deg),
            "ori_static_angle_deg": float(sr.norm(dim=-1).mean().item() * deg),
            "ori_step_angle_deg": float(st.norm(dim=-1).mean().item() * deg),
            "acc_axis_rms_ms2": float((ea * ea).mean().sqrt().item()),
            "acc_horiz_rms_ms2": float((ea[..., [0, 2]] ** 2).mean().sqrt().item()),
            "acc_vert_rms_ms2": float((ea[..., 1] ** 2).mean().sqrt().item()),
            "acc_bias_rms_ms2": float((sa * sa).mean().sqrt().item()),
        }

    return {
        "all7": _pack(slice(0, 7)),
        "body6": _pack(slice(0, 6)),
        "obj1": _pack(slice(6, 7)),
        "num_frames": int(acc_clean.shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_seqs_per_dataset", type=int, default=80)
    parser.add_argument(
        "--output_json",
        default="outputs/IMUHOI++/RNN_cano/gp_noise_eval_20261203/noise_stats_5datasets.json",
    )
    args = parser.parse_args()

    out: dict = {}
    for ds_name, ds_dir in CORPORA.items():
        files = sorted(glob.glob(os.path.join(ds_dir, "*.pt")))
        if len(files) > args.max_seqs_per_dataset:
            rng = np.random.RandomState(42)
            idx = sorted(rng.choice(len(files), size=args.max_seqs_per_dataset, replace=False).tolist())
            files = [files[i] for i in idx]

        per_mode = {"noitom": [], "gp_paper": [], "gp_code": []}
        for fpath in files:
            raw = torch.load(fpath, map_location="cpu")
            himu_c = raw["human_imu"].float()
            oimu_c = raw["obj_imu"].float()
            acc_c, r_c = unpack_clean_7imu_world(himu_c, oimu_c)

            himu_n, oimu_n = _apply_noitom_copy(raw, fpath, base_seed=42)
            acc_n, r_n = unpack_clean_7imu_world(himu_n, oimu_n)
            per_mode["noitom"].append(_seq_error_metrics(acc_c, r_c, acc_n, r_n))

            for mode in ("gp_paper", "gp_code"):
                d_copy = {
                    "position_global_full_gt_world": raw["position_global_full_gt_world"],
                    "rotation_global": raw["rotation_global"],
                    "obj_trans": raw["obj_trans"],
                    "obj_rot": raw["obj_rot"],
                    "human_imu": himu_c.clone(),
                    "obj_imu": oimu_c.clone(),
                }
                apply_globalpose_sequence_noise(d_copy, fpath, base_seed=42, mode=mode)
                acc_m, r_m = unpack_clean_7imu_world(d_copy["human_imu"], d_copy["obj_imu"])
                per_mode[mode].append(_seq_error_metrics(acc_c, r_c, acc_m, r_m))

        ds_summary = {"num_sequences_sampled": len(files)}
        for mode, rows in per_mode.items():
            weights = np.array([r["num_frames"] for r in rows], dtype=np.float64)
            weights /= weights.sum()
            mode_agg = {}
            for group in ("all7", "body6", "obj1"):
                keys = rows[0][group].keys()
                mode_agg[group] = {
                    k: round(float(sum(w * r[group][k] for w, r in zip(weights, rows))), 4)
                    for k in keys
                }
            ds_summary[mode] = mode_agg
        out[ds_name] = ds_summary
        print(f"[NoiseStats] {ds_name} ({len(files)} seqs): all7 ori_mean_angle_deg -> "
              f"noitom={ds_summary['noitom']['all7']['ori_mean_angle_deg']:.2f}, "
              f"gp_paper={ds_summary['gp_paper']['all7']['ori_mean_angle_deg']:.2f}, "
              f"gp_code={ds_summary['gp_code']['all7']['ori_mean_angle_deg']:.2f} | "
              f"acc_axis_rms -> "
              f"noitom={ds_summary['noitom']['all7']['acc_axis_rms_ms2']:.3f}, "
              f"gp_paper={ds_summary['gp_paper']['all7']['acc_axis_rms_ms2']:.3f}, "
              f"gp_code={ds_summary['gp_code']['all7']['acc_axis_rms_ms2']:.3f}")

    out_path = PROJECT_ROOT / args.output_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved noise statistics to {out_path}")


if __name__ == "__main__":
    main()
