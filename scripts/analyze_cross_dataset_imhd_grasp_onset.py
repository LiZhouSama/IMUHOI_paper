#!/usr/bin/env python3
"""IMHD: how the OMOMO-trained OT loses the grasp after contact onset.

Inputs are the per-frame error exports of the IMHD target HP + target VC pipeline with the target OT ("own") and with
the OMOMO OT (written by the frame-export block of run_module_swap.sh), plus the GT test data. HP and VC are identical
in both runs, so the hand-object relative error differs only through the OT.

    python scripts/analyze_cross_dataset_imhd_grasp_onset.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "outputs/IMUHOI++/RNN_cano/cross_dataset_omomo_20261109/module_swap/frame_errors"
OUT = ROOT / "experiments/07_cross_dataset_generalization/module_swap/imhd_grasp_onset.md"
BINS = ((0, 5), (5, 15), (15, 30), (30, 60), (60, 120), (120, 300), (300, 900), (900, None))
EARLY_ONSET = 30  # frames; the OT is initialised from the GT object position at frame 0
MIN_SEGMENT = 30


def contact_segments(contact: np.ndarray):
    edges = np.diff(np.r_[0, contact.astype(int), 0])
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def grasp_vectors(sample: dict) -> torch.Tensor:
    """Palm-to-object-origin vector in the object frame on GT contact frames (what the OT predicts as dir x length)."""
    joints, obj, rot = sample["position_global_full_gt_world"].float(), sample["obj_trans"].float(), sample["obj_rot"].float()
    out = []
    for key, joint in (("lhand_contact", 22), ("rhand_contact", 23)):
        c = sample[key].bool()
        out.append(torch.einsum("tji,tj->ti", rot[c], (obj - joints[:, joint])[c]))
    return torch.cat(out)


def main() -> None:
    own, omomo = np.load(FRAMES / "imhd_ot_own.npz"), np.load(FRAMES / "imhd_ot_omomo.npz")
    names = list(own["imhd/seq_name"])
    if names != list(omomo["imhd/seq_name"]):
        raise ValueError("the two exports cover different sequences")
    offsets = own["imhd/offsets"]
    if not np.array_equal(own["imhd/hand_err_cm"], omomo["imhd/hand_err_cm"]):
        print("note: hand errors differ slightly between runs (closed-loop feedback)")
    gt = {}
    for path in sorted(glob.glob(str(ROOT / "process/IMUHOI++cano/processed_split_data_IMHD/test/*.pt"))):
        sample = torch.load(path, map_location="cpu", weights_only=False)
        gt[sample["seq_name"]] = sample

    curves = {"early": {b: ([], []) for b in BINS}, "late": {b: ([], []) for b in BINS}}
    seq_rows = []
    for i, name in enumerate(names):
        sl = slice(offsets[i], offsets[i + 1])
        rel_own, rel_omomo = own["imhd/hoi_rel_err_cm"][sl], omomo["imhd/hoi_rel_err_cm"][sl]
        contact = own["imhd/gt_contact"][sl]
        on = lambda rel: np.concatenate([rel[contact[:, h], h] for h in (0, 1)]).mean()
        seq_rows.append((name.split("__")[-1], gt[name]["obj_name"], on(rel_own), on(rel_omomo)))
        for hand in (0, 1):
            for start, end in contact_segments(contact[:, hand]):
                if end - start < MIN_SEGMENT:
                    continue
                kind = "early" if start < EARLY_ONSET else "late"
                for b in BINS:
                    lo, hi = start + b[0], end if b[1] is None else min(end, start + b[1])
                    if hi > lo:
                        curves[kind][b][0].append(rel_own[lo:hi, hand].mean())
                        curves[kind][b][1].append(rel_omomo[lo:hi, hand].mean())

    lines = [
        "# IMHD：OMOMO 训练的 OT 在接触开始后如何偏离",
        "",
        "HP、VC 都是 IMHD 训练的，只有 OT 不同（own = IMHD 训练，OMOMO = OMOMO 训练）。",
        "误差为 GT 接触帧上的手-物相对误差 |(物体 − 手)预测 − (物体 − 手)GT|，单位 cm。",
        "",
        "## 误差随接触开始后帧数的变化",
        "",
        f"“开头接触”= 接触段在前 {EARLY_ONSET} 帧内开始（OT 在第 0 帧用 GT 物体位置初始化抓握向量）；"
        f"“中途接触”= 之后才开始。只统计长度 ≥ {MIN_SEGMENT} 帧的接触段。",
        "",
    ]
    for kind, label in (("early", "开头接触"), ("late", "中途接触")):
        lines += [f"**{label}（{len(curves[kind][BINS[0]][0])} 段）**", "", "| 接触开始后帧数 | own OT | OMOMO OT | 差 | 段数 |",
                  "|---|---|---|---|---|"]
        for b in BINS:
            a, o = curves[kind][b]
            if a:
                span = f"{b[0]}–{b[1]}" if b[1] is not None else f"{b[0]} 以后"
                lines.append(f"| {span} | {np.mean(a):.1f} | {np.mean(o):.1f} | {np.mean(o) - np.mean(a):+.1f} | {len(a)} |")
        lines.append("")

    lines += ["## 逐序列", "", "| 序列 | 物体 | own OT | OMOMO OT |", "|---|---|---|---|"]
    lines += [f"| {seq} | {obj} | {a:.1f} | {o:.1f} |" for seq, obj, a, o in seq_rows]
    lines += ["", "## GT 抓握向量（物体坐标系下，手掌 → 物体原点）", "",
              "| 物体 | 平均长度 (m) | 围绕平均向量的离散 (m) |", "|---|---|---|"]
    for obj in sorted({gt[n]["obj_name"] for n in names}):
        g = torch.cat([grasp_vectors(gt[n]) for n in names if gt[n]["obj_name"] == obj])
        lines.append(f"| IMHD {obj} | {g.norm(dim=-1).mean():.2f} | {(g - g.mean(0)).norm(dim=-1).mean():.2f} |")
    files = sorted(glob.glob(str(ROOT / "process/IMUHOI++cano/processed_split_data_OMOMO_full/train/*.pt")))
    files = list(np.random.default_rng(0).permutation(files)[:400])
    per_object = {}
    for path in files:
        sample = torch.load(path, map_location="cpu", weights_only=False)
        g = grasp_vectors(sample)
        if len(g):
            per_object.setdefault(sample["obj_name"], []).append(g)
    omomo_all = torch.cat([torch.cat(v) for v in per_object.values()])
    lines.append(f"| OMOMO 训练集（400 条序列，全部物体） | {omomo_all.norm(dim=-1).mean():.2f} | — |")
    if "suitcase" in per_object:
        lines.append(f"| OMOMO suitcase | {torch.cat(per_object['suitcase']).norm(dim=-1).mean():.2f} | — |")
    text = "\n".join(lines) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
