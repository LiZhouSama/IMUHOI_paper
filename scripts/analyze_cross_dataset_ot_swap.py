#!/usr/bin/env python3
"""Where does the OMOMO-trained OT lose on the other datasets?

Compares the in-domain pipeline with the same pipeline where only the OT comes from OMOMO (target HP and target VC kept),
using the per-sequence records of experiments/07_cross_dataset_generalization/run_module_swap.sh and the GT test data:
contact vs no-contact object error, refine head share, drift profile, and within-dataset correlation of the swap cost
with GT interaction geometry. Writes experiments/07_cross_dataset_generalization/module_swap/ot_swap_diagnostics.md.

    python scripts/analyze_cross_dataset_ot_swap.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/IMUHOI++/RNN_cano/cross_dataset_omomo_20261109"
OUT = ROOT / "experiments/07_cross_dataset_generalization/module_swap/ot_swap_diagnostics.md"
CELLS = {"own": "indomain/imuhoi++", "ot": "module_swap/hp_own__vc_own__ot_omomo"}
TEST_DIRS = {
    "imhd": "processed_split_data_IMHD", "behave": "processed_split_data_BEHAVE",
    "hodome": "processed_split_data_HODOME", "pahoi": "processed_split_data_PAHOI_full",
}
NAMES = {"imhd": "IMHD", "behave": "BEHAVE", "hodome": "HODome", "pahoi": "PAHOI"}
OMOMO_TRAIN = ROOT / "process/IMUHOI++cano/processed_split_data_OMOMO_full/train"


def records(cell: str, dataset: str) -> dict:
    path = RUN / CELLS[cell] / f"eval_{dataset}_records.json"
    return {r["seq_name"]: r for r in json.loads(path.read_text())["datasets"][dataset]}


def gt_geometry(path: str) -> dict:
    s = torch.load(path, map_location="cpu", weights_only=False)
    joints, obj = s["position_global_full_gt_world"].float(), s["obj_trans"].float()
    left, right = s["lhand_contact"].bool(), s["rhand_contact"].bool()
    # palm (joints 22/23) to object origin while that hand is in contact
    lever = torch.cat([(joints[:, 22] - obj).norm(dim=-1)[left], (joints[:, 23] - obj).norm(dim=-1)[right]])
    points = s["obj_points_canonical"].float() * float(s["obj_scale"].float().mean())
    return {
        "lever": float(lever.mean()) if len(lever) else np.nan,
        "radius": float(points.norm(dim=-1).max()),
        "obj_speed": float((obj[1:] - obj[:-1]).norm(dim=-1).mean() * 30),
        "bimanual": float((left & right).float().mean()),
    }


def omomo_train_lever(max_files: int = 500) -> float:
    files = sorted(glob.glob(str(OMOMO_TRAIN / "*.pt")))
    files = list(np.random.default_rng(0).permutation(files)[:max_files])
    return float(np.nanmean([gt_geometry(f)["lever"] for f in files]))


def main() -> None:
    lines = [
        "# OMOMO 训练的 OT 在其他数据集上哪里变差",
        "",
        "对比全 own（in-domain）与只把 OT 换成 OMOMO 训练（HP、VC 保持 own）。数值为逐序列均值（cm）。",
        "",
        "| Dataset | Obj 全帧 | Obj 接触帧 | Obj 非接触帧 | refine 前 Obj | refine 贡献 | 前 10% 帧 Obj | 漂移斜率 (cm/100 帧) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    pooled = []
    max_weight_diff = 0.0
    lever_ref = omomo_train_lever()
    for dataset in TEST_DIRS:
        own, ot = records("own", dataset), records("ot", dataset)
        if set(own) != set(ot):
            raise ValueError(f"{dataset}: cells were evaluated on different sequences")

        def mean(recs, fn):
            return float(np.nanmean([fn(r) for r in recs.values()]))

        def pair(fn):
            return f"{mean(own, fn):.2f} → {mean(ot, fn):.2f}"

        refine = lambda r: r["obj_trans_err_fusion_published_cm"] - r["obj_trans_err_fusion_raw_cm"]
        lines.append(
            f"| {NAMES[dataset]} | {pair(lambda r: r['obj_trans_err_fusion_published_cm'])} | "
            f"{pair(lambda r: r['obj_error_on_contact_cm'])} | {pair(lambda r: r['obj_error_off_contact_cm'])} | "
            f"{pair(lambda r: r['obj_trans_err_fusion_raw_cm'])} | {mean(own, refine):+.2f} → {mean(ot, refine):+.2f} | "
            f"{pair(lambda r: r['obj_error_profile_cm']['first_10pct_mean'])} | "
            f"{pair(lambda r: r['obj_error_profile_cm']['slope_per_100_frames'])} |"
        )
        # Fusion weights come from the VC contact probabilities; the OT only reaches them through closed-loop feedback.
        weights = lambda recs: np.array([[recs[s]["gating"]["mean_weights"][n] for n in ("left_fk", "right_fk", "imu", "static")]
                                         for s in sorted(own)])
        weight_diff = np.abs(weights(own) - weights(ot)).max()
        if weight_diff > 0.05:
            raise ValueError(f"{dataset}: fusion weights changed by {weight_diff:.3f} with the OT")
        max_weight_diff = max(max_weight_diff, float(weight_diff))
        geometry = {}
        for path in sorted(glob.glob(str(ROOT / "process/IMUHOI++cano" / TEST_DIRS[dataset] / "test/*.pt"))):
            seq = Path(path).stem
            if seq in own:
                geometry[seq] = gt_geometry(path)
        for seq in own:
            g = geometry[seq]
            pooled.append((dataset, ot[seq]["hoi_err_fusion_cm"] - own[seq]["hoi_err_fusion_cm"],
                           ot[seq]["obj_trans_err_fusion_published_cm"] - own[seq]["obj_trans_err_fusion_published_cm"],
                           abs(g["lever"] - lever_ref), g["radius"], g["obj_speed"], g["bimanual"]))
    lines += ["", f"融合权重由 VC 的接触概率决定，OT 只能通过在线闭环反馈间接影响它；换 OT 前后逐序列平均权重最多相差 "
              f"{max_weight_diff:.3f}，可以视为不变。", ""]

    datasets = np.array([row[0] for row in pooled])
    values = np.array([row[1:] for row in pooled], float)

    def demean(x):
        x = x.copy()
        for d in set(datasets):
            x[datasets == d] -= np.nanmean(x[datasets == d])
        return x

    lines += [
        "## 换 OT 的逐序列损失与 GT 交互几何的关系",
        "",
        f"Spearman 相关，先减去各数据集均值（只看数据集内部的差异）。手物距离 = 接触时手掌到物体原点的距离，"
        f"与 OMOMO 训练集均值 {lever_ref:.2f} m 之差的绝对值。",
        "",
        "| 序列特征 | 与 ΔHOI | 与 ΔObj |",
        "|---|---|---|",
    ]
    for name, column in (("手物距离与 OMOMO 均值之差（绝对值）", 2), ("物体尺寸（半径）", 3), ("物体平均速度", 4), ("双手同时接触的帧比例", 5)):
        cells = []
        for target in (0, 1):
            ok = np.isfinite(values[:, column]) & np.isfinite(values[:, target])
            rho, p = spearmanr(demean(values[:, column])[ok], demean(values[:, target])[ok])
            cells.append(f"ρ={rho:+.2f}（p={p:.1g}，n={ok.sum()}）")
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    text = "\n".join(lines) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
