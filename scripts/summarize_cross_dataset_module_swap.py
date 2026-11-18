#!/usr/bin/env python3
"""Module swap analysis of the cross-dataset gap (OMOMO-trained vs target-trained IMUHOI++).

Cells per target dataset, named by the training source of (HP, VC, OT):
    own      own   / own   / own     in-domain (published)
    vc       own   / OMOMO / own     only VC from OMOMO
    ot       own   / own   / OMOMO   only OT from OMOMO
    vcot     own   / OMOMO / OMOMO   VC + OT from OMOMO
    hp       OMOMO / own   / own     only HP from OMOMO
    omomo    OMOMO / OMOMO / OMOMO   cross-dataset row

The gap omomo - own is split exactly into an HP part and a VC/OT part (Shapley: each is the average of its two swap
effects in the 2x2), plus the interaction. Confidence intervals: paired bootstrap over test sequences.

    python scripts/summarize_cross_dataset_module_swap.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_cross_dataset_omomo import EXPECTED_SEQUENCES, NAMES, PROTOCOL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/IMUHOI++/RNN_cano/cross_dataset_omomo_20261109"
EXP = ROOT / "experiments/07_cross_dataset_generalization/module_swap"
TARGETS = ("imhd", "behave", "hodome", "pahoi")
MODULES = ("human_pose", "velocity_contact", "object_trans")
# cell: ((HP, VC, OT) training source, directory under RUN)
CELLS = {
    "own": (("own", "own", "own"), "indomain/imuhoi++"),
    "vc": (("own", "omomo", "own"), "module_swap/hp_own__vc_omomo__ot_own"),
    "ot": (("own", "own", "omomo"), "module_swap/hp_own__vc_own__ot_omomo"),
    "vcot": (("own", "omomo", "omomo"), "module_swap/hp_own__vcot_omomo"),
    "hp": (("omomo", "own", "own"), "module_swap/hp_omomo__vcot_own"),
    "omomo": (("omomo", "omomo", "omomo"), "imuhoi++"),
}
# key, label, eval-JSON key, display scale, decimals
METRICS = (
    ("obj", "Obj Err (cm)", "obj_trans_err_fusion_refine", 1.0, 2),
    ("hoi", "HOI Err (cm)", "hoi_err_fusion", 1.0, 2),
    ("mpjpe", "MPJPE (cm)", "mpjpe", 1.0, 2),
    ("mpjre", "MPJRE (deg)", "mpjre_angle", 1.0, 2),
    ("root", "Root Err (cm)", "root_trans_err", 1.0, 2),
    ("f1_l", "L-hand F1 (%)", "contact_f1_lhand", 100.0, 1),
    ("f1_r", "R-hand F1 (%)", "contact_f1_rhand", 100.0, 1),
    ("f1_obj", "Obj-motion F1 (%)", "contact_f1_obj", 100.0, 1),
)
# per-sequence values for the bootstrap; their mean must reproduce the eval JSON
SEQ_METRICS = {
    "obj": lambda r: r["obj_trans_err_fusion_published_cm"],
    "hoi": lambda r: r["hoi_err_fusion_cm"],
    "mpjpe": lambda r: r["human_error_cm"]["mpjpe"],
    "root": lambda r: r["human_error_cm"]["root_trans"],
}
N_BOOT = 4000


def load_cell(cell: str, dataset: str) -> tuple[dict, dict]:
    sources, sub = CELLS[cell]
    path = RUN / sub / f"eval_{dataset}.json"
    report = json.loads(path.read_text())
    for key, value in PROTOCOL.items():
        if report.get(key) != value:
            raise ValueError(f"{path}: {key}={report.get(key)!r}, expected {value!r}")
    records = json.loads(path.with_name(f"eval_{dataset}_records.json").read_text())
    for module, source in zip(MODULES, sources):
        is_omomo = "omomo" in records["protocol"][f"{module}_checkpoint"]
        if is_omomo != (source == "omomo"):
            raise ValueError(f"{path}: {module} checkpoint source is not {source}")
    seqs = {r["seq_name"]: r for r in records["datasets"][dataset]}
    if len(seqs) != EXPECTED_SEQUENCES[dataset]:
        raise ValueError(f"{path}: unexpected number of sequences")
    result = report["results"][dataset]
    means = {key: float(result[json_key]) * scale for key, _, json_key, scale, _ in METRICS}
    return means, seqs


def effects(m: dict) -> dict:
    """Exact split of the gap omomo - own; works on scalars or arrays."""
    return {
        "gap": m["omomo"] - m["own"],
        "hp": ((m["hp"] - m["own"]) + (m["omomo"] - m["vcot"])) / 2,
        "vcot": ((m["vcot"] - m["own"]) + (m["omomo"] - m["hp"])) / 2,
        "inter": m["omomo"] - m["hp"] - m["vcot"] + m["own"],
        "vc_at_own_hp": m["vc"] - m["own"],
        "ot_at_own_hp": m["ot"] - m["own"],
        "vcot_at_own_hp": m["vcot"] - m["own"],
        "vc_ot_inter": m["vcot"] - m["vc"] - m["ot"] + m["own"],
    }


def bootstrap(seq_values: dict, rng: np.random.Generator) -> dict:
    """seq_values: cell -> per-sequence array (same order). Returns effect -> (low, high) 95% CI."""
    n = len(next(iter(seq_values.values())))
    idx = rng.integers(0, n, size=(N_BOOT, n))
    means = {cell: np.nanmean(values[idx], axis=1) for cell, values in seq_values.items()}
    return {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in effects(means).items()}


def main() -> None:
    rng = np.random.default_rng(0)
    table, decomposition, rows_csv = {}, {}, []
    for dataset in TARGETS:
        loaded = {cell: load_cell(cell, dataset) for cell in CELLS}
        names = sorted(loaded["own"][1])
        if any(sorted(seqs) != names for _, seqs in loaded.values()):
            raise ValueError(f"{dataset}: cells were evaluated on different sequences")
        table[dataset] = {cell: means for cell, (means, _) in loaded.items()}
        decomposition[dataset] = {}
        for key, fn in SEQ_METRICS.items():
            seq_values = {cell: np.array([fn(seqs[s]) for s in names], float) for cell, (_, seqs) in loaded.items()}
            for cell, values in seq_values.items():
                if abs(np.nanmean(values) - table[dataset][cell][key]) > 0.02:
                    raise ValueError(f"{dataset}/{cell}/{key}: sequence mean does not reproduce the eval JSON")
            point = effects({cell: table[dataset][cell][key] for cell in CELLS})
            decomposition[dataset][key] = (point, bootstrap(seq_values, rng))
        for cell in CELLS:
            rows_csv.append({"dataset": dataset, "cell": cell, "hp": CELLS[cell][0][0], "vc": CELLS[cell][0][1],
                             "ot": CELLS[cell][0][2], **table[dataset][cell]})

    lines = [
        "# 跨数据集差距的模块互换分析",
        "",
        "每个模块标注训练来源：own = 在目标数据集上训练（in-domain，论文结果），OMOMO = 只在 OMOMO 上训练。",
        "评测协议与 07 主表相同（完整序列测试集，7/3，Noitom 噪声 seed 42），只评测、不重训。",
        "",
        "## 1. 六种组合的结果",
        "",
    ]
    cell_label = {c: " / ".join("OMOMO" if s == "omomo" else "own" for s in CELLS[c][0]) for c in CELLS}
    order = ("own", "vc", "ot", "vcot", "hp", "omomo")
    for dataset in TARGETS:
        lines += [f"**{NAMES[dataset]}**", "", "| HP / VC / OT | " + " | ".join(m[1] for m in METRICS) + " |",
                  "|" + "---|" * (1 + len(METRICS))]
        for cell in order:
            vals = " | ".join(f"{table[dataset][cell][k]:.{d}f}" for k, _, _, _, d in METRICS)
            lines.append(f"| {cell_label[cell]} | {vals} |")
        lines.append("")

    def fmt(point, ci):
        return f"{point:+.2f} [{ci[0]:+.1f}, {ci[1]:+.1f}]"

    lines += [
        "## 2. 差距拆分：HP vs VC/OT",
        "",
        "差距 = 全 OMOMO − 全 own。HP 部分 = 换 HP 的两个效应的平均（VC/OT 分别为 own 和 OMOMO 时），VC/OT 部分同理，",
        "两者之和恰好等于差距；交互 = 两个 HP 效应之差。方括号为逐序列配对 bootstrap 95% 区间。",
        "",
    ]
    for key, label in (("obj", "Obj Err (cm)"), ("hoi", "HOI Err (cm)"), ("mpjpe", "MPJPE (cm)"), ("root", "Root Err (cm)")):
        lines += [f"**{label}**", "", "| Dataset | own | 差距 | HP 部分 | VC/OT 部分 | 交互 | HP 占比 |", "|---|---|---|---|---|---|---|"]
        acc = {k: [] for k in ("gap", "hp", "vcot", "inter")}
        for dataset in TARGETS:
            point, ci = decomposition[dataset][key]
            for k in acc:
                acc[k].append(point[k])
            share = 100 * point["hp"] / point["gap"] if point["gap"] else float("nan")
            lines.append(f"| {NAMES[dataset]} | {table[dataset]['own'][key]:.2f} | {fmt(point['gap'], ci['gap'])} | "
                         f"{fmt(point['hp'], ci['hp'])} | {fmt(point['vcot'], ci['vcot'])} | "
                         f"{fmt(point['inter'], ci['inter'])} | {share:.0f}% |")
        mean = {k: float(np.mean(v)) for k, v in acc.items()}
        lines.append(f"| 四数据集均值 | {np.mean([table[d]['own'][key] for d in TARGETS]):.2f} | {mean['gap']:+.2f} | "
                     f"{mean['hp']:+.2f} | {mean['vcot']:+.2f} | {mean['inter']:+.2f} | "
                     f"{100 * mean['hp'] / mean['gap']:.0f}% |")
        lines.append("")

    lines += [
        "## 3. VC vs OT（HP 固定为 own）",
        "",
        "只换 VC、只换 OT、两者都换相对全 own 的增量；交互 = 两者都换 − 只换 VC − 只换 OT。",
        "",
    ]
    for key, label in (("obj", "Obj Err (cm)"), ("hoi", "HOI Err (cm)")):
        lines += [f"**{label}**", "", "| Dataset | 只换 VC | 只换 OT | VC + OT | 交互 |", "|---|---|---|---|---|"]
        for dataset in TARGETS:
            point, ci = decomposition[dataset][key]
            lines.append(f"| {NAMES[dataset]} | {fmt(point['vc_at_own_hp'], ci['vc_at_own_hp'])} | "
                         f"{fmt(point['ot_at_own_hp'], ci['ot_at_own_hp'])} | "
                         f"{fmt(point['vcot_at_own_hp'], ci['vcot_at_own_hp'])} | "
                         f"{fmt(point['vc_ot_inter'], ci['vc_ot_inter'])} |")
        lines.append("")
    text = "\n".join(lines)

    fields = ["dataset", "cell", "hp", "vc", "ot"] + [m[0] for m in METRICS]
    for directory in (RUN / "module_swap", EXP):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.md").write_text(text)
        with open(directory / "metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows_csv)
    print(text)


if __name__ == "__main__":
    main()
