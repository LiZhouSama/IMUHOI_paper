#!/usr/bin/env python3
"""Cross-dataset table with both methods trained on OMOMO only: 3-branch IMUHOI vs IMUHOI++.

Both rows use the current code (online HP v_init fix of 2026-11-18) and the unified online protocol.
  IMUHOI++  OMOMO: paper_hpfix main/full/omomo (main-table row); targets: paper_hpfix cross/<ds> (tab:cross_dataset).
  IMUHOI    OMOMO: paper_hpfix main/imuhoi/omomo (main-table row); targets: run_cross_imuhoi3b.sh.
The IMUHOI++ cells are checked against tab:cross_dataset in docs/latex.tex. Obj / HOI differences on the target
datasets get a paired bootstrap over test sequences. The pre-fix 2026-11-09 IMUHOI run is reported for reference.

    python scripts/summarize_cross_dataset_vs_imuhoi.py
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/IMUHOI++/RNN_cano"
HPFIX = RUNS / "paper_hpfix_20261118/runs"
CROSS = RUNS / "cross_dataset_omomo_20261109"
EXP = ROOT / "experiments/07_cross_dataset_generalization"
LATEX = ROOT / "docs/latex.tex"
ORDER = ("omomo", "imhd", "behave", "hodome", "pahoi")
NAMES = {"omomo": "OMOMO", "behave": "BEHAVE", "imhd": "IMHD", "pahoi": "PAHOI", "hodome": "HODome"}
SEQUENCES = {"omomo": 1173, "behave": 59, "imhd": 15, "pahoi": 113, "hodome": 36}
METHODS = ("imuhoi", "ours")
LABELS = {"imuhoi": "IMUHOI", "ours": "IMUHOI++"}
TEX_LABELS = {"imuhoi": "IMUHOI", "ours": r"\textbf{IMUHOI++}"}  # as in tab:sota_object_metrics
ARCH = {"imuhoi": ("imuhoi", "imuhoi"), "ours": ("v5", "v2")}
# key, column name, unit, result key
METRICS = (
    ("obj", "Obj Err", "cm", "obj_trans_err_fusion_refine"),
    ("hoi", "HOI Err", "cm", "hoi_err_fusion"),
    ("mpjpe", "MPJPE", "cm", "mpjpe"),
    ("mpjre", "MPJRE", "deg", "mpjre_angle"),
    ("root", "Root Err", "cm", "root_trans_err"),
    ("jitter", "Jitter", "mm/f²", "jitter"),
    ("obj_jitter", "Obj Jitter", "mm/f²", "obj_jitter"),
)
PROTOCOL = {
    "hoi_metric_protocol": "contact_palm", "hoi_aggregation": "mean_of_per_sequence_observation_means",
    "inference_mode": "batch_online", "resolved_online_window": 60, "resolved_online_lookahead": 10,
    "online_batch_size": 48, "human_pose_smoothing_half_width": 7, "online_obj_vel_init_diff_frames": 3,
    "contact_init_frame": 0, "seed": 42, "simulate_imu_noise": True, "simulate_imu_noise_seed": 42,
    "eval_imu_noise": False, "mpjre_axis_angle_conversion": "canonical_float64",
}
BOOT = 4000


def paths(method: str, ds: str, fixed: bool = True) -> tuple[Path, Path]:
    if method == "ours":
        d = HPFIX / ("main/full/omomo" if ds == "omomo" else f"cross/{ds}")
        return d / "eval.json", d / "records.json"
    if ds == "omomo":
        d = HPFIX / "main/imuhoi/omomo"
        return d / "eval.json", d / "records.json"
    d = CROSS / ("imuhoi3b_hpfix" if fixed else "imuhoi3b")
    return d / f"eval_{ds}.json", d / f"eval_{ds}_records.json"


def load(method: str, ds: str, fixed: bool = True) -> dict:
    eval_path, records_path = paths(method, ds, fixed)
    report = json.loads(eval_path.read_text())
    for key, value in PROTOCOL.items():
        if report.get(key) != value:
            raise ValueError(f"{eval_path}: {key}={report.get(key)!r}, expected {value!r}")
    if (report["velocity_contact_arch"], report["object_trans_arch"]) != ARCH[method]:
        raise ValueError(f"{eval_path}: architecture does not match {method}")
    records = json.loads(records_path.read_text())
    seqs = records["datasets"][ds]
    if len(seqs) != SEQUENCES[ds]:
        raise ValueError(f"{records_path}: {len(seqs)} sequences, expected {SEQUENCES[ds]}")
    for module in ("human_pose", "velocity_contact", "object_trans"):
        if "omomo" not in records["protocol"][f"{module}_checkpoint"]:
            raise ValueError(f"{records_path}: {module} checkpoint is not OMOMO-trained")
    result = report["results"][ds]
    row = {key: float(result[rk]) for key, _, _, rk in METRICS}
    per_seq = {s["seq_name"]: (s["obj_trans_err_fusion_published_cm"],
                               np.nan if s["hoi_err_fusion_cm"] is None else s["hoi_err_fusion_cm"]) for s in seqs}
    obj, hoi = np.array(list(per_seq.values()), dtype=float).T
    if abs(obj.mean() - row["obj"]) > 0.02 or abs(np.nanmean(hoi) - row["hoi"]) > 0.02:
        raise ValueError(f"{records_path}: sequence means do not reproduce {eval_path}")
    return {"row": row, "seqs": per_seq, "source": str(eval_path.relative_to(ROOT))}


def latex_cells() -> dict[str, list[str]]:
    text = LATEX.read_text()
    start = text.index(r"\label{tab:cross_dataset}")
    block = text[start:text.index(r"\end{tabular}", start)]
    cells = {}
    for ds in ORDER:
        line = re.search(rf"^{NAMES[ds]} &([^\n]*)\\\\", block, flags=re.M)
        cells[ds] = [c.strip().replace(r"\textbf{", "").rstrip("}") for c in line.group(1).split("&")][-len(METRICS):]
    return cells


def bootstrap(a: dict, b: dict, index: int, rng) -> tuple[float, float, float]:
    """Paired mean difference b - a over sequences with both values, 95% percentile interval."""
    names = [n for n in a if not (np.isnan(a[n][index]) or np.isnan(b[n][index]))]
    d = np.array([b[n][index] - a[n][index] for n in names])
    boots = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
    return d.mean(), *np.percentile(boots, [2.5, 97.5])


def main() -> None:
    data = {m: {ds: load(m, ds) for ds in ORDER} for m in METHODS}
    # Pre-HP-fix IMUHOI runs; the PAHOI one used the pre-fix PAHOI corpus (object alignment bug) and was archived
    # outside the repository on 2026-11-21, so that row is reported without a pre-fix value.
    prefix = {ds: load("imuhoi", ds, fixed=False) for ds in ORDER[1:] if paths("imuhoi", ds, fixed=False)[0].is_file()}
    for ds, cells in latex_cells().items():
        ours = [f"{data['ours'][ds]['row'][k]:.2f}" for k, *_ in METRICS]
        if cells != ours:
            raise ValueError(f"tab:cross_dataset {ds}: manuscript {cells} != run {ours}")
    rng = np.random.default_rng(42)
    stats = {ds: [bootstrap(data["imuhoi"][ds]["seqs"], data["ours"][ds]["seqs"], i, rng) for i in (0, 1)]
             for ds in ORDER[1:]}

    # Markdown
    head = "| Dataset | Method | " + " | ".join(f"{n} ({u})" for _, n, u, _ in METRICS) + " |"
    md = ["# 跨数据集泛化：IMUHOI 与 IMUHOI++ 都只在 OMOMO 上训练", "",
          "两种方法都只用 OMOMO 训练，直接在 OMOMO 测试集和其他四个数据集的完整序列测试集上评测，不做微调。",
          "统一在线协议（窗口 60 / 前瞻 10，HP 平滑 7，速度 3 帧差分初始化，初始接触 0，Noitom 噪声 seed 42，batch 48），"
          "都用 2026-11-18 修复在线 HP 初值后的代码。OMOMO 两行就是主表的 IMUHOI 和 IMUHOI++ 行。"
          "IMUHOI 是主表里的三分支 IMUHOI（同一组 OMOMO checkpoint）。每个数据集内较好的值加粗。", "",
          head, "|" + "---|" * (len(METRICS) + 2)]
    for ds in ORDER:
        for m in METHODS:
            cells = []
            for k, *_ in METRICS:
                v, other = data[m][ds]["row"][k], data[METHODS[1 - METHODS.index(m)]][ds]["row"][k]
                cells.append(f"**{v:.2f}**" if round(v, 2) < round(other, 2) else f"{v:.2f}")
            md.append(f"| {NAMES[ds] if m == 'imuhoi' else ''} | {LABELS[m]} | " + " | ".join(cells) + " |")
    md += ["", "## IMUHOI++ − IMUHOI（目标数据集，逐序列配对 bootstrap，95% 区间）", "",
           "| Dataset | 序列数 | ΔObj (cm) | ΔHOI (cm) | Obj 相对变化 | HOI 相对变化 |", "|---|---|---|---|---|---|"]
    for ds in ORDER[1:]:
        (do, lo, hi), (dh, lh, hh) = stats[ds]
        a = data["imuhoi"][ds]["row"]
        md.append(f"| {NAMES[ds]} | {SEQUENCES[ds]} | {do:+.2f} [{lo:+.2f}, {hi:+.2f}] | {dh:+.2f} [{lh:+.2f}, {hh:+.2f}] | "
                  f"{(data['ours'][ds]['row']['obj'] / a['obj'] - 1) * 100:+.1f}% | "
                  f"{(data['ours'][ds]['row']['hoi'] / a['hoi'] - 1) * 100:+.1f}% |")
    mean = {m: {k: np.mean([data[m][ds]["row"][k] for ds in ORDER[1:]]) for k, *_ in METRICS} for m in METHODS}
    md += ["", "四个目标数据集的平均：" + "；".join(
        f"{n} IMUHOI {mean['imuhoi'][k]:.2f} / IMUHOI++ {mean['ours'][k]:.2f}" for k, n, _, _ in METRICS) + "。",
        "", "## IMUHOI：HP 修复前（2026-11-09）与修复后", "",
        "| Dataset | " + " | ".join(n for _, n, _, _ in METRICS) + " |", "|" + "---|" * (len(METRICS) + 1)]
    for ds in ORDER[1:]:
        md.append(f"| {NAMES[ds]} | " + " | ".join(
            f"{data['imuhoi'][ds]['row'][k]:.2f}" + (f" ({prefix[ds]['row'][k]:.2f})" if ds in prefix else "")
            for k, *_ in METRICS) + " |")
    md += ["", "括号内为修复前。PAHOI 的修复前运行用的是物体对齐修复前的语料，已移出仓库，所以这一行没有括号。"
           if "pahoi" not in prefix else "括号内为修复前。", "", "来源：", ""]
    md += [f"- {LABELS[m]} {NAMES[ds]}：`{data[m][ds]['source']}`" for m in METHODS for ds in ORDER]

    # LaTeX
    tex = [r"\begin{table*}[t]", r"\centering",
           r"\caption{Cross-dataset generalization: both methods are trained on OMOMO only and tested on the OMOMO "
           r"test set and on each other dataset without fine-tuning. Lower is better; the better value per dataset "
           r"is in \textbf{bold}.}",
           r"\vspace{-3mm}", r"\label{tab:cross_dataset}", r"\setlength{\tabcolsep}{4pt}",
           r"\renewcommand{\arraystretch}{1.06}", r"\small", r"\begin{tabular}{ll*{7}{c}}", r"\toprule",
           r"\textbf{Dataset} & \textbf{Method} & " + " & ".join(n for _, n, _, _ in METRICS) + r" \\",
           r"& & " + " & ".join("(" + u.replace("²", "$^2$") + ")" for _, _, u, _ in METRICS) + r" \\"]
    for ds in ORDER:
        tex.append(r"\midrule")
        for m in METHODS:
            cells = []
            for k, *_ in METRICS:
                v, other = data[m][ds]["row"][k], data[METHODS[1 - METHODS.index(m)]][ds]["row"][k]
                cells.append(rf"\textbf{{{v:.2f}}}" if round(v, 2) < round(other, 2) else f"{v:.2f}")
            first = rf"\multirow{{2}}{{*}}{{{NAMES[ds]}}}" if m == "imuhoi" else ""
            tex.append(f"{first} & {TEX_LABELS[m]} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]

    (EXP / "paper_table_vs_imuhoi.md").write_text("\n".join(md) + "\n")
    (EXP / "paper_table_vs_imuhoi.tex").write_text("\n".join(tex) + "\n")
    with (EXP / "metrics_vs_imuhoi.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "sequences"] + [k for k, *_ in METRICS] + ["source"])
        for ds in ORDER:
            for m in METHODS:
                w.writerow([ds, m, SEQUENCES[ds]] + [f"{data[m][ds]['row'][k]:.6f}" for k, *_ in METRICS]
                           + [data[m][ds]["source"]])
    print("\n".join(md))


if __name__ == "__main__":
    main()
