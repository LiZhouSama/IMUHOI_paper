#!/usr/bin/env python3
"""Cross-dataset generalization table: IMUHOI++ trained on OMOMO only, tested on OMOMO and the other four datasets.

Reads the full-sequence eval JSONs written by
experiments/07_cross_dataset_generalization/run_cross_dataset.sh and refuses to summarize a run that
deviates from the unified online protocol (7/3, Noitom noise seed 42) or was not trained on OMOMO.

    python scripts/summarize_cross_dataset_omomo.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/IMUHOI++/RNN_cano/cross_dataset_omomo_20261109"
EXP = ROOT / "experiments/07_cross_dataset_generalization"
TARGETS = ("imhd", "behave", "hodome", "pahoi")  # evaluated by run_cross_dataset.sh
ROW_ORDER = ("omomo",) + TARGETS  # source dataset first
NAMES = {"omomo": "OMOMO", "behave": "BEHAVE", "imhd": "IMHD", "pahoi": "PAHOI", "hodome": "HODome"}
EXPECTED_SEQUENCES = {"behave": 59, "imhd": 15, "pahoi": 113, "hodome": 36}
# Source dataset: the published IMUHOI++ row (paper Tables 1 and 2), not re-evaluated here.
PUBLISHED_OMOMO = {
    "dataset": "omomo", "sequences": 1173, "source": "paper Tables 1 and 2 (published IMUHOI++ row)",
    "obj": 13.34, "hoi": 10.48, "mpjpe": 2.99, "mpjre": 4.39, "root": 6.00, "jitter": 2.96, "obj_jitter": 4.80,
}
OMOMO_RUN_MARKER = "vc_v5_20260930_ot_omomo_v5ar_unified"
# key, name, unit, result key (None = derived), decimals, display scale
METRICS = (
    ("obj", "Obj Err", "cm", "obj_trans_err_fusion_refine", 2, 1.0),
    ("hoi", "HOI Err", "cm", "hoi_err_fusion", 2, 1.0),
    ("mpjpe", "MPJPE", "cm", "mpjpe", 2, 1.0),
    ("mpjre", "MPJRE", "deg", "mpjre_angle", 2, 1.0),
    ("geodesic", "Geodesic", "deg", None, 2, 1.0),
    ("root", "Root Err", "cm", "root_trans_err", 2, 1.0),
    ("jitter", "Jitter", "mm/f²", "jitter", 2, 1.0),
    ("obj_jitter", "Obj Jitter", "mm/f²", "obj_jitter", 2, 1.0),
    ("f1_l", "Left-hand F1", "%", "contact_f1_lhand", 1, 100.0),
    ("f1_r", "Right-hand F1", "%", "contact_f1_rhand", 1, 100.0),
    ("f1_obj", "Obj-motion F1", "%", "contact_f1_obj", 1, 100.0),
)
# Columns of the paper table; the remaining metrics are only written to metrics.csv.
TABLE_METRICS = tuple(m for m in METRICS if m[0] not in {"geodesic", "f1_l", "f1_r", "f1_obj"})
PROTOCOL = {
    "hoi_metric_protocol": "contact_palm", "hoi_hand_anchor": "palms_22_23",
    "hoi_aggregation": "mean_of_per_sequence_observation_means", "inference_mode": "batch_online",
    "resolved_online_window": 60, "resolved_online_lookahead": 10, "online_batch_size": 48,
    "human_pose_smoothing_half_width": 7, "online_obj_vel_init_diff_frames": 3,
    "object_trans_nocontact_lock_vertical": False, "eval_oracle_vc": None, "eval_vc_contact_init": None,
    "contact_init_frame": 0, "seed": 42, "simulate_imu_noise": True, "simulate_imu_noise_seed": 42,
    "eval_imu_noise": False, "mpjre_axis_angle_conversion": "canonical_float64",
    "velocity_contact_arch": "v5", "object_trans_arch": "v2",
}


def load_row(dataset: str) -> dict:
    path = RUN / "imuhoi++" / f"eval_{dataset}.json"
    report = json.loads(path.read_text())
    for key, value in PROTOCOL.items():
        if report.get(key) != value:
            raise ValueError(f"{path}: {key}={report.get(key)!r}, expected {value!r}")
    if OMOMO_RUN_MARKER not in report["config"]:
        raise ValueError(f"{path}: config {report['config']} is not the OMOMO run")

    records_path = path.with_name(f"eval_{dataset}_records.json")
    records = json.loads(records_path.read_text())
    if len(records["datasets"][dataset]) != EXPECTED_SEQUENCES[dataset]:
        raise ValueError(f"{records_path}: unexpected number of sequences")
    for module in ("human_pose", "velocity_contact", "object_trans"):
        if "omomo" not in records["protocol"][f"{module}_checkpoint"]:
            raise ValueError(f"{records_path}: {module} checkpoint is not OMOMO-trained")

    result = report["results"][dataset]
    row = {"dataset": dataset, "sequences": EXPECTED_SEQUENCES[dataset], "source": str(path.relative_to(ROOT))}
    for key, _, _, result_key, *_ in METRICS:
        if result_key is not None:
            row[key] = float(result[result_key])
    geodesic = result["per_joint_rot"]["geodesic_deg"]
    row["geodesic"] = sum(geodesic) / len(geodesic)
    return row


def row_cells(row: dict) -> list[str]:
    return [f"{row[key] * scale:.{decimals}f}" for key, _, _, _, decimals, scale in TABLE_METRICS]


def markdown(rows: dict) -> str:
    lines = [
        "# 跨数据集泛化：IMUHOI++ 只在 OMOMO 上训练，在 OMOMO 测试集和其他四个数据集上测试",
        "",
        "完整序列测试集，统一在线协议（窗口 60 / 前瞻 10，HP 平滑 7，速度 3 帧差分初始化，初始接触 0，Noitom 噪声 seed 42），不做微调。",
        "",
        "| Dataset | " + " | ".join(f"{name} ({unit})" for _, name, unit, *_ in TABLE_METRICS) + " |",
        "|" + "---|" * (1 + len(TABLE_METRICS)),
    ]
    for dataset in ROW_ORDER:
        lines.append(f"| {NAMES[dataset]} | " + " | ".join(row_cells(rows[dataset])) + " |")
    return "\n".join(lines) + "\n"


def latex(rows: dict) -> str:
    units = " & ".join(f"({unit})".replace("²", "$^2$") for _, _, unit, *_ in TABLE_METRICS)
    lines = [
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Cross-dataset generalization of our method: trained on OMOMO only and tested on the OMOMO test set "
        "and on each other dataset without fine-tuning. Lower is better.}",
        "\\vspace{-3mm}", "\\label{tab:cross_dataset}", "\\setlength{\\tabcolsep}{4pt}",
        "\\renewcommand{\\arraystretch}{1.06}", "\\small",
        f"\\begin{{tabular}}{{l*{{{len(TABLE_METRICS)}}}{{c}}}}", "\\toprule",
        "\\textbf{Dataset} & " + " & ".join(name for _, name, *_ in TABLE_METRICS) + " \\\\",
        f"& {units} \\\\", "\\midrule",
    ]
    for dataset in ROW_ORDER:
        lines.append(f"{NAMES[dataset]} & " + " & ".join(row_cells(rows[dataset])) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = {dataset: load_row(dataset) for dataset in TARGETS}
    rows["omomo"] = PUBLISHED_OMOMO
    text = markdown(rows)
    tex = latex(rows)
    fields = ["dataset", "sequences"] + [m[0] for m in METRICS] + ["source"]
    EXP.mkdir(parents=True, exist_ok=True)
    for directory in (RUN, EXP):
        (directory / "paper_table.md").write_text(text)
        (directory / "paper_table.tex").write_text(tex)
        with open(directory / "metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows[d] for d in ROW_ORDER)
    print(text)


if __name__ == "__main__":
    main()
