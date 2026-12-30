#!/usr/bin/env python3
"""Aggregate 5-dataset Noitom vs GP-Paper vs GP-Code evaluations for IMU-HOI++ and IMU-HOI."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX_ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
OUT_ROOT = PROJECT_ROOT / "outputs/IMUHOI++/RNN_cano/gp_noise_eval_20261203"
HPFIX_RUNS = PROJECT_ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/main"
IMHDFIX_EVALS = IMHDFIX_ROOT / "outputs/imhdfix_20261202/evals/main"

DATASETS = ("omomo", "imhd", "behave", "hodome", "pahoi")
DATASET_LABELS = {
    "omomo": "OMOMO",
    "imhd": "IMHD (synth)",
    "behave": "BEHAVE",
    "hodome": "HODome",
    "pahoi": "PAHOI",
}
ROWS = ("imuhoi", "full")
ROW_LABELS = {"imuhoi": "IMU-HOI", "full": "IMU-HOI++"}
MODES = ("noitom", "gp_paper", "gp_code")
MODE_LABELS = {
    "noitom": "Ours (Noitom)",
    "gp_paper": "GP-Paper",
    "gp_code": "GP-Code",
}

METRICS = (
    ("obj_trans_err_fusion", "Obj (cm)"),
    ("hoi_err_fusion", "HOI (cm)"),
    ("obj_jitter", "ObjJit"),
    ("mpjpe", "MPJPE (cm)"),
    ("mpjre_angle", "MPJRE (deg)"),
    ("root_trans_err", "Root (cm)"),
    ("jitter", "HumJit"),
    ("contact_f1_lhand", "F1-L"),
    ("contact_f1_rhand", "F1-R"),
    ("contact_f1_obj", "F1-Obj"),
)


def _load_eval_metrics(mode: str, row: str, dataset: str) -> dict[str, float]:
    if mode == "noitom":
        if dataset == "imhd":
            path = IMHDFIX_EVALS / row / "imhd/eval.json"
        else:
            path = HPFIX_RUNS / row / dataset / "eval.json"
    else:
        path = OUT_ROOT / "runs" / mode / row / dataset / "eval.json"

    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    res = data["results"][dataset]
    return {k: float(res.get(k, float("nan"))) for k, _ in METRICS}


def main() -> int:
    table: dict = {}
    for mode in MODES:
        table[mode] = {}
        for row in ROWS:
            table[mode][row] = {}
            for ds in DATASETS:
                table[mode][row][ds] = _load_eval_metrics(mode, row, ds)
            # 5-dataset macro average (same pooling convention as the paper headline)
            avg = {}
            for k, _ in METRICS:
                avg[k] = sum(table[mode][row][ds][k] for ds in DATASETS) / len(DATASETS)
            table[mode][row]["mean5"] = avg

    # Compute relative reductions of IMU-HOI++ over IMU-HOI for each mode & dataset
    reductions: dict = {}
    for mode in MODES:
        reductions[mode] = {}
        for ds in (*DATASETS, "mean5"):
            base = table[mode]["imuhoi"][ds]
            ours = table[mode]["full"][ds]
            reductions[mode][ds] = {
                "obj_rel_pct": 100.0 * (base["obj_trans_err_fusion"] - ours["obj_trans_err_fusion"]) / base["obj_trans_err_fusion"],
                "hoi_rel_pct": 100.0 * (base["hoi_err_fusion"] - ours["hoi_err_fusion"]) / base["hoi_err_fusion"],
                "root_rel_pct": 100.0 * (base["root_trans_err"] - ours["root_trans_err"]) / base["root_trans_err"],
                "obj_abs_diff_cm": base["obj_trans_err_fusion"] - ours["obj_trans_err_fusion"],
                "hoi_abs_diff_cm": base["hoi_err_fusion"] - ours["hoi_err_fusion"],
            }

    summary = {"metrics": table, "imuhoipp_vs_imuhoi_reduction": reductions}
    out_json = OUT_ROOT / "summary_all5.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print concise Markdown tables
    lines = []
    lines.append("# GlobalPose 7-IMU Noise Evaluation Summary (5 Datasets)\n")
    lines.append("## 1. Object & Interaction Metrics (`Obj / HOI / ObjJit`)\n")
    header = "| Noise Regime | Method | OMOMO | IMHD | BEHAVE | HODome | PAHOI | 5-Set Mean |"
    sep = "|---|---|---|---|---|---|---|---|"
    lines.extend([header, sep])
    for mode in MODES:
        for row in ROWS:
            cells = []
            for ds in (*DATASETS, "mean5"):
                m = table[mode][row][ds]
                cells.append(f"{m['obj_trans_err_fusion']:.2f} / {m['hoi_err_fusion']:.2f} / {m['obj_jitter']:.2f}")
            lines.append(f"| {MODE_LABELS[mode]} | {ROW_LABELS[row]} | " + " | ".join(cells) + " |")
        red_cells = []
        for ds in (*DATASETS, "mean5"):
            r = reductions[mode][ds]
            red_cells.append(f"-{r['obj_rel_pct']:.1f}% / -{r['hoi_rel_pct']:.1f}%")
        lines.append(f"| {MODE_LABELS[mode]} | **Δ% (Ours vs IMU-HOI)** | " + " | ".join(red_cells) + " |")

    lines.append("\n## 2. Human Pose & Root Translation Metrics (`MPJPE / MPJRE / Root / HumJit`)\n")
    lines.extend([header, sep])
    for mode in MODES:
        for row in ROWS:
            cells = []
            for ds in (*DATASETS, "mean5"):
                m = table[mode][row][ds]
                cells.append(
                    f"{m['mpjpe']:.2f} / {m['mpjre_angle']:.2f} / {m['root_trans_err']:.2f} / {m['jitter']:.2f}"
                )
            lines.append(f"| {MODE_LABELS[mode]} | {ROW_LABELS[row]} | " + " | ".join(cells) + " |")

    lines.append("\n## 3. Contact F1 (`F1-L / F1-R / F1-Obj`)\n")
    lines.extend([header, sep])
    for mode in MODES:
        for row in ROWS:
            cells = []
            for ds in (*DATASETS, "mean5"):
                m = table[mode][row][ds]
                cells.append(
                    f"{m['contact_f1_lhand']:.3f} / {m['contact_f1_rhand']:.3f} / {m['contact_f1_obj']:.3f}"
                )
            lines.append(f"| {MODE_LABELS[mode]} | {ROW_LABELS[row]} | " + " | ".join(cells) + " |")

    md_text = "\n".join(lines) + "\n"
    out_md = OUT_ROOT / "summary_all5.md"
    out_md.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"Saved {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
