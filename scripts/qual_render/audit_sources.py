#!/usr/bin/env python3
"""CPU-only source audit; this is NOT verification from exported predictions.

Usage (repository root):
  /home/l/anaconda3/envs/SAGE/bin/python -I scripts/qual_render/audit_sources.py

Exit 2 means the requested paper protocol conflicts with candidates.csv.
No torch imports, inference, rendering, or edits to the candidate CSV occur.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

METHODS = {
    "dip18": "DIP (GT root trans.)",
    "tip": "TIP",
    "transpose": "TransPose",
    "globalpose": "GlobalPose",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--tolerance-cm", type=float, default=0.01)
    parser.add_argument("--output", type=Path, default=Path("outputs/qualitative_20261117/verify_predictions.json"))
    args = parser.parse_args()
    repo = args.repo.resolve()
    candidate_path = repo / "experiments/11_qualitative_selection/candidates.csv"
    table_path = repo / "outputs/Comparisons/all5_baselines_vs_imuhoi_20261023/metrics.json"
    rows = list(csv.DictReader(candidate_path.open()))
    paper_rows = json.loads(table_path.read_text())
    reports = {}

    def load(path):
        path = Path(path)
        if not path.is_absolute():
            path = repo / path
        key = str(path.resolve())
        if key not in reports:
            reports[key] = json.loads(path.read_text())
        return reports[key]

    checks = []
    for row in rows:
        for method, label in METHODS.items():
            paper_row = next(p for p in paper_rows if p["dataset"] == row["dataset"] and p["method"] == label)
            paper = load(paper_row["source"])
            csv_source = load(row[f"{method}_eval_json"])
            sequence = next(p for p in paper["per_sequence"] if p["seq_name"] == row["seq_name"])
            csv_sequence = next(p for p in csv_source["per_sequence"] if p["seq_name"] == row["seq_name"])
            metric_checks = {}
            for metric in ("obj", "hoi"):
                csv_value = float(row[f"{method}_{metric}_sequence_cm"])
                paper_value = float(sequence["metrics"][f"{metric}_err_cm"])
                source_value = float(csv_sequence["metrics"][f"{metric}_err_cm"])
                metric_checks[metric] = {
                    "csv_cm": csv_value,
                    "csv_source_cm": source_value,
                    "csv_matches_its_source": abs(csv_value - source_value) <= args.tolerance_cm,
                    "paper_cm": paper_value,
                    "absolute_difference_cm": abs(csv_value - paper_value),
                    "pass": abs(csv_value - paper_value) <= args.tolerance_cm,
                }
            tail_matches = sequence["num_frames"] == int(row["num_frames"]) + 10
            checks.append({
                "dataset": row["dataset"], "seq_name": row["seq_name"], "method": method,
                "csv_source": row[f"{method}_eval_json"], "paper_source": paper_row["source"],
                "checkpoint": paper["checkpoint"], "protocol": paper["protocol"],
                "paper_root_translation_oracle": paper.get("root_translation_oracle"),
                "csv_root_translation_oracle": csv_source.get("root_translation_oracle"),
                "paper_translation_mode": paper.get("translation_mode"),
                "csv_translation_mode": csv_source.get("translation_mode"),
                "globalpose_physics_applied": paper.get("globalpose_physics_applied"),
                "num_frames": sequence["num_frames"], "ten_extra_tail_frames": tail_matches,
                "metrics": metric_checks,
                "pass": tail_matches and all(v["pass"] for v in metric_checks.values()),
            })
    failed = [c for c in checks if not c["pass"]]
    summary = {}
    for dataset in dict.fromkeys(r["dataset"] for r in rows):
        summary[dataset] = {}
        for method in METHODS:
            selected = [c for c in checks if c["dataset"] == dataset and c["method"] == method]
            summary[dataset][method] = {
                "source_audit": "FAIL" if any(not c["pass"] for c in selected) else "PASS",
                "candidates": len(selected),
                "max_hoi_difference_cm": max(c["metrics"]["hoi"]["absolute_difference_cm"] for c in selected),
                "prediction_verification": "NOT_RUN",
            }
        for method in ("ours", "imuhoi"):
            summary[dataset][method] = {"source_audit": "NOT_RUN", "prediction_verification": "NOT_RUN"}
    result = {
        "status": "BLOCKED_SOURCE_PROTOCOL_CONFLICT" if failed else "SOURCE_AUDIT_PASSED_PREDICTIONS_NOT_VERIFIED",
        "verification_stage": "source_preflight_only",
        "verified_from_exported_predictions": False,
        "predictions_exported": False, "rendering_permitted": False,
        "tolerance_cm": args.tolerance_cm,
        "candidate_csv": str(candidate_path),
        "candidate_csv_sha256": hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        "paper_table": str(table_path),
        "failed_source_checks": len(failed), "total_source_checks": len(checks),
        "summary": summary, "checks": checks,
        "blocking_reason": (
            "Candidate DIP scores use fixed initial root; requested paper DIP uses GT root. "
            "Its joints and contact-palm HOI change while object translation is unchanged. "
            "Need authorization to use paper GT-root JSON as the DIP verification reference, "
            "or to change the requested visual protocol. Do not alter candidates.csv."
        ) if failed else None,
    }
    destination = args.output if args.output.is_absolute() else repo / args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(result["status"])
    for dataset, methods in summary.items():
        print(dataset, "; ".join(f"{m}: {v['source_audit']}" for m, v in methods.items()))
    print(f"Report: {destination}")
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
