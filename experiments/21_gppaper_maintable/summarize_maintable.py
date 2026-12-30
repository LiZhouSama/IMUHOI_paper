#!/usr/bin/env python3
"""Aggregate and compare the 6-row x 5-dataset Main Table:
Published Noitom vs. Zero-Shot GP-Paper vs. Retrained GP-Paper.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
CAMP = WS / "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
ZEROSHOT = WS / "outputs/IMUHOI++/RNN_cano/gp_noise_eval_20261203/summary_all5.json"

DATASETS = (
    ("omomo", "OMOMO"),
    ("imhd", "IMHD²"),
    ("behave", "BEHAVE"),
    ("hodome", "HODome"),
    ("pahoi", "PAHOI"),
)
ROWS = (
    ("dip18", "DIP*"),
    ("tip", "TIP*"),
    ("transpose", "TransPose*"),
    ("globalpose", "GlobalPose*"),
    ("imuhoi", "IMU-HOI"),
    ("full", "IMU-HOI++"),
)

OBJ_KEYS = ("obj", "hoi", "ojit")
HUM_KEYS = ("ang", "pos", "root", "jit")


def _extract_ours(eval_json: Path, ds: str) -> dict | None:
    if not eval_json.is_file():
        return None
    d = json.loads(eval_json.read_text())["results"][ds]
    return {
        "obj": float(d["obj_trans_err_fusion_refine"]),
        "hoi": float(d["hoi_err_fusion"]),
        "ojit": float(d["obj_jitter"]),
        "ang": float(d["mpjre_angle"]),
        "pos": float(d["mpjpe"]),
        "root": float(d["root_trans_err"]),
        "jit": float(d["jitter"]),
    }


def _extract_baseline(eval_json: Path, method: str) -> dict | None:
    if not eval_json.is_file():
        return None
    m = json.loads(eval_json.read_text())["metrics"]
    return {
        "obj": float(m["obj_err_cm"]),
        "hoi": float(m["hoi_err_cm"]),
        "ojit": float(m["obj_trans_jitter_mm_frame2"]),
        "ang": float(m["human_ang_err_deg"]),
        "pos": float(m["human_pos_err_cm"]),
        "root": None if method == "dip18" else float(m["root_trans_err_cm"]),
        "jit": float(m["human_jitter_mm_frame2"]),
    }


def load_published_noitom() -> dict[str, dict[str, dict | None]]:
    out: dict[str, dict[str, dict | None]] = {r: {} for r, _ in ROWS}
    for ds, _ in DATASETS:
        for row in ("imuhoi", "full"):
            if ds == "imhd":
                p = IMHDFIX / f"outputs/imhdfix_20261202/evals/main/{row}/imhd/eval.json"
            else:
                p = WS / f"outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/main/{row}/{ds}/eval.json"
            out[row][ds] = _extract_ours(p, ds)
        for m in ("dip18", "tip", "transpose", "globalpose"):
            fname = f"eval_{ds}_test_online" + ("_gtroot" if m == "dip18" else "") + ".json"
            if ds == "omomo":
                p = WS / f"outputs/Comparisons/omomo_cano_20261023/{m}/{fname}"
            elif ds == "imhd":
                p = IMHDFIX / f"outputs/imhdfix_20261202/comparisons/imhd/{m}/{fname}"
            else:
                p = WS / f"outputs/Comparisons/all4_cano_20261023/{ds}/{m}/{fname}"
            out[m][ds] = _extract_baseline(p, m)
    return out


def load_retrained_gppaper() -> dict[str, dict[str, dict | None]]:
    out: dict[str, dict[str, dict | None]] = {r: {} for r, _ in ROWS}
    for ds, _ in DATASETS:
        for row in ("imuhoi", "full"):
            p = CAMP / f"evals/main/{row}/{ds}/eval.json"
            out[row][ds] = _extract_ours(p, ds)
        for m in ("dip18", "tip", "transpose", "globalpose"):
            fname = f"eval_{ds}_test_online" + ("_gtroot" if m == "dip18" else "") + ".json"
            p = CAMP / f"comparisons/{ds}/{m}/{fname}"
            out[m][ds] = _extract_baseline(p, m)
    return out


def fmt(v: float | None) -> str:
    return "--" if v is None else f"{v:.2f}"


def mean_over_5(row_dict: dict[str, dict | None], key: str) -> float | None:
    vals = []
    for ds, _ in DATASETS:
        cell = row_dict.get(ds)
        if cell is None:
            return None
        if cell[key] is not None:
            vals.append(cell[key])
    return sum(vals) / len(vals) if vals else None


def render_markdown(noitom: dict, gppaper: dict) -> str:
    lines: list[str] = []
    done_cells = sum(1 for r, _ in ROWS for ds, _ in DATASETS if gppaper[r][ds] is not None)
    lines.append(f"# Main Table Under GP-Paper 7-IMU Noise ({done_cells}/30 cells complete)\n")

    # Table 1: Object-centric metrics
    lines.append("## 1. Object-Centric Metrics (`Obj Err cm` / `HOI Err cm` / `Obj Jitter mm/f²`)\n")
    hdr = "| Method | Noise Setting | " + " | ".join(lbl for _, lbl in DATASETS) + " | 5-Set Mean |"
    sep = "| :--- | :--- | " + " | ".join(":---:" for _ in DATASETS) + " | :---: |"
    lines.extend([hdr, sep])
    for r, r_lbl in ROWS:
        for tag, table in (("Noitom (Published)", noitom), ("**GP-Paper (Retrained)**", gppaper)):
            cells = []
            for ds, _ in DATASETS:
                c = table[r][ds]
                cells.append("pending" if c is None else f"{fmt(c['obj'])} / {fmt(c['hoi'])} / {fmt(c['ojit'])}")
            m_obj = mean_over_5(table[r], "obj")
            m_hoi = mean_over_5(table[r], "hoi")
            m_jit = mean_over_5(table[r], "ojit")
            m_str = "pending" if m_obj is None else f"{fmt(m_obj)} / {fmt(m_hoi)} / {fmt(m_jit)}"
            lines.append(f"| {r_lbl} | {tag} | " + " | ".join(cells) + f" | {m_str} |")

    # Table 2: Human-centric metrics
    lines.append("\n## 2. Human Pose & Translation Metrics (`Ang deg` / `Pos cm` / `Root cm` / `Jitter mm/f²`)\n")
    lines.extend([hdr, sep])
    for r, r_lbl in ROWS:
        for tag, table in (("Noitom (Published)", noitom), ("**GP-Paper (Retrained)**", gppaper)):
            cells = []
            for ds, _ in DATASETS:
                c = table[r][ds]
                cells.append(
                    "pending"
                    if c is None
                    else f"{fmt(c['ang'])} / {fmt(c['pos'])} / {fmt(c['root'])} / {fmt(c['jit'])}"
                )
            m_ang = mean_over_5(table[r], "ang")
            m_pos = mean_over_5(table[r], "pos")
            m_root = mean_over_5(table[r], "root")
            m_jit = mean_over_5(table[r], "jit")
            m_str = (
                "pending"
                if m_ang is None
                else f"{fmt(m_ang)} / {fmt(m_pos)} / {fmt(m_root)} / {fmt(m_jit)}"
            )
            lines.append(f"| {r_lbl} | {tag} | " + " | ".join(cells) + f" | {m_str} |")

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow_partial", action="store_true")
    args = ap.parse_args()

    noitom = load_published_noitom()
    gppaper = load_retrained_gppaper()
    missing = [f"{r}/{ds}" for r, _ in ROWS for ds, _ in DATASETS if gppaper[r][ds] is None]
    if missing and not args.allow_partial:
        raise SystemExit(f"Missing {len(missing)}/30 cells: {missing}")

    md = render_markdown(noitom, gppaper)
    out_dir = CAMP / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "maintable_comparison.md").write_text(md)
    (out_dir / "maintable_comparison.json").write_text(
        json.dumps({"published_noitom": noitom, "retrained_gppaper": gppaper, "missing": missing}, indent=2) + "\n"
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
