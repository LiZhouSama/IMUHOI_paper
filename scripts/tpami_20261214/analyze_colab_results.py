#!/usr/bin/env python3
"""Aggregate Colab training/evaluation outputs for TPAMI 2026-12-14 rebuttal:
  1. Cross-subject / cross-object isolated split results (OMOMO 3 strata + BEHAVE Sub07+08)
  2. VC internal ablation contact panel (all 5 datasets x Full SE2, IMU-HOI VC, w/o Factorization,
     w/o Pose-First+Coupling, plus BEHAVE w/o Pose Prior Only) using exact Table 3 metric definitions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
LOCAL_EVALS = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals"
COLAB_RUNS = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs"
OUT_MD = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/colab_summary.md"

sys.path.insert(0, str(ROOT / "scripts/vc_probe"))
import analyze_contact_events as A1  # noqa: E402
import contact_metric_panel as CMP  # noqa: E402
import summarize_vc_ablation as S  # noqa: E402

DATASETS = ("omomo", "imhd", "behave", "hodome", "pahoi")
DS_LABEL = {"omomo": "OMOMO", "imhd": "IMHD²", "behave": "BEHAVE", "hodome": "HODome", "pahoi": "PAHOI"}
TEST_DIRS = {
    "omomo": ROOT / "process/IMUHOI++cano/processed_split_data_OMOMO_full/test",
    "imhd": ROOT / "process/IMUHOI++cano/processed_split_data_IMHD/test",
    "behave": ROOT / "process/IMUHOI++cano/processed_split_data_BEHAVE/test",
    "hodome": ROOT / "process/IMUHOI++cano/processed_split_data_HODOME/test",
    "pahoi": ROOT / "process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
}


def read_eval(eval_json: Path, ds: str) -> dict | None:
    if not eval_json.is_file():
        return None
    d = json.loads(eval_json.read_text(encoding="utf-8"))
    r = d.get("results", {}).get(ds, {})
    return {
        "obj": r.get("obj_trans_err_fusion_refine") if r.get("obj_trans_err_fusion_refine") is not None else r.get("obj_trans_err_fusion"),
        "hoi": r.get("hoi_err_fusion"),
        "mpjpe": r.get("mpjpe"),
        "mpjre": r.get("mpjre"),
        "root": r.get("root_trans_err"),
        "l_f1": r.get("contact_f1_lhand"),
        "r_f1": r.get("contact_f1_rhand"),
        "m_f1": r.get("contact_f1_obj"),
    }


_GT_CACHE: dict[str, dict[str, np.ndarray]] = {}


def load_gt_for_ds(ds: str, files: list[str]) -> dict[str, np.ndarray]:
    cache = _GT_CACHE.setdefault(ds, {})
    tdir = TEST_DIRS[ds]
    for f in files:
        if f in cache:
            continue
        d = torch.load(tdir / f"{f}.pt", map_location="cpu", weights_only=False)
        T_pub = int(d["obj_trans"].shape[0]) - A1.LOOKAHEAD
        cache[f] = np.stack([d[f"{c}_contact"].numpy().astype(bool)[:T_pub] for c in S.CHANNELS], axis=1)
    return {f: cache[f] for f in files}


def compute_contact_panel(probs_dir: Path, ds: str) -> dict | None:
    if not probs_dir.is_dir():
        return None
    pt_files = sorted(probs_dir.glob("*.pt"))
    if not pt_files:
        return None

    files = [pf.stem for pf in pt_files]
    probs = S.load_probs(probs_dir, files)
    gt = load_gt_for_ds(ds, files)
    # Guard length match
    for f in files:
        T = min(len(gt[f]), len(probs[f]))
        gt[f] = gt[f][:T]
        probs[f] = probs[f][:T]

    fstats, hard_neg = S.frame_stats(files, gt, probs)
    c = CMP.panel_counts(files, gt, probs)

    seg_hand_50 = float(S.f1_counts(c["seg"][:, 0, 2].sum(0)))
    ev_f1s = [float(S.f1_counts(c["ev"][:, 0, k].sum(0))) for k in (0, 1)]
    evall_hand = float(np.mean(ev_f1s))
    flicker_hand = float((c["flicker"][:, 0] * CMP.FPS * 60).sum() / max(c["flicker"][:, 1].sum(), 1e-12))

    return {
        "n_seq": len(files),
        "l_f1": 100.0 * float(np.nanmean(fstats["f1"][:, 0])),
        "r_f1": 100.0 * float(np.nanmean(fstats["f1"][:, 1])),
        "m_f1": 100.0 * float(np.nanmean(fstats["f1"][:, 2])),
        "j_acc": 100.0 * float(np.mean(c["joint"])),
        "seg_f1_50": 100.0 * seg_hand_50,
        "ev_f1": 100.0 * evall_hand,
        "hard_neg": 100.0 * float(np.nanmean(hard_neg)) if np.isfinite(hard_neg).any() else float("nan"),
        "flicker": flicker_hand,
    }


def fmt(v, nd=2) -> str:
    if v is None or not np.isfinite(v):
        return "--"
    return f"{v:.{nd}f}"


def main() -> int:
    lines = ["# TPAMI 2026-12-14 Colab Training & Ablation Summary\n"]

    # 1. Cross-subject / Cross-object isolated splits
    lines.append("## 1. Isolated Splits Comparison (All `final.pt`, Route B2-Gate 135D, Zero Test Leakage)\n")
    lines.append("### 1A. OMOMO Joint Isolated Split (`sub16/17` + unseen `{largebox, smalltable, floorlamp}`)\n")
    lines.append("| Stratum | Method | Obj (cm) | HOI (cm) | MPJPE (cm) | Root (cm) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for stratum, label in [
        ("unseen_sub", "Unseen Subject + Seen Object (467)"),
        ("unseen_obj", "Seen Subject + Unseen Object (941)"),
        ("unseen_both", "Unseen Subject + Unseen Object (135)"),
        ("all", "All Isolated Test (1543)"),
    ]:
        for run_name, mlabel, use_b2 in [
            ("omomo_iso_imuhoi_frozen", "IMU-HOI (frozen HP)", False),
            ("omomo_iso_imuhoipp_se2", "IMU-HOI++ (B2-Gate 135D)", True),
        ]:
            ep = COLAB_RUNS / run_name / (f"b2gate_eval_{stratum}/eval.json" if use_b2 else f"eval_{stratum}/eval.json")
            m = read_eval(ep, "omomo")
            if m is None:
                lines.append(f"| {label} | {mlabel} | -- | -- | -- | -- |")
            else:
                lines.append(
                    f"| {label} | {mlabel} | {fmt(m['obj'])} | {fmt(m['hoi'])} | {fmt(m['mpjpe'])} | {fmt(m['root'])} |"
                )
    lines.append("")

    lines.append("### 1B. BEHAVE Cross-Subject Split (`Sub07 + Sub08`, 56 full sequences)\n")
    lines.append("| Method | Obj (cm) | HOI (cm) | MPJPE (cm) | Root (cm) |")
    lines.append("|---|---:|---:|---:|---:|")
    for run_name, mlabel, use_b2 in [
        ("behave_xsub_imuhoi_frozen", "IMU-HOI (frozen HP)", False),
        ("behave_xsub_imuhoipp_se2", "IMU-HOI++ (B2-Gate 135D)", True),
    ]:
        ep = COLAB_RUNS / run_name / ("b2gate_eval/eval.json" if use_b2 else "eval/eval.json")
        m = read_eval(ep, "behave")
        if m is None:
            lines.append(f"| {mlabel} | -- | -- | -- | -- |")
        else:
            lines.append(f"| {mlabel} | {fmt(m['obj'])} | {fmt(m['hoi'])} | {fmt(m['mpjpe'])} | {fmt(m['root'])} |")
    lines.append("")

    # 2. VC Internal Ablations (All 5 datasets + BEHAVE Scheme B)
    lines.append("## 2. VC Internal Ablation Panel (Route B2-Gate 135D, All 5 Datasets)\n")
    lines.append("| Dataset | Variant | L-F1 | R-F1 | M-F1 | J-Acc | Seg@50 | Evt-F1 | Obj (cm) | HOI (cm) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds in DATASETS:
        variants = [
            ("Full (B2-Gate 135D)", LOCAL_EVALS / f"b2gate_full/{ds}/eval.json", LOCAL_EVALS / f"se2_full/{ds}/probs"),
            ("w/o Factorization (direct)", COLAB_RUNS / f"vc_direct_{ds}/b2gate_eval/eval.json", COLAB_RUNS / f"vc_direct_{ds}/eval/probs"),
            ("w/o Pose-First + Coupling (npnc)", COLAB_RUNS / f"vc_npnc_{ds}/b2gate_eval/eval.json", COLAB_RUNS / f"vc_npnc_{ds}/eval/probs"),
        ]
        if ds == "behave":
            variants.append((
                "w/o Pose Prior Only [Scheme B] (nopose)",
                COLAB_RUNS / "vc_nopose_behave/b2gate_eval/eval.json",
                COLAB_RUNS / "vc_nopose_behave/eval/probs",
            ))
        for vlabel, ep, probs_dir in variants:
            m = read_eval(ep, ds)
            cp = compute_contact_panel(probs_dir, ds)
            if m is None and cp is None:
                lines.append(f"| {DS_LABEL[ds]} | {vlabel} | -- | -- | -- | -- | -- | -- | -- | -- |")
            else:
                lf = cp["l_f1"] if cp else (100 * m["l_f1"] if m and m["l_f1"] is not None else None)
                rf = cp["r_f1"] if cp else (100 * m["r_f1"] if m and m["r_f1"] is not None else None)
                mf = cp["m_f1"] if cp else (100 * m["m_f1"] if m and m["m_f1"] is not None else None)
                ja = cp["j_acc"] if cp else None
                sf = cp["seg_f1_50"] if cp else None
                ef = cp["ev_f1"] if cp else None
                obj = m["obj"] if m else None
                hoi = m["hoi"] if m else None
                lines.append(
                    f"| {DS_LABEL[ds]} | {vlabel} | {fmt(lf, 1)} | {fmt(rf, 1)} | {fmt(mf, 1)} | {fmt(ja, 1)} | "
                    f"{fmt(sf, 1)} | {fmt(ef, 1)} | {fmt(obj)} | {fmt(hoi)} |"
                )
    lines.append("")

    # 3. Complete 5-Dataset IMU-HOI 4-branch (frozen HP) — Local (OMOMO/BEHAVE/HODome) + Colab (IMHD2/PAHOI)
    lines.append("## 3. IMU-HOI 4-branch (frozen HP, Stage-III) — Complete 5 Datasets\n")
    lines.append("| Variant | OMOMO (Obj/HOI/Root) | IMHD² (Obj/HOI/Root) | BEHAVE (Obj/HOI/Root) | HODome (Obj/HOI/Root) | PAHOI (Obj/HOI/Root) | 5-DS Mean Obj/HOI |")
    lines.append("|---|---|---|---|---|---|---|")
    for ckpt_tag, label in [("best", "IMU-HOI 4-branch (frozen HP, best)"), ("final", "IMU-HOI 4-branch (frozen HP, final)")]:
        cells, objs, hois = [], [], []
        for ds in DATASETS:
            if ds in ("imhd", "pahoi"):
                ep = COLAB_RUNS / f"imuhoi4h_frozen_{ds}/eval_{ckpt_tag}/eval.json"
                if not ep.is_file() and ckpt_tag == "final":
                    ep = COLAB_RUNS / f"imuhoi4h_frozen_{ds}/eval/eval.json"
            else:
                ep = LOCAL_EVALS / f"frozen_hp/imuhoi4h_{ckpt_tag}/{ds}/eval.json"
            m = read_eval(ep, ds)
            if m is None:
                cells.append("--")
            else:
                cells.append(f"{fmt(m['obj'])} / {fmt(m['hoi'])} / {fmt(m['root'])}")
                if m["obj"] is not None:
                    objs.append(m["obj"])
                if m["hoi"] is not None:
                    hois.append(m["hoi"])
        mean_str = f"{np.mean(objs):.2f} / {np.mean(hois):.2f}" if len(objs) == 5 else "--"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {mean_str} |")
    lines.append("")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
