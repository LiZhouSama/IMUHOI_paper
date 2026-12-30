#!/usr/bin/env python3
"""Aggregate local pure-eval outputs into clean markdown tables:
  1. Frozen-HP IMU-HOI & Our VC + IMU-HOI OT (Table 1 & Table 4)
  2. Table 5 (all 5 datasets: wo_fusion, wo_state, Full orig, Full SE2)
  3. Table 5 Regime-Stratified Breakdown (error delta, frame %, jitter per regime!)
  4. SE(2) Full Contact Panel (L-F1, R-F1, M-F1, J-Acc, Seg-F1@50, Event-F1)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
LOCAL_EVALS = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals"
OUT_MD = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/local_summary.md"

sys.path.insert(0, str(ROOT / "scripts/b4_modes"))
import partition_io as pio  # noqa: E402

DATASETS = ("omomo", "imhd", "behave", "hodome", "pahoi")
DS_LABEL = {"omomo": "OMOMO", "imhd": "IMHD²", "behave": "BEHAVE", "hodome": "HODome", "pahoi": "PAHOI"}


def read_metrics(eval_json: Path, ds: str) -> dict | None:
    if not eval_json.is_file():
        return None
    d = json.loads(eval_json.read_text(encoding="utf-8"))
    r = d.get("results", {}).get(ds, {})
    return {
        "obj": r.get("obj_trans_err_fusion_refine") if r.get("obj_trans_err_fusion_refine") is not None else r.get("obj_trans_err_fusion"),
        "hoi": r.get("hoi_err_fusion"),
        "root": r.get("root_trans_err"),
        "mpjpe": r.get("mpjpe"),
        "mpjre": r.get("mpjre"),
        "jit": r.get("obj_jitter") if r.get("obj_jitter") is not None else r.get("obj_trans_jitter_fusion_refine"),
        "l_f1": r.get("contact_f1_lhand"),
        "r_f1": r.get("contact_f1_rhand"),
        "m_f1": r.get("contact_f1_obj"),
    }


def read_seq_jitter(records_json: Path, ds: str) -> float | None:
    if not records_json.is_file():
        return None
    d = json.loads(records_json.read_text(encoding="utf-8"))
    recs = d.get("datasets", {}).get(ds, [])
    vals = [float(x["obj_jitter"]) for x in recs if x.get("obj_jitter") is not None and np.isfinite(x["obj_jitter"])]
    return float(np.mean(vals)) if vals else None


def fmt(v, nd=2) -> str:
    if v is None or not np.isfinite(v):
        return "--"
    return f"{v:.{nd}f}"


def compute_regime_table(use_b2gate: bool = True) -> str:
    """Compute Table 5 regime-stratified Obj & HOI errors & deltas across all 5 datasets."""
    hpfix_runs = ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs"
    imhd_full_npz = IMHDFIX / "outputs/imhdfix_20261202/s2r/evals/main/full/imhd/frames.npz"
    imhd_full_rec = IMHDFIX / "outputs/imhdfix_20261202/s2r/evals/main/full/imhd/records.json"

    regimes = [
        ("all", "All frames", None),
        ("static_pre", "Static (pre-grasp)", ("static_pre",)),
        ("static_post", "Static (post-release)", ("static_post",)),
        ("nohand_move", "Unheld moving", ("nohand_move",)),
        ("single", "Single-hand grasp", ("left", "right")),
        ("both", "Bimanual grasp", ("both",)),
    ]

    route_tag = "Route B2-Gate 135D" if use_b2gate else "Orig-World"
    lines = [f"## 3. Table 5 Regime-Stratified Breakdown ({route_tag}, Pooled Frame Obj Error, cm)\n"]
    lines.append(
        "Each cell shows: `Full Obj` | `w/o fusion (Δ)` | `w/o state (Δ)` (positive Δ = worse without the bundle).\n"
    )
    for ds in DATASETS:
        if use_b2gate:
            full_npz = LOCAL_EVALS / f"b2gate_full/{ds}/frames.npz"
            full_rec = LOCAL_EVALS / f"b2gate_full/{ds}/records.json"
            wof_npz = LOCAL_EVALS / f"b2gate_t5/wo_fusion/{ds}/frames.npz"
            wos_npz = LOCAL_EVALS / f"b2gate_t5/wo_state/{ds}/frames.npz"
            wof_rec = LOCAL_EVALS / f"b2gate_t5/wo_fusion/{ds}/records.json"
            wos_rec = LOCAL_EVALS / f"b2gate_t5/wo_state/{ds}/records.json"
        else:
            full_npz = (
                imhd_full_npz
                if ds == "imhd"
                else hpfix_runs / ("drift/full/omomo" if ds == "omomo" else f"main/full/{ds}") / "frames.npz"
            )
            full_rec = (
                imhd_full_rec
                if ds == "imhd"
                else hpfix_runs / f"main/full/{ds}/records.json"
            )
            wof_npz = LOCAL_EVALS / f"table5_frames/wo_fusion/{ds}/frames.npz"
            wos_npz = LOCAL_EVALS / f"table5_frames/wo_state/{ds}/frames.npz"
            wof_rec = LOCAL_EVALS / f"table5_frames/wo_fusion/{ds}/records.json"
            wos_rec = LOCAL_EVALS / f"table5_frames/wo_state/{ds}/records.json"

        if not (full_npz.is_file() and wof_npz.is_file() and wos_npz.is_file()):
            lines.append(f"### {DS_LABEL[ds]} (pending frames.npz)\n")
            continue

        j_full_pack = pio.join(ds, full_npz)
        j_wof_pack = pio.join(ds, wof_npz)
        j_wos_pack = pio.join(ds, wos_npz)
        j_full = j_full_pack["sequences"]
        j_wof = j_wof_pack["sequences"]
        j_wos = j_wos_pack["sequences"]
        ftype_names = j_full_pack["codes"]["ftype"]

        j_jit_full = read_seq_jitter(full_rec, ds)
        j_jit_wof = read_seq_jitter(wof_rec, ds)
        j_jit_wos = read_seq_jitter(wos_rec, ds)

        lines.append(f"### {DS_LABEL[ds]}")
        if j_jit_full and j_jit_wof and j_jit_wos:
            lines.append(
                f"Sequence Jitter (mm/frame²): Full = **{j_jit_full:.2f}** | "
                f"w/o fusion = **{j_jit_wof:.2f}** ({j_jit_wof/j_jit_full:.2f}×) | "
                f"w/o state = **{j_jit_wos:.2f}** ({j_jit_wos/j_jit_full:.2f}×)\n"
            )
        lines.append("| Regime | Frame % | Full Obj | w/o fusion (Δ) | w/o state (Δ) | Full HOI | w/o fusion HOI (Δ) | w/o state HOI (Δ) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

        stems = sorted(j_full.keys())
        total_frames = sum(len(j_full[s]["ftype"]) for s in stems)

        for key, label, ftypes in regimes:
            f_codes = None if ftypes is None else {ftype_names.index(n) for n in ftypes}
            obj_f, obj_wf, obj_ws = [], [], []
            hoi_f, hoi_wf, hoi_ws = [], [], []
            n_frames = 0
            for s in stems:
                ft = j_full[s]["ftype"]
                m = np.ones(len(ft), dtype=bool) if f_codes is None else np.isin(ft, list(f_codes))
                n_frames += int(m.sum())
                if not m.any():
                    continue
                obj_f.append(j_full[s]["obj_err_cm"][m])
                obj_wf.append(j_wof[s]["obj_err_cm"][m])
                obj_ws.append(j_wos[s]["obj_err_cm"][m])
                for arr, src in ((hoi_f, j_full[s]), (hoi_wf, j_wof[s]), (hoi_ws, j_wos[s])):
                    c = src["gt_contact"][m] > 0.5
                    if c.any():
                        arr.append(src["hoi_rel_err_cm"][m][c])
            frac = 100.0 * n_frames / max(1, total_frames)
            if not obj_f:
                lines.append(f"| {label} | {frac:.1f}% | -- | -- | -- | -- | -- | -- |")
                continue
            mf = float(np.mean(np.concatenate(obj_f)))
            mwf = float(np.mean(np.concatenate(obj_wf)))
            mws = float(np.mean(np.concatenate(obj_ws)))
            if hoi_f:
                hf = float(np.mean(np.concatenate(hoi_f)))
                hwf = float(np.mean(np.concatenate(hoi_wf)))
                hws = float(np.mean(np.concatenate(hoi_ws)))
                h_str = f"{hf:.2f} | {hwf:.2f} ({hwf-hf:+.2f}) | {hws:.2f} ({hws-hf:+.2f})"
            else:
                h_str = "-- | -- | --"
            lines.append(
                f"| {label} | {frac:.1f}% | {mf:.2f} | {mwf:.2f} ({mwf-mf:+.2f}) | {mws:.2f} ({mws-mf:+.2f}) | {h_str} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    out = ["# TPAMI 2026-12-14 Local Pure-Eval Summary\n"]

    # Section 1: Frozen-HP Table 1 & Table 4
    out.append("## 1. Frozen-HP Stage-III Baselines & SE(2) Full (Table 1 & Table 4)\n")
    out.append("| Method | OMOMO (Obj/HOI/Root) | IMHD² (Obj/HOI/Root) | BEHAVE (Obj/HOI/Root) | HODome (Obj/HOI/Root) | PAHOI (Obj/HOI/Root) | 5-DS Mean Obj/HOI |")
    out.append("|---|---|---|---|---|---|---|")

    rows = [
        ("IMU-HOI (frozen HP, Stage-III best)", lambda ds: LOCAL_EVALS / f"frozen_hp/imuhoi_best/{ds}/eval.json"),
        ("IMU-HOI (frozen HP, Stage-III final)", lambda ds: LOCAL_EVALS / f"frozen_hp/imuhoi_final/{ds}/eval.json"),
        ("IMU-HOI 4-branch (frozen HP, best)", lambda ds: LOCAL_EVALS / f"frozen_hp/imuhoi4h_best/{ds}/eval.json"),
        ("IMU-HOI 4-branch (frozen HP, final)", lambda ds: LOCAL_EVALS / f"frozen_hp/imuhoi4h_final/{ds}/eval.json"),
        ("Our VC + IMU-HOI OT (frozen HP, best)", lambda ds: LOCAL_EVALS / f"frozen_hp/ourvc_imuhoiot_best/{ds}/eval.json"),
        ("Our VC + IMU-HOI OT (frozen HP, final)", lambda ds: LOCAL_EVALS / f"frozen_hp/ourvc_imuhoiot_final/{ds}/eval.json"),
        ("IMU-HOI++ (Route A SE(2), final)", lambda ds: LOCAL_EVALS / f"se2_full/{ds}/eval.json"),
        ("IMU-HOI++ (Route B2-Gate 135D)", lambda ds: LOCAL_EVALS / f"b2gate_full/{ds}/eval.json"),
    ]
    for label, path_fn in rows:
        cells = []
        objs, hois = [], []
        for ds in DATASETS:
            m = read_metrics(path_fn(ds), ds)
            if m is None:
                cells.append("--")
            else:
                cells.append(f"{fmt(m['obj'])} / {fmt(m['hoi'])} / {fmt(m['root'])}")
                if m["obj"] is not None:
                    objs.append(m["obj"])
                if m["hoi"] is not None:
                    hois.append(m["hoi"])
        mean_str = f"{np.mean(objs):.2f} / {np.mean(hois):.2f}" if len(objs) == 5 else "--"
        out.append(f"| {label} | " + " | ".join(cells) + f" | {mean_str} |")
    out.append("")

    # Section 2: Table 5 All 5 Datasets (Route B2-Gate 135D)
    out.append("## 2. Table 5 Internal Object-State Ablation — Route B2-Gate 135D (All 5 Datasets: Obj / HOI / Jitter)\n")
    out.append("| Method | OMOMO | IMHD² | BEHAVE | HODome | PAHOI | 5-DS Mean Obj/HOI/Jit |")
    out.append("|---|---|---|---|---|---|---|")
    t5_rows = [
        ("w/o adaptive fusion (B2-Gate)", lambda ds: (LOCAL_EVALS / f"b2gate_t5/wo_fusion/{ds}/eval.json", LOCAL_EVALS / f"b2gate_t5/wo_fusion/{ds}/records.json")),
        ("w/o object-state mod. (B2-Gate)", lambda ds: (LOCAL_EVALS / f"b2gate_t5/wo_state/{ds}/eval.json", LOCAL_EVALS / f"b2gate_t5/wo_state/{ds}/records.json")),
        ("IMU-HOI++ Full (B2-Gate 135D)", lambda ds: (LOCAL_EVALS / f"b2gate_full/{ds}/eval.json", LOCAL_EVALS / f"b2gate_full/{ds}/records.json")),
    ]
    for label, fn in t5_rows:
        cells, objs, hois, jits = [], [], [], []
        for ds in DATASETS:
            ep, rp = fn(ds)
            m = read_metrics(ep, ds)
            jit = read_seq_jitter(rp, ds)
            if m is None:
                cells.append("--")
            else:
                cells.append(f"{fmt(m['obj'])} / {fmt(m['hoi'])} / {fmt(jit)}")
                if m["obj"] is not None:
                    objs.append(m["obj"])
                if m["hoi"] is not None:
                    hois.append(m["hoi"])
                if jit is not None:
                    jits.append(jit)
        mean_str = f"{np.mean(objs):.2f} / {np.mean(hois):.2f} / {np.mean(jits):.2f}" if len(objs) == 5 else "--"
        out.append(f"| {label} | " + " | ".join(cells) + f" | {mean_str} |")
    out.append("")

    # Section 3: Regime-stratified breakdown (B2-Gate 135D)
    out.append(compute_regime_table(use_b2gate=True))

    OUT_MD.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD}", flush=True)
    print("\n".join(out[:45]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
