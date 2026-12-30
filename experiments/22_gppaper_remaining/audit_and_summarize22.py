#!/usr/bin/env python3
"""Checkpoint audit and live/final table generator for Campaign 22 (22_gppaper_remaining).

Can be run at any point during or after the campaign (`--allow_partial`) on CPU only to inspect
verified local checkpoints and generate Markdown + JSON tables for:
1. All-5 Joint Unified Model (`Noitom` + `GP-Paper`, `IMU-HOI++` + `IMU-HOI`) vs In-Domain
2. Module A (`GP-Paper` Module Swaps & OT Ablations + Table 4 Contact Windows + VC Contact Panel + Table S1 Drift)
3. Module B (`GP-Paper` Plug-in Backbones: `{DIP*, TIP*, TransPose*, GlobalPose*} + Plug-in`)
4. Module C (`GP-Paper` Temporal Backbone x Context Length: `LSTM` vs `Mamba-2`, W in {60,120,240}, paired bootstrap 95% CI + interaction)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
sys.path.insert(0, str(WS))
sys.path.insert(0, str(WS / "scripts/vc_probe"))
sys.path.insert(0, str(WS / "experiments/18_backbone_context_length"))
sys.path.insert(0, str(WS / "scripts/drift_b1"))

from utils.hoi_metrics import hoi_window_errors  # noqa: E402
import contact_metric_panel as vc_panel  # noqa: E402
import analyze as ctx_analyze  # noqa: E402
import analyze_drift as drift_analyze  # noqa: E402

C21 = WS / "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
C22 = WS / "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204"
NOITOM_HPFIX = WS / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118"
DATASETS = ("omomo", "imhd", "behave", "hodome", "pahoi")
LONG_DATASETS = ("behave", "imhd", "hodome")
DS_LABEL = {"omomo": "OMOMO", "imhd": "IMHD", "behave": "BEHAVE", "hodome": "HODome", "pahoi": "PAHOI"}

OBJ = "obj_trans_err_fusion_refine"
HOI = "hoi_err_fusion"
BI_HOI = "hoi_err_bimanual"
OJIT = "obj_jitter"
ANG = "mpjre_angle"
POS = "mpjpe"
ROOTE = "root_trans_err"
HJIT = "jitter"

BEST_COLOR = "#ff4d4f"


def colorize(text: str) -> str:
    return f'<span style="color:{BEST_COLOR}">{text}</span>'


def load_eval(path: Path, ds: str) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text())["results"][ds]


def load_comp_eval(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text())["metrics"]


def fmt(val, nd: int = 2, highlight: bool = False, suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "--"
    s = f"{float(val):.{nd}f}{suffix}"
    return colorize(s) if highlight else s


def fmt_group(
    vals: list[float | None],
    nd: int = 2,
    higher_better: bool = False,
    abs_closest_zero: bool = False,
    suffixes: list[str] | None = None,
) -> list[str]:
    """Format a column/pair of values, highlighting the best (rounded) value in BEST_COLOR when >=2 valid entries exist."""
    rounded: list[float | None] = []
    scores: list[float | None] = []
    for v in vals:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            rounded.append(None)
            scores.append(None)
        else:
            r = round(float(v), nd)
            rounded.append(r)
            scores.append(abs(r) if abs_closest_zero else r)
    valid = [s for s in scores if s is not None]
    if len(valid) >= 2:
        best = max(valid) if (higher_better and not abs_closest_zero) else min(valid)
    else:
        best = None
    out: list[str] = []
    for idx, (v, s) in enumerate(zip(vals, scores)):
        sfx = suffixes[idx] if suffixes else ""
        if s is None:
            out.append("--")
        else:
            out.append(fmt(v, nd=nd, highlight=(best is not None and s == best), suffix=sfx))
    return out


def fmt_slash_tuples(
    rows_tuples: list[tuple[float | None, ...] | None],
    nds: tuple[int, ...] | int = 2,
    higher_flags: tuple[bool, ...] | bool = False,
    sep: str = "/",
    row_suffixes: list[tuple[str, ...] | None] | None = None,
) -> list[str]:
    """Given N rows each having a K-tuple of metrics (or None if row pending), highlight best per sub-metric."""
    if not rows_tuples:
        return []
    k = max((len(t) for t in rows_tuples if t is not None), default=0)
    if k == 0:
        return ["--" for _ in rows_tuples]
    nd_list = (nds,) * k if isinstance(nds, int) else nds
    hi_list = (higher_flags,) * k if isinstance(higher_flags, bool) else higher_flags
    cols_fmt: list[list[str]] = []
    for j in range(k):
        col_vals = [t[j] if (t is not None and j < len(t)) else None for t in rows_tuples]
        col_sfx = [
            (row_suffixes[i][j] if (row_suffixes and row_suffixes[i] is not None and j < len(row_suffixes[i])) else "")
            for i in range(len(rows_tuples))
        ]
        cols_fmt.append(fmt_group(col_vals, nd=nd_list[j], higher_better=hi_list[j], suffixes=col_sfx))
    out: list[str] = []
    for i, t in enumerate(rows_tuples):
        if t is None:
            out.append("--")
        else:
            out.append(sep.join(cols_fmt[j][i] for j in range(k)))
    return out


def mean_vals(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and not np.isnan(v)]
    return float(np.mean(clean)) if clean and len(clean) == len(vals) else None


def hoi_windows_from_npz(npz_path: Path, ds: str) -> dict | None:
    if not npz_path.is_file():
        return None
    d = np.load(npz_path, allow_pickle=False)
    rel = d[f"{ds}/hoi_rel_err_cm"]
    contact = d[f"{ds}/gt_contact"]
    offsets = d[f"{ds}/offsets"]
    per_seq: dict[str, list[float]] = {f"{kind}{k}": [] for k in (0, 15, 30) for kind in ("win", "trans")}
    for a, b in zip(offsets[:-1], offsets[1:]):
        obs = hoi_window_errors(
            torch.from_numpy(rel[a:b].astype(np.float64)),
            torch.from_numpy(contact[a:b, 0]),
            torch.from_numpy(contact[a:b, 1]),
            windows=(0, 15, 30),
        )
        for key, values in obs.items():
            if values.numel():
                per_seq[key].append(float(values.mean().item()))
    return {k: (float(np.mean(v)) if v else None) for k, v in per_seq.items()}


def compute_vc_contact_panel_cached(cache_path: Path) -> dict:
    """Compute (or load cached) 5-dataset VC contact-metric panel from C22/evals/probs/{full,imuhoivc}."""
    fp_items = {}
    for ds in DATASETS:
        for v in ("full", "imuhoivc"):
            ev_p = C22 / f"evals/probs/{v}/{ds}/eval.json"
            rec_p = C22 / f"evals/probs/{v}/{ds}/records.json"
            pr_dir = C22 / f"evals/probs/{v}/{ds}/probs"
            if not (ev_p.is_file() and rec_p.is_file() and pr_dir.is_dir()):
                return {}
            n_pt = len(list(pr_dir.glob("*.pt")))
            if n_pt == 0:
                return {}
            fp_items[f"{ds}_{v}"] = {
                "eval_sha": hashlib.sha256(ev_p.read_bytes()).hexdigest(),
                "rec_sha": hashlib.sha256(rec_p.read_bytes()).hexdigest(),
                "n_pt": n_pt,
            }
    fingerprint = hashlib.sha256(json.dumps(fp_items, sort_keys=True).encode()).hexdigest()
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text())
        if cached.get("fingerprint") == fingerprint:
            return cached["results"]

    vc_panel.VARIANTS = (("full", "IMU-HOI++"), ("imuhoivc", "IMU-HOI VC + Our OT"))
    vc_panel.S.SETUPS["omomo"]["data"] = WS / "process/IMUHOI++cano/processed_split_data_OMOMO_full/test"
    vc_panel.S.SETUPS["behave"]["data"] = WS / "process/IMUHOI++cano/processed_split_data_BEHAVE/test"
    vc_panel.S.SETUPS["hodome"]["data"] = WS / "process/IMUHOI++cano/processed_split_data_HODOME/test"
    vc_panel.S.SETUPS["pahoi"]["data"] = WS / "process/IMUHOI++cano/processed_split_data_PAHOI_full/test"
    imhd_test = IMHDFIX / "process/IMUHOI++cano/processed_split_data_IMHD/test"
    vc_panel.S.SETUPS["imhd"]["data"] = imhd_test if imhd_test.is_dir() else (WS / "process/IMUHOI++cano/processed_split_data_IMHD/test")
    vc_panel.S.variant_dir = lambda name: C22 / "evals/probs" / name / vc_panel.S.DS
    orig_check = vc_panel.S.check_against_eval
    vc_panel.S.check_against_eval = lambda name, m, eval_json: orig_check(name, m, Path(eval_json).with_name("eval.json"))

    results = {}
    for ds in DATASETS:
        results[ds] = vc_panel.evaluate(ds, W_seed=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"fingerprint": fingerprint, "results": results}, indent=2) + "\n")
    return results


def load_drift_seqs_from_npz(npz_path: Path, ds: str) -> dict | None:
    if not npz_path.is_file():
        return None
    z = np.load(npz_path, allow_pickle=False)
    offsets = z[f"{ds}/offsets"]
    names = [str(name) for name in z[f"{ds}/seq_name"]]
    seqs = {}
    for idx, name in enumerate(names):
        a, b = offsets[idx], offsets[idx + 1]
        seqs[name] = {
            "obj": z[f"{ds}/obj_err_cm"][a:b].astype(np.float64),
            "root": z[f"{ds}/root_err_cm"][a:b].astype(np.float64),
            "rel": z[f"{ds}/hoi_rel_err_cm"][a:b].astype(np.float64),
            "contact": z[f"{ds}/gt_contact"][a:b].astype(bool),
        }
    return seqs


def compute_drift_metrics() -> dict:
    """Compute Table S1 long-horizon drift slopes (cm/100f) and median errors at 10s/30s/45s on BEHAVE, IMHD, HODome."""
    row_specs = [
        ("imuhoi3b", "IMU-HOI", lambda ds: C22 / f"evals/main/imuhoi/{ds}/frames.npz"),
        ("ourvc_imuhoiot", "Our VC + IMU-HOI OT", lambda ds: C22 / f"evals/abla/ourvc_imuhoiot/{ds}/frames.npz"),
        ("imuhoivc", "IMU-HOI VC + Our OT", lambda ds: C22 / f"evals/abla/imuhoivc/{ds}/frames.npz"),
        ("wo_fusion", "w/o adaptive expert fusion", lambda ds: C22 / f"evals/abla/wo_fusion/{ds}/frames.npz"),
        ("wo_state", "w/o object-state modelling", lambda ds: C22 / f"evals/abla/wo_state/{ds}/frames.npz"),
        ("ours", "IMU-HOI++ (Full)", lambda ds: C22 / f"evals/probs/full/{ds}/frames.npz"),
    ]
    out: dict = {}
    for ds in LONG_DATASETS:
        loaded = {}
        for r_key, r_lbl, p_fn in row_specs:
            seqs = load_drift_seqs_from_npz(p_fn(ds), ds)
            if seqs is not None:
                loaded[r_key] = (r_lbl, seqs)
        if not loaded:
            continue
        names = sorted(set.intersection(*(set(v[1]) for v in loaded.values())))
        out[ds] = {"n_sequences": len(names), "rows": {}}
        for r_key, (r_lbl, seqs) in loaded.items():
            rm: dict = {"label": r_lbl}
            for kind in ("obj", "hoi", "root"):
                slopes = np.array([drift_analyze.slope(seqs[n], kind) for n in names])
                c = drift_analyze.curve({n: seqs[n] for n in names}, kind)
                horizons = {}
                for h in (5, 10, 30, 45):
                    b = h - 1
                    horizons[f"{h}s"] = drift_analyze.summarize(c["matrix"][:, b]) if b < len(c["t_s"]) else None
                rm[kind] = {
                    "slope_cm_per_100f": drift_analyze.summarize(slopes),
                    "horizon": horizons,
                }
            out[ds]["rows"][r_key] = rm
    return out


def compute_ctx_pair_and_steady(ds: str, w: int, t0: int) -> dict:
    """Compute single-run steady metrics and (when both LSTM and Mamba-2 exist) paired bootstrap 95% CIs."""
    l_npz = C22 / f"evals/ctx/{ds}_lstm_w{w}/eval_{ds}_final_frames.npz"
    m_npz = C22 / f"evals/ctx/{ds}_mamba2_w{w}/eval_{ds}_final_frames.npz"
    l_runs = ctx_analyze.load(l_npz, ds) if l_npz.is_file() else None
    m_runs = ctx_analyze.load(m_npz, ds) if m_npz.is_file() else None

    def single_stats(run_dict):
        if run_dict is None:
            return None, None
        names = sorted(run_dict.keys())
        arr = np.array([ctx_analyze.per_sequence(run_dict[n], t0)[:3] for n in names])
        return names, {
            "n_seq": int(np.isfinite(arr[:, 0]).sum()),
            "obj_steady": float(np.nanmean(arr[:, 0])),
            "hoi_steady": float(np.nanmean(arr[:, 1])),
            "root_steady": float(np.nanmean(arr[:, 2])),
            "_arr": arr,
        }

    l_names, l_st = single_stats(l_runs)
    m_names, m_st = single_stats(m_runs)
    gaps = None
    if l_runs is not None and m_runs is not None:
        _, vals = ctx_analyze.table({"L": l_runs, "M": m_runs}, t0)
        gaps = []
        for k in range(3):
            mean, lo, hi, n = ctx_analyze.bootstrap_ci(vals["M"][:, k] - vals["L"][:, k], reps=10000, seed=0)
            sig = bool(lo > 0 or hi < 0)
            gaps.append({"mean": float(mean), "lo": float(lo), "hi": float(hi), "n": int(n), "sig": sig})
    for st in (l_st, m_st):
        if st is not None:
            st.pop("_arr", None)
    return {"lstm_steady": l_st, "mamba2_steady": m_st, "gaps": gaps}


def compute_ctx_interaction(ds: str, w_min: int, w_max: int, t0: int) -> list[dict] | None:
    """Compute paired interaction (M_{w_max} - L_{w_max}) - (M_{w_min} - L_{w_min}) with 10k sequence bootstrap."""
    paths = {
        f"L{w_min}": C22 / f"evals/ctx/{ds}_lstm_w{w_min}/eval_{ds}_final_frames.npz",
        f"M{w_min}": C22 / f"evals/ctx/{ds}_mamba2_w{w_min}/eval_{ds}_final_frames.npz",
        f"L{w_max}": C22 / f"evals/ctx/{ds}_lstm_w{w_max}/eval_{ds}_final_frames.npz",
        f"M{w_max}": C22 / f"evals/ctx/{ds}_mamba2_w{w_max}/eval_{ds}_final_frames.npz",
    }
    if not all(p.is_file() for p in paths.values()):
        return None
    runs = {k: ctx_analyze.load(p, ds) for k, p in paths.items()}
    _, vals = ctx_analyze.table(runs, t0)
    out = []
    for k in range(3):
        diff = (vals[f"M{w_max}"][:, k] - vals[f"L{w_max}"][:, k]) - (vals[f"M{w_min}"][:, k] - vals[f"L{w_min}"][:, k])
        mean, lo, hi, n = ctx_analyze.bootstrap_ci(diff, reps=10000, seed=0)
        out.append({"mean": float(mean), "lo": float(lo), "hi": float(hi), "n": int(n), "sig": bool(lo > 0 or hi < 0)})
    return out


def audit_checkpoints() -> dict:
    master_path = C22 / "queue/jobs_master.json"
    master = json.loads(master_path.read_text())
    done_jobs, synced_jobs, missing_details = 0, 0, {}
    pt_files: set[str] = set()
    for j in master:
        jid = j["id"]
        is_done = (C22 / "queue/state" / f"{jid}.done").is_file()
        if is_done:
            done_jobs += 1
        miss = []
        for g in j.get("sync_globs") or []:
            hits = [h for h in glob.glob(str(WS / g)) if os.path.isfile(h) and os.path.getsize(h) > 0]
            if not hits:
                miss.append(g)
            else:
                for h in hits:
                    if h.endswith(".pt"):
                        pt_files.add(h)
        if is_done and not miss:
            synced_jobs += 1
        elif miss:
            missing_details[jid] = miss
    total_bytes = sum(os.path.getsize(p) for p in pt_files)
    return {
        "master_total": len(master),
        "done_jobs": done_jobs,
        "fully_synced_jobs": synced_jobs,
        "pt_file_count": len(pt_files),
        "pt_total_gib": round(total_bytes / (1024 ** 3), 3),
        "missing_by_job": missing_details,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow_partial", action="store_true")
    args = ap.parse_args()

    audit = audit_checkpoints()
    print(
        f"[audit] Done={audit['done_jobs']}/{audit['master_total']} | "
        f"FullySynced={audit['fully_synced_jobs']}/{audit['master_total']} | "
        f"Checkpoints={audit['pt_file_count']} .pt ({audit['pt_total_gib']} GiB)"
    )
    if audit["fully_synced_jobs"] < audit["master_total"] and not args.allow_partial:
        print(f"Pending jobs: {len(audit['missing_by_job'])}")
        return 1

    sum_dir = C22 / "summary"
    sum_dir.mkdir(parents=True, exist_ok=True)

    md_lines = [
        "# Campaign 22 Summary: All Remaining `GP-Paper` Models & Dual-Noise All-5 Joint Unified Model",
        "",
        f"- **Verified Jobs**: `{audit['fully_synced_jobs']} / {audit['master_total']}`",
        f"- **Synced Checkpoints**: `{audit['pt_file_count']}` `.pt` files (`{audit['pt_total_gib']} GiB`)",
        "",
        "---",
        "",
        "## 1. All-5 Joint Unified Generalization (`Noitom` vs `GP-Paper`, `IMU-HOI++` vs `IMU-HOI`)",
        "",
        "*注：最优值按各噪声设定（`Noitom` 组 4 行、`GP-Paper` 组 4 行）内各子指标独立以<span style=\"color:#ff4d4f\">红色字体</span>标出（越低越好）。*",
        "",
        "| Noise | Training Mode | Method | OMOMO (Obj/HOI/Root) | IMHD (Obj/HOI/Root) | BEHAVE (Obj/HOI/Root) | HODome (Obj/HOI/Root) | PAHOI (Obj/HOI/Root) | 5-DS Mean (Obj / HOI / MPJPE / Root) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    summary_json: dict = {"audit": audit, "unified": {}, "module_a": {}, "module_b": {}, "module_c": {}}

    unified_groups = [
        (
            "Noitom",
            [
                ("In-Domain (per-DS)", "IMU-HOI", lambda ds: load_eval(NOITOM_HPFIX / f"runs/main/imuhoi/{ds}/eval.json", ds)),
                ("In-Domain (per-DS)", "IMU-HOI++", lambda ds: load_eval(NOITOM_HPFIX / f"runs/main/full/{ds}/eval.json", ds)),
                ("All-5 Joint Unified", "IMU-HOI", lambda ds: load_eval(C22 / f"evals/unified/noitom/imuhoi/{ds}/eval.json", ds)),
                ("All-5 Joint Unified", "IMU-HOI++", lambda ds: load_eval(C22 / f"evals/unified/noitom/full/{ds}/eval.json", ds)),
            ],
        ),
        (
            "GP-Paper",
            [
                ("In-Domain (per-DS)", "IMU-HOI", lambda ds: load_eval(C21 / f"evals/main/imuhoi/{ds}/eval.json", ds)),
                ("In-Domain (per-DS)", "IMU-HOI++", lambda ds: load_eval(C21 / f"evals/main/full/{ds}/eval.json", ds)),
                ("All-5 Joint Unified", "IMU-HOI", lambda ds: load_eval(C22 / f"evals/unified/gp_paper/imuhoi/{ds}/eval.json", ds)),
                ("All-5 Joint Unified", "IMU-HOI++", lambda ds: load_eval(C22 / f"evals/unified/gp_paper/full/{ds}/eval.json", ds)),
            ],
        ),
    ]
    for noise_lbl, grp_rows in unified_groups:
        grp_data = []
        for mode_lbl, meth_lbl, getter in grp_rows:
            per_ds = {ds: getter(ds) for ds in DATASETS}
            summary_json["unified"][f"{noise_lbl}__{mode_lbl}__{meth_lbl}"] = per_ds
            grp_data.append((mode_lbl, meth_lbl, per_ds))
        ds_cols_fmt: dict[str, list[str]] = {}
        for ds in DATASETS:
            tups = [(d[ds][OBJ], d[ds][HOI], d[ds][ROOTE]) if d[ds] else None for _, _, d in grp_data]
            ds_cols_fmt[ds] = fmt_slash_tuples(tups, nds=2, higher_flags=False, sep="/")
        mean_tups = []
        for _, _, per_ds in grp_data:
            m_obj = mean_vals([per_ds[d][OBJ] if per_ds[d] else None for d in DATASETS])
            m_hoi = mean_vals([per_ds[d][HOI] if per_ds[d] else None for d in DATASETS])
            m_pos = mean_vals([per_ds[d][POS] if per_ds[d] else None for d in DATASETS])
            m_rt = mean_vals([per_ds[d][ROOTE] if per_ds[d] else None for d in DATASETS])
            mean_tups.append((m_obj, m_hoi, m_pos, m_rt) if m_obj is not None else None)
        mean_col_fmt = fmt_slash_tuples(mean_tups, nds=2, higher_flags=False, sep=" / ")
        for idx, (mode_lbl, meth_lbl, _) in enumerate(grp_data):
            cells = [ds_cols_fmt[ds][idx] for ds in DATASETS]
            md_lines.append(f"| {noise_lbl} | {mode_lbl} | {meth_lbl} | " + " | ".join(cells) + f" | {mean_col_fmt[idx]} |")

    # 2. Module A: OT & Module-Swap Ablations under GP-Paper
    md_lines += [
        "",
        "## 2. Module A: `GP-Paper` Module Swaps & OT Component Ablations (`Obj / HOI / Bi-HOI / ObjJit`)",
        "",
        "*注：每列各子指标在全部 6 组方法中的最优值（越低越好）已用<span style=\"color:#ff4d4f\">红色字体</span>标出。*",
        "",
        "| Method | OMOMO | IMHD | BEHAVE | HODome | PAHOI | 5-DS Mean (Obj / HOI / Bi-HOI / Jit) |",
        "|---|---|---|---|---|---|---|",
    ]
    abla_rows = [
        ("IMU-HOI", lambda ds: load_eval(C21 / f"evals/main/imuhoi/{ds}/eval.json", ds)),
        ("Our VC + IMU-HOI OT", lambda ds: load_eval(C22 / f"evals/abla/ourvc_imuhoiot/{ds}/eval.json", ds)),
        ("IMU-HOI VC + Our OT", lambda ds: load_eval(C22 / f"evals/abla/imuhoivc/{ds}/eval.json", ds)),
        ("w/o adaptive expert fusion", lambda ds: load_eval(C22 / f"evals/abla/wo_fusion/{ds}/eval.json", ds)),
        ("w/o object-state modelling", lambda ds: load_eval(C22 / f"evals/abla/wo_state/{ds}/eval.json", ds)),
        ("IMU-HOI++ (Full)", lambda ds: load_eval(C21 / f"evals/main/full/{ds}/eval.json", ds)),
    ]
    abla_data = []
    for label, getter in abla_rows:
        per_ds = {ds: getter(ds) for ds in DATASETS}
        summary_json["module_a"][label] = per_ds
        abla_data.append((label, per_ds))
    abla_ds_fmt: dict[str, list[str]] = {}
    for ds in DATASETS:
        tups = [
            (d[ds][OBJ], d[ds][HOI], d[ds].get(BI_HOI), d[ds][OJIT]) if d[ds] else None
            for _, d in abla_data
        ]
        abla_ds_fmt[ds] = fmt_slash_tuples(tups, nds=2, higher_flags=False, sep="/")
    abla_mean_tups = []
    for _, per_ds in abla_data:
        m_vals = tuple(mean_vals([per_ds[d].get(k) if per_ds[d] else None for d in DATASETS]) for k in (OBJ, HOI, BI_HOI, OJIT))
        abla_mean_tups.append(m_vals if m_vals[0] is not None else None)
    abla_mean_fmt = fmt_slash_tuples(abla_mean_tups, nds=2, higher_flags=False, sep=" / ")
    for idx, (label, _) in enumerate(abla_data):
        cells = [abla_ds_fmt[ds][idx] for ds in DATASETS]
        md_lines.append(f"| {label} | " + " | ".join(cells) + f" | {abla_mean_fmt[idx]} |")

    # Table 4: Contact-window table (HOI@0, HOI@15, trans@15, HOI@30 + Contact F1)
    md_lines += [
        "",
        "### Table 4 (`GP-Paper` VC Contact & Transition Window Ablation: `IMU-HOI VC + Our OT` vs `IMU-HOI++`)",
        "",
        "*注：按每个数据集内两行配对比较，`L-F1 / R-F1 / Obj-F1` 越高越好，误差项越低越好，最优值已用<span style=\"color:#ff4d4f\">红色字体</span>标出。*",
        "",
        "| Dataset | Variant | L-F1 ↑ | R-F1 ↑ | Obj-F1 ↑ | Obj Err ↓ | HOI@0 ↓ | HOI@15 ↓ | trans@15 ↓ | HOI@30 ↓ |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    summary_json["module_a"]["vc_windows"] = {}
    vc_accum: dict[str, list[tuple[float | None, ...]]] = {"imuhoivc": [], "full": []}
    for ds in DATASETS:
        pair_rows = []
        for vtag, vname, ev_p, npz_p in (
            ("imuhoivc", "IMU-HOI VC + Our OT", C22 / f"evals/abla/imuhoivc/{ds}/eval.json", C22 / f"evals/abla/imuhoivc/{ds}/frames.npz"),
            ("full", "IMU-HOI++", C22 / f"evals/probs/full/{ds}/eval.json", C22 / f"evals/probs/full/{ds}/frames.npz"),
        ):
            ev = load_eval(ev_p, ds)
            win = hoi_windows_from_npz(npz_p, ds)
            summary_json["module_a"]["vc_windows"][f"{ds}__{vtag}"] = {"eval": ev, "windows": win}
            if ev and win:
                tup = (
                    ev.get("contact_f1_lhand"),
                    ev.get("contact_f1_rhand"),
                    ev.get("contact_f1_obj"),
                    ev[OBJ],
                    win["win0"],
                    win["win15"],
                    win["trans15"],
                    win["win30"],
                )
                vc_accum[vtag].append(tup)
                pair_rows.append((vname, tup))
            else:
                pair_rows.append((vname, None))
        col_specs = [(3, True), (3, True), (3, True), (2, False), (2, False), (2, False), (2, False), (2, False)]
        fmt_cols = [
            fmt_group([r[1][j] if r[1] is not None else None for r in pair_rows], nd=nd, higher_better=hi)
            for j, (nd, hi) in enumerate(col_specs)
        ]
        for r_i, (vname, _) in enumerate(pair_rows):
            md_lines.append(f"| {DS_LABEL[ds]} | {vname} | " + " | ".join(fmt_cols[j][r_i] for j in range(8)) + " |")

    if len(vc_accum["imuhoivc"]) == len(DATASETS) and len(vc_accum["full"]) == len(DATASETS):
        mean_pair = [
            ("IMU-HOI VC + Our OT", tuple(mean_vals([t[j] for t in vc_accum["imuhoivc"]]) for j in range(8))),
            ("IMU-HOI++", tuple(mean_vals([t[j] for t in vc_accum["full"]]) for j in range(8))),
        ]
        col_specs = [(3, True), (3, True), (3, True), (2, False), (2, False), (2, False), (2, False), (2, False)]
        fmt_cols = [
            fmt_group([r[1][j] for r in mean_pair], nd=nd, higher_better=hi)
            for j, (nd, hi) in enumerate(col_specs)
        ]
        for r_i, (vname, _) in enumerate(mean_pair):
            md_lines.append(f"| 5-DS Mean | {vname} | " + " | ".join(fmt_cols[j][r_i] for j in range(8)) + " |")

    # Table 4b / Contact-Metric Panel (Segmental F1@50, Event F1 +-10f, Joint Acc, Flicker, Hard-Neg FP)
    vc_panel_res = compute_vc_contact_panel_cached(sum_dir / "vc_contact_panel_cache.json")
    summary_json["module_a"]["vc_contact_panel"] = vc_panel_res
    if len(vc_panel_res) == len(DATASETS):
        md_lines += [
            "",
            "### Table 4b (`GP-Paper` Fine-Grained VC Contact-Metric Panel: Segmental, Event & Flicker Diagnostics)",
            "",
            "*注：由逐帧概率导出精确复算（已通过 `eval.json` `1e-6` 一致性校验）。`†` 表示 `IMU-HOI++` 与 `IMU-HOI VC + Our OT` 的配对序列 bootstrap 95% 区间不含 `0`；每数据集两行内更优值已用<span style=\"color:#ff4d4f\">红色字体</span>标出。*",
            "",
            "| Dataset | Variant | Joint Acc (%) ↑ | Seg-F1@50 (%) ↑ | Event F1 ±10f (%) ↑ | Hard-Neg FP (%) ↓ | Flicker (/min) ↓ | AP L/R (%) ↑ |",
            "|---|---|---|---|---|---|---|---|",
        ]
        p_accum: dict[str, list[tuple[float, ...]]] = {"imuhoivc": [], "full": []}
        for ds in DATASETS:
            vals = vc_panel_res[ds]["values"]
            dels = vc_panel_res[ds]["deltas"]["imuhoivc"]
            i_tup = (
                vals["imuhoivc"]["acc_joint"] * 100.0,
                vals["imuhoivc"]["seg_hand_50"] * 100.0,
                vals["imuhoivc"]["evall_hand"] * 100.0,
                vals["imuhoivc"]["hard_neg_fp"] * 100.0,
                vals["imuhoivc"]["flicker_hand"],
                vals["imuhoivc"]["ap_lhand"] * 100.0,
                vals["imuhoivc"]["ap_rhand"] * 100.0,
            )
            f_tup = (
                vals["full"]["acc_joint"] * 100.0,
                vals["full"]["seg_hand_50"] * 100.0,
                vals["full"]["evall_hand"] * 100.0,
                vals["full"]["hard_neg_fp"] * 100.0,
                vals["full"]["flicker_hand"],
                vals["full"]["ap_lhand"] * 100.0,
                vals["full"]["ap_rhand"] * 100.0,
            )
            p_accum["imuhoivc"].append(i_tup)
            p_accum["full"].append(f_tup)
            sig_keys = ("acc_joint", "seg_hand_50", "evall_hand", "hard_neg_fp", "flicker_hand", "ap_lhand", "ap_rhand")
            f_sfx = ["†" if dels[k]["sig"] != "" else "" for k in sig_keys]
            c_specs = [(1, True), (1, True), (1, True), (1, False), (2, False)]
            single_cols = [
                fmt_group([i_tup[j], f_tup[j]], nd=nd, higher_better=hi, suffixes=["", f_sfx[j]])
                for j, (nd, hi) in enumerate(c_specs)
            ]
            ap_col = fmt_slash_tuples(
                [(i_tup[5], i_tup[6]), (f_tup[5], f_tup[6])],
                nds=1,
                higher_flags=True,
                sep="/",
                row_suffixes=[("", ""), (f_sfx[5], f_sfx[6])],
            )
            md_lines.append(f"| {DS_LABEL[ds]} | IMU-HOI VC + Our OT | " + " | ".join(single_cols[j][0] for j in range(5)) + f" | {ap_col[0]} |")
            md_lines.append(f"| {DS_LABEL[ds]} | IMU-HOI++ | " + " | ".join(single_cols[j][1] for j in range(5)) + f" | {ap_col[1]} |")
        mi = tuple(float(np.mean([t[j] for t in p_accum["imuhoivc"]])) for j in range(7))
        mf = tuple(float(np.mean([t[j] for t in p_accum["full"]])) for j in range(7))
        c_specs = [(1, True), (1, True), (1, True), (1, False), (2, False)]
        m_cols = [fmt_group([mi[j], mf[j]], nd=nd, higher_better=hi) for j, (nd, hi) in enumerate(c_specs)]
        m_ap = fmt_slash_tuples([(mi[5], mi[6]), (mf[5], mf[6])], nds=1, higher_flags=True, sep="/")
        md_lines.append(f"| 5-DS Mean | IMU-HOI VC + Our OT | " + " | ".join(m_cols[j][0] for j in range(5)) + f" | {m_ap[0]} |")
        md_lines.append(f"| 5-DS Mean | IMU-HOI++ | " + " | ".join(m_cols[j][1] for j in range(5)) + f" | {m_ap[1]} |")

    # Table S1: Long-Horizon Drift Slopes & Horizon Errors (BEHAVE, IMHD, HODome)
    drift_res = compute_drift_metrics()
    summary_json["module_a"]["drift_long"] = drift_res
    if drift_res:
        md_lines += [
            "",
            "### Table S1 (`GP-Paper` Long-Horizon Error Drift on `BEHAVE`, `IMHD`, `HODome`: Median Slope & Fixed-Horizon Error)",
            "",
            "*注：`Slope` 为去除前 `2s` 瞬态后的逐帧误差 OLS 斜率跨序列中位数（`cm/100f`，`|Slope|` 越接近 `0` 越优）；`10s / 30s / 45s` 为对应 `1s` 时间窗误差跨序列中位数（越低越优）。每个数据集内每列最优值已用<span style=\"color:#ff4d4f\">红色字体</span>标出。*",
            "",
            "| Dataset | Method | Obj Slope | Obj 10s | Obj 30s | Obj 45s | HOI Slope | HOI 10s | HOI 30s | HOI 45s |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        col_defs = [
            ("obj", "slope", True), ("obj", "10s", False), ("obj", "30s", False), ("obj", "45s", False),
            ("hoi", "slope", True), ("hoi", "10s", False), ("hoi", "30s", False), ("hoi", "45s", False),
        ]
        for ds in LONG_DATASETS:
            if ds not in drift_res:
                continue
            r_items = list(drift_res[ds]["rows"].items())
            fmt_cols = []
            for kind, key, abs_zero in col_defs:
                vals = []
                for _, rm in r_items:
                    stat = rm[kind]["slope_cm_per_100f"] if key == "slope" else rm[kind]["horizon"].get(key)
                    vals.append(stat["median"] if (stat and stat.get("n", 0) > 0) else None)
                fmt_cols.append(fmt_group(vals, nd=2, higher_better=False, abs_closest_zero=abs_zero))
            for idx, (_, rm) in enumerate(r_items):
                md_lines.append(
                    f"| {DS_LABEL[ds]} | {rm['label']} | " + " | ".join(fmt_cols[c][idx] for c in range(len(col_defs))) + " |"
                )

    # 3. Module B: Plug-in Backbones under GP-Paper
    md_lines += [
        "",
        "## 3. Module B: `GP-Paper` Plug-in Human-Pose Backbones (`Obj / HOI / MPJPE / Root`)",
        "",
        "*注：按每组外部姿态骨干（`Host*` vs `Host* + Plug-in`）配对比较，各子指标更优值（越低越好）已用<span style=\"color:#ff4d4f\">红色字体</span>标出。*",
        "",
        "| Method | OMOMO | IMHD | BEHAVE | HODome | PAHOI | 5-DS Mean (Obj / HOI / MPJPE / Root) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m_code, m_label in (("dip18", "DIP*"), ("tip", "TIP*"), ("transpose", "TransPose*"), ("globalpose", "GlobalPose*")):
        host_ds = {}
        for ds in DATASETS:
            suf = "_gtroot" if m_code == "dip18" else ""
            host_ds[ds] = load_comp_eval(C21 / f"comparisons/{ds}/{m_code}/eval_{ds}_test_online{suf}.json")
        summary_json["module_b"][m_label] = host_ds

        plug_ds = {ds: load_eval(C22 / f"evals/plugin/{ds}/{m_code}/eval_final.json", ds) for ds in DATASETS}
        summary_json["module_b"][f"{m_label} + Plug-in"] = plug_ds

        pair_ds_fmt: dict[str, list[str]] = {}
        for d in DATASETS:
            h_tup = (
                (host_ds[d]["obj_err_cm"], host_ds[d]["hoi_err_cm"], host_ds[d]["human_pos_err_cm"], None if m_code == "dip18" else host_ds[d]["root_trans_err_cm"])
                if host_ds[d] else None
            )
            p_tup = (
                (plug_ds[d][OBJ], plug_ds[d][HOI], plug_ds[d][POS], None if m_code == "dip18" else plug_ds[d][ROOTE])
                if plug_ds[d] else None
            )
            pair_ds_fmt[d] = fmt_slash_tuples([h_tup, p_tup], nds=2, higher_flags=False, sep="/")

        hm_tup = (
            mean_vals([host_ds[d]["obj_err_cm"] if host_ds[d] else None for d in DATASETS]),
            mean_vals([host_ds[d]["hoi_err_cm"] if host_ds[d] else None for d in DATASETS]),
            mean_vals([host_ds[d]["human_pos_err_cm"] if host_ds[d] else None for d in DATASETS]),
            None if m_code == "dip18" else mean_vals([host_ds[d]["root_trans_err_cm"] if host_ds[d] else None for d in DATASETS]),
        )
        pm_obj = mean_vals([plug_ds[d][OBJ] if plug_ds[d] else None for d in DATASETS])
        pm_tup = (
            (
                pm_obj,
                mean_vals([plug_ds[d][HOI] if plug_ds[d] else None for d in DATASETS]),
                mean_vals([plug_ds[d][POS] if plug_ds[d] else None for d in DATASETS]),
                None if m_code == "dip18" else mean_vals([plug_ds[d][ROOTE] if plug_ds[d] else None for d in DATASETS]),
            )
            if pm_obj is not None else None
        )
        pair_mean_fmt = fmt_slash_tuples([hm_tup if hm_tup[0] is not None else None, pm_tup], nds=2, higher_flags=False, sep=" / ")
        md_lines.append(f"| {m_label} | " + " | ".join(pair_ds_fmt[d][0] for d in DATASETS) + f" | {pair_mean_fmt[0]} |")
        md_lines.append(f"| {m_label} + Plug-in | " + " | ".join(pair_ds_fmt[d][1] for d in DATASETS) + f" | {pair_mean_fmt[1]} |")

    # 4. Module C: LSTM vs Mamba-2 x Context Window W under GP-Paper
    md_lines += [
        "",
        "## 4. Module C: `GP-Paper` Temporal Backbone × Window Length (`final` checkpoints)",
        "",
        "*注：每行按同窗口 `W` 对比 `LSTM` 与 `Mamba-2`（稳态定义：`BEHAVE/IMHD/HODome` 取 `t >= 480`，`OMOMO/PAHOI` 取 `t >= 120`）。`†` 表示 `Mamba-2 − LSTM` 的 `10,000` 次配对序列 bootstrap 95% 置信区间不含 `0`；更低误差及 `Mamba-2` 负向增益（`Δ < 0`）已用<span style=\"color:#ff4d4f\">红色字体</span>标出。*",
        "",
        "| Dataset | W | LSTM All (Obj/HOI/Root) | Mamba-2 All (Obj/HOI/Root) | LSTM Steady (Obj/HOI/Root) | Mamba-2 Steady (Obj/HOI/Root) | Steady Δ (Mamba − LSTM: Obj / HOI / Root) |",
        "|---|---|---|---|---|---|---|",
    ]
    ctx_windows = {"omomo": (60, 120), "imhd": (60, 120, 240), "behave": (60, 120, 240), "hodome": (60, 120, 240), "pahoi": (60, 120)}
    steady_t0 = {"behave": 480, "hodome": 480, "imhd": 480, "omomo": 120, "pahoi": 120}
    inter_rows = []
    for ds in ("omomo", "imhd", "behave", "hodome", "pahoi"):
        for w in ctx_windows[ds]:
            l_ev = load_eval(C22 / f"evals/ctx/{ds}_lstm_w{w}/eval_{ds}_final.json", ds)
            m_ev = load_eval(C22 / f"evals/ctx/{ds}_mamba2_w{w}/eval_{ds}_final.json", ds)
            pair = compute_ctx_pair_and_steady(ds, w, steady_t0[ds])
            l_st, m_st, gaps = pair["lstm_steady"], pair["mamba2_steady"], pair["gaps"]
            summary_json["module_c"][f"{ds}_w{w}"] = {
                "lstm_all": l_ev,
                "mamba2_all": m_ev,
                "lstm_steady": l_st,
                "mamba2_steady": m_st,
                "steady_gaps_mamba_minus_lstm": gaps,
            }
            la_tup = (l_ev[OBJ], l_ev[HOI], l_ev[ROOTE]) if l_ev else None
            ma_tup = (m_ev[OBJ], m_ev[HOI], m_ev[ROOTE]) if m_ev else None
            la, ma = fmt_slash_tuples([la_tup, ma_tup], nds=2, higher_flags=False, sep="/")
            ls_tup = (l_st["obj_steady"], l_st["hoi_steady"], l_st["root_steady"]) if l_st else None
            ms_tup = (m_st["obj_steady"], m_st["hoi_steady"], m_st["root_steady"]) if m_st else None
            m_sfx = tuple("†" if gaps[k]["sig"] else "" for k in range(3)) if gaps else ("", "", "")
            ls, ms = fmt_slash_tuples(
                [ls_tup, ms_tup],
                nds=2,
                higher_flags=False,
                sep="/",
                row_suffixes=[("", "", ""), m_sfx],
            )
            if gaps is not None:
                dparts = []
                for g in gaps:
                    txt = f"{g['mean']:+.2f}{'†' if g['sig'] else ''} [{g['lo']:+.2f}, {g['hi']:+.2f}]"
                    dparts.append(colorize(txt) if round(g["mean"], 2) < 0 else txt)
                dstr = " / ".join(dparts)
            else:
                dstr = "--"
            md_lines.append(f"| {DS_LABEL[ds]} | {w} | {la} | {ma} | {ls} | {ms} | {dstr} |")

        w_min, w_max = ctx_windows[ds][0], ctx_windows[ds][-1]
        inter = compute_ctx_interaction(ds, w_min, w_max, steady_t0[ds])
        summary_json["module_c"][f"{ds}_interaction_w{w_max}_minus_w{w_min}"] = inter
        inter_rows.append((ds, w_min, w_max, inter))

    md_lines += [
        "",
        "### Module C Interaction: `(Mamba-2 − LSTM) @ W_max − (Mamba-2 − LSTM) @ W=60` (Steady State, 95% Paired Bootstrap CI)",
        "",
        "*注：负值（<span style=\"color:#ff4d4f\">红色字体</span>）表示随上下文窗口从 `W=60` 增至 `W_max`，`Mamba-2` 相比 `LSTM` 获得更大的稳态误差下降（即长窗口交叉效应）；`†` 表示 95% 区间不含 `0`。*",
        "",
        "| Dataset | Contrast | ΔΔ Obj Err (cm) [95% CI] | ΔΔ HOI Err (cm) [95% CI] | ΔΔ Root Err (cm) [95% CI] |",
        "|---|---|---|---|---|",
    ]
    for ds, w_min, w_max, inter in inter_rows:
        if inter is None:
            md_lines.append(f"| {DS_LABEL[ds]} | W={w_max} vs W={w_min} | -- | -- | -- |")
        else:
            cells = []
            for g in inter:
                txt = f"{g['mean']:+.2f}{'†' if g['sig'] else ''} [{g['lo']:+.2f}, {g['hi']:+.2f}]"
                cells.append(colorize(txt) if round(g["mean"], 2) < 0 else txt)
            md_lines.append(f"| {DS_LABEL[ds]} | W={w_max} vs W={w_min} | " + " | ".join(cells) + " |")

    (sum_dir / "campaign22_summary.md").write_text("\n".join(md_lines) + "\n")
    (sum_dir / "campaign22_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n")
    print(f"Wrote {sum_dir / 'campaign22_summary.md'} and {sum_dir / 'campaign22_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
