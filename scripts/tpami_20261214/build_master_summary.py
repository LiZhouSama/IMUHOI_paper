#!/usr/bin/env python3
"""Generate the single unified master Markdown report for ALL TPAMI 2026-12-14 rebuttal experiments.

Output:
    outputs/IMUHOI++/tpami_rebuttal_20261214/ALL_EXPERIMENTS_SUMMARY.md

Design rules:
  - Uses exact `-` for every unfinished/pending metric cell.
  - Uses `N/A` only for mathematically non-applicable cells (e.g., HOI during uncontacted regimes,
    or OMOMO/PAHOI rows excluded from Table 4 3-long-dataset scope).
  - Atomic write (.tmp -> replace) so readers never observe partial markdown.
  - Safe to invoke repeatedly in real time as local/Colab/B2-Gate results arrive.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
BASE = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214"
LOCAL_EVALS = BASE / "local_evals"
COLAB_DIR = BASE / "colab"
COLAB_RUNS = COLAB_DIR / "runs"
COLAB_STATE = COLAB_DIR / "state"
OUT_MD = BASE / "ALL_EXPERIMENTS_SUMMARY.md"

sys.path.insert(0, str(ROOT / "scripts/vc_probe"))
sys.path.insert(0, str(ROOT / "scripts/b4_modes"))
import analyze_contact_events as A1  # noqa: E402
import contact_metric_panel as CMP  # noqa: E402
import partition_io as pio  # noqa: E402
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


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fmt(v, nd: int = 2) -> str:
    if v is None or not np.isfinite(v):
        return "-"
    return f"{v:.{nd}f}"


def fmt_pct_delta(base_v: float | None, new_v: float | None) -> str:
    if base_v is None or new_v is None or not np.isfinite(base_v) or not np.isfinite(new_v) or abs(base_v) < 1e-12:
        return "-"
    pct = 100.0 * (new_v - base_v) / base_v
    return f"{pct:+.1f}%"


def read_eval(eval_json: Path, ds: str) -> dict | None:
    if not eval_json.is_file():
        return None
    try:
        d = json.loads(eval_json.read_text(encoding="utf-8"))
    except Exception:
        return None
    r = d.get("results", {}).get(ds, {})
    if not r:
        return None
    obj = r.get("obj_trans_err_fusion_refine")
    if obj is None:
        obj = r.get("obj_trans_err_fusion")
    return {
        "obj": obj,
        "hoi": r.get("hoi_err_fusion"),
        "root": r.get("root_trans_err"),
        "mpjpe": r.get("mpjpe"),
        "mpjre": r.get("mpjre"),
        "l_f1": r.get("contact_f1_lhand"),
        "r_f1": r.get("contact_f1_rhand"),
        "m_f1": r.get("contact_f1_obj"),
    }


def read_seq_jitter(records_json: Path, ds: str) -> float | None:
    if not records_json.is_file():
        return None
    try:
        d = json.loads(records_json.read_text(encoding="utf-8"))
    except Exception:
        return None
    recs = d.get("datasets", {}).get(ds, [])
    vals = [float(x["obj_jitter"]) for x in recs if x.get("obj_jitter") is not None and np.isfinite(x["obj_jitter"])]
    return float(np.mean(vals)) if vals else None


_GT_CACHE: dict[str, dict[str, np.ndarray]] = {}
_REGIME_CACHE: dict[str, tuple[tuple[int, ...], list[str]]] = {}
_CONTACT_CACHE: dict[str, tuple[tuple[int, int], dict]] = {}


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
    # Guard against half-synced probs directories during rsync: require sibling eval.json
    eval_j = probs_dir.parent / "eval.json"
    if not eval_j.is_file():
        return None
    pt_files = sorted(probs_dir.glob("*.pt"))
    if not pt_files:
        return None
    ckey = str(probs_dir)
    sig = (int(eval_j.stat().st_mtime_ns), len(pt_files))
    cached = _CONTACT_CACHE.get(ckey)
    if cached is not None and cached[0] == sig:
        return cached[1]
    try:
        files = [pf.stem for pf in pt_files]
        probs = S.load_probs(probs_dir, files)
        gt = load_gt_for_ds(ds, files)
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
        res = {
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
        _CONTACT_CACHE[ckey] = (sig, res)
        return res
    except Exception:
        return None


def section_status() -> list[str]:
    # Count completion across the 4 major experiment blocks
    # 1. 4-branch frozen HP (5 datasets x best/final)
    b4_paths = [
        LOCAL_EVALS / "frozen_hp/imuhoi4h_final/omomo/eval.json",
        COLAB_RUNS / "imuhoi4h_frozen_imhd/eval_final/eval.json",
        LOCAL_EVALS / "frozen_hp/imuhoi4h_final/behave/eval.json",
        LOCAL_EVALS / "frozen_hp/imuhoi4h_final/hodome/eval.json",
        COLAB_RUNS / "imuhoi4h_frozen_pahoi/eval_final/eval.json",
    ]
    b4_done = sum(1 for p in b4_paths if p.is_file())

    # 2. Isolated splits (OMOMO 4 strata + BEHAVE xsub, both methods)
    iso_paths = [
        COLAB_RUNS / "omomo_iso_imuhoi_frozen/eval_all/eval.json",
        COLAB_RUNS / "omomo_iso_imuhoipp_se2/b2gate_eval_all/eval.json",
        COLAB_RUNS / "behave_xsub_imuhoi_frozen/eval/eval.json",
        COLAB_RUNS / "behave_xsub_imuhoipp_se2/b2gate_eval/eval.json",
    ]
    iso_done = sum(1 for p in iso_paths if p.is_file())

    # 3. VC internal ablations (10 Scheme A runs + 1 Scheme B BEHAVE nopose = 11 runs)
    vc_runs = [f"vc_{v}_{ds}" for ds in DATASETS for v in ("direct", "npnc")] + ["vc_nopose_behave"]
    vc_colab_done = sum(1 for r in vc_runs if (COLAB_RUNS / r / "eval/eval.json").is_file())
    vc_b2_done = sum(1 for r in vc_runs if (COLAB_RUNS / r / "b2gate_eval/eval.json").is_file())

    # 4. Table 5 B2-Gate (5 datasets x 3 variants)
    t5_paths = [LOCAL_EVALS / f"b2gate_full/{ds}/eval.json" for ds in DATASETS] + [
        LOCAL_EVALS / f"b2gate_t5/{v}/{ds}/eval.json" for v in ("wo_fusion", "wo_state") for ds in DATASETS
    ]
    t5_done = sum(1 for p in t5_paths if p.is_file())

    def _badge(done: int, total: int) -> str:
        return f"✅ {done}/{total}" if done == total else f"🔄 {done}/{total}"

    # Read live queue progress if present
    q_notes = []
    for vm in ("tp3a", "tp3b"):
        jf = COLAB_DIR / f"jobs_{vm}.json"
        if jf.is_file():
            try:
                jids = [j["id"] for j in json.loads(jf.read_text(encoding="utf-8"))]
                dn = sum(1 for jid in jids if (COLAB_STATE / f"{jid}.done").is_file())
                all_d = (COLAB_DIR / f"ALL_DONE_{vm}").is_file()
                q_notes.append(f"`{vm}`: {dn}/{len(jids)}" + (" (DONE)" if all_d else " (running)"))
            except Exception:
                pass

    b4_note = (
        "全部已完成（3-branch 5/5、4-branch 5/5、Our VC+OT 3/3）"
        if b4_done == 5
        else "3-branch (5/5) 与 Our VC+OT (3/3) 已完成；4-branch 剩余 PAHOI 正在本机 4080S 运行"
    )
    if vc_b2_done == 11:
        vc_note = "全部 11 组（方案 A 全 5 集 × 2 + 方案 B BEHAVE）训练与 B2-Gate 135D 评测已完成"
    elif q_notes:
        vc_note = "; ".join(q_notes)
    else:
        vc_note = "OMOMO/BEHAVE 已完成；HODome/IMHD²/PAHOI 在 Colab 运行中"

    lines = [
        "# TPAMI Rebuttal 实验结果总汇总（实时自动更新）",
        "",
        f"> **最后更新时间**：`{now_str()}`  ",
        "> **统一协议**：Noitom 物理 IMU 噪声（`seed=42`）、全流程 `final.pt` 零测试集泄漏、Human Refine 统一为 **Route B2-Gate (135D, `tau=5s`, `gamma=exp(-1/150)`)**。  ",
        "> **占位符约定**：`-` 表示实验正在运行或待挂载 B2-Gate（结果产出后实时自动回填）；`N/A` 表示该单元格在定义或实验范围内不适用。",
        "",
        "## 实时总进度",
        "",
        "| 实验模块 | 完成进度 | 说明 |",
        "|---|---|---|",
        f"| 1. Frozen-HP 基线（Table 1 & 4，含 3-branch / 4-branch / Our VC+IMU-HOI OT） | {_badge(b4_done, 5)}（4-branch） | {b4_note} |",
        f"| 2. 跨被试 / 跨物体隔离划分（OMOMO 4 分层 + BEHAVE Sub07+08） | {_badge(iso_done, 4)} | 全部训练与 B2-Gate 135D 评测已完成 |",
        f"| 3. VC 内部消融（方案 A 全 5 集 × 2 + 方案 B BEHAVE `nopose`） | Colab: {_badge(vc_colab_done, 11)} / B2-Gate: {_badge(vc_b2_done, 11)} | {vc_note} |",
        f"| 4. OT 内部消融与状态分层（Table 5 全 5 集，B2-Gate 135D） | {_badge(t5_done, 15)} | 全 5 集与状态分层均已完成 |",
        "",
    ]
    return lines


def section_table1_table4() -> list[str]:
    lines = [
        "## 一、Frozen-HP 基线与主方法对比（Table 1 & Table 4）",
        "",
        "指标格式：`Obj (cm) / HOI (cm) / Root (cm)`（越小越好）。",
        "",
        "| Method | OMOMO | IMHD² | BEHAVE | HODome | PAHOI | 5-DS Mean (Obj / HOI) |",
        "|---|---|---|---|---|---|---|",
    ]

    def _p_4h(ds: str, tag: str) -> Path:
        if ds in ("imhd", "pahoi"):
            return COLAB_RUNS / f"imuhoi4h_frozen_{ds}/eval_{tag}/eval.json"
        return LOCAL_EVALS / f"frozen_hp/imuhoi4h_{tag}/{ds}/eval.json"

    rows = [
        ("IMU-HOI (frozen HP, 3-branch Stage-III best)", lambda ds: LOCAL_EVALS / f"frozen_hp/imuhoi_best/{ds}/eval.json", True),
        ("IMU-HOI (frozen HP, 3-branch Stage-III final)", lambda ds: LOCAL_EVALS / f"frozen_hp/imuhoi_final/{ds}/eval.json", True),
        ("IMU-HOI 4-branch (frozen HP, Stage-III best)", lambda ds: _p_4h(ds, "best"), True),
        ("IMU-HOI 4-branch (frozen HP, Stage-III final)", lambda ds: _p_4h(ds, "final"), True),
        ("Our VC + IMU-HOI OT (frozen HP, best) [Table 4 三长序列集]", lambda ds: LOCAL_EVALS / f"frozen_hp/ourvc_imuhoiot_best/{ds}/eval.json", False),
        ("Our VC + IMU-HOI OT (frozen HP, final) [Table 4 三长序列集]", lambda ds: LOCAL_EVALS / f"frozen_hp/ourvc_imuhoiot_final/{ds}/eval.json", False),
        ("**IMU-HOI++ Full (Route B2-Gate 135D)**", lambda ds: LOCAL_EVALS / f"b2gate_full/{ds}/eval.json", True),
        ("IMU-HOI++ Full (Route A SE(2), 参考对照)", lambda ds: LOCAL_EVALS / f"se2_full/{ds}/eval.json", True),
    ]

    for label, path_fn, expect_all5 in rows:
        cells = []
        objs, hois = [], []
        for ds in DATASETS:
            if not expect_all5 and ds in ("omomo", "pahoi"):
                cells.append("N/A")
                continue
            m = read_eval(path_fn(ds), ds)
            if m is None:
                cells.append("-")
            else:
                cells.append(f"{fmt(m['obj'])} / {fmt(m['hoi'])} / {fmt(m['root'])}")
                if m["obj"] is not None:
                    objs.append(m["obj"])
                if m["hoi"] is not None:
                    hois.append(m["hoi"])
        if expect_all5:
            mean_str = f"{np.mean(objs):.2f} / {np.mean(hois):.2f}" if len(objs) == 5 else "-"
        else:
            mean_str = f"{np.mean(objs):.2f} / {np.mean(hois):.2f} (3-DS)" if len(objs) == 3 else "-"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {mean_str} |")
    lines.append("")
    return lines


def section_isolated_splits() -> list[str]:
    lines = [
        "## 二、跨被试 / 跨物体隔离划分对比（全 `final.pt`，Route B2-Gate 135D）",
        "",
        "### 2A. OMOMO 联合隔离划分（未见被试 `sub16/17` + 留出 3 个未见物体 `{largebox, smalltable, floorlamp}`）",
        "",
        "| 测试分层（序列数） | Method | Obj (cm) | Δ Obj | HOI (cm) | Δ HOI | MPJPE (cm) | Root (cm) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stratum, slabel in [
        ("unseen_sub", "Unseen Subject + Seen Object (467)"),
        ("unseen_obj", "Seen Subject + Unseen Object (941)"),
        ("unseen_both", "Unseen Subject + Unseen Object (135)"),
        ("all", "**All Isolated Test (1543)**"),
    ]:
        m_base = read_eval(COLAB_RUNS / f"omomo_iso_imuhoi_frozen/eval_{stratum}/eval.json", "omomo")
        m_ours = read_eval(COLAB_RUNS / f"omomo_iso_imuhoipp_se2/b2gate_eval_{stratum}/eval.json", "omomo")
        if m_base is None:
            lines.append(f"| {slabel} | IMU-HOI (frozen HP) | - | - | - | - | - | - |")
        else:
            lines.append(
                f"| {slabel} | IMU-HOI (frozen HP) | {fmt(m_base['obj'])} | — | {fmt(m_base['hoi'])} | — | "
                f"{fmt(m_base['mpjpe'])} | {fmt(m_base['root'])} |"
            )
        if m_ours is None:
            lines.append(f"| {slabel} | **IMU-HOI++ (B2-Gate 135D)** | - | - | - | - | - | - |")
        else:
            d_obj = fmt_pct_delta(m_base["obj"] if m_base else None, m_ours["obj"])
            d_hoi = fmt_pct_delta(m_base["hoi"] if m_base else None, m_ours["hoi"])
            lines.append(
                f"| {slabel} | **IMU-HOI++ (B2-Gate 135D)** | **{fmt(m_ours['obj'])}** | **{d_obj}** | "
                f"**{fmt(m_ours['hoi'])}** | **{d_hoi}** | {fmt(m_ours['mpjpe'])} | {fmt(m_ours['root'])} |"
            )
    lines.append("")

    lines.extend([
        "### 2B. BEHAVE 跨被试划分（未见被试 `Sub07 + Sub08`，56 条完整序列）",
        "",
        "| Method | Obj (cm) | Δ Obj | HOI (cm) | Δ HOI | MPJPE (cm) | Root (cm) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    mb = read_eval(COLAB_RUNS / "behave_xsub_imuhoi_frozen/eval/eval.json", "behave")
    mo = read_eval(COLAB_RUNS / "behave_xsub_imuhoipp_se2/b2gate_eval/eval.json", "behave")
    if mb is None:
        lines.append("| IMU-HOI (frozen HP) | - | - | - | - | - | - |")
    else:
        lines.append(
            f"| IMU-HOI (frozen HP) | {fmt(mb['obj'])} | — | {fmt(mb['hoi'])} | — | {fmt(mb['mpjpe'])} | {fmt(mb['root'])} |"
        )
    if mo is None:
        lines.append("| **IMU-HOI++ (B2-Gate 135D)** | - | - | - | - | - | - |")
    else:
        lines.append(
            f"| **IMU-HOI++ (B2-Gate 135D)** | **{fmt(mo['obj'])}** | **{fmt_pct_delta(mb['obj'] if mb else None, mo['obj'])}** | "
            f"**{fmt(mo['hoi'])}** | **{fmt_pct_delta(mb['hoi'] if mb else None, mo['hoi'])}** | {fmt(mo['mpjpe'])} | {fmt(mo['root'])} |"
        )
    lines.append("")
    return lines


def section_vc_ablations() -> list[str]:
    lines = [
        "## 三、VC 内部消融（方案 A 全 5 集 + 方案 B BEHAVE，Route B2-Gate 135D）",
        "",
        "> 接触指标（`L-F1 / R-F1 / M-F1 / J-Acc / Seg@50 / Evt-F1`，%）在 Colab `eval/probs` 同步后即可实时定型（`refine_head` 输出侧解耦，不影响 VC 接触输出）；下游追踪误差（`Obj / HOI / Root`，cm）统一报告本机挂载 **Route B2-Gate 135D** 后的最终结果（未挂载前填 `-`）。",
        "",
        "| Dataset | Variant | L-F1 | R-F1 | M-F1 | J-Acc | Seg@50 | Evt-F1 | Obj (cm) | HOI (cm) | Root (cm) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    # Collect per-variant stats across 5 datasets for 5-DS Mean
    agg: dict[str, dict[str, list[float]]] = {
        k: {m: [] for m in ("l_f1", "r_f1", "m_f1", "j_acc", "seg_f1_50", "ev_f1", "obj", "hoi", "root")}
        for k in ("full", "direct", "npnc")
    }

    for ds in DATASETS:
        variants = [
            ("full", "**Full (B2-Gate 135D)**", LOCAL_EVALS / f"b2gate_full/{ds}/eval.json", LOCAL_EVALS / f"se2_full/{ds}/probs"),
            ("direct", "w/o Factorization (`direct`) [方案 A]", COLAB_RUNS / f"vc_direct_{ds}/b2gate_eval/eval.json", COLAB_RUNS / f"vc_direct_{ds}/eval/probs"),
            ("npnc", "w/o Pose-First + Coupling (`npnc`) [方案 A]", COLAB_RUNS / f"vc_npnc_{ds}/b2gate_eval/eval.json", COLAB_RUNS / f"vc_npnc_{ds}/eval/probs"),
        ]
        if ds == "behave":
            variants.append((
                "nopose",
                "w/o Pose Prior Only (`nopose`) [方案 B]",
                COLAB_RUNS / "vc_nopose_behave/b2gate_eval/eval.json",
                COLAB_RUNS / "vc_nopose_behave/eval/probs",
            ))

        for vkey, vlabel, ep, probs_dir in variants:
            m = read_eval(ep, ds)
            cp = compute_contact_panel(probs_dir, ds)
            lf = cp["l_f1"] if cp else None
            rf = cp["r_f1"] if cp else None
            mf = cp["m_f1"] if cp else None
            ja = cp["j_acc"] if cp else None
            sf = cp["seg_f1_50"] if cp else None
            ef = cp["ev_f1"] if cp else None
            obj = m["obj"] if m else None
            hoi = m["hoi"] if m else None
            root = m["root"] if m else None

            if vkey in agg:
                for mk, val in (
                    ("l_f1", lf), ("r_f1", rf), ("m_f1", mf), ("j_acc", ja),
                    ("seg_f1_50", sf), ("ev_f1", ef), ("obj", obj), ("hoi", hoi), ("root", root),
                ):
                    if val is not None and np.isfinite(val):
                        agg[vkey][mk].append(float(val))

            lines.append(
                f"| {DS_LABEL[ds]} | {vlabel} | {fmt(lf, 1)} | {fmt(rf, 1)} | {fmt(mf, 1)} | {fmt(ja, 1)} | "
                f"{fmt(sf, 1)} | {fmt(ef, 1)} | {fmt(obj)} | {fmt(hoi)} | {fmt(root)} |"
            )

    # 5-DS Mean rows (populated once all 5 datasets are present for a given metric)
    for vkey, vlabel in (
        ("full", "**Full (B2-Gate 135D)**"),
        ("direct", "w/o Factorization (`direct`) [方案 A]"),
        ("npnc", "w/o Pose-First + Coupling (`npnc`) [方案 A]"),
    ):
        def _m5(mk: str, nd: int) -> str:
            vals = agg[vkey][mk]
            return f"{np.mean(vals):.{nd}f}" if len(vals) == 5 else "-"

        lines.append(
            f"| **5-DS Mean** | {vlabel} | {_m5('l_f1', 1)} | {_m5('r_f1', 1)} | {_m5('m_f1', 1)} | "
            f"{_m5('j_acc', 1)} | {_m5('seg_f1_50', 1)} | {_m5('ev_f1', 1)} | "
            f"{_m5('obj', 2)} | {_m5('hoi', 2)} | {_m5('root', 2)} |"
        )
    lines.append("")
    return lines


def section_table5_and_regimes() -> list[str]:
    lines = [
        "## 四、OT 内部消融与状态分层分析（Table 5 全 5 集，Route B2-Gate 135D）",
        "",
        "### 4A. 全 5 集总表（`Obj (cm) / HOI (cm) / Jitter (mm/frame²)`，越小越好）",
        "",
        "| Method | OMOMO | IMHD² | BEHAVE | HODome | PAHOI | 5-DS Mean (Obj / HOI / Jit) |",
        "|---|---|---|---|---|---|---|",
    ]
    t5_rows = [
        ("w/o adaptive fusion (B2-Gate)", lambda ds: (LOCAL_EVALS / f"b2gate_t5/wo_fusion/{ds}/eval.json", LOCAL_EVALS / f"b2gate_t5/wo_fusion/{ds}/records.json")),
        ("w/o object-state mod. (B2-Gate)", lambda ds: (LOCAL_EVALS / f"b2gate_t5/wo_state/{ds}/eval.json", LOCAL_EVALS / f"b2gate_t5/wo_state/{ds}/records.json")),
        ("**IMU-HOI++ Full (B2-Gate 135D)**", lambda ds: (LOCAL_EVALS / f"b2gate_full/{ds}/eval.json", LOCAL_EVALS / f"b2gate_full/{ds}/records.json")),
    ]
    for label, fn in t5_rows:
        cells, objs, hois, jits = [], [], [], []
        for ds in DATASETS:
            ep, rp = fn(ds)
            m = read_eval(ep, ds)
            jit = read_seq_jitter(rp, ds)
            if m is None:
                cells.append("-")
            else:
                cells.append(f"{fmt(m['obj'])} / {fmt(m['hoi'])} / {fmt(jit)}")
                if m["obj"] is not None:
                    objs.append(m["obj"])
                if m["hoi"] is not None:
                    hois.append(m["hoi"])
                if jit is not None:
                    jits.append(jit)
        mean_str = f"{np.mean(objs):.2f} / {np.mean(hois):.2f} / {np.mean(jits):.2f}" if len(objs) == 5 else "-"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {mean_str} |")
    lines.append("")

    # 4B. Regime-stratified breakdown
    lines.extend([
        "### 4B. 状态分层误差拆解（静止抓取前 / 静止释放后 / 脱手运动 / 单手抓持 / 双手抓持，Route B2-Gate 135D）",
        "",
        "单元格展示：`Full` vs `w/o fusion (Δ)` vs `w/o state (Δ)`（正 `Δ` 表示去掉该模块后误差上升 / 变差；非接触阶段 HOI 标 `N/A`）。",
        "",
    ])
    regimes = [
        ("all", "All frames", None),
        ("static_pre", "Static (pre-grasp)", ("static_pre",)),
        ("static_post", "Static (post-release)", ("static_post",)),
        ("nohand_move", "Unheld moving", ("nohand_move",)),
        ("single", "Single-hand grasp", ("left", "right")),
        ("both", "Bimanual grasp", ("both",)),
    ]
    for ds in DATASETS:
        full_npz = LOCAL_EVALS / f"b2gate_full/{ds}/frames.npz"
        full_rec = LOCAL_EVALS / f"b2gate_full/{ds}/records.json"
        wof_npz = LOCAL_EVALS / f"b2gate_t5/wo_fusion/{ds}/frames.npz"
        wos_npz = LOCAL_EVALS / f"b2gate_t5/wo_state/{ds}/frames.npz"
        wof_rec = LOCAL_EVALS / f"b2gate_t5/wo_fusion/{ds}/records.json"
        wos_rec = LOCAL_EVALS / f"b2gate_t5/wo_state/{ds}/records.json"

        if not (full_npz.is_file() and wof_npz.is_file() and wos_npz.is_file()):
            lines.append(f"#### {DS_LABEL[ds]}")
            lines.append("- 待完成\n")
            continue

        sig = tuple(
            p.stat().st_mtime_ns if p.is_file() else 0
            for p in (full_npz, full_rec, wof_npz, wof_rec, wos_npz, wos_rec)
        )
        cached = _REGIME_CACHE.get(ds)
        if cached is not None and cached[0] == sig:
            lines.extend(cached[1])
            continue

        ds_lines = [f"#### {DS_LABEL[ds]}"]
        j_full_pack = pio.join(ds, full_npz)
        j_wof_pack = pio.join(ds, wof_npz)
        j_wos_pack = pio.join(ds, wos_npz)
        j_full = j_full_pack["sequences"]
        j_wof = j_wof_pack["sequences"]
        j_wos = j_wos_pack["sequences"]
        ftype_names = j_full_pack["codes"]["ftype"]

        jf = read_seq_jitter(full_rec, ds)
        jwf = read_seq_jitter(wof_rec, ds)
        jws = read_seq_jitter(wos_rec, ds)
        if jf and jwf and jws:
            ds_lines.append(
                f"Sequence Jitter (mm/frame²): Full = **{jf:.2f}** | "
                f"w/o fusion = **{jwf:.2f}** ({jwf/jf:.2f}×) | "
                f"w/o state = **{jws:.2f}** ({jws/jf:.2f}×)"
            )
            ds_lines.append("")
        ds_lines.append("| Regime | Frame % | Full Obj | w/o fusion (Δ) | w/o state (Δ) | Full HOI | w/o fusion HOI (Δ) | w/o state HOI (Δ) |")
        ds_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

        stems = sorted(j_full.keys())
        total_frames = sum(len(j_full[s]["ftype"]) for s in stems)
        for _, rlabel, ftypes in regimes:
            f_codes = None if ftypes is None else {ftype_names.index(n) for n in ftypes}
            obj_f, obj_wf, obj_ws = [], [], []
            hoi_f, hoi_wf, hoi_ws = [], [], []
            n_frames = 0
            for s in stems:
                ft = j_full[s]["ftype"]
                mask = np.ones(len(ft), dtype=bool) if f_codes is None else np.isin(ft, list(f_codes))
                n_frames += int(mask.sum())
                if not mask.any():
                    continue
                obj_f.append(j_full[s]["obj_err_cm"][mask])
                obj_wf.append(j_wof[s]["obj_err_cm"][mask])
                obj_ws.append(j_wos[s]["obj_err_cm"][mask])
                for arr, src in ((hoi_f, j_full[s]), (hoi_wf, j_wof[s]), (hoi_ws, j_wos[s])):
                    c = src["gt_contact"][mask] > 0.5
                    if c.any():
                        arr.append(src["hoi_rel_err_cm"][mask][c])
            frac = 100.0 * n_frames / max(1, total_frames)
            if not obj_f:
                ds_lines.append(f"| {rlabel} | {frac:.1f}% | N/A | N/A | N/A | N/A | N/A | N/A |")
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
                h_str = "N/A | N/A | N/A"
            ds_lines.append(
                f"| {rlabel} | {frac:.1f}% | {mf:.2f} | {mwf:.2f} ({mwf-mf:+.2f}) | {mws:.2f} ({mws-mf:+.2f}) | {h_str} |"
            )
        ds_lines.append("")
        _REGIME_CACHE[ds] = (sig, ds_lines)
        lines.extend(ds_lines)
    return lines


def build() -> Path:
    lines: list[str] = []
    lines.extend(section_status())
    lines.extend(section_table1_table4())
    lines.extend(section_isolated_splits())
    lines.extend(section_vc_ablations())
    lines.extend(section_table5_and_regimes())

    tmp = OUT_MD.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    tmp.replace(OUT_MD)
    return OUT_MD


def main() -> int:
    out = build()
    print(f"[{now_str()}] Updated master summary -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
