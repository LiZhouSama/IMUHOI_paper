#!/usr/bin/env python3
"""Generate the unified live Markdown report for Plan 1 (2026-12-17) Colab campaign.

Output:
    outputs/IMUHOI++/plan1_20261217/ALL_EXPERIMENTS_SUMMARY.md

Design rules (matching TPAMI 2026-12-14 reporting strategy):
  - Exact `-` for every unfinished/pending metric cell.
  - `N/A` only for non-applicable cells (e.g., OMOMO/PAHOI in Table 4 3-long-dataset swap).
  - Atomic write (.tmp -> os.replace) so readers never see partial markdown.
  - Safe to invoke continuously every 30s as Colab results sync to disk.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/IMUHOI++/plan1_20261217"
COLAB_DIR = BASE / "colab"
COLAB_RUNS = COLAB_DIR / "runs"
COLAB_STATE = COLAB_DIR / "state"
OUT_MD = BASE / "ALL_EXPERIMENTS_SUMMARY.md"

# Reference directories for side-by-side comparison
_ARCH_CVPR = ROOT / "outputs/IMUHOI++/cvpr_bridge_se2_20261213/archive_w60_se2_20261213/evals"
PREV_CVPR_DIR = _ARCH_CVPR if _ARCH_CVPR.is_dir() else ROOT / "outputs/IMUHOI++/cvpr_bridge_se2_20261213/evals"
PREV_TPAMI_LOCAL = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals"
PREV_TPAMI_COLAB = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs"

DATASETS_5 = ("omomo", "imhd", "behave", "hodome", "pahoi")
DATASETS_3 = ("omomo", "imhd", "behave")
DS_LABEL = {"omomo": "OMOMO", "imhd": "IMHD²", "behave": "BEHAVE", "hodome": "HODome", "pahoi": "PAHOI"}

# Audited CVPR Table 2 numbers (exact match with outputs/IMUHOI++/cvpr_bridge_se2_20261213/summary/report.json)
CVPR_PUBLISHED = {
    "omomo": {"obj": 11.305566844763828, "hoi_ego": 17.44364480517279, "hoi_palm": 18.046559793738165, "mpjpe": 2.3495445793103698, "root": 11.070069906158578},
    "imhd": {"obj": 43.9698, "hoi_ego": 43.3914, "hoi_palm": 43.07, "mpjpe": 3.6853, "root": 18.3736},
    "behave": {"obj": 20.9002, "hoi_ego": 25.7423, "hoi_palm": 26.80, "mpjpe": 2.7653, "root": 11.1418},
}
CVPR_PUBLISHED_ONLINE = {
    "omomo": {"obj": 12.113701714679104, "hoi_ego": 18.488285629460137, "hoi_palm": 19.325123077442687, "mpjpe": 2.5340751828681185, "root": 11.030248983643677},
    "imhd": {"obj": 41.85, "hoi_ego": 41.39, "hoi_palm": 41.16, "mpjpe": 3.69, "root": 18.17},
    "behave": {"obj": 22.26, "hoi_ego": 26.79, "hoi_palm": 27.94, "mpjpe": 2.84, "root": 10.93},
}


def load_audited_cvpr_baselines() -> tuple[dict, dict]:
    """Load exact CVPR IMU-HOI offline/online baseline numbers from report.json if available."""
    off = {k: dict(v) for k, v in CVPR_PUBLISHED.items()}
    onl = {k: dict(v) for k, v in CVPR_PUBLISHED_ONLINE.items()}
    rj = ROOT / "outputs/IMUHOI++/cvpr_bridge_se2_20261213/summary/report.json"
    if not rj.is_file():
        return off, onl
    try:
        data = json.loads(rj.read_text(encoding="utf-8"))
        for row in data.get("rows", []):
            if row.get("method") != "IMU-HOI (CVPR)":
                continue
            ds = row.get("ds_key")
            if ds not in DATASETS_3:
                continue
            rec = {
                "obj": row.get("obj_cm"),
                "hoi_ego": row.get("hoi_old_cm"),
                "hoi_palm": row.get("hoi_new_cm"),
                "mpjpe": row.get("mpjpe_cm"),
                "root": row.get("root_cm"),
            }
            if row.get("mode") == "offline":
                off[ds] = rec
            elif row.get("mode") == "online":
                onl[ds] = rec
    except Exception:
        pass
    return off, onl


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fmt(v, nd: int = 2) -> str:
    if v is None or not np.isfinite(v):
        return "-"
    return f"{v:.{nd}f}"


def fmt_delta(base_v: float | None, new_v: float | None) -> str:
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
        "hoi_ego": r.get("hoi_err_fusion_egoimu", r.get("hoi_err_fusion")),
        "hoi_palm": r.get("hoi_err_fusion_contact_palm", r.get("hoi_err_fusion")),
        "root": r.get("root_trans_err"),
        "mpjpe": r.get("mpjpe"),
        "mpjre": r.get("mpjre"),
        "jitter": r.get("jitter"),
        "obj_jitter": r.get("obj_jitter"),
    }


def _badge(done: int, total: int) -> str:
    return f"✅ {done}/{total}" if done == total and total > 0 else f"🔄 {done}/{total}"


def read_vm_status() -> list[str]:
    alloc = {}
    alloc_f = COLAB_DIR / "allocated_vms.jsonl"
    if alloc_f.is_file():
        for line in alloc_f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                alloc[rec["name"]] = rec
            except Exception:
                pass

    lines = [
        "### Colab 多机并行调度状态",
        "",
        "| 队列 / VM | 分配 GPU | 部署状态 | 作业进度 | 说明 |",
        "|---|---|---|---|---|",
    ]
    for q in ("p1c", "p1b", "p1a"):
        jf = COLAB_DIR / f"jobs_{q}.json"
        if not jf.is_file():
            continue
        jobs = json.loads(jf.read_text(encoding="utf-8"))
        jids = [j["id"] for j in jobs]
        done_ids = [jid for jid in jids if (COLAB_STATE / f"{jid}.done").is_file()]
        fail_ids = [jid for jid in jids if (COLAB_STATE / f"{jid}.failed").is_file()]
        gpu = alloc.get(q, {}).get("gpu", "-")
        dep_f = COLAB_DIR / f"DEPLOYED_{q}"
        all_d = (COLAB_DIR / f"ALL_DONE_{q}").is_file()
        stopped = (COLAB_DIR / f"STOPPED_{q}").is_file()
        if dep_f.is_file():
            dep_info = json.loads(dep_f.read_text(encoding="utf-8"))
            host_vm = dep_info.get("host_vm", q)
            if dep_info.get("rollover"):
                gpu = f"{alloc.get(host_vm, {}).get('gpu', '?')} (rollover@{host_vm})"
        if all_d and stopped:
            st = "✅ 完成并已关机省算力"
        elif all_d:
            st = "✅ 完成（待停机/同步）"
        elif dep_f.is_file():
            st = "🚀 运行中"
        elif q in alloc:
            st = "📦 打包/部署中"
        else:
            st = "⏳ 抢卡中 (G4>H100>A100)"
        note = f"失败 {len(fail_ids)}: {','.join(fail_ids)}" if fail_ids else (
            "全部完成" if all_d else f"最新完成: `{done_ids[-1]}`" if done_ids else "等待首个作业完成"
        )
        lines.append(f"| `{q}` | `{gpu}` | {st} | {_badge(len(done_ids), len(jids))} | {note} |")
    lines.append("")
    return lines


def section_status() -> list[str]:
    a_done = sum(
        1 for ds in DATASETS_3
        if (COLAB_RUNS / f"cvpr_w120_b2gate_{ds}/eval_offline_final/eval.json").is_file()
        and (COLAB_RUNS / f"cvpr_w120_b2gate_{ds}/eval_online_w60_final/eval.json").is_file()
    )
    b1_f_done = sum(1 for ds in DATASETS_5 if (COLAB_RUNS / f"main_imuhoi_{ds}/eval_frozen/eval.json").is_file())
    b1_j_done = sum(1 for ds in DATASETS_5 if (COLAB_RUNS / f"main_imuhoi_{ds}/eval_joint/eval.json").is_file())
    b2_done = sum(1 for ds in ("imhd", "behave", "hodome") if (COLAB_RUNS / f"swap_ourvc_imuhoiot_{ds}/eval/eval.json").is_file())
    b3_done = int((COLAB_RUNS / "tab6_iso_imuhoi_omomo/eval_frozen_all/eval.json").is_file()) + int(
        (COLAB_RUNS / "tab6_xsub_imuhoi_behave/eval_frozen/eval.json").is_file()
    )

    lines = [
        "# Plan 1（CVPR Bridge W=120 B2-Gate + 主文 IMU-HOI 修复与全 `final.pt` 统一）实时汇总报告",
        "",
        f"> **最后更新时间**：`{now_str()}`  ",
        "> **执行方式**：100% Google Colab 多机强卡并行（本机零训练），每 6 分钟自动回拉权重与评测并实时刷新本报告。  ",
        "> **核心协议**：",
        "> - **模块 A (`cvpr_bridge`)**：CVPR 原版划分 + Gaussian $\\sigma=0.1$ 噪声（评测干净），`W=120`（`batch=400, K=2`，等 48,000 帧/步、`6900/2300` 步），原生 **Route B2-Gate (135D, $\\tau=5$s)**，零早停 `final.pt`，Offline + Online (`W=60` & `W=120`) 双评测。",
        "> - **模块 B1/B2/B3 (`IMU-HOI`)**：TPAMI Noitom 物理噪声，`W=60`，完整恢复 CVPR 原版损失权重（`obj_vel=10, hand_vel=10, obj_trans=1.0, obj_vel_cons=1.0, gate_weak=0.0`），修复 OT 训练手腕锚点 Bug（[train_object_trans.py](file:///d:/a_WORK/Projects/PhD/tasks/IMUHOI/train/rnn/train_object_trans.py#L782)），零早停全流程 `final.pt`。",
        "> **占位符约定**：`-` 表示正在训练/等待回传；`N/A` 表示定义上不适用。",
        "",
        "## 实时总进度",
        "",
        "| 模块 | 实验内容 | 完成进度 |",
        "|---|---|---|",
        f"| **A** | `cvpr_bridge` W=120 + Route B2-Gate 135D（OMOMO / IMHD² / BEHAVE） | {_badge(a_done, 3)} |",
        f"| **B1** | 主实验 5 集 `IMU-HOI (frozen HP)` / `IMU-HOI`（Table 1 & 4） | Frozen: {_badge(b1_f_done, 5)} / Joint: {_badge(b1_j_done, 5)} |",
        f"| **B2** | 模块互换 3 集 `Our VC + IMU-HOI OT`（Table 4） | {_badge(b2_done, 3)} |",
        f"| **B3** | 泛化表 2 划分 `IMU-HOI (frozen HP)`（Table 6: `omomo_iso` + `behave_xsub`） | {_badge(b3_done, 2)} |",
        "",
    ]
    lines.extend(read_vm_status())
    return lines


def section_module_a() -> list[str]:
    cvpr_off, cvpr_onl = load_audited_cvpr_baselines()
    lines = [
        "## 一、模块 A：CVPR 原作 Setting 下 `IMU-HOI++` 升级（`W=120` + `Route B2-Gate 135D` + `final.pt`）",
        "",
        "### 1A. Offline 整段推理主对比（对齐 CVPR Table 2）",
        "指标：`Obj (cm)` / `HOI_ego (cm)` / `HOI_palm (cm)` / `MPJPE (cm)` / `Root (cm)`（越小越好）。",
        "",
        "| Dataset | Method | Obj | HOI (EgoIMU) | HOI (Palm) | MPJPE | Root | Δ Obj vs CVPR IMU-HOI |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    pub_list, prev_list, cur_list = [], [], []
    for ds in DATASETS_3:
        pub = cvpr_off[ds]
        prev = read_eval(PREV_CVPR_DIR / ds / "eval_offline_final.json", ds)
        cur = read_eval(COLAB_RUNS / f"cvpr_w120_b2gate_{ds}/eval_offline_final/eval.json", ds)
        pub_list.append(pub)
        if prev:
            prev_list.append(prev)
        if cur:
            cur_list.append(cur)
        lines.append(
            f"| {DS_LABEL[ds]} | CVPR Published `IMU-HOI` (W=120, Offline) | {fmt(pub['obj'])} | {fmt(pub['hoi_ego'])} | {fmt(pub['hoi_palm'])} | {fmt(pub['mpjpe'])} | {fmt(pub['root'])} | — |"
        )
        if prev:
            lines.append(
                f"| {DS_LABEL[ds]} | 旧 `cvpr_bridge_se2` (W=60, SE2, final) | {fmt(prev['obj'])} | {fmt(prev['hoi_ego'])} | {fmt(prev['hoi_palm'])} | {fmt(prev['mpjpe'])} | {fmt(prev['root'])} | {fmt_delta(pub['obj'], prev['obj'])} |"
            )
        if cur:
            lines.append(
                f"| {DS_LABEL[ds]} | **新 `IMU-HOI++` (W=120, B2-Gate 135D, final)** | **{fmt(cur['obj'])}** | **{fmt(cur['hoi_ego'])}** | **{fmt(cur['hoi_palm'])}** | {fmt(cur['mpjpe'])} | {fmt(cur['root'])} | **{fmt_delta(pub['obj'], cur['obj'])}** |"
            )
        else:
            lines.append(
                f"| {DS_LABEL[ds]} | **新 `IMU-HOI++` (W=120, B2-Gate 135D, final)** | - | - | - | - | - | - |"
            )

    def _avg(lst, key):
        vals = [x[key] for x in lst if x and x.get(key) is not None and np.isfinite(x[key])]
        return float(np.mean(vals)) if len(vals) == 3 else None

    pub_obj_m = _avg(pub_list, "obj")
    lines.append(
        f"| **3-DS Mean** | CVPR Published `IMU-HOI` (W=120, Offline) | {fmt(pub_obj_m)} | {fmt(_avg(pub_list, 'hoi_ego'))} | {fmt(_avg(pub_list, 'hoi_palm'))} | {fmt(_avg(pub_list, 'mpjpe'))} | {fmt(_avg(pub_list, 'root'))} | — |"
    )
    if len(prev_list) == 3:
        prev_obj_m = _avg(prev_list, "obj")
        lines.append(
            f"| **3-DS Mean** | 旧 `cvpr_bridge_se2` (W=60, SE2, final) | {fmt(prev_obj_m)} | {fmt(_avg(prev_list, 'hoi_ego'))} | {fmt(_avg(prev_list, 'hoi_palm'))} | {fmt(_avg(prev_list, 'mpjpe'))} | {fmt(_avg(prev_list, 'root'))} | {fmt_delta(pub_obj_m, prev_obj_m)} |"
        )
    if len(cur_list) == 3:
        cur_obj_m = _avg(cur_list, "obj")
        lines.append(
            f"| **3-DS Mean** | **新 `IMU-HOI++` (W=120, B2-Gate 135D, final)** | **{fmt(cur_obj_m)}** | **{fmt(_avg(cur_list, 'hoi_ego'))}** | **{fmt(_avg(cur_list, 'hoi_palm'))}** | {fmt(_avg(cur_list, 'mpjpe'))} | {fmt(_avg(cur_list, 'root'))} | **{fmt_delta(pub_obj_m, cur_obj_m)}** |"
        )
    lines.append("")

    lines.extend([
        "### 1B. Online 滑动窗评测补充（`W=60, D=10` 与 `W=120, D=10`）",
        "",
        "| Dataset | Method / Eval Window | Obj (cm) | HOI (EgoIMU) | HOI (Palm) | MPJPE (cm) | Root (cm) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    onl_cvpr_list, onl_w60_list, onl_w120_list = [], [], []
    for ds in DATASETS_3:
        cb = cvpr_onl[ds]
        onl_cvpr_list.append(cb)
        lines.append(
            f"| {DS_LABEL[ds]} | CVPR `IMU-HOI` (Online W=60, D=10) | {fmt(cb['obj'])} | {fmt(cb['hoi_ego'])} | {fmt(cb['hoi_palm'])} | {fmt(cb['mpjpe'])} | {fmt(cb['root'])} |"
        )
        for label, tag, bucket in (
            ("新 `IMU-HOI++` Online W=60, D=10", "eval_online_w60_final", onl_w60_list),
            ("新 `IMU-HOI++` Online W=120, D=10", "eval_online_w120_final", onl_w120_list),
        ):
            m = read_eval(COLAB_RUNS / f"cvpr_w120_b2gate_{ds}/{tag}/eval.json", ds)
            if m:
                bucket.append(m)
                lines.append(
                    f"| {DS_LABEL[ds]} | {label} | {fmt(m['obj'])} | {fmt(m['hoi_ego'])} | {fmt(m['hoi_palm'])} | {fmt(m['mpjpe'])} | {fmt(m['root'])} |"
                )
            else:
                lines.append(f"| {DS_LABEL[ds]} | {label} | - | - | - | - | - |")
    lines.append(
        f"| **3-DS Mean** | CVPR `IMU-HOI` (Online W=60, D=10) | {fmt(_avg(onl_cvpr_list, 'obj'))} | {fmt(_avg(onl_cvpr_list, 'hoi_ego'))} | {fmt(_avg(onl_cvpr_list, 'hoi_palm'))} | {fmt(_avg(onl_cvpr_list, 'mpjpe'))} | {fmt(_avg(onl_cvpr_list, 'root'))} |"
    )
    if len(onl_w60_list) == 3:
        lines.append(
            f"| **3-DS Mean** | 新 `IMU-HOI++` Online W=60, D=10 | **{fmt(_avg(onl_w60_list, 'obj'))}** | **{fmt(_avg(onl_w60_list, 'hoi_ego'))}** | **{fmt(_avg(onl_w60_list, 'hoi_palm'))}** | {fmt(_avg(onl_w60_list, 'mpjpe'))} | {fmt(_avg(onl_w60_list, 'root'))} |"
        )
    if len(onl_w120_list) == 3:
        lines.append(
            f"| **3-DS Mean** | 新 `IMU-HOI++` Online W=120, D=10 | **{fmt(_avg(onl_w120_list, 'obj'))}** | **{fmt(_avg(onl_w120_list, 'hoi_ego'))}** | **{fmt(_avg(onl_w120_list, 'hoi_palm'))}** | {fmt(_avg(onl_w120_list, 'mpjpe'))} | {fmt(_avg(onl_w120_list, 'root'))} |"
        )
    lines.append("")
    return lines


def section_module_b1_b2() -> list[str]:
    lines = [
        "## 二、模块 B1 & B2：主文物理噪声下 `IMU-HOI` 修复重训（Table 1 & Table 4）",
        "",
        "指标格式：`Obj (cm) / HOI (cm) / Root (cm)`（越小越好）。新方案统一采用：`W=60`、`obj_vel=10, hand_vel=10, obj_trans=1, obj_vel_cons=1`、手腕输入、无早停 `final.pt`。",
        "",
        "| Method | OMOMO | IMHD² (S2R) | BEHAVE | HODome | PAHOI | Mean (Obj / HOI) |",
        "|---|---|---|---|---|---|---|",
    ]

    rows = [
        ("旧 `IMU-HOI (frozen HP)` [P3 best, 掌心Bug, vel=1]", lambda ds: PREV_TPAMI_LOCAL / f"frozen_hp/imuhoi_best/{ds}/eval.json", True),
        ("**新 `IMU-HOI (frozen HP)` [P1 final, 手腕, 原版权重]**", lambda ds: COLAB_RUNS / f"main_imuhoi_{ds}/eval_frozen/eval.json", True),
        ("**新 `IMU-HOI` (HP+OT Joint) [P1 final, 手腕, 原版权重]**", lambda ds: COLAB_RUNS / f"main_imuhoi_{ds}/eval_joint/eval.json", True),
        ("旧 `Our VC + IMU-HOI OT` [P3 best, 掌心Bug] (Tab 4)", lambda ds: PREV_TPAMI_LOCAL / f"frozen_hp/ourvc_imuhoiot_best/{ds}/eval.json", False),
        ("**新 `Our VC + IMU-HOI OT` [P1 final, 手腕, 原版权重] (Tab 4)**", lambda ds: COLAB_RUNS / f"swap_ourvc_imuhoiot_{ds}/eval/eval.json", False),
        ("`IMU-HOI++` 主方法 (Route B2-Gate 135D, 参考)", lambda ds: PREV_TPAMI_LOCAL / f"b2gate_full/{ds}/eval.json", True),
    ]

    for label, fn, all5 in rows:
        cells = []
        objs, hois = [], []
        for ds in DATASETS_5:
            if not all5 and ds in ("omomo", "pahoi"):
                cells.append("N/A")
                continue
            m = read_eval(fn(ds), ds)
            if m is None:
                cells.append("-")
            else:
                cells.append(f"{fmt(m['obj'])} / {fmt(m['hoi'])} / {fmt(m['root'])}")
                if m["obj"] is not None:
                    objs.append(m["obj"])
                if m["hoi"] is not None:
                    hois.append(m["hoi"])
        target_n = 5 if all5 else 3
        suffix = "" if all5 else " (3-DS)"
        mean_str = f"{np.mean(objs):.2f} / {np.mean(hois):.2f}{suffix}" if len(objs) == target_n else "-"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {mean_str} |")
    lines.append("")
    return lines


def section_module_b3() -> list[str]:
    lines = [
        "## 三、模块 B3：Table 6 跨被试 / 跨物体泛化实验 `IMU-HOI (frozen HP)` 同步修复",
        "",
        "| 分层 / 划分 | Method | Obj (cm) | HOI (cm) | MPJPE (cm) | Root (cm) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    iso_strata = [
        ("OMOMO Unseen-S (467)", "unseen_sub"),
        ("OMOMO Unseen-O (941)", "unseen_obj"),
        ("OMOMO Unseen-B (135)", "unseen_both"),
        ("OMOMO All Isolated (1543)", "all"),
    ]
    for title, st in iso_strata:
        old_m = read_eval(PREV_TPAMI_COLAB / f"omomo_iso_imuhoi_frozen/eval_{st}/eval.json", "omomo")
        new_m = read_eval(COLAB_RUNS / f"tab6_iso_imuhoi_omomo/eval_frozen_{st}/eval.json", "omomo")
        ours_m = read_eval(PREV_TPAMI_COLAB / f"omomo_iso_imuhoipp_se2/b2gate_eval_{st}/eval.json", "omomo")
        if old_m:
            lines.append(f"| {title} | 旧 `IMU-HOI (frozen HP)` (vel=1, 掌心Bug) | {fmt(old_m['obj'])} | {fmt(old_m['hoi'])} | {fmt(old_m['mpjpe'])} | {fmt(old_m['root'])} |")
        if new_m:
            lines.append(f"| {title} | **新 `IMU-HOI (frozen HP)` (手腕, 原版权重)** | **{fmt(new_m['obj'])}** | **{fmt(new_m['hoi'])}** | {fmt(new_m['mpjpe'])} | {fmt(new_m['root'])} |")
        else:
            lines.append(f"| {title} | **新 `IMU-HOI (frozen HP)` (手腕, 原版权重)** | - | - | - | - |")
        if ours_m:
            lines.append(f"| {title} | `IMU-HOI++` (B2-Gate 135D, 参考) | {fmt(ours_m['obj'])} | {fmt(ours_m['hoi'])} | {fmt(ours_m['mpjpe'])} | {fmt(ours_m['root'])} |")

    old_b = read_eval(PREV_TPAMI_COLAB / "behave_xsub_imuhoi_frozen/eval/eval.json", "behave")
    new_b = read_eval(COLAB_RUNS / "tab6_xsub_imuhoi_behave/eval_frozen/eval.json", "behave")
    ours_b = read_eval(PREV_TPAMI_COLAB / "behave_xsub_imuhoipp_se2/b2gate_eval/eval.json", "behave")
    if old_b:
        lines.append(f"| BEHAVE Unseen-S (56) | 旧 `IMU-HOI (frozen HP)` (vel=1, 掌心Bug) | {fmt(old_b['obj'])} | {fmt(old_b['hoi'])} | {fmt(old_b['mpjpe'])} | {fmt(old_b['root'])} |")
    if new_b:
        lines.append(f"| BEHAVE Unseen-S (56) | **新 `IMU-HOI (frozen HP)` (手腕, 原版权重)** | **{fmt(new_b['obj'])}** | **{fmt(new_b['hoi'])}** | {fmt(new_b['mpjpe'])} | {fmt(new_b['root'])} |")
    else:
        lines.append("| BEHAVE Unseen-S (56) | **新 `IMU-HOI (frozen HP)` (手腕, 原版权重)** | - | - | - | - |")
    if ours_b:
        lines.append(f"| BEHAVE Unseen-S (56) | `IMU-HOI++` (B2-Gate 135D, 参考) | {fmt(ours_b['obj'])} | {fmt(ours_b['hoi'])} | {fmt(ours_b['mpjpe'])} | {fmt(ours_b['root'])} |")
    lines.append("")
    return lines


def build() -> Path:
    BASE.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.extend(section_status())
    lines.extend(section_module_a())
    lines.extend(section_module_b1_b2())
    lines.extend(section_module_b3())
    tmp = OUT_MD.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, OUT_MD)
    return OUT_MD


if __name__ == "__main__":
    p = build()
    print(f"[{now_str()}] Wrote {p}")
