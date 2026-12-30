#!/usr/bin/env python3
"""Aggregate EgoIMU CVPR baseline + latest IMU-HOI++ (SE(2) refine) results
across OMOMO, IMHD2, and BEHAVE under Offline & Online modes and BOTH HOI metrics.
"""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path

IMUHOI_ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = IMUHOI_ROOT / "outputs/IMUHOI++/cvpr_bridge_se2_20261213"
SUMMARY_DIR = OUT_ROOT / "summary"

DATASETS = ("omomo", "imhd", "behave")
DATASET_LABELS = {"omomo": "OMOMO", "imhd": "IMHD2", "behave": "BEHAVE"}
CVPR_TABLE2 = {
    "omomo": {"obj": 11.31, "hoi_old": 17.44, "mpjpe": 2.35, "root": 11.07, "jitter": 2.77},
    "imhd": {"obj": 43.97, "hoi_old": 43.39, "mpjpe": 3.69, "root": 18.37, "jitter": 10.38},
    "behave": {"obj": 20.90, "hoi_old": 25.74, "mpjpe": 2.77, "root": 11.14, "jitter": 8.19},
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "--"
    return f"{float(v):.2f}"


def fmt4(v) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "--"
    return f"{float(v):.4f}"


def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    ego_summary = read_json(OUT_ROOT / "egoimu_baseline/summary.json")

    rows = []
    for ds in DATASETS:
        for mode in ("offline", "online"):
            e = ego_summary[ds][mode]
            er = e["results"]
            rows.append(
                {
                    "dataset": DATASET_LABELS[ds],
                    "ds_key": ds,
                    "method": "IMU-HOI (CVPR)",
                    "checkpoint": "best",
                    "mode": mode,
                    "n_seqs": e["sequence_count"],
                    "obj_cm": er["obj_trans_err_fusion"],
                    "hoi_old_cm": er["hoi_err_fusion_egoimu"],
                    "hoi_new_cm": er["hoi_err_fusion_contact_palm"],
                    "mpjpe_cm": er["mpjpe"],
                    "root_cm": er["root_trans_err"],
                    "mpjre_deg": er["mpjre_angle"],
                    "jitter": er["jitter"],
                    "obj_jitter": er["obj_jitter"],
                    "source": str(OUT_ROOT / f"egoimu_baseline/{ds}_{mode}.json"),
                }
            )
            for tag, label in (("final", "IMU-HOI++ (Latest SE2, final)"), ("best", "IMU-HOI++ (Latest SE2, best ref)")):
                p = OUT_ROOT / f"evals/{ds}/eval_{mode}_{tag}.json"
                if not p.exists():
                    continue
                d = read_json(p)
                cov = read_json(p.with_suffix(".coverage.json"))
                assert cov["status"] == "passed"
                mr = d["results"][ds]
                rows.append(
                    {
                        "dataset": DATASET_LABELS[ds],
                        "ds_key": ds,
                        "method": label,
                        "checkpoint": tag,
                        "mode": mode,
                        "n_seqs": cov["successful_unique_sequences"],
                        "obj_cm": mr["obj_trans_err_fusion"],
                        "hoi_old_cm": mr["hoi_err_fusion_egoimu"],
                        "hoi_new_cm": mr["hoi_err_fusion_contact_palm"],
                        "mpjpe_cm": mr["mpjpe"],
                        "root_cm": mr["root_trans_err"],
                        "mpjre_deg": mr["mpjre_angle"],
                        "jitter": mr["jitter"],
                        "obj_jitter": mr["obj_jitter"],
                        "source": str(p),
                    }
                )

    # Compute 3-dataset macro means per (method, mode)
    macro_rows = []
    seen_groups = []
    for r in rows:
        g = (r["method"], r["checkpoint"], r["mode"])
        if g not in seen_groups:
            seen_groups.append(g)
    for method, ckpt, mode in seen_groups:
        sub = [r for r in rows if (r["method"], r["checkpoint"], r["mode"]) == (method, ckpt, mode)]
        if len(sub) == 3:
            macro = {
                "dataset": "3-Dataset Mean",
                "ds_key": "mean3",
                "method": method,
                "checkpoint": ckpt,
                "mode": mode,
                "n_seqs": sum(r["n_seqs"] for r in sub),
            }
            for k in ("obj_cm", "hoi_old_cm", "hoi_new_cm", "mpjpe_cm", "root_cm", "mpjre_deg", "jitter", "obj_jitter"):
                vals = [r[k] for r in sub if r[k] is not None and math.isfinite(r[k])]
                macro[k] = sum(vals) / len(vals) if vals else None
            macro["source"] = "macro_mean(OMOMO,IMHD2,BEHAVE)"
            macro_rows.append(macro)

    all_rows = rows + macro_rows
    (SUMMARY_DIR / "report.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "cvpr_table2": CVPR_TABLE2,
                "rows": rows,
                "macro_means": macro_rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with (SUMMARY_DIR / "report.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    lines = [
        "# CVPR 划分与噪声下：原版 IMU-HOI vs 最新 IMU-HOI++（含 SE(2) Human Refine）三数据集对照",
        "",
        f"生成时间：{datetime.now().isoformat(timespec='seconds')}",
        "",
        "## 1. CVPR Table 2 复现核验（原版 EgoIMU Offline，保留两位小数逐项一致）",
        "",
        "| 数据集 | 评测序列数 | 论文 Obj | 实测 Obj | 论文 HOI(旧) | 实测 HOI(旧) | 论文 MPJPE | 实测 MPJPE | 论文 Root | 实测 Root | 论文 Jitter | 实测 Jitter |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        p = CVPR_TABLE2[ds]
        e = ego_summary[ds]["offline"]["results"]
        n = ego_summary[ds]["offline"]["sequence_count"]
        lines.append(
            f"| {DATASET_LABELS[ds]} | {n} | {p['obj']:.2f} | {e['obj_trans_err_fusion']:.4f} | "
            f"{p['hoi_old']:.2f} | {e['hoi_err_fusion_egoimu']:.4f} | "
            f"{p['mpjpe']:.2f} | {e['mpjpe']:.4f} | "
            f"{p['root']:.2f} | {e['root_trans_err']:.4f} | "
            f"{p['jitter']:.2f} | {e['jitter']:.4f} |"
        )

    for mode, title in (("offline", "2. Offline 整段推理主对照（对齐 CVPR Table 2）"), ("online", "3. Online 因果推理对照（W=60, D=10，对齐当前 TPAMI 协议）")):
        lines += [
            "",
            f"## {title}",
            "",
            "- **HOI (旧/CVPR)**：GT 接触帧用手腕（20/21），无接触帧用根节点（0），逐序列均值后再宏平均。",
            "- **HOI (新/IMUHOI++)**：仅在 GT 接触帧用掌心（middle1 MCP，SMPL-H 25/40 或 SMPL-24 22/23），不含非接触帧。",
            "- **主结果**：`IMU-HOI++ (Latest SE2, final)` 采用固定轮数不早停且全阶段 `final.pt` 串联（零测试集泄漏）；`best ref` 为窗口验证参考行。",
            "",
            "| 数据集 | 方法 | 序列数 | Obj (cm) | HOI 旧 (cm) | HOI 新 (cm) | MPJPE (cm) | Root (cm) | Ang (deg) | Hum Jit | Obj Jit |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in [x for x in all_rows if x["mode"] == mode]:
            lines.append(
                f"| {r['dataset']} | {r['method']} | {r['n_seqs']} | "
                f"{fmt(r['obj_cm'])} | {fmt(r['hoi_old_cm'])} | {fmt(r['hoi_new_cm'])} | "
                f"{fmt(r['mpjpe_cm'])} | {fmt(r['root_cm'])} | {fmt(r['mpjre_deg'])} | "
                f"{fmt(r['jitter'])} | {fmt(r['obj_jitter'])} |"
            )

    lines += [
        "",
        "## 4. 协议与数据边界说明",
        "- **划分与裁段**：OMOMO 4705 train / 1177 test；BEHAVE 1551 train / 387 test（评测 340 条 `obj_contact>=10` 片段）；IMHD2 345 train / 114 test（全部 114 条满足 `obj_contact>=10`）。所有序列成员与裁段边界均严格对齐 `../EgoIMU/process/`。",
        "- **噪声分布**：`simulate_imu_noise=False`；训练与窗口验证对 6 人体 IMU + 1 物体 IMU 全 9 维加独立高斯噪声 σ=0.1；完整测试不加噪（clean）；IMHD2 使用 100% 合成 `human_imu` 与合成 `obj_imu`（无真实物体 IMU），严格匹配 CVPR Table 2。",
        "- **最新 IMU-HOI++ 配置**：W=60, `obj_vel/hand_vel=1.0`, VC-v5ar, OT `v2c_lg_static_biclose` (`ablation_code=210`), 最新重力对齐 SE(2) 等变 human refine (`refine_coord_frame=se2`, `frame_code=2`), BF16, `human_pose_smoothing_half_width=7`, `online_obj_vel_init_diff_frames=3`, scheduled sampling, `vc_grouped_lr`, step-space schedule scaling。",
        "- **保留的预处理差异**：IMU-HOI++ 保留当前 canonical neutral/zero-betas 骨架、24 关节掌心锚点、运动-接触因子分解标签与 IMHD2 重力对齐旋转；原版 IMU-HOI 保留 CVPR 原生 SMPL-H male 预处理、旧接触标签与原版评估器。",
    ]
    (SUMMARY_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summary written to {SUMMARY_DIR / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
