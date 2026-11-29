#!/usr/bin/env python3
"""B4 step 2b: paired contrasts between interaction strata and between pipelines.

Uses the sums, the aggregation and the sequence-bootstrap resamples of stratified_errors.py, so every CI here is
consistent with results/strata_errors.csv:
  within   stratum A - stratum B of one pipeline, in cm (single - both, push_drag - lift_carry, ...)
  between  relative reduction of pipeline a vs pipeline b on one stratum: 100 * (1 - a / b), in %
  gap      reduction on stratum A - reduction on stratum B, in percentage points (where an advantage is larger)
Pipelines that share a VC isolate the OT: IMUHOI++ vs Our VC + IMUHOI OT (our VC) and IMUHOI VC + Our OT vs IMUHOI
(IMUHOI VC). The rows with the IMUHOI OT also carry the HP that was fine-tuned jointly with it.

Outputs (default experiments/13_interaction_mode_strata/):
    results/strata_contrasts.csv   every contrast with its 95 % CI
    strata_contrasts.md            the same as tables

    OMP_NUM_THREADS=4 python scripts/b4_modes/strata_contrasts.py [--datasets ...]
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stratified_errors import (DATASETS, DS_NAME, EXP, KEYS, LABEL, MIN_FRAMES, MIN_SEQ, PENDING,  # noqa: E402
                               ROW_NAME, ROWS, aggregate, bootstrap_weights, per_sequence_sums)

WITHIN = [("single", "both"), ("left", "right"), ("push_drag", "lift_carry"), ("tilted_drag", "lift_carry"),
          ("tilted_drag", "push_drag"), ("swing", "lift_carry"), ("lift_carry/carry", "lift_carry/lift_inplace")]
WITHIN_ROWS = ("full", "imuhoi")  # pipelines shown in the markdown (the CSV has all)
BETWEEN = [("full", "imuhoi", "IMUHOI++ 对 IMUHOI"),
           ("full", "ourvc_imuhoiot", "只换 OT（VC 都是我们的）：IMUHOI++ 对 Our VC + IMUHOI OT"),
           ("imuhoivc", "imuhoi", "只换 OT（VC 都是 IMUHOI 的）：IMUHOI VC + Our OT 对 IMUHOI"),
           ("full", "imuhoivc", "只换 VC（OT 都是我们的）：IMUHOI++ 对 IMUHOI VC + Our OT"),
           ("ourvc_imuhoiot", "imuhoi", "只换 VC（OT 都是 IMUHOI 的）：Our VC + IMUHOI OT 对 IMUHOI")]
BETWEEN_STRATA = ("all", "left", "right", "single", "both", "lift_carry", "swing", "push_drag", "tilted_drag",
                  "touch", "sit_ride")
GAPS = [("single", "both"), ("push_drag", "lift_carry"), ("tilted_drag", "lift_carry"), ("swing", "lift_carry"),
        ("tilted_drag", "push_drag")]
METRICS = ("obj", "hoi")
SHORT = {"all": "全部帧", "left": "仅左手", "right": "仅右手", "single": "单手", "both": "双手",
         "lift_carry": "搬起/携带", "lift_carry/carry": "携带", "lift_carry/lift_inplace": "原地搬起",
         "swing": "挥动", "push_drag": "推/拖（竖直）", "tilted_drag": "斜拖", "touch": "触碰", "sit_ride": "坐着带动"}


def ci(x: np.ndarray) -> tuple[float, float]:
    """Percentile 95 % CI over the resamples; NaN when the contrast is undefined in > 5 % of them."""
    y = x[np.isfinite(x)]
    if y.size < 0.95 * x.size:
        return float("nan"), float("nan")
    lo, hi = np.percentile(y, [2.5, 97.5])
    return float(lo), float(hi)


def analyse_dataset(ds: str, rows, n_boot: int, seed: int, mode: str, min_frames: int) -> list[dict]:
    data = per_sequence_sums(ds, rows)
    F = data["frames"]
    W = bootstrap_weights(F.shape[0], n_boot, seed)
    ones = np.ones((1, F.shape[0]))
    idx = {k: i for i, k in enumerate(KEYS)}
    est, boot = {}, {}
    for row in rows:
        d = data["rows"][row]
        for metric, (num, den, cnt) in {"obj": (d["OS"], F, F), "hoi": (d["HS"], d["HC"], d["HF"])}.items():
            est[row, metric] = aggregate(ones, num, den, cnt, mode, min_frames)[0]
            boot[row, metric] = aggregate(W, num, den, cnt, mode, min_frames)
    # Stratum sizes; HOI observations depend on GT contact only, so any pipeline gives them.
    d0 = data["rows"][rows[0]]
    small = {}
    for metric, (n, c) in {"obj": (F, F), "hoi": (d0["HC"], d0["HF"])}.items():
        inside = (c >= max(min_frames, 1)) & (n > 0)
        n_obs, n_seq = (n * inside).sum(axis=0), inside.sum(axis=0)
        small[metric] = (n_seq < MIN_SEQ) | (n_obs < MIN_FRAMES)

    out = []

    def add(kind, metric, unit, pipeline, versus, a, b, value, samples, is_small, diff_cm=float("nan")):
        if not np.isfinite(value):
            return
        lo, hi = ci(samples)
        out.append(dict(dataset=ds, kind=kind, metric=metric, unit=unit, pipeline=pipeline, versus=versus,
                        stratum=a, stratum_b=b, est=float(value), lo=lo, hi=hi,
                        sig=bool(np.isfinite(lo) and (lo > 0 or hi < 0)), small=bool(is_small),
                        diff_cm=float(diff_cm), aggregation=mode))

    with np.errstate(invalid="ignore", divide="ignore"):
        for row in rows:
            for a, b in WITHIN:
                for m in METRICS:
                    ia, ib = idx[a], idx[b]
                    add("within", m, "cm", row, "", a, b, est[row, m][ia] - est[row, m][ib],
                        boot[row, m][:, ia] - boot[row, m][:, ib], small[m][ia] or small[m][ib])
        for ra, rb, _ in BETWEEN:
            if ra not in rows or rb not in rows:
                continue
            for m in METRICS:
                red = 100.0 * (1.0 - est[ra, m] / est[rb, m])
                red_b = 100.0 * (1.0 - boot[ra, m] / boot[rb, m])
                for s in BETWEEN_STRATA:
                    i = idx[s]
                    add("between", m, "%", ra, rb, s, "", red[i], red_b[:, i], small[m][i],
                        diff_cm=est[ra, m][i] - est[rb, m][i])
                for a, b in GAPS:
                    ia, ib = idx[a], idx[b]
                    add("gap", m, "pp", ra, rb, a, b, red[ia] - red[ib], red_b[:, ia] - red_b[:, ib],
                        small[m][ia] or small[m][ib])
    return out


# ----------------------------------------------------------------------------------------------- markdown
def fmt(x: float, unit: str) -> str:
    s = f"{x:+.2f}" if unit == "cm" else (f"{x:.0f}%" if unit == "%" else f"{x:+.0f}")
    return s.replace("-", "−")


def cell(r: dict | None) -> str:
    if r is None:
        return "—"
    u = r["unit"]
    txt = fmt(r["est"], u)
    if np.isfinite(r["lo"]):
        lo, hi = (fmt(r["lo"], "pp" if u == "%" else u), fmt(r["hi"], "pp" if u == "%" else u))
        txt += f" [{lo.lstrip('+')}, {hi.lstrip('+')}]" if u == "%" else f" [{lo}, {hi}]"
    if r["small"]:
        return f"*{txt}*"
    return txt + ("" if r["sig"] else "†")


def table(by, datasets, key_rows, key_fn, label_fn) -> list[str]:
    L = ["| 对比 | " + " | ".join(f"{DS_NAME[d]} Obj | {DS_NAME[d]} HOI" for d in datasets) + " |",
         "|---" * (2 * len(datasets) + 1) + "|"]
    for k in key_rows:
        cells = [cell(by.get(key_fn(ds, m, k))) for ds in datasets for m in METRICS]
        if all(c == "—" for c in cells):
            continue
        L.append(f"| {label_fn(k)} | " + " | ".join(cells) + " |")
    return L


def write_markdown(results: list[dict], datasets, rows, path: Path, n_boot: int, mode: str):
    by = {(r["dataset"], r["kind"], r["metric"], r["pipeline"], r["versus"], r["stratum"], r["stratum_b"]): r
          for r in results}
    agg = "该分层所有打分帧的平均" if mode == "pooled" else "先序列内平均、再跨序列平均"
    L = ["# B4 分层对比：分层之间、方法之间的配对差", "",
         "由 `scripts/b4_modes/strata_contrasts.py` 生成，数据集：" + "、".join(DS_NAME[d] for d in datasets) + "。",
         "",
         f"- 分层数值与 `strata_errors.md` 相同（{agg}）。方括号是按序列 bootstrap 的 95% 置信区间（{n_boot} 次，"
         "与 `strata_errors.md` 用同一组重采样，同一数据集的所有方法共用）。",
         "- † = 置信区间包含 0；*斜体* = 涉及小分层（少于 5 条序列或 500 帧 / 接触观测），不做 † 标注。",
         "- 只换 OT 的两组对比里，VC 相同；带 IMUHOI OT 的两行用的是与 IMUHOI OT 联合微调过的 HP，所以人体也略有不同。",
         "- PAHOI 的 IMUHOI 和 Our VC + IMUHOI OT 是论文协议的 seed 42，三分支 OT 在接触帧上门控塌缩到 IMU 分支"
         "（见 `experiments/14_pahoi_object_alignment_fix`）。",
         "", "## 1. 同一方法内，两个分层之差（cm，A − B）", ""]
    for row in [r for r in WITHIN_ROWS if r in rows]:
        L += [f"### {ROW_NAME[row]}", ""]
        L += table(by, datasets, WITHIN, lambda ds, m, k: (ds, "within", m, row, "", k[0], k[1]),
                   lambda k: f"{SHORT[k[0]]} − {SHORT[k[1]]}")
        L.append("")
    L += ["## 2. 方法之间：每个分层上的降幅（%，1 − a / b）", "",
          "正值 = 前一个方法误差更低。方括号是降幅的置信区间（百分点）。", ""]
    for ra, rb, title in BETWEEN:
        if ra not in rows or rb not in rows:
            continue
        L += [f"### {title}", ""]
        L += table(by, datasets, BETWEEN_STRATA, lambda ds, m, k: (ds, "between", m, ra, rb, k, ""),
                   lambda k: SHORT[k])
        L.append("")
    L += ["## 3. 降幅之差（百分点，分层 A 的降幅 − 分层 B 的降幅）", "",
          "正值 = 前一个方法的优势在分层 A 上更大。", ""]
    for ra, rb, title in BETWEEN:
        if ra not in rows or rb not in rows:
            continue
        L += [f"### {title}", ""]
        L += table(by, datasets, GAPS, lambda ds, m, k: (ds, "gap", m, ra, rb, k[0], k[1]),
                   lambda k: f"{SHORT[k[0]]} − {SHORT[k[1]]}")
        L.append("")
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=[d for d in DATASETS if d not in PENDING])
    ap.add_argument("--rows", nargs="+", default=list(ROWS))
    ap.add_argument("--aggregation", choices=["per_sequence", "pooled"], default="pooled")
    ap.add_argument("--min-frames", type=int, default=1)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--md", default="strata_contrasts.md")
    ap.add_argument("--csv", default="results/strata_contrasts.csv")
    ap.add_argument("--out", type=Path, default=EXP)
    args = ap.parse_args()
    datasets = [d for d in DATASETS if d in args.datasets]
    results = []
    for ds in datasets:
        t0 = time.time()
        results += analyse_dataset(ds, args.rows, args.boot, args.seed, args.aggregation, args.min_frames)
        print(f"[B4 contrasts] {ds}: {time.time() - t0:.0f} s", flush=True)
    csv_path = args.out / args.csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    write_markdown(results, datasets, args.rows, args.out / args.md, args.boot, args.aggregation)
    print(f"[B4 contrasts] wrote {csv_path} and {args.out / args.md}")


if __name__ == "__main__":
    main()
