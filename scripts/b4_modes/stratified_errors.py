#!/usr/bin/env python3
"""B4 step 2: Obj / HOI Err per interaction stratum for the main-table pipelines.

Strata are GT frame types, motion modes and motion submodes (see make_interaction_partition.py). By default
(``--aggregation pooled``, decided 2026-11-22) a stratum value is the mean over all of its scored frames:
  Obj  = |published object position - GT|
  HOI  = palm-relative object error on the stratum's GT hand-contact frames, one observation per contacting hand
         (the paper metric)
and its % change is taken against the pooled mean over all scored frames of the same run: 100 * (stratum / all - 1).
``--aggregation per_sequence`` aggregates like the paper's main table instead (mean within each sequence, then over
the sequences that contain the stratum); the stratum of all frames then reproduces eval.json and is the reference.
95 % CIs come from a sequence bootstrap that resamples sequences jointly for the stratum and the reference; every
pipeline of a dataset uses the same resamples (``bootstrap_weights``).

The markdown tables show the hand-interaction strata only (``--tables contact``, decided 2026-11-22): static frames,
no-hand moving frames and the no-hand motion sources stay in the CSV but not in the tables.

Outputs (default experiments/13_interaction_mode_strata/):
    results/strata_errors.csv   every stratum with its CI
    strata_errors.md            stratum sizes, then one table per pipeline (rows = strata, columns = datasets)

    OMP_NUM_THREADS=4 python scripts/b4_modes/stratified_errors.py [--datasets ...] [--rows ...] [--tables all]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from partition_io import FRAME_NPZ, ROOT, join  # noqa: E402

EXP = ROOT / "experiments/13_interaction_mode_strata"
DATASETS = ("omomo", "imhd", "behave", "hodome", "pahoi")  # paper order
DS_NAME = {"omomo": "OMOMO", "imhd": "IMHD", "behave": "BEHAVE", "hodome": "HODOME", "pahoi": "PAHOI"}
# PAHOI was re-preprocessed (object alignment fix) and its models retrained on 2026-11-20/21; its partition and the
# frame errors of the HP-fix runs were regenerated from the fixed corpus on 2026-11-21, so nothing is pending.
PENDING: set[str] = set()
ROWS = ("full", "imuhoi", "imuhoivc", "ourvc_imuhoiot")
ROW_NAME = {"full": "IMUHOI++", "imuhoi": "IMUHOI", "imuhoivc": "IMUHOI VC + Our OT",
            "ourvc_imuhoiot": "Our VC + IMUHOI OT"}
MIN_SEQ, MIN_FRAMES = 5, 500  # smaller strata are flagged (italic) in the tables

# (key, group, display label, selector). selector: None = every scored frame,
# (field, names) = frames whose code is one of names, ("submode", mode, submode) = one submode of a mode.
STRATA = [
    ("all", "reference", "全部帧", None),
    ("static_pre", "ftype", "静止，未被移动过 `static_pre`", ("ftype", ("static_pre",))),
    ("static_post", "ftype", "静止，已被移动过 `static_post`", ("ftype", ("static_post",))),
    ("nohand_move", "ftype", "无手移动 `nohand_move`", ("ftype", ("nohand_move",))),
    ("left", "ftype", "仅左手 `left`", ("ftype", ("left",))),
    ("right", "ftype", "仅右手 `right`", ("ftype", ("right",))),
    ("single", "ftype", "单手合计（左 + 右）", ("ftype", ("left", "right"))),
    ("both", "ftype", "双手 `both`", ("ftype", ("both",))),
    ("m_static", "mode", "静止（两类合计）`static`", ("mode", ("static",))),
    ("lift_carry", "mode", "搬起/携带 `lift_carry`", ("mode", ("lift_carry",))),
    ("lift_carry/carry", "submode", "　└ 携带 `carry`", ("submode", "lift_carry", "carry")),
    ("lift_carry/lift_inplace", "submode", "　└ 原地搬起 `lift_inplace`", ("submode", "lift_carry", "lift_inplace")),
    ("swing", "mode", "挥动 `swing`", ("mode", ("swing",))),
    ("push_drag", "mode", "推/拖（竖直）`push_drag`", ("mode", ("push_drag",))),
    ("push_drag/push", "submode", "　└ 推 `push`", ("submode", "push_drag", "push")),
    ("push_drag/pull", "submode", "　└ 拉 `pull`", ("submode", "push_drag", "pull")),
    ("push_drag/lateral", "submode", "　└ 侧向 `lateral`", ("submode", "push_drag", "lateral")),
    ("tilted_drag", "mode", "斜拖 `tilted_drag`", ("mode", ("tilted_drag",))),
    ("tilted_drag/push", "submode", "　└ 推 `push`", ("submode", "tilted_drag", "push")),
    ("tilted_drag/pull", "submode", "　└ 拉 `pull`", ("submode", "tilted_drag", "pull")),
    ("tilted_drag/lateral", "submode", "　└ 侧向 `lateral`", ("submode", "tilted_drag", "lateral")),
    ("pivot", "mode", "原地翻转 `pivot`", ("mode", ("pivot",))),
    ("rotate", "mode", "原地转动 `rotate`", ("mode", ("rotate",))),
    ("roll_ball", "mode", "滚球 `roll_ball`", ("mode", ("roll_ball",))),
    ("touch", "mode", "触碰 `touch`", ("mode", ("touch",))),
    ("sit_ride", "mode", "坐着带动 `sit_ride`", ("mode", ("sit_ride",))),
    ("body_carry", "mode", "身体背负（无手）`body_carry`", ("mode", ("body_carry",))),
    ("foot", "mode", "脚推/踢（无手）`foot`", ("mode", ("foot",))),
    ("boundary", "mode", "接触边界（无手）`boundary`", ("mode", ("boundary",))),
    ("hand_unlabelled", "mode", "手标签缺失（无手）`hand_unlabelled`", ("mode", ("hand_unlabelled",))),
    ("free_or_noise", "mode", "自由运动/噪声（无手）`free_or_noise`", ("mode", ("free_or_noise",))),
    ("gt_artifact", "mode", "GT 伪影（无手，PAHOI）`gt_artifact`", ("mode", ("gt_artifact",))),
]
KEYS = [s[0] for s in STRATA]
GROUP = {key: group for key, group, _, _ in STRATA}
LABEL = {key: label for key, _, label, _ in STRATA}
SECTION = {"ftype": "帧类型", "mode": "运动方式", "submode": "运动方式"}
# Strata without hand contact by definition; left out of the markdown tables with --tables contact.
NONCONTACT = ("static_pre", "static_post", "nohand_move", "m_static", "body_carry", "foot", "boundary",
              "hand_unlabelled", "free_or_noise", "gt_artifact")


def stratum_masks(rec: dict, codes: dict) -> np.ndarray:
    """[T', S] float mask of every stratum on the scored frames of one sequence."""
    cols = []
    for _, _, _, sel in STRATA:
        if sel is None:
            m = np.ones(len(rec["ftype"]), dtype=bool)
        elif sel[0] == "submode":
            m = (rec["mode"] == codes["mode"].index(sel[1])) & (rec["submode"] == codes["submode"].index(sel[2]))
        else:
            m = np.isin(rec[sel[0]], [codes[sel[0]].index(name) for name in sel[1]])
        cols.append(m)
    return np.stack(cols, axis=1).astype(np.float64)


def main_table_values(ds: str, row: str) -> tuple[float, float]:
    res = json.loads((FRAME_NPZ[row][ds].parent / "eval.json").read_text())["results"][ds]
    return float(res["obj_trans_err_fusion_refine"]), float(res["hoi_err_fusion"])


def per_sequence_sums(ds: str, rows) -> dict:
    """Per-sequence error sums / counts of every stratum, shared masks, main-table values per pipeline."""
    joined = {row: join(ds, FRAME_NPZ[row][ds]) for row in rows}
    stems = sorted(joined[rows[0]]["sequences"])
    codes = joined[rows[0]]["codes"]
    for row in rows[1:]:
        if sorted(joined[row]["sequences"]) != stems:
            raise ValueError(f"{ds}: {row} covers other sequences than {rows[0]}")
    masks = [stratum_masks(joined[rows[0]]["sequences"][s], codes) for s in stems]
    out = {"stems": stems, "frames": np.stack([m.sum(axis=0) for m in masks]), "rows": {}}  # frames [N, S]
    for row in rows:
        seqs = joined[row]["sequences"]
        obj_sum, hoi_sum, hoi_obs, hoi_frames, main_obj, main_hoi = [], [], [], [], [], []
        for stem, M in zip(stems, masks):
            rec = seqs[stem]
            if len(rec["obj_err_cm"]) != M.shape[0]:
                raise ValueError(f"{ds}/{row}/{stem}: scored frames differ between pipelines")
            obj = rec["obj_err_cm"].astype(np.float64)
            rel = rec["hoi_rel_err_cm"].astype(np.float64)
            gt = rec["gt_contact"].astype(bool)
            obj_sum.append(obj @ M)
            hoi_sum.append(np.where(gt[:, 0], rel[:, 0], 0.0) @ M + np.where(gt[:, 1], rel[:, 1], 0.0) @ M)
            hoi_obs.append(gt[:, 0].astype(np.float64) @ M + gt[:, 1].astype(np.float64) @ M)
            hoi_frames.append(gt.any(axis=1).astype(np.float64) @ M)
            main_obj.append(rec["obj_err_seq_cm"])
            main_hoi.append(rec["hoi_err_seq_cm"])
        ref_obj, ref_hoi = main_table_values(ds, row)
        main_obj, main_hoi = np.asarray(main_obj), np.asarray(main_hoi)
        # The main-table numbers are the per-sequence means of the same scored frames.
        if abs(main_obj.mean() - ref_obj) > 2e-3 or abs(np.nanmean(main_hoi) - ref_hoi) > 2e-3:
            raise ValueError(f"{ds}/{row}: frames.npz does not reproduce eval.json "
                             f"({main_obj.mean():.4f}/{np.nanmean(main_hoi):.4f} vs {ref_obj:.4f}/{ref_hoi:.4f})")
        out["rows"][row] = dict(OS=np.stack(obj_sum), HS=np.stack(hoi_sum), HC=np.stack(hoi_obs),
                                HF=np.stack(hoi_frames), main_obj=main_obj, main_hoi=main_hoi,
                                ref_obj=ref_obj, ref_hoi=ref_hoi)
    return out


def bootstrap_weights(n_seq: int, n_boot: int, seed: int) -> np.ndarray:
    """[B, N] resample counts of a sequence bootstrap (a fresh generator per dataset, shared by all pipelines)."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_seq, n_seq), minlength=n_seq)
                     for _ in range(n_boot)]).astype(np.float64)


def aggregate(W: np.ndarray, num: np.ndarray, den: np.ndarray, count: np.ndarray, mode: str,
              min_frames: int) -> np.ndarray:
    """Stratum means [B, S] for sequence weights W [B, N] (bootstrap counts; a row of ones = point estimate).

    num / den [N, S]: per-sequence error sums and observation counts; count [N, S]: frames that decide whether a
    sequence enters a stratum (>= min_frames). pooled = sum(W num) / sum(W den); per_sequence = weighted mean of the
    per-sequence means of the sequences that enter the stratum.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        if mode == "pooled":
            return (W @ num) / (W @ den)
        present = (count >= min_frames) & (den > 0)
        seq_mean = np.where(present, num / np.where(den > 0, den, 1.0), 0.0)
        return (W @ seq_mean) / (W @ present.astype(np.float64))


def analyse_dataset(ds: str, rows, n_boot: int, seed: int, mode: str, min_frames: int) -> list[dict]:
    data = per_sequence_sums(ds, rows)
    F = data["frames"]
    n_seq_total, total = F.shape[0], F[:, 0].sum()
    W = bootstrap_weights(n_seq_total, n_boot, seed)
    ones = np.ones((1, n_seq_total))

    out = []
    for row in rows:
        d = data["rows"][row]
        obj = aggregate(ones, d["OS"], F, F, mode, min_frames)[0]
        hoi = aggregate(ones, d["HS"], d["HC"], d["HF"], mode, min_frames)[0]
        obj_b = aggregate(W, d["OS"], F, F, mode, min_frames)
        hoi_b = aggregate(W, d["HS"], d["HC"], d["HF"], mode, min_frames)
        if mode == "pooled":
            # Same-aggregation reference: the pooled mean over all scored frames (stratum 0).
            ref_obj, ref_hoi, ref_obj_b, ref_hoi_b = obj[0], hoi[0], obj_b[:, 0], hoi_b[:, 0]
        else:
            ref_obj, ref_hoi = d["ref_obj"], d["ref_hoi"]
            valid = np.isfinite(d["main_hoi"])
            with np.errstate(invalid="ignore", divide="ignore"):
                ref_obj_b = (W @ d["main_obj"]) / W.sum(1)
                ref_hoi_b = (W @ np.where(valid, d["main_hoi"], 0.0)) / (W @ valid.astype(np.float64))
            if min_frames == 1 and (abs(obj[0] - ref_obj) > 2e-3 or abs(hoi[0] - ref_hoi) > 2e-3):
                raise ValueError(f"{ds}/{row}: the all-frame stratum does not reproduce the main table")
        with np.errstate(invalid="ignore", divide="ignore"):
            d_obj_b = 100.0 * (obj_b / ref_obj_b[:, None] - 1.0)
            d_hoi_b = 100.0 * (hoi_b / ref_hoi_b[:, None] - 1.0)

        def ci(x, s):
            col = x[:, s]
            col = col[np.isfinite(col)]
            if col.size < 0.95 * x.shape[0]:  # stratum missing from > 5 % of the resamples
                return float("nan"), float("nan")
            lo, hi = np.percentile(col, [2.5, 97.5])
            return float(lo), float(hi)

        obj_in = (F >= min_frames) & (F > 0)
        hoi_in = (d["HF"] >= min_frames) & (d["HC"] > 0)
        for s, (key, group, label, _) in enumerate(STRATA):
            n_frames = int(F[obj_in[:, s], s].sum())
            n_seq = int(obj_in[:, s].sum())
            n_hoi_obs = int(d["HC"][hoi_in[:, s], s].sum())
            n_seq_hoi = int(hoi_in[:, s].sum())
            r = dict(
                dataset=ds, row=row, row_name=ROW_NAME[row], stratum=key, group=group, label=label,
                aggregation=mode, min_frames=min_frames,
                n_frames=n_frames, frame_share_pct=100.0 * F[:, s].sum() / total, n_seq=n_seq,
                n_hoi_obs=n_hoi_obs, n_seq_hoi=n_seq_hoi,
                small_obj=bool(n_frames and (n_seq < MIN_SEQ or n_frames < MIN_FRAMES)),
                small_hoi=bool(n_hoi_obs and (n_seq_hoi < MIN_SEQ or n_hoi_obs < MIN_FRAMES)),
                main_obj=d["ref_obj"], main_hoi=d["ref_hoi"], ref_obj=float(ref_obj), ref_hoi=float(ref_hoi),
                obj=float(obj[s]), hoi=float(hoi[s]),
                d_obj_pct=float(100.0 * (obj[s] / ref_obj - 1.0)), d_hoi_pct=float(100.0 * (hoi[s] / ref_hoi - 1.0)),
            )
            r["obj_lo"], r["obj_hi"] = ci(obj_b, s)
            r["hoi_lo"], r["hoi_hi"] = ci(hoi_b, s)
            r["d_obj_lo"], r["d_obj_hi"] = ci(d_obj_b, s)
            r["d_hoi_lo"], r["d_hoi_hi"] = ci(d_hoi_b, s)
            out.append(r)
    return out


# ----------------------------------------------------------------------------------------------- markdown
def fmt_pct(x: float) -> str:
    return f"{x:+.0f}%".replace("-", "−")


def cell(r: dict, metric: str) -> str:
    val = r[metric]
    if not np.isfinite(val):
        return "—"
    small = r[f"small_{metric}"]
    d, lo, hi = r[f"d_{metric}_pct"], r[f"d_{metric}_lo"], r[f"d_{metric}_hi"]
    # Small strata get no significance mark: they are missing from many resamples.
    mark = "†" if not small and np.isfinite(lo) and lo <= 0.0 <= hi else ""
    txt = f"{val:.2f} ({fmt_pct(d)}{mark})"
    return f"*{txt}*" if small else txt


def size_table(by, datasets, row, keys) -> list[str]:
    L = ["| 分层 | " + " | ".join(DS_NAME[d] for d in datasets) + " |", "|---" * (len(datasets) + 1) + "|"]
    for k in keys:
        cells = []
        for ds in datasets:
            r = by[(ds, row, k)]
            cells.append("—" if not r["n_frames"] else f"{r['frame_share_pct']:.1f}% / {r['n_seq']}")
        L.append(f"| {LABEL[k]} | " + " | ".join(cells) + " |")
    return L


def error_table(by, datasets, row, keys, mode: str) -> list[str]:
    n_cols = 2 * len(datasets)
    L = ["| 分层 | " + " | ".join(f"{DS_NAME[d]} Obj | {DS_NAME[d]} HOI" for d in datasets) + " |",
         "|---" * (n_cols + 1) + "|",
         "| **主表** | " + " | ".join(
             f"**{by[(ds, row, 'all')]['main_obj']:.2f}** | **{by[(ds, row, 'all')]['main_hoi']:.2f}**"
             for ds in datasets) + " |"]
    if mode == "pooled":
        L.append("| 全部帧（逐帧平均，百分比的参照） | " + " | ".join(
            f"{by[(ds, row, 'all')]['obj']:.2f} | {by[(ds, row, 'all')]['hoi']:.2f}" for ds in datasets) + " |")
    section = None
    for k in keys:
        if k == "all":
            continue
        if SECTION.get(GROUP[k]) != section:
            section = SECTION[GROUP[k]]
            L.append(f"| ***{section}*** |" + " |" * n_cols)
        cells = []
        for ds in datasets:
            r = by[(ds, row, k)]
            cells += ["—", "—"] if not r["n_frames"] else [cell(r, "obj"), cell(r, "hoi")]
        L.append(f"| {LABEL[k]} | " + " | ".join(cells) + " |")
    return L


def legend(mode: str, min_frames: int, n_boot: int, tables: str) -> list[str]:
    if mode == "per_sequence":
        agg = [
            "- 每个分层的数值与主表同一口径：先在每条序列内对该分层的帧取平均，再对含该分层的序列取平均"
            + (f"（序列内该分层少于 {min_frames} 帧的不计入）" if min_frames > 1 else "") + "。"
            "Obj 是逐帧物体误差；HOI 只取分层内的 GT 接触帧，每只接触的手一个观测，与论文 HOI 定义相同，"
            "分层内没有接触帧的序列不计入 HOI；没有手接触的分层 HOI 记“—”。",
            "- 所有帧合在一起就是主表数值；括号内百分比 = 相对该方法主表数值的升降：(分层值 / 主表值 − 1) × 100%。",
        ]
    else:
        agg = [
            "- 每个分层的数值 = 该分层所有打分帧的平均（HOI 只取 GT 接触帧，每只接触的手一个观测）。",
            "- 括号内百分比 = 相对该方法全部帧逐帧平均的升降：(分层值 / 全部帧逐帧平均 − 1) × 100%，分母与分层值同一口径"
            + ("；全部帧包括表中没有列出的静止帧和无手移动帧" if tables == "contact" else "")
            + "。“主表”一行（先序列内平均、再跨序列平均）只作对照。",
        ]
    return agg + [
        f"- † = 百分比的 95% 置信区间包含 0，即与参照值没有可分辨的差别。置信区间来自按序列的 bootstrap（{n_boot} 次，"
        "分层值和参照值用同一组重采样序列一起重算；同一数据集的所有方法共用同一组重采样）。",
        f"- *斜体* = 小分层（少于 {MIN_SEQ} 条序列或少于 {MIN_FRAMES} 帧；HOI 按接触观测数计），数值仅供参考，不做 † 标注。",
        "- 各数字的置信区间见 `results/strata_errors.csv`。",
    ]


def write_markdown(results: list[dict], datasets, rows, path: Path, n_boot: int, mode: str, min_frames: int,
                   tables: str = "contact"):
    by = {(r["dataset"], r["row"], r["stratum"]): r for r in results}
    ref = rows[0]
    hidden = set(NONCONTACT) if tables == "contact" else set()
    full_keys = [k for k in KEYS if k not in hidden and any(by[(ds, ref, k)]["n_frames"] for ds in datasets)]
    # Compact view: no submodes, no duplicate static row, no stratum that is small or empty everywhere.
    compact_keys = [k for k in full_keys if k == "all" or (
        GROUP[k] in ("ftype", "mode") and k != "m_static"
        and any(by[(ds, ref, k)]["n_frames"] and not by[(ds, ref, k)]["small_obj"] for ds in datasets))]
    dropped = [k for k in full_keys if k not in compact_keys and GROUP[k] == "mode" and k != "m_static"]
    names = [DS_NAME[d] for d in datasets]
    size_keys = [k for k in compact_keys if k != "all"]
    L = ["# B4 分层误差：各帧类型 / 运动方式上的 Obj Err 与 HOI Err", "",
         "由 `scripts/b4_modes/stratified_errors.py` 生成。数据集：" + "、".join(names)
         + ("（PAHOI 为 2026-11-21 物体对齐修复后的语料与重训模型）。" if "pahoi" in datasets else "。"), ""]
    if "pahoi" in datasets and {"imuhoi", "ourvc_imuhoiot"} & set(rows):
        L += ["PAHOI 的 IMUHOI 和 Our VC + IMUHOI OT 两行是论文协议的 seed 42，这两次训练的三分支 OT 在接触帧上门控塌缩到 "
              "IMU 分支（见 `experiments/14_pahoi_object_alignment_fix`），读这两行的 PAHOI 列时要记住这一点。", ""]
    L += legend(mode, min_frames, n_boot, tables)
    if hidden:
        L.append("- 表中只列有手接触的分层：两类静止、无手移动，以及无手移动帧的各个来源（"
                 + "、".join(f"`{k}`" for k in NONCONTACT if k not in ("static_pre", "static_post", "nohand_move",
                                                                       "m_static"))
                 + "）都不在表里，它们的数值仍在 CSV 中（`--tables all` 可以生成含这些分层的表）。")
    L += ["", "## 精简表", "",
          "去掉了运动方式的子类" + ("" if hidden else "、与两类静止重复的“静止（两类合计）”")
          + "，以及在所有数据集上都是小分层或不存在的运动方式（"
          + "、".join(f"`{k}`" for k in dropped) + "）；这些都在后面的完整表里。", "",
          "### 分层大小（占打分帧的 % / 计入的序列数）", ""]
    L += size_table(by, datasets, ref, size_keys)
    L.append("")
    for row in rows:
        L += [f"### {ROW_NAME[row]}", ""] + error_table(by, datasets, row, compact_keys, mode) + [""]
    L += ["## 完整表（含子类和小分层）", "", "### 分层大小（占打分帧的 % / 计入的序列数）", ""]
    L += size_table(by, datasets, ref, [k for k in full_keys if k != "all"])
    L.append("")
    for row in rows:
        L += [f"### {ROW_NAME[row]}（完整）", ""] + error_table(by, datasets, row, full_keys, mode) + [""]
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=[d for d in DATASETS if d not in PENDING])
    ap.add_argument("--rows", nargs="+", default=list(ROWS))
    ap.add_argument("--aggregation", choices=["per_sequence", "pooled"], default="pooled",
                    help="pooled = mean over all frames of the stratum (default); per_sequence = mean of the "
                         "per-sequence stratum means (main-table aggregation)")
    ap.add_argument("--min-frames", type=int, default=1,
                    help="per_sequence only: a sequence enters a stratum only with >= this many frames of it")
    ap.add_argument("--tables", choices=["contact", "all"], default="contact",
                    help="contact = markdown tables without the static / no-hand strata (default); all = every stratum")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-pending", action="store_true",
                    help="allow datasets whose corpus is being rebuilt (their partition / evals may be stale)")
    ap.add_argument("--md", default="strata_errors.md", help="markdown file name under --out")
    ap.add_argument("--csv", default="results/strata_errors.csv", help="CSV file name under --out")
    ap.add_argument("--out", type=Path, default=EXP)
    args = ap.parse_args()
    pending = sorted(set(args.datasets) & PENDING)
    if pending and not args.include_pending:
        raise SystemExit(f"{pending}: corpus is being rebuilt; regenerate the partition and frame errors first "
                         "(or pass --include-pending to analyse the stale files)")
    datasets = [d for d in DATASETS if d in args.datasets]
    results = []
    for ds in datasets:
        t0 = time.time()
        results += analyse_dataset(ds, args.rows, args.boot, args.seed, args.aggregation, args.min_frames)
        print(f"[B4] {ds}: {len(args.rows)} pipelines, {time.time() - t0:.0f} s", flush=True)
    csv_path = args.out / args.csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    write_markdown(results, datasets, args.rows, args.out / args.md, args.boot, args.aggregation, args.min_frames,
                   args.tables)
    print(f"[B4] wrote {csv_path} and {args.out / args.md}")


if __name__ == "__main__":
    main()
