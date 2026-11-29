#!/usr/bin/env python3
"""Markdown census of the B4 interaction partition (writes experiments/13_interaction_mode_strata/census.md).

    python scripts/b4_modes/summarize_partition.py
"""
from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/13_interaction_mode_strata"
PART = EXP / "partition"
ORDER = ["omomo", "imhd", "behave", "hodome", "pahoi"]  # paper dataset order
NAME = {"omomo": "OMOMO", "imhd": "IMHD", "behave": "BEHAVE", "hodome": "HODOME", "pahoi": "PAHOI"}
FTYPES = ["static_pre", "static_post", "nohand_move", "left", "right", "both"]
HAND_MODES = ["lift_carry", "swing", "push_drag", "tilted_drag", "pivot", "rotate", "roll_ball", "touch", "sit_ride"]
NOHAND_MODES = ["gt_artifact", "foot", "body_carry", "sit_ride", "boundary", "hand_unlabelled", "free_or_noise"]
MIN_SEQ, MIN_FRAMES = 5, 500  # a stratum is "reportable" with >= 5 sequences and >= 500 scored frames


def pct(x, n):
    return f"{100.0 * x / n:.1f}" if n else "-"


def main():
    census = json.loads((PART / "census.json").read_text())
    segs = list(csv.DictReader(open(PART / "segments.csv")))
    seqs = list(csv.DictReader(open(PART / "sequences.csv")))
    for r in segs:
        r["n_published"] = int(r["n_published"])
    lines = ["# B4 交互分层：五个测试集的 GT 统计", "",
             "由 `scripts/b4_modes/summarize_partition.py` 从 `partition/` 生成。帧数只计在线评测打分的帧（每条序列前 T−10 帧）。", ""]

    # Overview
    lines += ["## 测试集概况", "", "| 数据集 | 序列 | 打分帧 | 中位长度 (s) | 物体种类 | 自带动作标签 |", "|---|---|---|---|---|---|"]
    tags = {"omomo": "无（只有物体名）", "imhd": "序列名里的动作（13 种）", "behave": "序列名后缀（hand/lift/move/sit/lean/hug/play）",
            "hodome": "无（只有物体名）", "pahoi": "`action` 字段（grab/hold/support/push）+ 物体重量"}
    for ds in ORDER:
        rows = [r for r in seqs if r["dataset"] == ds]
        T = np.array([int(r["T"]) for r in rows])
        lines.append(f"| {NAME[ds]} | {len(rows)} | {census[ds]['published_frames']} | {np.median(T) / 30:.1f} | "
                     f"{len({r['obj'] for r in rows})} | {tags[ds]} |")
    lines.append("")

    # Frame types
    lines += ["## 帧类型（占打分帧的 %，括号内为含该类的序列数）", "",
              "| 帧类型 | " + " | ".join(NAME[d] for d in ORDER) + " |", "|---" * (len(ORDER) + 1) + "|"]
    for ft in FTYPES:
        cells = []
        for ds in ORDER:
            c = census[ds]
            cells.append(f"{pct(c['ftype'][ft]['frames'], c['published_frames'])} ({c['ftype'][ft]['sequences']})")
        lines.append(f"| {ft} | " + " | ".join(cells) + " |")
    lines.append("")

    # Motion modes
    lines += ["## 运动方式（占打分帧的 % / 段数 / 序列数）", "",
              "| 运动方式 | " + " | ".join(NAME[d] for d in ORDER) + " |", "|---" * (len(ORDER) + 1) + "|"]
    for m in ["static"] + HAND_MODES + [x for x in NOHAND_MODES if x != "sit_ride"]:
        if not any(census[ds]["mode"][m] for ds in ORDER):
            continue
        cells = []
        for ds in ORDER:
            c = census[ds]
            f = c["mode"][m]
            cells.append("—" if not f else f"{pct(f, c['published_frames'])} / {c['mode_segments'][m]} / {c['mode_sequences'][m]}")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines.append("")
    lines += ["子类（段数）：", ""]
    for ds in ORDER:
        sub = census[ds]["submode_segments"]
        lines.append(f"- {NAME[ds]}：" + "，".join(f"{k} {v}" for k, v in sorted(sub.items())))
    lines.append("")

    # Hand-mode contents
    lines += ["## 各运动方式由哪些物体/动作构成（打分帧数，前 4 项）", ""]
    for ds in ORDER:
        lines += [f"### {NAME[ds]}", "", "| 运动方式 | 物体 / 动作标签（帧数） |", "|---|---|"]
        for m in HAND_MODES + [x for x in NOHAND_MODES if x != "sit_ride"]:
            cnt = collections.Counter()
            for r in segs:
                if r["dataset"] == ds and r["mode"] == m and r["n_published"]:
                    key = r["obj"] if r["action"] in ("-", "") else f"{r['obj']}:{r['action']}"
                    cnt[(key, r["kind"])] += r["n_published"]
            if not cnt:
                continue
            items = "，".join(f"{k}{'' if kind == 'hand' else '（无手）'} {v}" for (k, kind), v in cnt.most_common(4))
            lines.append(f"| {m} | {items} |")
        lines.append("")

    # Non-hand drivers as share of nohand_move frames
    lines += ["## 无手移动帧的来源（占该数据集 nohand_move 帧的 %）", "",
              "| 来源 | " + " | ".join(NAME[d] for d in ORDER) + " |", "|---" * (len(ORDER) + 1) + "|"]
    nh_frames = {}
    for ds in ORDER:
        with np.load(PART / f"{ds}.npz") as npz:
            z = {k: npz[k] for k in ("ftype", "mode", "seg", "published", "codes")}
        codes = json.loads(str(z["codes"]))
        nh = (z["ftype"] == codes["ftype"].index("nohand_move")) & z["published"]
        kind = {int(r["seg"]): r["kind"] for r in segs if r["dataset"] == ds}
        in_hand_seg = np.array([kind.get(int(s), "") == "hand" for s in z["seg"]])
        nh_frames[ds] = (nh, z["mode"], codes, in_hand_seg)
    for m in NOHAND_MODES + ["hand-segment gap"]:
        cells = []
        for ds in ORDER:
            nh, mode, codes, in_hand_seg = nh_frames[ds]
            n = int(nh.sum())
            if m == "hand-segment gap":
                k = int((nh & in_hand_seg).sum())
            else:
                k = int((nh & ~in_hand_seg & (mode == codes["mode"].index(m))).sum())
            cells.append(pct(k, n) if k else "—")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("hand-segment gap = 手接触段内 ≤5 帧的间隙帧（帧类型是 nohand_move，运动方式随所在的手接触段）。")
    lines.append("")

    # Reportability
    lines += [f"## 可报告的分层（≥ {MIN_SEQ} 条序列且 ≥ {MIN_FRAMES} 打分帧记 ✓，否则给出帧数/序列数）", "",
              "| 分层 | " + " | ".join(NAME[d] for d in ORDER) + " |", "|---" * (len(ORDER) + 1) + "|"]
    seq_by_ds = collections.defaultdict(list)
    for r in seqs:
        seq_by_ds[r["dataset"]].append(r)

    def cell(ds, col):
        rows = seq_by_ds[ds]
        f = sum(int(r[col]) for r in rows)
        s = sum(1 for r in rows if int(r[col]) > 0)
        if f >= MIN_FRAMES and s >= MIN_SEQ:
            return "✓"
        return "—" if f == 0 else f"{f} f / {s} seq"

    for ft in FTYPES:
        lines.append(f"| 帧类型 {ft} | " + " | ".join(cell(ds, "ft_" + ft) for ds in ORDER) + " |")
    for m in ["lift_carry", "swing", "push_drag", "tilted_drag", "sit_ride", "foot", "body_carry", "gt_artifact"]:
        lines.append(f"| 运动方式 {m} | " + " | ".join(cell(ds, "m_" + m) for ds in ORDER) + " |")
    lines.append("")
    (EXP / "census.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {EXP / 'census.md'}")


if __name__ == "__main__":
    main()
