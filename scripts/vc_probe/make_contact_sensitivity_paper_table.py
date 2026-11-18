#!/usr/bin/env python3
"""Paper-format table of the A3 contact-error sensitivity (experiments/05_contact_error_sensitivity).

Rows: each pipeline's real VC, exact GT contact, GT contact shifted by K = 5 / 10 / 15 frames with onsets and
releases together (the uniform shift), onsets only, releases only, shrunk (onsets late, releases early) and extended
(onsets early, releases late) segments, and 5 % flicker (3-10 frame inverted runs); both pipelines receive identical
corrupted contact.  Columns per pipeline: object error, HOI error and object jitter, each with its increase over exact
GT contact in parentheses.  Everything comes from the results.json of analyze_contact_oracle.py (copied into the
experiment folder); the eval JSONs it lists are re-read for the human metrics and checked against it.

    python scripts/vc_probe/make_contact_sensitivity_paper_table.py [--baseline imuhoivc|imuhoi3b]

imuhoivc (default, 2026-11-05): IMU-HOI's VC + our OT -> imuhoivc/paper_table.{md,tex};
imuhoi3b (2026-11-04 version): the original three-branch IMUHOI -> imuhoi3b/paper_table.{md,tex}.
The main table of the experiment (2026-11-06) is IMUHOI++ alone: make_contact_sensitivity_ours_table.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_contact_oracle as O  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/05_contact_error_sensitivity"
DATASETS = (("omomo", "OMOMO"), ("behave", "BEHAVE"))
BASELINES = {"imuhoivc": ("IMUHOI VC + our OT", OUT / "imuhoivc"), "imuhoi3b": ("IMUHOI", OUT / "imuhoi3b")}
OBJ, HOI, JIT = "obj_trans_err_fusion_refine", "hoi_err_fusion", "obj_jitter"
METRICS = ((OBJ, "Obj"), (HOI, "HOI"), (JIT, "Jitter"))
TESTED = (OBJ, HOI)  # per-sequence records exist only for these two
HUMAN = (("mpjpe", "MPJPE"), ("root_trans_err", "Root"))
# Row groups: (group title or None, short tag for the paired table, ((run name, label), ...)); conditions missing
# from results.json are left out.
GROUPS = (
    (None, "", (("real", "Real VC"), ("s0", "Exact GT contact"))),
    ("Onset and release shifted together", "both",
     tuple((f"s{-k}", f"early {k} f") for k in (15, 10, 5)) + tuple((f"s{k}", f"late {k} f") for k in (5, 10, 15))),
    ("Onset only", "onset",
     tuple((f"on-{k}", f"early {k} f") for k in (15, 10, 5)) + tuple((f"on{k}", f"late {k} f") for k in (5, 10, 15))),
    ("Release only", "release",
     tuple((f"rel-{k}", f"early {k} f") for k in (15, 10, 5)) + tuple((f"rel{k}", f"late {k} f") for k in (5, 10, 15))),
    ("Segment shrunk / extended (both ends)", "",
     tuple((f"shrink{k}", f"shrunk {k} f") for k in (5, 10, 15))
     + tuple((f"extend{k}", f"extended {k} f") for k in (5, 10, 15))),
    ("Flicker", "flicker", (("f05", "5% of frames"),)),
)
# Flagged cells (*), reported but not interpreted.  Three-branch (2026-11-04): spurious contacts snap its drifting
# IMU-integrated object back to the hand, which lowers its BEHAVE object error under flicker.  IMU-HOI VC + our OT:
# computed -- every Obj / HOI cell of either pipeline whose increase one sequence alone moves by more than
# INFLUENCE_CM; the note gives that sequence and the cell without it.
ARTIFACT = {"imuhoi3b": {("behave", "imuhoi3b", "f05", OBJ)}}
INFLUENCE_CM = 1.0
REC_KEY = {key: rec for key, rec, _ in O.METRICS}  # aggregate metric -> per-sequence record field
REAL_RECORDS = {"ours": "full", "imuhoivc": "imuhoivc"}  # 06-ablation runs of the same models, with records.json
# What the flagged sequence does (checked by hand on its per-frame error profile): (Chinese note, LaTeX caption).
MECHANISM = {("behave", "Date05_Sub06_suitcase_hand"): (
    "在 GT 无手接触的帧里物体一路漂走（最后 10% 帧平均偏 5 m）；它自己的 VC 和翻转都会多出接触，把物体拉回手边",
    "with exact contacts its object drifts away while no hand touches it; extra contacts snap it back to the hand")}
NOTE_LABEL = {"real": "真实 VC", "f05": "5% 翻转"}
_RECORDS = {}


def load(ds, baseline, out_dir):
    res = json.loads((out_dir / ds / "results.json").read_text())
    assert res["baseline"] == baseline, (ds, res["baseline"])
    pipes = (baseline, "ours")
    ev = {}
    for pipe in pipes:  # the eval JSONs the analysis read; checked against its numbers
        ev[(pipe, "real")] = json.loads(O.real_eval(pipe, ds).read_text())["results"][ds]
        for key in TESTED:
            assert abs(ev[(pipe, "real")][key] - res["real"][pipe][key]) < 1e-6, (ds, pipe, key)
        for name in res["conditions"]:
            ev[(pipe, name)] = json.loads(Path(res["sources"][f"{pipe}|{name}"]).read_text())["results"][ds]
            row = res["runs"][f"{pipe}|{name}"]
            for key in TESTED:
                assert abs(row[key]["value"] - ev[(pipe, name)][key]) < 1e-6, (ds, pipe, name, key)
                if name != "s0":
                    delta = ev[(pipe, name)][key] - ev[(pipe, "s0")][key]
                    assert abs(row[key]["delta"] - delta) < 1e-6, (ds, pipe, name, key)
    for name in res["conditions"]:  # identical corrupted contact for both pipelines
        f1 = [res["runs"][f"{pipe}|{name}"]["contact_f1"] for pipe in pipes]
        assert np.allclose(f1[0], f1[1], atol=1e-9), (ds, name)
    return res, ev


def value(res, pipe, name, key):
    if name == "real":
        return res["real"][pipe][key]
    return res["runs"][f"{pipe}|{name}"][key]["value"]


def f1_text(res, pipes, name):
    if name == "real":  # each pipeline's own VC
        return " / ".join(f"{100 * np.mean(res['real'][pipe]['contact_f1']):.1f}" for pipe in pipes)
    return f"{100 * np.mean(res['runs'][f'{pipes[0]}|{name}']['contact_f1']):.1f}"


def mark(ds, res, pipe, name, key, artifact):
    """dagger / double dagger: our increase is significantly smaller / larger than the baseline's (paired); * flagged."""
    if (ds, pipe, name, key) in artifact:
        return "*"
    if pipe != "ours" or key not in TESTED or name in ("real", "s0"):
        return ""
    _, lo, hi = res["pairs"][name][key]
    return "†" if hi < 0 else "‡" if lo > 0 else ""


def records(res, ds, pipe, name):
    """Per-sequence records behind one table cell, keyed by sequence stem."""
    if name == "real":
        path = O.A.RUNS / O.ABLATION_ROOT[ds] / REAL_RECORDS[pipe] / "records.json"
    else:
        source = Path(res["sources"][f"{pipe}|{name}"])
        path = source.with_name(source.stem + "_records.json")
    if path not in _RECORDS:
        rows = json.loads(path.read_text())["datasets"][ds]
        _RECORDS[path] = {Path(r["seq_path"]).stem: r for r in rows}
        assert len(_RECORDS[path]) == len(rows) == res["sequences"], path
        if name == "real":  # the ablation run must be the real-VC eval of the table
            for key in TESTED:
                mean = np.nanmean([np.nan if r[REC_KEY[key]] is None else r[REC_KEY[key]] for r in rows])
                assert abs(mean - res["real"][pipe][key]) < 1e-4, (path, key)
    return _RECORDS[path]


def increases(res, ds, pipe, name, key):
    """Per-sequence increase over exact GT contact; sequences without a value (no contact, HOI) are left out."""
    cur, base, field = records(res, ds, pipe, name), records(res, ds, pipe, "s0"), REC_KEY[key]
    return {s: cur[s][field] - base[s][field] for s in base if cur[s][field] is not None and base[s][field] is not None}


def influential(loaded, pipes):
    """{(ds, pipe, name, key): stem} for the cells whose increase one sequence alone moves by more than INFLUENCE_CM."""
    flagged = {}
    for ds, _ in DATASETS:
        res = loaded[ds][0]
        for _, _, rows in rows_of(res):
            for name, _ in rows:
                for pipe in pipes:
                    for key in TESTED if name != "s0" else ():
                        inc = increases(res, ds, pipe, name, key)
                        stem = max(inc, key=lambda s: abs(inc[s]))
                        if abs(inc[stem]) / len(inc) > INFLUENCE_CM:
                            flagged[(ds, pipe, name, key)] = stem
    return flagged


def influence_notes(loaded, names, flagged):
    """One note per flagged sequence: what it does and the flagged cells without it (paired gap with bootstrap CI)."""
    notes = []
    for ds, pipe, stem in sorted({(ds, pipe, stem) for (ds, pipe, _, _), stem in flagged.items()}):
        res = loaded[ds][0]
        ds_name = dict(DATASETS)[ds]
        cells_ = [(name, key) for _, _, rows in rows_of(res) for name, _ in rows for key in TESTED
                  if flagged.get((ds, pipe, name, key)) == stem]
        unit = {OBJ: "Obj", HOI: "HOI"}
        s0 = {p: records(res, ds, p, "s0")[stem] for p in ("ours", pipe)}
        seq = (f"{ds_name} 的 {stem}（{s0[pipe]['duration_s']:.0f} s，{res['sequences']} 条中的 1 条）：{names[pipe]} 在精确 GT "
               "接触下 " + "、".join(f"{unit[key]} {s0[pipe][REC_KEY[key]]:.1f} cm（IMUHOI++ {s0['ours'][REC_KEY[key]]:.1f}）"
                                    for key in dict.fromkeys(key for _, key in cells_)))
        here, without = [], []
        for name, key in cells_:
            label = NOTE_LABEL.get(name, name)
            label += " " if label[-1].isascii() else ""  # space between Latin and CJK text
            inc = {p: increases(res, ds, p, name, key) for p in ("ours", pipe)}
            common = sorted((set(inc["ours"]) & set(inc[pipe])) - {stem})
            mean = {p: np.mean([inc[p][s] for s in common]) for p in inc}
            here.append(f"{label}下为 {records(res, ds, pipe, name)[stem][REC_KEY[key]]:.1f} cm")
            text = f"{label}的 {unit[key]} 增量 IMUHOI++ {mean['ours']:+.2f} / {names[pipe]} {mean[pipe]:+.2f}"
            if name != "real":
                gap = np.array([inc["ours"][s] - inc[pipe][s] for s in common])
                W = O.A.boot_weights(len(common))
                lo, hi = np.percentile((W @ gap) / W.sum(1), [2.5, 97.5])
                verdict = "†" if hi < 0 else "‡" if lo > 0 else "不显著"
                text += f"，配对差 {gap.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]（{verdict}）"
            without.append(text)
        why = MECHANISM.get((ds, stem), ("", ""))[0]
        notes.append(seq + (f"，{why}" if why else "") + "；这条序列" + "、".join(here)
                     + f"。去掉它（剩 {res['sequences'] - 1} 条）后：" + "；".join(without) + "。")
    return notes


def cells(ds, res, pipes, name, tex, artifact):
    out = []
    for pipe in pipes:
        for key, _ in METRICS:
            v = value(res, pipe, name, key)
            m = mark(ds, res, pipe, name, key, artifact)
            if tex:
                m = {"†": r"$^\dagger$", "‡": r"$^\ddagger$", "*": r"$^*$", "": ""}[m]
            text = f"{v:.2f}"
            if name != "s0":
                delta = v - value(res, pipe, "s0", key)
                text += rf"\,{{\scriptsize $({delta:+.2f})$}}" if tex else f" ({delta:+.2f})"
            out.append(text + m)
    return out


def rows_of(res):
    """Groups restricted to the conditions present in results.json."""
    present = set(res["conditions"]) | {"real"}
    return [(title, tag, [row for row in rows if row[0] in present]) for title, tag, rows in GROUPS
            if any(row[0] in present for row in rows)]


def human_change(loaded, pipes):
    """Largest |change| of the human metrics over the table rows, relative to exact GT contact, per pipeline."""
    worst = {}
    for pipe in pipes:
        for key, _ in HUMAN:
            worst[(pipe, key)] = max(abs(ev[(pipe, name)][key] - ev[(pipe, "s0")][key])
                                     for res, ev in loaded.values()
                                     for _, _, rows in rows_of(res) for name, _ in rows)
    return worst


def event_note(loaded):
    """Share of GT contact segments that vanish (shrunk) or merge (extended), per dataset."""
    parts = []
    for ds, name_ds in DATASETS:
        stats = loaded[ds][0].get("event_stats", {})
        shrink = [stats.get(f"shrink{k}") for k in (5, 10, 15)]
        extend = [stats.get(f"extend{k}") for k in (5, 10, 15)]
        if all(shrink) and all(extend):
            parts.append(f"{name_ds} 缩短 5 / 10 / 15 帧时消失 "
                         + " / ".join(f"{100 * s['vanished'] / s['segments']:.1f}%" for s in shrink)
                         + " 的接触段，延长时合并 "
                         + " / ".join(f"{100 * s['merged'] / s['segments']:.1f}%" for s in extend))
    return "；".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", choices=tuple(BASELINES), default="imuhoivc")
    args = ap.parse_args()
    base_label, out_dir = BASELINES[args.baseline]
    pipes = (args.baseline, "ours")
    names = {args.baseline: base_label, "ours": "IMUHOI++"}
    loaded = {ds: load(ds, args.baseline, out_dir) for ds, _ in DATASETS}
    worst = human_change(loaded, pipes)
    flagged = influential(loaded, pipes) if args.baseline == "imuhoivc" else {}
    artifact = ARTIFACT.get(args.baseline, set()) | set(flagged)

    def jitter_swap(pipe):  # object jitter with the pipeline's own VC -> with exact GT contact, per dataset
        return "，".join(f"{n} {loaded[ds][0]['real'][pipe][JIT]:.2f} → {value(loaded[ds][0], pipe, 's0', JIT):.2f}"
                        for ds, n in DATASETS)

    header = ["Contact input", "Contact F1"] + [f"{names[p]} {m}" for p in pipes for _, m in METRICS]
    if args.baseline == "imuhoivc":
        intro = ("IMUHOI VC + our OT：把 VC 换成原版 IMUHOI 的 VC（五数据集主表中 IMUHOI 用的同一个 VC-IMUHOI 检查点），"
                 "OT 和联合阶段按 IMUHOI++ 的配方重训，HP 相同（experiments/06 的 imuhoivc 行）。接触被替换后，两条管线"
                 "只差在 OT 权重（各自与自己的 VC 一起训练）和 VC 输出的物体速度，所以扰动行比较的是两个 OT 对接触误差的"
                 "敏感性；真实 VC 行比较的才是两个 VC 本身。")
    else:
        intro = "IMUHOI 为原版三分支模型，即五数据集主对比表中的同一条管线。"
    md = ["# 接触误差敏感性（A3）：论文格式表", "",
          "在线推理时把 VC 输出的三路接触（左手、右手、物体运动）换成 GT 接触，再施加一种扰动，两条管线收到逐帧相同的接触。"
          + intro + "7/3 协议、测试集、seed 42。", "",
          "- 扰动（30 fps，5 / 10 / 15 帧 = 0.17 / 0.33 / 0.50 s）："
          "起止同移 = 整段接触提前或推迟；仅起始 / 仅结束 = 只移动接触开始 / 结束的时刻；缩短 K = 开始晚 K 帧且结束早 K 帧，"
          "延长 K = 开始早 K 帧且结束晚 K 帧；5% 翻转 = 每条序列每路随机反转 3–10 帧的片段（实际 4.8–5.0%）。"
          "移动后为空的接触段消失，相互重叠的合并；从序列第一帧开始或到最后一帧结束的段保留这一端。",
          "- 每格：误差，括号内为相对“精确 GT 接触”的增量；真实 VC 行的括号即离完美接触的差距。",
          "- Contact F1：注入接触的帧级 F1，左手 / 右手 / 物体运动三路平均，百分比；真实 VC 行依次为 "
          + " / ".join(names[p] for p in pipes) + " 各自 VC 的 F1。",
          "- Obj、HOI 单位 cm；Jitter 为物体轨迹二阶差分的平均模长（mm/帧²），与主表同一指标。",
          "- † / ‡：IMUHOI++ 的增量比 " + names[args.baseline] + " 显著更小 / 更大（逐序列配对 bootstrap 95% 区间不含 0）。"
          "Jitter 没有逐序列记录，不做检验。",
          "- Jitter 的基准（真实 VC → 精确 GT 接触）：" + "；".join(f"{names[p]} {jitter_swap(p)}" for p in pipes) + "。"]
    if args.baseline == "imuhoi3b":
        md += ["- \\*：BEHAVE 上 IMUHOI 的物体误差在翻转下反而下降。三分支没有静止候选，非接触段的 IMU 积分一路漂移，"
               "假接触把物体吸回手边，等于重置漂移；这一格不代表抗干扰能力。"]
    elif flagged:
        md += [f"- \\*：单独一条序列就让该格的增量变化超过 {INFLUENCE_CM:.0f} cm（两条管线的全部 Obj / HOI 格子都按这条规则"
               "检查过，只有这些格子超过）。" + " ".join(influence_notes(loaded, names, flagged))]
    note = event_note(loaded)
    if note:
        md += [f"- 缩短 / 延长对接触段的影响：{note}。"]
    md += ["- 人体指标不受接触影响，表中不列：表内各行相对精确 GT 接触，MPJPE 最多变化 "
           + " / ".join(f"{worst[(pipe, 'mpjpe')]:.3f}" for pipe in pipes) + " cm，Root 最多变化 "
           + " / ".join(f"{worst[(pipe, 'root_trans_err')]:.3f}" for pipe in pipes) + " cm（"
           + " / ".join(names[p] for p in pipes) + "）。", ""]
    ncol = len(header)
    tex = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{l" + "c" * (ncol - 1) + "}", r"\toprule",
           " & & " + " & ".join(rf"\multicolumn{{{len(METRICS)}}}{{c}}{{{names[p]}}}" for p in pipes) + r" \\",
           "".join(rf"\cmidrule(lr){{{3 + i * len(METRICS)}-{2 + (i + 1) * len(METRICS)}}}" for i in range(len(pipes))),
           r"Contact input & F1 (\%) & " + " & ".join(m for _ in pipes for _, m in METRICS) + r" \\"]
    for ds, ds_name in DATASETS:
        res, ev = loaded[ds]
        md += [f"**{ds_name}**（{res['sequences']} 条测试序列）", "",
               "| " + " | ".join(header) + " |", "|---" * ncol + "|"]
        tex += [r"\midrule", rf"\multicolumn{{{ncol}}}{{l}}{{\textbf{{{ds_name}}}}} \\"]
        for title, _, rows in rows_of(res):
            if title:
                md.append(f"| *{title}* |" + " |" * (ncol - 1))
                tex.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{title}}}}} \\")
            for name, label in rows:
                md.append(f"| {label} | {f1_text(res, pipes, name)} | "
                          + " | ".join(cells(ds, res, pipes, name, False, artifact)) + " |")
                tex.append(rf"\quad {label.replace('%', chr(92) + '%')} & {f1_text(res, pipes, name)} & "
                           + " & ".join(cells(ds, res, pipes, name, True, artifact)) + r" \\")
        md.append("")
    # Paired evidence behind the daggers.
    md += [f"## 配对比较：IMUHOI++ 的增量减 {names[args.baseline]} 的增量（cm，95% 区间，负数表示 IMUHOI++ 退化更少）", "",
           "| Contact input | " + " | ".join(f"{n} {m}" for _, n in DATASETS for k, m in METRICS if k in TESTED) + " |",
           "|---" * (1 + len(DATASETS) * len(TESTED)) + "|"]
    for title, tag, rows in rows_of(loaded[DATASETS[0][0]][0]):
        if title is None:
            continue
        for name, label in rows:
            row = []
            for ds, _ in DATASETS:
                pair = loaded[ds][0]["pairs"].get(name)
                for key in TESTED:
                    if pair is None:
                        row.append("–")
                        continue
                    mean, lo, hi = pair[key]
                    row.append(f"{mean:+.2f} [{lo:+.2f}, {hi:+.2f}]"
                               + ("*" if any((ds, p, name, key) in artifact for p in pipes) else ""))
            md.append(f"| {(tag + ' ' + label).strip()} | " + " | ".join(row) + " |")
    md.append("")
    caption = (r"\caption{Downstream sensitivity to contact errors. Inside the online loop, the estimated contacts (both "
               r"hands and object motion) are replaced by ground-truth contacts that are shifted in time (onsets and "
               r"releases together, onsets only, releases only, or both ends inwards / outwards; 5--15 frames at 30\,fps) "
               r"or flickered (5\% of the frames inverted in 3--10-frame runs); both methods receive identical corrupted "
               r"contacts. Each cell gives the error and, in parentheses, its increase over exact ground-truth contact. "
               r"F1: frame-level F1 of the injected contacts averaged over the left hand, right hand and object motion "
               r"(Real VC: " + " / ".join(names[p] for p in pipes) + r"). Obj and HOI in cm; Jitter: object "
               r"acceleration in mm/frame$^2$. $^\dagger$/$^\ddagger$: our increase is smaller/larger than "
               + names[args.baseline] + r"'s, with a 95\% paired sequence-bootstrap interval excluding zero.")
    if args.baseline == "imuhoivc":
        caption += (r" IMUHOI VC + our OT: the contact estimator of IMUHOI with our object module, trained with the same "
                    r"recipe.")
        for ds, stem in sorted({(ds, stem) for (ds, _, _, _), stem in flagged.items()}):
            why = MECHANISM.get((ds, stem), ("", ""))[1]
            caption += (rf" $^*$: one {dict(DATASETS)[ds]} sequence alone changes this increase by more than "
                        rf"{INFLUENCE_CM:.0f}\,cm" + (f"; {why}." if why else "."))
    else:
        caption += r" $^*$: spurious contacts snap IMUHOI's drifting IMU-integrated object back to the hand."
    tex += [r"\bottomrule", r"\end{tabular}", caption + "}", r"\label{tab:contact_sensitivity}", r"\end{table*}"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paper_table.md").write_text("\n".join(md) + "\n")
    (out_dir / "paper_table.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
