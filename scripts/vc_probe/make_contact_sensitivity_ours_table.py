#!/usr/bin/env python3
"""IMUHOI++-only paper tables of the A3 contact-error sensitivity (experiments/05_contact_error_sensitivity).

Conditions (all IMUHOI++ = VC-v5ar + OT-v2_armrot_biclose, the published checkpoint of each dataset, 7/3 protocol,
test split, seed 42):
  - exact GT contact (s0) and the real VC (p00);
  - GT contact with timing errors: onsets and releases shifted together (5 / 10 / 15 frames), onsets only or releases
    only (5 / 10 / 15 / 30 frames), segments shrunk (onsets late, releases early) or extended (onsets early, releases
    late; 5 / 10 / 15 frames);
  - GT contact with flicker: 1 / 2 / 5 / 10 / 20 % of the frames inverted in 3-10 frame runs (f<NN>);
  - the VC's own prediction with the same flicker mask (p<NN>, no GT; dump_contact_oracle.py --flip_pred_frac).
Increases are relative to exact GT contact, except for the prediction-flicker rows, which are relative to the real VC
(run p00 = the plain evaluation through the same hooks, checked to equal the published real-VC eval).
Since 2026-11-07 the tables leave out the uniform shifts and the prediction flicker (TABLE_SKIP; user request); both
stay in results_ours.json, and the prediction flicker is plotted by plot_flicker_dose_response.py.

Outputs (experiments/05_contact_error_sensitivity):
  paper_table_full.{md,tex}  every table condition; per dataset the injected contact's frame F1, Obj, HOI and object
                             jitter as "value (increase)"; one table* per block of FULL_BLOCKS (appendix). The md adds
                             the sequence-bootstrap 95 % interval of every Obj / HOI increase.
  paper_table_main.{md,tex}  main-text subset (MAIN_RUNS: onsets only and releases only, 5 / 15 / 30 frames early
                             or late; GT flicker at 1 / 5 / 20 %), Obj / HOI increases of every dataset in one table.
  results_ours.json          every value, increase and interval (read by plot_flicker_dose_response.py).

    python scripts/vc_probe/make_contact_sensitivity_ours_table.py [--datasets omomo,behave,imhd,pahoi,hodome]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_contact_oracle as O  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/05_contact_error_sensitivity"
DATASETS = {"omomo": "OMOMO", "behave": "BEHAVE", "imhd": "IMHD", "pahoi": "PAHOI", "hodome": "HODOME"}  # paper order
FULL_BLOCKS = (("omomo", "behave"), ("imhd", "pahoi"), ("hodome",))  # datasets per table* of the full table;
# three datasets (12 "value (increase)" columns) shrink below a legible font in one table*.
OBJ, HOI, JIT = "obj_trans_err_fusion_refine", "hoi_err_fusion", "obj_jitter"
METRICS = ((OBJ, "Obj"), (HOI, "HOI"), (JIT, "Jitter"))
REC_KEY = {key: rec for key, rec, _ in O.METRICS}  # tested metrics -> per-sequence record field
HUMAN = (("mpjpe", "MPJPE"), ("root_trans_err", "Root"))
FLIP_LEVELS = (1, 2, 5, 10, 20)
EVENT_SHIFTS = (5, 10, 15, 30)  # onset-only / release-only shifts in frames (30 added 2026-11-07)
# (group title, short tag, ((run name, label, reference run), ...)); the increase is taken against the reference run.
GROUPS = (
    (None, "", (("s0", "Exact GT contact", None), ("p00", "Real VC", "s0"))),
    ("GT contact, onsets and releases shifted together", "both",
     tuple((f"s{-k}", f"early {k} f", "s0") for k in (15, 10, 5))
     + tuple((f"s{k}", f"late {k} f", "s0") for k in (5, 10, 15))),
    ("GT contact, onsets only", "onset",
     tuple((f"on-{k}", f"early {k} f", "s0") for k in EVENT_SHIFTS[::-1])
     + tuple((f"on{k}", f"late {k} f", "s0") for k in EVENT_SHIFTS)),
    ("GT contact, releases only", "release",
     tuple((f"rel-{k}", f"early {k} f", "s0") for k in EVENT_SHIFTS[::-1])
     + tuple((f"rel{k}", f"late {k} f", "s0") for k in EVENT_SHIFTS)),
    ("GT contact, segments shrunk / extended", "",
     tuple((f"shrink{k}", f"shrunk {k} f", "s0") for k in (5, 10, 15))
     + tuple((f"extend{k}", f"extended {k} f", "s0") for k in (5, 10, 15))),
    ("GT contact with flicker", "GT flicker", tuple((f"f{n:02d}", f"{n}% of frames", "s0") for n in FLIP_LEVELS)),
    ("Predicted contact with flicker (vs. real VC)", "predicted flicker",
     tuple((f"p{n:02d}", f"{n}% of frames", "p00") for n in FLIP_LEVELS)),
)
# Groups computed (json, figure) but not tabulated, by tag: uniform shifts and prediction flicker (user, 2026-11-07).
TABLE_SKIP = {"both", "predicted flicker"}
TABLE_GROUPS = tuple(g for g in GROUPS if g[1] not in TABLE_SKIP)
# Main-text subset; groups left without rows (shrunk / extended = onset + release, additive) are dropped.
MAIN_RUNS = {"s0", "p00", "f01", "f05", "f20"} | {
    f"{prefix}{k}" for prefix in ("on", "rel") for k in (-30, -15, -5, 5, 15, 30)}
EVENT_LOG = re.compile(r"\[A3\] events onset [-+]\d+ release [-+]\d+: (\d+) segments, (\d+) vanished")
FLIP_LOG = re.compile(r"\[A3\] (?:prediction )?flicker [0-9.]+: flipped (\d+) of (\d+)")
CAPTION_SETUP = (r"Inside the online loop, the estimated contacts (both hands and object motion) are replaced by "
                 r"ground-truth contacts with timing errors ({timing}; at 30\,fps) or with flicker ({levels} of the "
                 r"frames inverted in 3--10-frame runs). Real VC: the estimated contacts, unmodified.")


def load(ds):
    """{run name: (aggregate results, {seq_path: record}, log path)} for every table row of IMUHOI++."""
    runs = {}
    for _, _, rows in GROUPS:
        for name, _, _ in rows:
            result, records = O.load_run(ds, "ours", name)
            runs[name] = (result, records, O.run_path(ds, "ours", name).with_suffix(".log"))
    # p00 must be the published real-VC evaluation in all its aggregates.
    real = json.loads(O.real_eval("ours", ds).read_text())["results"][ds]
    for key in (OBJ, HOI, JIT, "contact_f1_lhand", "contact_f1_rhand", "contact_f1_obj", "mpjpe"):
        assert abs(runs["p00"][0][key] - real[key]) < 1e-6, (ds, key, runs["p00"][0][key], real[key])
    keys = sorted(runs["s0"][1])
    assert all(sorted(rec) == keys for _, rec, _ in runs.values()), ds
    return runs, keys


def increase(runs, keys, W, name, ref, key):
    """Mean per-sequence increase over the reference run and its sequence-bootstrap 95 % interval."""
    field = REC_KEY[key]
    diff = O.per_sequence(runs[name][1], keys, field) - O.per_sequence(runs[ref][1], keys, field)
    valid = (~np.isnan(diff)).astype(float)
    diff = np.nan_to_num(diff)
    mean = float(diff.sum() / valid.sum())
    assert abs(mean - (runs[name][0][key] - runs[ref][0][key])) < 1e-6, (name, ref, key)  # aggregate = seq mean
    draws = (W @ diff) / np.maximum(W @ valid, 1)
    return mean, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def flipped_fraction(log):
    match = FLIP_LOG.search(log.read_text(errors="replace")) if log.is_file() else None
    assert match, log  # every flicker run logs its flipped-frame count
    return int(match.group(1)) / int(match.group(2))


def vanished(runs, name):
    """"vanished of segments (share)" of an event-shift run, from the [A3] line of its log."""
    match = EVENT_LOG.search(runs[name][2].read_text(errors="replace"))
    assert match, runs[name][2]
    total, gone = int(match.group(1)), int(match.group(2))
    return f"{gone} / {total} 段（{100 * gone / total:.0f}%）"


def tex_header(datasets, columns):
    """Two header rows: dataset names over their columns, then the column names."""
    width = len(columns)
    return [" & " + " & ".join(rf"\multicolumn{{{width}}}{{c}}{{{DATASETS[ds]}}}" for ds in datasets) + r" \\",
            "".join(rf"\cmidrule(lr){{{2 + i * width}-{1 + (i + 1) * width}}}" for i in range(len(datasets))),
            "Contact input & " + " & ".join(c for _ in datasets for c in columns) + r" \\", r"\midrule"]


def tex_body(groups, cells):
    out = []
    for title, _, rows in groups:
        if title:
            out.append(rf"\multicolumn{{{1 + cells.ncol}}}{{l}}{{\textit{{{title}}}}} \\")
        for name, label, ref in rows:
            out.append((r"\quad " if title else "") + label.replace("%", r"\%") + " & "
                       + " & ".join(cells(name, ref)) + r" \\")
    return out


def md_body(groups, cells):
    out = []
    for title, _, rows in groups:
        if title:
            out.append(f"| *{title}* |" + " |" * cells.ncol)
        out += [f"| {label} | " + " | ".join(cells(name, ref)) + " |" for name, label, ref in rows]
    return out


class Cells:
    """Row cells of a table over a list of datasets; ncol = number of numeric columns."""

    def __init__(self, fn, datasets, per_dataset):
        self.fn, self.datasets, self.ncol = fn, datasets, per_dataset * len(datasets)

    def __call__(self, name, ref):
        return [c for ds in self.datasets for c in self.fn(ds, name, ref)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", default=",".join(DATASETS), help="comma-separated, from " + ",".join(DATASETS))
    args = parser.parse_args()
    selected = [ds for ds in DATASETS if ds in args.datasets.split(",")]
    assert selected and set(args.datasets.split(",")) <= set(DATASETS), args.datasets
    blocks = [b for b in ([ds for ds in block if ds in selected] for block in FULL_BLOCKS) if b]

    data = {}
    for ds in selected:
        runs, keys = load(ds)
        data[ds] = (runs, keys, O.A.boot_weights(len(keys)))

    def value(ds, name, key):
        return data[ds][0][name][0][key]

    def f1(ds, name):
        return 100 * np.mean([value(ds, name, k) for k in ("contact_f1_lhand", "contact_f1_rhand", "contact_f1_obj")])

    # Increases with intervals, kept for the json and the md interval table.
    results = {"datasets": {}, "flip_fraction": {}, "n_sequences": {ds: len(data[ds][1]) for ds in selected}}
    for ds in selected:
        runs, keys, W = data[ds]
        res = results["datasets"][ds] = {}
        for _, _, rows in GROUPS:
            for name, _, ref in rows:
                entry = res[name] = {"reference": ref, "f1": f1(ds, name)}
                for key, _ in METRICS:
                    entry[key] = {"value": value(ds, name, key)}
                    if ref is not None:
                        entry[key]["delta"] = value(ds, name, key) - value(ds, ref, key)
                        if key != JIT:  # no per-sequence jitter record
                            mean, lo, hi = increase(runs, keys, W, name, ref, key)
                            entry[key].update(delta=mean, ci=[lo, hi])
        res["sources"] = {name: str(O.run_path(ds, "ours", name)) for _, _, rows in GROUPS for name, _, _ in rows}
        for kind in ("f", "p"):
            results["flip_fraction"][f"{ds}|{kind}"] = [flipped_fraction(runs[f"{kind}{n:02d}"][2]) for n in FLIP_LEVELS]
    human = {key: max(abs(value(ds, name, key) - value(ds, ref or name, key))
                      for ds in selected for _, _, rows in GROUPS for name, _, ref in rows) for key, _ in HUMAN}

    def full_cells(tex):
        def fn(ds, name, ref):
            out = [f"{f1(ds, name):.1f}"]
            for key, _ in METRICS:
                text = f"{value(ds, name, key):.2f}"
                if ref is not None:
                    delta = results["datasets"][ds][name][key]["delta"]
                    text += rf"\,{{\scriptsize $({delta:+.2f})$}}" if tex else f" ({delta:+.2f})"
                out.append(text)
            return out
        return fn

    def main_cell(ds, name, ref):  # absolute error for the reference row, increase otherwise
        entry = results["datasets"][ds][name]
        return [f"{entry[key]['value']:.2f}" if ref is None else f"{entry[key]['delta']:+.2f}" for key in (OBJ, HOI)]

    full_columns = ("F1",) + tuple(m for _, m in METRICS)
    names = " / ".join(DATASETS[ds] for ds in selected)
    notes = [
        f"IMUHOI++（VC-v5ar + OT-v2_armrot_biclose，各数据集的发表版检查点）在线推理，7/3 协议、测试集、seed 42。"
        "除“真实 VC”外，VC 输出的三路接触（左手、右手、物体运动）都被替换成带误差的 GT 接触。"
        "测试序列数：" + "、".join(f"{DATASETS[ds]} {results['n_sequences'][ds]}" for ds in selected) + "。", "",
        "- 时刻误差（30 fps，5 / 10 / 15 / 30 帧 = 0.17 / 0.33 / 0.50 / 1.0 s）：仅起始 / 仅结束 = 只移动接触开始 / 结束的"
        "时刻（5–30 帧）；缩短 K = 开始晚 K 帧且结束早 K 帧，延长 K = 开始早 K 帧且结束晚 K 帧（5–15 帧）。移动后为空的"
        "接触段消失，相互重叠的合并；从序列第一帧开始或到最后一帧结束的段保留这一端。",
        "- 30 帧时被移空而消失的接触段（三路合计）：" + "；".join(
            f"{DATASETS[ds]} 起始推迟 {vanished(data[ds][0], 'on30')}、结束提前 {vanished(data[ds][0], 'rel-30')}"
            for ds in selected) + "。",
        "- GT 翻转：每条序列每路随机反转 3–10 帧的片段。实际翻转比例：" + "；".join(
            f"{DATASETS[ds]} " + " / ".join(f"{100 * x:.1f}%" for x in results["flip_fraction"][f"{ds}|f"])
            for ds in selected) + "。",
        "- 增量相对“精确 GT 接触”；真实 VC 行的增量即离完美接触的差距。",
        "- 表中不列整段平移（起止同移）和预测翻转（2026-11-07 起）；它们的数值仍在 `results_ours.json`，预测翻转见 "
        "`flicker_dose_response.pdf`。",
        "- Obj、HOI 单位 cm；Jitter 为物体轨迹二阶差分的平均模长（mm/帧²），与主表同一指标；"
        "F1 为输入 OT 的接触相对 GT 的帧级 F1，三路平均，百分比。",
        f"- 人体指标不受接触影响，表中不列：各行相对其参照行，MPJPE 最多变化 {human['mpjpe']:.3f} cm，"
        f"Root 最多变化 {human['root_trans_err']:.3f} cm。",
        "- 真实 VC 行由翻转比例为 0 的预测翻转运行（p00，同一套钩子）给出，与已发表的真实 VC 评估逐项一致。", ""]

    # Full table (appendix): one block per FULL_BLOCKS entry.
    md_full = ["# 接触误差敏感性（A3）：IMUHOI++ 完整表（附录）", ""] + notes
    tex_full = []
    for i, block in enumerate(blocks):
        md_cells, tex_cells = Cells(full_cells(False), block, 4), Cells(full_cells(True), block, 4)
        md_full += ["| Contact input | " + " | ".join(f"{DATASETS[ds]} {c}" for ds in block for c in full_columns) + " |",
                    "|---" * (1 + md_cells.ncol) + "|"] + md_body(TABLE_GROUPS, md_cells) + [""]
        caption = (r"Downstream sensitivity of IMUHOI++ to contact errors"
                   + (f" ({', '.join(DATASETS[ds] for ds in block)})" if len(blocks) > 1 else "") + ". "
                   + CAPTION_SETUP.format(timing=r"onsets only or releases only, 5--30 frames early or late; or "
                                                 r"both ends inwards / outwards, 5--15 frames", levels=r"1--20\%")
                   + r" Each cell gives the error and, in parentheses, its increase over exact ground-truth contact. "
                   r"F1: frame-level F1 of the contacts fed to the object module, "
                   r"averaged over the left hand, right hand and object motion. Obj and HOI in cm; Jitter: object "
                   r"acceleration in mm/frame$^2$.")
        tex_full += ([r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
                      r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",  # shrink only, never enlarge
                      r"\begin{tabular}{l" + "c" * tex_cells.ncol + "}", r"\toprule"]
                     + tex_header(block, (r"F1 (\%)",) + tuple(m for _, m in METRICS)) + tex_body(TABLE_GROUPS, tex_cells)
                     + [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{caption}}}",
                        r"\label{tab:contact_sensitivity_full" + (chr(ord("a") + i) if len(blocks) > 1 else "") + "}",
                        r"\end{table*}", ""])
    md_full += ["## 增量的 95% 区间（逐序列 bootstrap，cm）", "",
                "| Contact input | " + " | ".join(f"{DATASETS[ds]} {m}" for ds in selected for _, m in METRICS[:2]) + " |",
                "|---" * (1 + 2 * len(selected)) + "|"]
    for _, tag, rows in TABLE_GROUPS:
        for name, label, ref in rows:
            if ref is not None:
                md_full.append(f"| {(tag + ' ' + label).strip()} | " + " | ".join(
                    "{:+.2f} [{:+.2f}, {:+.2f}]".format(e["delta"], *e["ci"])
                    for ds in selected for e in (results["datasets"][ds][name][k] for k in (OBJ, HOI))) + " |")

    # Main-text table: subset of rows, Obj / HOI increases of every dataset.
    main_groups = [g for g in ((t, tag, tuple(r for r in rows if r[0] in MAIN_RUNS)) for t, tag, rows in TABLE_GROUPS)
                   if g[2]]
    assert sum(len(rows) for _, _, rows in main_groups) == len(MAIN_RUNS)
    cells = Cells(main_cell, selected, 2)
    md_main = (["# 接触误差敏感性（A3）：IMUHOI++ 主文表", ""] + notes
               + ["- 主文只列仅起始、仅结束各提前 / 推迟 5 / 15 / 30 帧，以及 1 / 5 / 20% 的 GT 翻转；第一行为误差，其余各行为"
                  "增量。缩短 / 延长约等于对应的仅起始与仅结束之和，只在完整表（`paper_table_full.md`）中列出，区间也见完整表。", "",
                  "| Contact input | " + " | ".join(f"{DATASETS[ds]} {m}" for ds in selected for m in ("Obj", "HOI")) + " |",
                  "|---" * (1 + cells.ncol) + "|"] + md_body(main_groups, cells) + [""])
    caption = (r"Downstream sensitivity of IMUHOI++ to contact errors. "
               + CAPTION_SETUP.format(timing=r"onsets only or releases only, 5, 15 or 30 frames early or late",
                                      levels=r"1, 5 or 20\%")
               + r" First row: object and HOI error (cm) with exact ground-truth contact; other rows: increase over "
               r"it. Full results, including segments shrunk or extended, frame F1 and object jitter, are in the "
               r"supplementary material.")
    tex_main = ([r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
                 r"\begin{tabular}{l" + "c" * cells.ncol + "}", r"\toprule"]
                + tex_header(selected, ("Obj", "HOI")) + tex_body(main_groups, cells)
                + [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", r"\label{tab:contact_sensitivity}",
                   r"\end{table*}"])

    (OUT / "paper_table_full.md").write_text("\n".join(md_full) + "\n")
    (OUT / "paper_table_full.tex").write_text("\n".join(tex_full))
    (OUT / "paper_table_main.md").write_text("\n".join(md_main))
    (OUT / "paper_table_main.tex").write_text("\n".join(tex_main) + "\n")
    (OUT / "results_ours.json").write_text(json.dumps(results, indent=1))
    print("\n".join(md_main))


if __name__ == "__main__":
    main()
