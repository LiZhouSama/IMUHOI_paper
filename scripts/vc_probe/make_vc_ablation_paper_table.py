#!/usr/bin/env python3
"""Paper-format tables of the VC module ablation (experiments/06_vc_module_ablation).

Reads each dataset's metrics.json (written by summarize_vc_ablation.py) and writes paper_table.md and
paper_table.tex comparing IMUHOI's VC inside our pipeline (the VC-IMUHOI checkpoint of the published three-branch
baseline, our OT + joint stage retrained with the full row's command) with the full IMUHOI++ model: rows = metrics
(left / right hand-contact F1, object-motion F1, hand contact-event F1 within +-10 frames, object and HOI error),
column groups = datasets, one column per method.  --all_rows adds the component ablations (paper_table_all.{md,tex});
with eight methods the datasets become row groups and the metrics columns.  With --panel the metrics come from
contact_metric_panel.py (paper_table_panel*.{md,tex}): frame F1, joint-state accuracy, segmental F1@50 and event F1
over all inner transitions next to the errors.

The best value per dataset and metric (as displayed, ties included) is bold.  The Markdown files also mark with a
dagger a difference to the full model whose 95 % paired sequence-bootstrap interval excludes zero; the LaTeX files
follow the paper's table format (table*, booktabs, caption on top, best in bold, no daggers) with natural-width l / c
columns at \small: the fixed-width L / C column types of the paper's preamble wrap these headers.  Datasets without
results are skipped.

    python scripts/vc_probe/make_vc_ablation_paper_table.py [--panel] [--all_rows]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/06_vc_module_ablation"
# key, Markdown name, LaTeX name; order of the paper's tables
DATASETS = (("omomo", "OMOMO", "OMOMO"), ("imhd", "IMHD", "$IMHD^{2}$"), ("behave", "BEHAVE", "BEHAVE"),
            ("hodome", "HODome", "HODOME"), ("pahoi", "PAHOI", "PAHOI"))
# key, Markdown label, LaTeX label (short: the two methods are column headers in the main table)
ALL_ROWS = (("imuhoivc", "IMUHOI", "IMUHOI"),
            ("full", "Ours", r"\textbf{Ours}"),
            ("no_prior_bundle", "w/o HP prior", "w/o HP prior"),
            ("direct", "w/o conditional contact", "w/o conditional contact"),
            ("no_larm", "w/o left arm", "w/o left arm"), ("no_rarm", "w/o right arm", "w/o right arm"),
            ("no_torso", "w/o torso", "w/o torso"), ("no_legs", "w/o legs", "w/o legs"))
ROWS = ALL_ROWS[:2]  # the paper table compares IMUHOI's VC with ours in the same pipeline
UP, DOWN = r" $\uparrow$", r" $\downarrow$"
# key, Markdown label, LaTeX row label (main table), LaTeX column header (*_all), scale, digits, lower is better
METRICS = (("f1_lhand", "Left-hand F1 (%)", "Left-hand F1" + UP, "F1-L" + UP, 100, 1, False),
           ("f1_rhand", "Right-hand F1 (%)", "Right-hand F1" + UP, "F1-R" + UP, 100, 1, False),
           ("f1_obj", "Obj-motion F1 (%)", "Obj-motion F1" + UP, "F1-Obj" + UP, 100, 1, False),
           ("ev_hand", "Event F1 (%)", "Event F1" + UP, "Evt-F1" + UP, 100, 1, False),
           ("obj", "Obj Err (cm)", "Obj Err (cm)" + DOWN, "Obj" + DOWN, 1, 2, True),
           ("hoi", "HOI Err (cm)", "HOI Err (cm)" + DOWN, "HOI" + DOWN, 1, 2, True))
PANEL = ROOT / "outputs/IMUHOI++/RNN_cano/vc_ablation_metric_panel_20261104/metrics.json"
PANEL_METRICS = (("f1_lhand", "Left-hand F1 (%)", "Left-hand F1" + UP, "F1-L" + UP, 100, 1, False),
                 ("f1_rhand", "Right-hand F1 (%)", "Right-hand F1" + UP, "F1-R" + UP, 100, 1, False),
                 ("f1_obj", "Obj-motion F1 (%)", "Obj-motion F1" + UP, "F1-Obj" + UP, 100, 1, False),
                 ("acc_joint", "Joint Acc (%)", "Joint Acc" + UP, "Acc" + UP, 100, 1, False),
                 ("seg_hand_50", "Seg-F1@50 (%)", "Seg-F1@50" + UP, "Seg-F1" + UP, 100, 1, False),
                 ("evall_hand", "Event F1 (%)", "Event F1" + UP, "Evt-F1" + UP, 100, 1, False),
                 ("obj", "Obj Err (cm)", "Obj Err (cm)" + DOWN, "Obj" + DOWN, 1, 2, True),
                 ("hoi", "HOI Err (cm)", "HOI Err (cm)" + DOWN, "HOI" + DOWN, 1, 2, True))


def load(ds):
    path = OUT / ds / "metrics.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    return data["rows"], data["deltas_vs_full"]


def load_panel(ds, _cache={}):
    if "data" not in _cache:
        _cache["data"] = json.loads(PANEL.read_text())
    data = _cache["data"].get(ds)
    # panel CIs are of the full model's advantage: same zero-exclusion test as the plain difference
    return None if data is None else (data["values"], data["deltas"])


def cell(rows, deltas, name, key, scale, digits):
    if name not in rows:
        return None, False
    value = f"{rows[name][key] * scale:.{digits}f}"
    significant = False
    if name in deltas:
        lo, hi = deltas[name][key]["ci95"]
        significant = not (lo <= 0.0 <= hi)
    return value, significant


def best_values(rows, metrics, methods):
    """Best displayed value per metric among the methods shown."""
    best = {}
    for key, _, _, _, scale, digits, lower in metrics:
        shown = [round(rows[name][key] * scale, digits) for name, _, _ in methods if name in rows]
        if shown:
            best[key] = min(shown) if lower else max(shown)
    return best


def formatted(block, name, metric, latex):
    """Cell text: value, bold when best; Markdown adds the significance dagger."""
    _, _, rows, deltas, best = block
    key, _, _, _, scale, digits, _ = metric
    value, significant = cell(rows, deltas, name, key, scale, digits)
    if value is None:
        return "-" if latex else "–"
    bold = round(rows[name][key] * scale, digits) == best[key]
    if latex:
        return rf"\textbf{{{value}}}" if bold else value
    return (f"**{value}**" if bold else value) + ("†" if significant else "")


def tex_head(caption, label, n_columns):
    """Natural-width columns (no resize): the table keeps the body font scale and never wraps a header."""
    return [r"\begin{table*}[t]", r"\centering", rf"\caption{{{caption}}}", r"\vspace{-3mm}",
            rf"\label{{{label}}}", r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.06}",
            r"\small", rf"\begin{{tabular}}{{l*{{{n_columns}}}{{c}}}}", r"\toprule"]


def tex_tail():
    return [r"\bottomrule", r"\end{tabular}", r"\vspace{-0.6em}", r"\end{table*}"]


def tex_by_metric(blocks, metrics, methods, caption):
    """Rows = metrics, column groups = datasets, one column per method."""
    m = len(methods)
    lines = tex_head(caption, "tab:vc_ablation", m * len(blocks))
    lines += [rf"& \multicolumn{{{m}}}{{c}}{{{block[1]}}}" for block in blocks]
    lines[-1] += r" \\"
    lines += [rf"\cmidrule(lr){{{2 + i * m}-{1 + (i + 1) * m}}}" for i in range(len(blocks))]
    lines += [r"\textbf{Metrics}"] + ["& " + " & ".join(label for _, _, label in methods)] * len(blocks)
    lines[-1] += r" \\"
    lines += [r"\midrule", ""]
    for metric in metrics:
        lines.append(metric[2])
        lines += ["& " + " & ".join(formatted(block, name, metric, True) for name, _, _ in methods)
                  for block in blocks]
        lines[-1] += r" \\"
        lines.append("")
    return lines + tex_tail()


def tex_by_dataset(blocks, metrics, methods, caption):
    """Many methods: datasets as row groups, metrics as columns."""
    lines = tex_head(caption, "tab:vc_ablation_all", len(metrics))
    lines += [r"\textbf{Methods} & " + " & ".join(metric[3] for metric in metrics) + r" \\", r"\midrule"]
    for i, block in enumerate(blocks):
        if i:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{len(metrics) + 1}}}{{l}}{{\textit{{{block[1]}}}}} \\")
        for name, _, label in methods:
            lines.append(label + " & " + " & ".join(formatted(block, name, metric, True) for metric in metrics)
                         + r" \\")
    return lines + tex_tail()


def md_by_metric(blocks, metrics, methods):
    head = "| Metric | " + " | ".join(f"{block[0]} {label}" for block in blocks for _, label, _ in methods) + " |"
    lines = [head, "|---" * (len(blocks) * len(methods) + 1) + "|"]
    for metric in metrics:
        lines.append(f"| {metric[1]} | " + " | ".join(formatted(block, name, metric, False)
                                                     for block in blocks for name, _, _ in methods) + " |")
    return lines + [""]


def md_by_dataset(blocks, metrics, methods):
    lines = []
    for block in blocks:
        lines += [f"**{block[0]}**", "", "| Method | " + " | ".join(metric[1] for metric in metrics) + " |",
                  "|---" * (len(metrics) + 1) + "|"]
        lines += [f"| {label} | " + " | ".join(formatted(block, name, metric, False) for metric in metrics) + " |"
                  for name, label, _ in methods]
        lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", action="store_true", help="metrics from contact_metric_panel.py")
    ap.add_argument("--all_rows", action="store_true", help="also list the component ablations (*_all files)")
    args = ap.parse_args()
    metrics, loader, stem = (PANEL_METRICS, load_panel, "paper_table_panel") if args.panel else \
        (METRICS, load, "paper_table")
    methods = ALL_ROWS if args.all_rows else ROWS
    stem += "_all" if args.all_rows else ""

    blocks = []  # (Markdown name, LaTeX name, rows, deltas, best)
    for ds, name_md, name_tex in DATASETS:
        loaded = loader(ds)
        if loaded is not None:
            rows, deltas = loaded
            blocks.append((name_md, name_tex, rows, deltas, best_values(rows, metrics, methods)))

    md = ["# VC 模块消融：论文格式表" + ("（全部消融行）" if args.all_rows else "（IMUHOI 的 VC 对 IMUHOI++ 的 VC）"), "",
          "加粗：同一数据集内每项指标的最优值；†：与 IMUHOI++ 的差值 95% 配对 bootstrap 区间不含 0（LaTeX 版不标）。",
          "IMUHOI：把我们管线（IMUHOI++，即 Ours）的 VC 换成原版 IMUHOI 的 VC（主对比表中 IMUHOI 所用的同一个检查点），其余相同。"]
    if args.panel:
        md += ["Joint Acc：左手、右手、物体运动三个状态同时正确的帧比例；Seg-F1@50：手接触段按 IoU ≥ 0.5 匹配的分段 F1；"
               "Event F1：手接触起止在 ±10 帧内匹配的 F1（全部起止）。"]
    else:
        md += ["Event F1：手接触起止在 ±10 帧内匹配的 F1（A1 区间）。"]
    md.append("")
    caption_core = r"IMUHOI: our pipeline with the VC of IMUHOI. Best in \textbf{bold}."
    if args.all_rows:
        keys = {metric[0] for metric in metrics}
        legend = r"F1-L / F1-R / F1-Obj: left-hand / right-hand / object-motion F1; "
        legend += r"Acc: joint-state accuracy; Seg-F1: segmental F1@50; " if "acc_joint" in keys else ""
        legend += r"Evt-F1: contact-event F1. "
        md += md_by_dataset(blocks, metrics, methods)
        tex = tex_by_dataset(blocks, metrics, methods, r"Ablation of the VC module. " + legend + caption_core)
    else:
        md += md_by_metric(blocks, metrics, methods)
        tex = tex_by_metric(blocks, metrics, methods, r"Effect of the VC module. " + caption_core)
    (OUT / f"{stem}.md").write_text("\n".join(md) + "\n")
    (OUT / f"{stem}.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
