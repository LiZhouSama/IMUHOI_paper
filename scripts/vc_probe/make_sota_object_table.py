#!/usr/bin/env python3
"""Object-centric comparison table (paper Table 1) with the two VC / OT cross rows (2026-11-08).

External baselines (DIP*, TIP*, TransPose*, GlobalPose*) are the published values of the paper's table
(outputs/Comparisons/all5_baselines_vs_imuhoi_20261023); IMUHOI, the two cross rows and IMUHOI++ are read from their
best-checkpoint eval JSONs (unified 7/3 protocol, seed-42 test noise).  The cross rows swap one module and retrain
the rest with the recipe of the pipeline that keeps its OT:
  IMUHOI VC + Our OT   run_ablation.sh <ds> imuhoivc        (VC-IMUHOI checkpoint, our OT + joint VC+OT)
  Our VC + IMUHOI OT   run_ablation.sh <ds> ourvc_imuhoiot  (our v5ar VC frozen, three-branch OT + joint HP+OT)
Best (lowest) value of every column over all rows in bold.

    python scripts/vc_probe/make_sota_object_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs/IMUHOI++/RNN_cano"
OUT = ROOT / "experiments/06_vc_module_ablation/sota_object_table.tex"
DATASETS = ("omomo", "imhd", "behave", "hodome", "pahoi")  # column order of the paper's table
ABL = {"omomo": "vc_ablation_omomo_20261030", "behave": "vc_ablation_behave_20261031",
       "imhd": "vc_ablation_imhd_20261101", "pahoi": "vc_ablation_pahoi_20261101", "hodome": "vc_ablation_hodome_20261101"}
IMUHOI3B = {"omomo": "imuhoi3b_20261012_omomo_unified/vc_imuhoi_ot_3branch",
            "behave": "imuhoi3b_20261008_behave/vc_imuhoi_ot_3branch",
            **{ds: f"remaining3_v5ar_vs_imuhoi3b_20261010/{ds}/imuhoi3b/vc_imuhoi_ot_3branch"
               for ds in ("imhd", "pahoi", "hodome")}}
# (Obj Err, HOI Err, Jitter) per dataset in DATASETS order, as published in the paper's table
EXTERNAL = (
    ("DIP*", ((66.63, 68.61, 1.90), (274.25, 269.31, 10.04), (88.10, 95.99, 2.05), (162.36, 171.92, 2.08),
              (26.61, 31.42, 1.05))),
    ("TIP*", ((34.64, 35.81, 1.44), (276.28, 263.04, 6.32), (126.25, 134.08, 1.47), (198.22, 206.24, 1.58),
              (14.97, 17.97, 0.95))),
    ("TransPose*", ((26.24, 33.15, 1.36), (356.46, 355.15, 7.74), (84.91, 100.96, 1.54), (169.37, 178.94, 1.44),
                    (12.77, 23.59, 1.02))),
    ("GlobalPose*", ((18.91, 20.51, 1.80), (266.77, 258.18, 9.26), (83.90, 97.58, 2.40), (116.14, 128.71, 2.33),
                     (8.71, 12.05, 1.58))),
)
KEYS = ("obj_trans_err_fusion_refine", "hoi_err_fusion", "obj_jitter")


def ours(path, ds):
    res = json.loads(path.read_text())["results"][ds]
    return tuple(round(res[k], 2) for k in KEYS)


def main():
    rows = [(name, list(vals)) for name, vals in EXTERNAL]
    rows.append(("IMUHOI", [ours(RUNS / IMUHOI3B[ds] / f"eval_{ds}_best.json", ds) for ds in DATASETS]))
    rows.append(("IMUHOI VC + Our OT",
                 [ours(RUNS / ABL[ds] / "imuhoivc" / "eval_dump.json", ds) for ds in DATASETS]))
    rows.append(("Our VC + IMUHOI OT",
                 [ours(RUNS / ABL[ds] / "ourvc_imuhoiot" / "eval_dump.json", ds) for ds in DATASETS]))
    rows.append((r"\textbf{IMUHOI++}", [ours(RUNS / ABL[ds] / "full" / "eval_dump.json", ds) for ds in DATASETS]))
    best = [[min(r[1][d][m] for r in rows) for m in range(3)] for d in range(len(DATASETS))]

    def fmt(d, m, v):
        return rf"\textbf{{{v:.2f}}}" if v == best[d][m] else f"{v:.2f}"

    lines = [
        "% ---------------- Table 1: Object-centric metrics ----------------",
        "% uniform column widths: tweak \\cw if needed",
        r"\newcommand{\cw}{0.88cm}                 % each metric column width",
        r"\newcommand{\mw}{1.5cm}                  % Methods column width",
        r"\newcolumntype{C}{>{\centering\arraybackslash}m{\cw}}",
        r"\newcolumntype{L}{>{\raggedright\arraybackslash}m{\mw}}",
        "",
        r"\begin{table*}[t]", r"\centering",
        r"\renewcommand{\mw}{3.1cm}  % wider Methods column in this table only (the cross rows' names)",
        r"\caption{Comparison of object-centric performance on five HOI datasets. Numbers are lower-is-better. "
        r"Best in \textbf{bold}.}",
        r"\vspace{-3mm}", r"\label{tab:sota_object_metrics}", r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.06}", r"\scriptsize", r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{L*{15}{C}}", r"\toprule",
        r"& \multicolumn{3}{c}{OMOMO} & \multicolumn{3}{c}{$IMHD^{2}$} & \multicolumn{3}{c}{BEHAVE} & "
        r"\multicolumn{3}{c}{HODOME} & \multicolumn{3}{c}{PAHOI} \\",
        r"\cmidrule(lr){2-4}", r"\cmidrule(lr){5-7}", r"\cmidrule(lr){8-10}", r"\cmidrule(lr){11-13}",
        r"\cmidrule(lr){14-16}", r"\textbf{Methods}"] + ["& Obj Err & HOI Err & Jitter"] * 4 + [
        r"& Obj Err & HOI Err & Jitter \\", r"\midrule", ""]
    for i, (name, vals) in enumerate(rows):
        if name == "IMUHOI VC + Our OT":
            lines.append(r"\midrule")
        lines.append(name)
        cells = ["& " + " & ".join(fmt(d, m, vals[d][m]) for m in range(3)) for d in range(len(DATASETS))]
        cells[-1] += r" \\"
        lines += cells + [""]
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\vspace{-0.6em}", r"\end{table*}"]
    OUT.write_text("\n".join(lines) + "\n")
    for name, vals in rows[4:]:
        print(f"{name:22s}", "  ".join("/".join(f"{x:.2f}" for x in v) for v in vals))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
