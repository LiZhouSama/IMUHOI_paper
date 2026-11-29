#!/usr/bin/env python3
"""Replace every PAHOI cell of the manuscript tables by the PAHOI-fix results (fixed object alignment).

Only the PAHOI column group of each table changes.  Before a cell is replaced, its current value must equal the
evaluation that produced it (paper_hpfix / Comparisons / plug-in originals), so a row is never mapped to the wrong
source; bold marks are recomputed with the manuscript's rules (column minimum; plug-in table: better of each pair).
The intro percentages (pooled 1 - sum(IMUHOI++) / sum(IMUHOI) over the five datasets) are recomputed too.

    python scripts/pahoifix/make_tables_pahoi.py [--self-test]      # writes outputs/pahoifix_20261120/paper/
    python scripts/pahoifix/make_tables_pahoi.py --apply             # + writes docs/latex.tex (backup first)

--self-test feeds the original evaluations in as "new" values: the tables must come out unchanged.
--imuhoi-run / --ourvc-run s43|s44 take the IMUHOI / Our VC + IMUHOI OT rows from the extra-seed retrain of that
row (evals/diag/<run>/pahoi) instead of the protocol seed 42; the seed-42 runs of both three-branch OT rows
collapsed onto the IMU branch on the fixed data.  The choice applies to every table and to the intro percentage.
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
MAIN = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
sys.path.insert(0, str(MAIN / "scripts/paper_newfull"))
import make_paper_tables as M  # noqa: E402

TEX = MAIN / "docs/latex.tex"
CAMP = WS / "outputs/pahoifix_20261120"
OUT = CAMP / "paper"
HPFIX = MAIN / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118"
OLD_COMP = MAIN / "outputs/Comparisons/all4_cano_20261023/pahoi"
OLD_PLUG = MAIN / "outputs/IMUHOI++/RNN_cano/paper_newfull_20261113/server_results/train"
OBJ, HOI, OJIT, ANG, POS, ROOTE, JIT, BI_HOI = M.OBJ, M.HOI, M.OJIT, M.ANG, M.POS, M.ROOTE, M.JIT, M.BI_HOI
METHODS = M.METHODS  # label -> method id
PAHOI = M.ORDER.index("pahoi")
# Comparisons eval keys of each paper metric
BASE_KEYS = {OBJ: "obj_err_cm", HOI: "hoi_err_cm", OJIT: "obj_trans_jitter_mm_frame2", ANG: "human_ang_err_deg",
             POS: "human_pos_err_cm", ROOTE: "root_trans_err_cm", JIT: "human_jitter_mm_frame2"}
CHANGES, SOURCES = [], {}
NEW_RUN = {}  # paper row -> evals/diag run that represents it (set from --imuhoi-run / --ourvc-run)
ALLOW_PENDING, PENDING = [False], []  # --allow-pending: rows without a new evaluation keep their value (preview)


def ours_eval(kind: str, row: str, old: bool) -> dict:
    if old:
        path = HPFIX / "runs" / kind / row / "pahoi" / "eval.json" if row else HPFIX / "runs" / kind / "pahoi" / "eval.json"
    elif row in NEW_RUN:
        path = CAMP / "evals/diag" / NEW_RUN[row] / "pahoi" / "eval.json"
    else:
        path = CAMP / "evals" / kind / row / "pahoi" / "eval.json" if row else CAMP / "evals" / kind / "pahoi" / "eval.json"
    SOURCES[f"{'old' if old else 'new'}:{kind}/{row}"] = str(path)
    return json.loads(path.read_text())["results"]["pahoi"]


def baseline_eval(method: str, old: bool) -> dict:
    root = OLD_COMP if old else CAMP / "comparisons/pahoi"
    name = "eval_pahoi_test_online_gtroot.json" if method == "dip18" else "eval_pahoi_test_online.json"
    path = root / method / name
    SOURCES[f"{'old' if old else 'new'}:baseline/{method}"] = str(path)
    metrics = json.loads(path.read_text())["metrics"]
    out = {k: metrics[v] for k, v in BASE_KEYS.items()}
    if method == "dip18":
        out[ROOTE] = None  # ground-truth root translation, shown as '-'
    return out


def plugin_eval(method: str, old: bool) -> dict:
    if old:
        path = OLD_PLUG / f"plugin_pahoi_{method}_s42/v2c_lg_static_biclose/eval_pahoi_final.json"
    else:
        path = CAMP / "evals/plugin" / method / "pahoi/eval.json"
    SOURCES[f"{'old' if old else 'new'}:plugin/{method}"] = str(path)
    out = json.loads(path.read_text())["results"]["pahoi"]
    if method == "dip18":
        out = dict(out, **{ROOTE: None})
    return out


def row_source(table: str, name: str):
    """(callable(old) -> dict, keys) for a table row name."""
    n = name.strip()
    base = re.fullmatch(r"(DIP|TIP|TransPose|GlobalPose)\*", n)
    plug = re.fullmatch(r"(DIP|TIP|TransPose|GlobalPose)\* \+\s+Plug-in", n)
    if base:
        return (lambda old, m=METHODS[base.group(1)]: baseline_eval(m, old))
    if plug:
        return (lambda old, m=METHODS[plug.group(1)]: plugin_eval(m, old))
    if re.fullmatch(r"IMUHOI", n):
        return lambda old: ours_eval("main", "imuhoi", old)
    if n.startswith("IMUHOI VC + Our OT"):
        return lambda old: ours_eval("main", "imuhoivc", old)
    if n.startswith("Our VC + IMUHOI OT"):
        return lambda old: ours_eval("main", "ourvc_imuhoiot", old)
    if "IMUHOI++" in n:
        return lambda old: ours_eval("main", "full", old)
    if n.startswith("w/o adaptive expert fusion"):
        return lambda old: ours_eval("abl", "wo_fusion", old)
    if n.startswith("w/o object-state modelling"):
        return lambda old: ours_eval("abl", "wo_state", old)
    raise ValueError(f"{table}: no PAHOI source for row {n!r}")


def fmt(v):
    return "-" if v is None else f"{v:.2f}"


def pahoi_cells(text, label, keys, bold_rule, self_test):
    s, e = M.table_block(text, label)
    head, items, tail = M.parse_rows(text[s:e])
    g = len(keys)
    for k, it in enumerate(items):
        if it == r"\midrule":
            continue
        name, cells = it
        src = row_source(label, name)
        old = src(True)
        try:
            new = src(self_test)
        except FileNotFoundError:
            if not ALLOW_PENDING[0]:
                raise
            new = old
            PENDING.append(f"{label} / {M.strip(name)}")
        cur = cells[g * PAHOI:g * (PAHOI + 1)]
        for key, c in zip(keys, cur):
            if M.strip(c) != fmt(old[key]):
                raise ValueError(f"{label}/{name.strip()}/{key}: manuscript {c} != original evaluation {fmt(old[key])}")
        new_cells = [fmt(new[key]) for key in keys]
        for key, a, b in zip(keys, cur, new_cells):
            CHANGES.append((label, M.strip(name), key, M.strip(a), b))
        items[k] = (name, cells[:g * PAHOI] + new_cells + cells[g * (PAHOI + 1):])
    rows = [it for it in items if it != r"\midrule"]
    bold = bold_rule(rows) if bold_rule else M.column_min_bold(rows)
    return s, e, edit_group_lines(text[s:e], rows, g, bold, label)


def edit_group_lines(block, rows, g, bold, label):
    """Rewrite only the PAHOI cell line of every row; every other byte of the table stays as it is.

    Each row is a name line followed by one '&' line per dataset group.  The bold marks the rule gives for the
    other groups must equal the manuscript's (a consistency check of the rule and the row parsing)."""
    lines = block.split("\n")
    start = next(i for i, l in enumerate(lines) if l.strip() == r"\midrule") + 1
    r, group = -1, 0
    for i in range(start, len(lines)):
        s = lines[i].strip()
        if s.startswith(r"\bottomrule"):
            break
        if not s or s == r"\midrule":
            continue
        if not s.startswith("&"):
            r += 1
            group = 0
            continue
        cells = rows[r][1][g * group:g * (group + 1)]
        shown = [rf"\textbf{{{c}}}" if c not in ("-", "--") and bold(r, g * group + j) else c
                 for j, c in enumerate(cells)]
        if group == PAHOI:
            end = r" \\" if s.endswith("\\\\") else ""
            lines[i] = lines[i][:len(lines[i]) - len(lines[i].lstrip())] + "& " + " & ".join(shown) + end
        else:
            current = [c.strip().rstrip("\\").strip() for c in s[1:].split("&")]
            if current != shown:
                raise ValueError(f"{label}: bold rule disagrees with the manuscript in row {rows[r][0].strip()!r}, "
                                 f"group {group}: {current} vs {shown}")
        group += 1
    return "\n".join(lines)


def plug_bold(rows):
    names = [n for n, _ in rows]

    def bold(i, j):  # better of each (X*, X* + Plug-in) pair; the reference row is never bold
        name = names[i]
        if "Plug-in" in name:
            partner = names.index(name.split("+")[0].strip())
        elif name.rstrip("*").strip() in METHODS or name.endswith("*"):
            partner = next(k for k, n in enumerate(names) if "Plug-in" in n and n.startswith(name.split()[0]))
        else:
            return False
        a, b = M.number(rows[i][1][j]), M.number(rows[partner][1][j])
        return a is not None and b is not None and round(a, 2) <= round(b, 2)
    return bold


def cross_block(text, self_test):
    s, e = M.table_block(text, "tab:cross_dataset")
    block = text[s:e]
    keys = (OBJ, HOI, POS, ANG, ROOTE, JIT, OJIT)
    old, new = ours_eval("cross", "", True), ours_eval("cross", "", self_test)
    line = re.search(r"^PAHOI &[^\n]*\\\\$", block, flags=re.M)
    cur = [M.strip(c) for c in line.group(0).split("&")[1:]]
    for key, c in zip(keys, cur):
        if c != fmt(old[key]):
            raise ValueError(f"tab:cross_dataset/PAHOI/{key}: manuscript {c} != original {fmt(old[key])}")
    for key, c in zip(keys, cur):
        CHANGES.append(("tab:cross_dataset", "PAHOI", key, c, fmt(new[key])))
    new_line = "PAHOI & " + " & ".join(fmt(new[k]) for k in keys) + r" \\"
    return s, e, block[:line.start()] + new_line + block[line.end():]


def vc_block(text, self_test):
    """tab:vc_ablation from the contact panel: four datasets from paper_hpfix, PAHOI recomputed."""
    s, e = M.table_block(text, "tab:vc_ablation")
    src = HPFIX / "results/contact_panel/paper_table_panel.tex" if self_test else CAMP / "contact_panel/paper_table_panel.tex"
    SOURCES["vc_panel"] = str(src)
    old_caption = re.search(r"\\caption\{.*?\}\n", text[s:e], flags=re.S).group(0)
    new = re.sub(r"\\caption\{.*?\}\n", lambda _m: old_caption, src.read_text().strip(), count=1, flags=re.S)
    return s, e, new


def headline(text, self_test):
    """Intro: pooled object / HOI reduction of IMUHOI++ vs IMUHOI over the five datasets."""
    sums = {}
    for row, kind in (("full", "ours"), ("imuhoi", "base")):
        for key in (OBJ, HOI):
            total = 0.0
            for ds in M.ORDER:
                if ds == "pahoi":
                    v = ours_eval("main", row, True if self_test else False)[key]
                else:
                    v = json.loads((HPFIX / "runs/main" / row / ds / "eval.json").read_text())["results"][ds][key]
                total += v
            sums[(kind, key)] = total
    obj = 100 * (1 - sums[("ours", OBJ)] / sums[("base", OBJ)])
    hoi = 100 * (1 - sums[("ours", HOI)] / sums[("base", HOI)])
    pattern = r"by (\d+\.\d)\\% and (\d+\.\d)\\% on average"
    m = re.search(pattern, text)
    if not m:
        raise ValueError("intro percentage sentence not found")
    CHANGES.append(("intro", "pooled reduction", "obj/HOI", f"{m.group(1)}/{m.group(2)}", f"{obj:.1f}/{hoi:.1f}"))
    return m.start(), m.end(), f"by {obj:.1f}\\% and {hoi:.1f}\\% on average"


def claims(text):
    """'lowest hand-object and root-translation errors on all five benchmarks' vs the external rows + IMUHOI."""
    out = []
    for label, keys, metric_names in (("tab:sota_object_metrics", (OBJ, HOI, OJIT), ("Obj", "HOI", "Jitter")),
                                      ("tab:sota_human_metrics", (ANG, POS, ROOTE, JIT), ("Ang", "Pos", "Root", "Jitter"))):
        s, e = M.table_block(text, label)
        _, items, _ = M.parse_rows(text[s:e])
        rows = [it for it in items if it != r"\midrule"]
        g = len(keys)
        for j, metric in enumerate(metric_names):
            col = g * PAHOI + j
            vals = [(M.strip(n), M.number(c[col])) for n, c in rows]
            vals = [(n, v) for n, v in vals if v is not None]
            best = min(vals, key=lambda t: t[1])
            ours = next(v for n, v in vals if "IMUHOI++" in n)
            out.append(f"{label} PAHOI {metric}: best {best[0]} {best[1]:.2f}; IMUHOI++ {ours:.2f}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--imuhoi-run", choices=("s42", "s43", "s44"), default="s42")
    ap.add_argument("--ourvc-run", choices=("s42", "s43", "s44"), default="s42")
    ap.add_argument("--allow-pending", action="store_true",
                    help="preview: rows whose new evaluation does not exist yet keep their manuscript value")
    args = ap.parse_args()
    ALLOW_PENDING[0] = args.allow_pending
    if args.self_test and (args.imuhoi_run != "s42" or args.ourvc_run != "s42"):
        raise SystemExit("--self-test compares the original runs; it takes no seed choice")
    if args.imuhoi_run != "s42":
        NEW_RUN["imuhoi"] = f"imuhoi3b_{args.imuhoi_run}"
    if args.ourvc_run != "s42":
        NEW_RUN["ourvc_imuhoiot"] = f"ourvc_imuhoiot_{args.ourvc_run}"
    text = TEX.read_text()
    edits = []
    edits.append(pahoi_cells(text, "tab:sota_object_metrics", (OBJ, HOI, OJIT), None, args.self_test))
    edits.append(pahoi_cells(text, "tab:sota_human_metrics", (ANG, POS, ROOTE, JIT), None, args.self_test))
    edits.append(pahoi_cells(text, "tab:plug_backbone", (OBJ, HOI, POS, ROOTE), plug_bold, args.self_test))
    edits.append(vc_block(text, args.self_test))
    edits.append(cross_block(text, args.self_test))
    edits.append(pahoi_cells(text, "tab:ablation_heads", (OBJ, HOI, BI_HOI, OJIT), None, args.self_test))
    edits.append(headline(text, args.self_test))
    new_text = text
    for s, e, rep in sorted(edits, key=lambda t: -t[0]):  # back to front keeps offsets valid
        new_text = new_text[:s] + rep + new_text[e:]
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "selftest" if args.self_test else "pahoifix" + "".join(f"_{r}-{v.rsplit('_', 1)[1]}" for r, v in NEW_RUN.items())
    if PENDING:
        tag += "_preview"
    (OUT / f"latex.{tag}.tex").write_text(new_text)
    md = ["# PAHOI cells: original -> PAHOI fix", ""]
    md += [f"Three-branch OT rows: IMUHOI from {NEW_RUN.get('imuhoi', 'seed 42 (protocol)')}, Our VC + IMUHOI OT "
           f"from {NEW_RUN.get('ourvc_imuhoiot', 'seed 42 (protocol)')}.", ""]
    md += ["| Table | Row | Metric | Before | After |", "|---|---|---|---|---|"]
    md += [f"| {t} | {r} | {k} | {a} | {b} |" for t, r, k, a, b in CHANGES]
    if PENDING:
        md += ["", f"## Pending rows (old values kept): {len(PENDING)}", ""] + [f"- {r}" for r in PENDING]
    md += ["", "## Ranking checks (PAHOI columns after the update)", ""] + [f"- {c}" for c in claims(new_text)]
    (OUT / f"changes.{tag}.md").write_text("\n".join(md) + "\n")
    (OUT / f"sources.{tag}.json").write_text(json.dumps(SOURCES, indent=1) + "\n")
    changed = sum(1 for _, _, _, a, b in CHANGES if a != b)
    print(f"{tag}: {len(CHANGES)} cells checked, {changed} changed; tables identical to manuscript: {new_text == text}")
    if args.apply:
        if PENDING:
            raise SystemExit(f"--apply refused: {len(PENDING)} rows have no new evaluation yet")
        if args.self_test:
            raise SystemExit("--apply with --self-test is not allowed")
        stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        backup = MAIN / f"docs/backup/latex.before_pahoifix_{stamp}.tex"
        shutil.copy2(TEX, backup)
        if TEX.read_text() != text:
            raise SystemExit("docs/latex.tex changed while the tables were built; rerun")
        TEX.write_text(new_text)
        print(f"applied to {TEX} (backup {backup})")


if __name__ == "__main__":
    main()
