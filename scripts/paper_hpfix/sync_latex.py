#!/usr/bin/env python
"""Write the HP-fix tables and the intro headline numbers into docs/latex.tex.

Tables: each block (\\begin{table*} ... \\end{table*} holding the label) takes the table rows of its generated
counterpart (<batch>/results/paper/<label>.tex from make_tables.py; tab:drift from <batch>/results/drift/
paper_table.tex).  The two blocks are compared line by line after dropping blank lines; only table rows (lines with
'&') may differ, so captions, comments and the manuscript's blank-line layout stay as they are.  Any other difference
aborts without writing.

Headline: "reduces the object and hand--object errors of the preliminary version by X\\% and Y\\%" is the pooled
reduction 1 - sum_ds(IMUHOI++) / sum_ds(IMUHOI) over the five datasets, from the main-table runs of the batch
(the 2026-11-14 values 67.7 / 74.8 follow from the same formula on the original runs).

The manuscript is copied to docs/backup/ before it is changed.  Tables whose source is still missing are skipped.

    python scripts/paper_hpfix/sync_latex.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEX = ROOT / 'docs/latex.tex'
BATCH = ROOT / 'outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118'
PAPER = BATCH / 'results/paper'
SOURCES = {
    'tab:sota_object_metrics': PAPER / 'tab_sota_object_metrics.tex',
    'tab:sota_human_metrics': PAPER / 'tab_sota_human_metrics.tex',
    'tab:plug_backbone': PAPER / 'tab_plug_backbone.tex',
    'tab:vc_ablation': PAPER / 'tab_vc_ablation.tex',
    'tab:cross_dataset': PAPER / 'tab_cross_dataset.tex',
    'tab:ablation_heads': PAPER / 'tab_ablation_heads.tex',
    'tab:drift': BATCH / 'results/drift/paper_table.tex',
}
DATASETS = ('omomo', 'imhd', 'behave', 'hodome', 'pahoi')
HEADLINE = re.compile(r'(preliminary version by )(\d+\.\d)(\\% and )(\d+\.\d)(\\% on average)')


def table_span(text, label):
    for m in re.finditer(r'\\begin\{table\*\}.*?\\end\{table\*\}', text, flags=re.S):
        if f'\\label{{{label}}}' in m.group(0):
            return m.start(), m.end()
    raise SystemExit(f'{label}: no table block in {TEX}')


def merge(label, old, new):
    """Old block with its table rows taken from the new block; returns (block, changed line pairs)."""
    m = re.search(r'\\begin\{table\*\}.*?\\end\{table\*\}', new, flags=re.S)  # drop comments around the block
    if m is None:
        raise SystemExit(f'{label}: generated file holds no table block')
    old_lines, new_rows = old.split('\n'), [l for l in m.group(0).split('\n') if l.strip()]
    old_rows = [l for l in old_lines if l.strip()]
    if len(old_rows) != len(new_rows):
        raise SystemExit(f'{label}: {len(old_rows)} non-blank lines in the manuscript, {len(new_rows)} generated')
    changed = [(a, b) for a, b in zip(old_rows, new_rows) if a != b]
    bad = [(a, b) for a, b in changed if '&' not in a or '&' not in b or '\\caption' in a + b or '\\label' in a + b]
    if bad:
        raise SystemExit(f'{label}: non-row lines differ: {bad[:3]}')
    it = iter(new_rows)
    return '\n'.join(next(it) if l.strip() else l for l in old_lines), changed


def pooled_reduction():
    """(obj %, HOI %) = 1 - sum(IMUHOI++) / sum(IMUHOI) over the five datasets."""
    sums = {}
    for row in ('full', 'imuhoi'):
        for ds in DATASETS:
            run = BATCH / 'runs/main' / row / ds
            if not (run / 'job.done').is_file():
                return None
            res = json.loads((run / 'eval.json').read_text())['results'][ds]
            for key in ('obj_trans_err_fusion_refine', 'hoi_err_fusion'):
                sums[row, key] = sums.get((row, key), 0.0) + res[key]
    return tuple(100 * (1 - sums['full', k] / sums['imuhoi', k]) for k in ('obj_trans_err_fusion_refine', 'hoi_err_fusion'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    text = original = TEX.read_text()
    report = []
    for label, path in SOURCES.items():
        if not path.is_file():
            report.append(f'{label}: pending ({path.relative_to(ROOT)} missing)')
            continue
        s, e = table_span(text, label)
        block, changed = merge(label, text[s:e], path.read_text())
        text = text[:s] + block + text[e:]
        report.append(f'{label}: {len(changed)} rows changed')
    red = pooled_reduction()
    m = HEADLINE.search(text)
    if red is None:
        report.append('headline: main-table runs pending')
    elif m is None:
        raise SystemExit('headline sentence not found')
    else:
        new = f'{red[0]:.1f}', f'{red[1]:.1f}'
        text = text[:m.start()] + m.group(1) + new[0] + m.group(3) + new[1] + m.group(5) + text[m.end():]
        report.append(f'headline: {m.group(2)}/{m.group(4)} -> {new[0]}/{new[1]} '
                      f'(pooled {red[0]:.2f} / {red[1]:.2f} %)')
    print('\n'.join(report))
    if text == original:
        print('manuscript already up to date')
        return 0
    if args.dry_run:
        print('dry run: manuscript not written')
        return 0
    backup = ROOT / 'docs/backup' / f"latex.before_hpfix_{time.strftime('%Y%m%dT%H%M%S')}.tex"
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TEX, backup)
    tmp = TEX.with_suffix('.tex.tmp')
    tmp.write_text(text)
    tmp.replace(TEX)
    print(f'wrote {TEX.relative_to(ROOT)} (backup {backup.relative_to(ROOT)})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
