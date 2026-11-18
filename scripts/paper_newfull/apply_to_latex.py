#!/usr/bin/env python
"""Put the refreshed tables (results/paper/*.tex) and the headline percentages into docs/latex.tex.

Replaces each table* block by its \\label, adds a provenance comment above it, and updates the
"reduces the object and hand--object errors of the preliminary version by X\\% and Y\\%" sentence
(five-dataset mean error vs IMU-HOI 3-branch, the same rule that gave the old 66.0 / 73.0).
A byte copy of the original is saved first; the script refuses to run twice on the same text.

    python scripts/paper_newfull/apply_to_latex.py [--dry-run]
"""
from __future__ import annotations
import argparse
import difflib
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / 'outputs/IMUHOI++/RNN_cano/paper_newfull_20261113'
TEX = ROOT / 'docs/latex.tex'
BLOCKS = {'tab:sota_object_metrics': 'tab_sota_object_metrics', 'tab:sota_human_metrics': 'tab_sota_human_metrics',
          'tab:plug_backbone': 'tab_plug_backbone', 'tab:vc_ablation': 'tab_vc_ablation',
          'tab:cross_dataset': 'tab_cross_dataset', 'tab:ablation_heads': 'tab_ablation_heads'}
MARK = '% refreshed 2026-11-14 (new full v2c_lg_static_biclose, seed 42, final checkpoints):'
DS = ('omomo', 'imhd', 'behave', 'hodome', 'pahoi')


def block_span(text, label):
    at = text.index(rf'\label{{{label}}}')
    start = text.rindex(r'\begin{table*}', 0, at)
    return start, text.index(r'\end{table*}', at) + len(r'\end{table*}')


def headline():
    rows = json.loads((ROOT / 'outputs/Comparisons/all5_baselines_vs_imuhoi_20261023/metrics.json').read_text())
    imu = {r['dataset']: r for r in rows if r['method'] == 'IMUHOI (3-branch)'}
    new = {ds: json.loads((C / 'assets/full' / ds / 'reference.json').read_text())['results'][ds] for ds in DS}
    out = []
    for ours, theirs in (('obj_trans_err_fusion_refine', 'obj'), ('hoi_err_fusion', 'hoi')):
        out.append(100 * (1 - sum(new[d][ours] for d in DS) / sum(imu[d][theirs] for d in DS)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    original = TEX.read_text()
    if MARK in original:
        raise SystemExit('docs/latex.tex already refreshed; restore the backup first if you want to redo it')
    text = original
    for label, name in BLOCKS.items():
        new_block = (C / 'results/paper' / f'{name}.tex').read_text().rstrip('\n')
        s, e = block_span(text, label)
        note = f'{MARK} {label}; sources outputs/IMUHOI++/RNN_cano/paper_newfull_20261113/results/paper/sources.json\n'
        text = text[:s] + note + new_block + text[e:]
    obj, hoi = headline()
    pattern = r'by \d+\.\d\\% and \d+\.\d\\% on average'
    text, n = re.subn(pattern, lambda _m: f'by {obj:.1f}\\% and {hoi:.1f}\\% on average', text)
    if n != 1:
        raise SystemExit(f'headline sentence: {n} matches')
    diff = list(difflib.unified_diff(original.splitlines(), text.splitlines(), 'latex.tex (before)', 'latex.tex (after)',
                                     lineterm='', n=0))
    report = C / 'results/paper/latex_update.diff'
    report.write_text('\n'.join(diff) + '\n')
    print(f'headline: object {obj:.1f}%, hand-object {hoi:.1f}%; {len(diff)} diff lines -> {report.relative_to(ROOT)}')
    if args.dry_run:
        return 0
    stamp = datetime.now().strftime('%Y%m%dT%H%M%S')
    backup = C / 'results/paper' / f'latex.before_{stamp}.tex'
    backup.write_bytes(TEX.read_bytes())
    assert hashlib.sha256(backup.read_bytes()).hexdigest() == hashlib.sha256(original.encode()).hexdigest()
    TEX.write_text(text)
    print('backup', backup.relative_to(ROOT), '| updated docs/latex.tex')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
