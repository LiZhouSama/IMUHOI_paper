#!/usr/bin/env python
"""Markdown tables of experiments/10_state_recovery_b3/README.md from one B3 result set.

The README tables (d20 contact recovery, IMUHOI++ - w/o state paired windows, window echo, next contact) were
written by hand on 2026-11-17.  This script regenerates them from the analysis outputs so that the HP-fix rerun can
replace them.  On the pre-fix outputs it reproduces 36 of the 38 README table rows verbatim; the other two differ
by 0.01 in the hand-computed 'mean r over the first second' (here: mean over events of the mean r over frames
1-30; OMOMO IMUHOI++ 0.0946 vs README 0.10, PAHOI w/o state 0.0249 vs 0.03).

    python scripts/paper_hpfix/b3_readme_tables.py --results experiments/10_state_recovery_b3 \
        --runs outputs/IMUHOI++/RNN_cano/state_recovery_b3_20261116/runs/main
    python scripts/paper_hpfix/b3_readme_tables.py --results <batch>/results/b3 --runs <batch>/b3_view/runs/main
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/state_recovery_b3'))
import analyze_b3 as A  # noqa: E402

DATASETS = (('omomo', 'OMOMO'), ('behave', 'BEHAVE'), ('imhd', 'IMHD'), ('hodome', 'HODome'), ('pahoi', 'PAHOI'))
ROWS = (('full', 'IMUHOI++'), ('imuhoi', 'IMU-HOI'), ('wo_state', 'w/o 状态建模'))


def f2(v):
    return '–' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.2f}'


def signed(v, digits=3):
    return f'{v:+.{digits}f}'.replace('-', '−')


def readme_numbers(runs):
    """Mean r over the first second and the echo peak, d20 contact events (same recipe as analyze_b3_hpfix.py)."""
    out = {}
    for ds, _ in DATASETS:
        for row, _ in ROWS:
            ev = [e for e in A.event_curves(Path(runs) / ds / f'{row}.npz', 300)
                  if e['variant'] == 'd20' and e['stratum'] == 'contact']
            med = np.nanmedian(np.stack([e['r'] for e in ev]), 0)
            out[ds, row] = dict(first=float(np.mean([np.nanmean(e['r'][1:31]) for e in ev])),
                                echo=float(np.nanmax(med[58:67])), r55=float(med[55]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', required=True, type=Path)
    ap.add_argument('--runs', required=True, type=Path, help='runs/main with <ds>/<row>.npz')
    args = ap.parse_args()
    summary = {(s['dataset'], s['row'], s['variant'], s['stratum']): s
               for s in json.loads((args.results / 'summary.json').read_text())}
    paired = json.loads((args.results / 'paired.json').read_text())
    nxt = {(s['dataset'], s['row']): s for s in json.loads((args.results / 'next_contact.json').read_text())}
    numbers = readme_numbers(args.runs)

    print('| 数据集 | 模型 | r(1 帧) | r(5 帧) | r(0.5 s) | r(1 s) | r(3 s) | r(10 s) | 降到 0.1 所需时间 | 前 1 s 平均 r | 前 1 s 平均多出的误差 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for ds, name in DATASETS:
        for i, (row, label) in enumerate(ROWS):
            s = summary[ds, row, 'd20', 'contact']
            r300 = s['r300_med'] if s['r300_n'] else None
            print(f"| {name if i == 0 else ''}{' ' if i == 0 else ''}| {label} | {f2(s['r1_med'])} | {f2(s['r5_med'])} | {f2(s['r15_med'])} | "
                  f"{f2(s['r30_med'])} | {f2(s['r90_med'])} | {f2(r300)} | {s['t10_med_s']:.2f} s | "
                  f"{numbers[ds, row]['first']:.2f} | {s['excess1s_cm'] + 0.0:.2f} cm |".replace('-0.00 cm', '0.00 cm'))
    print()
    print('| 数据集 | 接触中 0.5–1 s | 接触中 1–3 s | 接触中 3–10 s | 无接触 0.5–1 s | 无接触 1–3 s | 无接触 3–10 s |')
    print('|---|---|---|---|---|---|---|')
    for ds, name in DATASETS:
        cells = []
        for stratum in ('contact', 'free'):
            for window in ('r_0.5-1s', 'r_1-3s', 'r_3-10s'):
                p = [q for q in paired if q['dataset'] == ds and q['vs'] == 'wo_state' and q['stratum'] == stratum
                     and q['window'] == window]
                cells.append('–' if not p else f"{signed(p[0]['diff'])} [{signed(p[0]['lo'])}, {signed(p[0]['hi'])}]")
        print(f"| {name} | " + ' | '.join(cells) + ' |')
    print()
    print('| 数据集 | IMUHOI++ | IMU-HOI | w/o 状态建模 |')
    print('|---|---|---|---|')
    for ds, name in DATASETS:
        print(f"| {name} | " + ' | '.join(f"{numbers[ds, row]['echo']:.2f} ({numbers[ds, row]['r55']:.2f})"
                                           for row, _ in ROWS) + ' |')
    print()
    print('| 数据集 | 到达接触的事件数 | IMUHOI++ 接触前 → 接触后 1 s | IMU-HOI | w/o 状态建模 |')
    print('|---|---|---|---|---|')
    for ds, name in DATASETS:
        cells = [f"{nxt[ds, row]['r_before_contact']:.2f} → {nxt[ds, row]['r_1s_after_contact']:.2f}" for row, _ in ROWS]
        print(f"| {name} | {nxt[ds, 'full']['reached']} / {nxt[ds, 'full']['n']} | " + ' | '.join(cells) + ' |')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
