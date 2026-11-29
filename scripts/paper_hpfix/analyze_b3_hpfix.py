#!/usr/bin/env python
"""fig:perturbation (B3 state recovery) from the HP-fix batch.

Same steps as scripts/state_recovery_b3 on 2026-11-16/17, on runs/b3__<row>__<ds>/<row>.npz and
runs/b3mech__<probe>__<ds>/full.npz (original event specs reused; they depend only on GT contact):
  0. view <batch>/b3_view/runs/{main,mech_<probe>}/<ds>/<row>.npz
  1. baseline reproduction: unperturbed rows vs the per-sequence records of the new main / ablation runs
  2. analyze_b3.py      -> <batch>/results/b3/{summary.*, paired.json, next_contact.json, recovery_d20.*, ...}
  3. plot_paper.py      -> <batch>/results/b3/{perturbation_recovery.*, perturbation_filter.*, paper_curves.json}
  4. analyze_mechanism.py -> <batch>/results/b3/mechanism.md
  5. README numbers without a script (mean r over the first second, echo table) -> <batch>/results/b3/readme_numbers.json

    python scripts/paper_hpfix/analyze_b3_hpfix.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / 'outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118'
VIEW = BATCH / 'b3_view'
OUT = BATCH / 'results/b3'
DATASETS = ('omomo', 'behave', 'imhd', 'hodome', 'pahoi')
ROWS = ('full', 'imuhoi', 'wo_state')
PROBES = ('nofilter', 'nofeedback', 'bothoff')


def link(target, name):
    name.parent.mkdir(parents=True, exist_ok=True)
    if name.is_symlink() or name.exists():
        name.unlink()
    os.symlink(os.path.relpath(target, name.parent), name)


def main():
    pairs = [(BATCH / 'runs' / f'b3__{row}__{ds}' / f'{row}.npz', VIEW / 'runs/main' / ds / f'{row}.npz')
             for ds in DATASETS for row in ROWS]
    pairs += [(BATCH / 'runs' / f'b3mech__{probe}__{ds}' / 'full.npz', VIEW / f'runs/mech_{probe}' / ds / 'full.npz')
              for ds in ('hodome', 'behave') for probe in PROBES]
    missing = [str(t) for t, _ in pairs if not (t.is_file() and (t.parent / 'job.done').is_file())]
    if missing:
        raise SystemExit(f'pending: {missing}')
    for target, name in pairs:
        link(target, name)
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. baseline reproduction against the new main-table / ablation per-sequence records
    ref = {'full': 'runs/main/full/{ds}/records.json', 'imuhoi': 'runs/main/imuhoi/{ds}/records.json',
           'wo_state': 'runs/abl/wo_state/{ds}/records.json'}
    check = {}
    for ds in DATASETS:
        for row in ROWS:
            z = np.load(VIEW / 'runs/main' / ds / f'{row}.npz')
            recs = {r['seq_name']: r for r in json.loads((BATCH / ref[row].format(ds=ds)).read_text())['datasets'][ds]}
            d_obj, d_hoi = [], []
            for i, (kind, seq) in enumerate(zip(z['rows/kind'], z['rows/seq'])):
                if kind != 'baseline':
                    continue
                r = recs[str(seq)]
                d_obj.append(abs(z['rows/obj_err_seq_cm'][i] - r['obj_trans_err_fusion_published_cm']))
                if r.get('hoi_err_fusion_cm') is not None and np.isfinite(z['rows/hoi_err_seq_cm'][i]):
                    d_hoi.append(abs(z['rows/hoi_err_seq_cm'][i] - r['hoi_err_fusion_cm']))
            check[f'{ds}/{row}'] = dict(n=len(d_obj), max_obj=float(max(d_obj)), max_hoi=float(max(d_hoi)) if d_hoi else None)
            print(f"{ds:7s} {row:8s} n={len(d_obj):4d} max|dObj|={max(d_obj):.4f} "
                  f"max|dHOI|={max(d_hoi) if d_hoi else float('nan'):.4f}", flush=True)
    (OUT / 'baseline_check.json').write_text(json.dumps(check, indent=1) + '\n')

    sys.path.insert(0, str(ROOT / 'scripts/state_recovery_b3'))
    argv = sys.argv
    import analyze_b3 as A
    A.CAMPAIGN = VIEW
    sys.argv = ['analyze_b3.py', '--tag', 'main', '--out', str(OUT), '--plot']
    A.main()
    import plot_paper
    sys.argv = ['plot_paper.py', '--tag', 'main', '--out', str(OUT)]
    plot_paper.main()
    import analyze_mechanism as M
    M.RUNS = A.CAMPAIGN / 'runs'
    sys.argv = ['analyze_mechanism.py', '--out', str(OUT / 'mechanism.md')]
    M.main()
    sys.argv = argv

    # 5. README numbers that no script generated before (recipes reproduce the pre-fix README on the old data)
    numbers = {}
    for ds in DATASETS:
        for row in ROWS:
            ev = [e for e in A.event_curves(A.CAMPAIGN / 'runs/main' / ds / f'{row}.npz', 300)
                  if e['variant'] == 'd20' and e['stratum'] == 'contact']
            if not ev:
                continue
            first_second = float(np.mean([np.nanmean(e['r'][1:31]) for e in ev]))
            med = np.nanmedian(np.stack([e['r'] for e in ev]), 0)
            numbers[f'{ds}/{row}'] = dict(n_events=len(ev), mean_r_first_1s=first_second,
                                          echo_max_58_66=float(np.nanmax(med[58:67])), r_at_55=float(med[55]))
    (OUT / 'readme_numbers.json').write_text(json.dumps(numbers, indent=1) + '\n')
    print('B3 analysis written to', OUT, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
