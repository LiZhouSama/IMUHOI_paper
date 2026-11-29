#!/usr/bin/env python
"""fig:perturbation (B3 state recovery) with the PAHOI rows of the PAHOI fix campaign (2026-11-20).

Same steps as scripts/paper_hpfix/analyze_b3_hpfix.py.  The view takes OMOMO / BEHAVE / IMHD / HODOME and the
mechanism probes from the HP-fix batch of the main tree, and PAHOI from this campaign: runs on the fixed corpus,
retrained checkpoints, events re-drawn from the fixed GT (outputs/pahoifix_20261120/specs_b3/pahoi.json).

    python scripts/pahoifix/analyze_b3_pahoifix.py              # -> outputs/pahoifix_20261120/paper/b3
    python scripts/pahoifix/analyze_b3_pahoifix.py --self-test  # PAHOI from the HP-fix batch as well; every output
                                                                 # must equal the published results/b3
    python scripts/pahoifix/analyze_b3_pahoifix.py --imuhoi-run s43   # PAHOI IMUHOI row from the extra-seed retrain
                                                                       # (same choice as make_tables_pahoi.py)
"""
from __future__ import annotations

import filecmp
import json
import os
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
MAIN = Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI')
BATCH = MAIN / 'outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118'
CAMP = WS / 'outputs/pahoifix_20261120'
DATASETS = ('omomo', 'behave', 'imhd', 'hodome', 'pahoi')
ROWS = ('full', 'imuhoi', 'wo_state')
PROBES = ('nofilter', 'nofeedback', 'bothoff')
REF = {'full': 'main/full/{ds}/records.json', 'imuhoi': 'main/imuhoi/{ds}/records.json',
       'wo_state': 'abl/wo_state/{ds}/records.json'}


def link(target, name):
    name.parent.mkdir(parents=True, exist_ok=True)
    if name.is_symlink() or name.exists():
        name.unlink()
    os.symlink(target, name)


def sources(ds, row, self_test, imuhoi_run='s42'):
    """(npz, done marker, per-sequence records of the matching main-table / ablation run)."""
    if ds == 'pahoi' and row == 'imuhoi' and imuhoi_run != 's42' and not self_test:
        run = f'imuhoi3b_{imuhoi_run}'
        return (CAMP / 'evals/diag' / f'{run}_b3' / 'imuhoi.npz', CAMP / 'local/state' / f'eval_diag_{run}_b3.done',
                CAMP / 'evals/diag' / run / 'pahoi/records.json')
    if ds == 'pahoi' and not self_test:
        return (CAMP / 'evals' / f'b3__{row}__pahoi' / f'{row}.npz',
                CAMP / 'local/state' / f'eval_b3__{row}__pahoi.done', CAMP / 'evals' / REF[row].format(ds=ds))
    run = BATCH / 'runs' / f'b3__{row}__{ds}'
    return run / f'{row}.npz', run / 'job.done', BATCH / 'runs' / REF[row].format(ds=ds)


def main():
    self_test = '--self-test' in sys.argv[1:]
    imuhoi_run = sys.argv[sys.argv.index('--imuhoi-run') + 1] if '--imuhoi-run' in sys.argv else 's42'
    if imuhoi_run not in ('s42', 's43', 's44') or (self_test and imuhoi_run != 's42'):
        raise SystemExit(f'bad --imuhoi-run {imuhoi_run}')
    tag = 'b3_selftest' if self_test else 'b3' + ('' if imuhoi_run == 's42' else f'_imuhoi-{imuhoi_run}')
    out = CAMP / 'paper' / tag
    view = CAMP / 'paper' / f'{tag}_view' if tag != 'b3' else CAMP / 'paper' / 'b3_view'
    if self_test:
        view = CAMP / 'paper' / 'b3_view_selftest'
    pairs, records = [], {}
    for ds in DATASETS:
        for row in ROWS:
            npz, done, rec = sources(ds, row, self_test, imuhoi_run)
            pairs.append((npz, done, view / 'runs/main' / ds / f'{row}.npz'))
            records[(ds, row)] = rec
    for ds in ('hodome', 'behave'):
        for probe in PROBES:
            run = BATCH / 'runs' / f'b3mech__{probe}__{ds}'
            pairs.append((run / 'full.npz', run / 'job.done', view / f'runs/mech_{probe}' / ds / 'full.npz'))
    missing = [str(npz) for npz, done, _ in pairs if not (npz.is_file() and done.is_file())]
    if missing:
        raise SystemExit(f'pending: {missing}')
    for npz, _, name in pairs:
        link(npz, name)
    out.mkdir(parents=True, exist_ok=True)

    # 1. unperturbed rows reproduce the per-sequence records of the matching main-table / ablation runs
    check = {}
    for ds in DATASETS:
        for row in ROWS:
            z = np.load(view / 'runs/main' / ds / f'{row}.npz')
            recs = {r['seq_name']: r for r in json.loads(records[(ds, row)].read_text())['datasets'][ds]}
            d_obj, d_hoi = [], []
            for i, (kind, seq) in enumerate(zip(z['rows/kind'], z['rows/seq'])):
                if kind != 'baseline':
                    continue
                r = recs[str(seq)]
                d_obj.append(abs(z['rows/obj_err_seq_cm'][i] - r['obj_trans_err_fusion_published_cm']))
                if r.get('hoi_err_fusion_cm') is not None and np.isfinite(z['rows/hoi_err_seq_cm'][i]):
                    d_hoi.append(abs(z['rows/hoi_err_seq_cm'][i] - r['hoi_err_fusion_cm']))
            check[f'{ds}/{row}'] = dict(n=len(d_obj), max_obj=float(max(d_obj)),
                                        max_hoi=float(max(d_hoi)) if d_hoi else None)
            print(f"{ds:7s} {row:8s} n={len(d_obj):4d} max|dObj|={max(d_obj):.4f} "
                  f"max|dHOI|={max(d_hoi) if d_hoi else float('nan'):.4f}", flush=True)
    (out / 'baseline_check.json').write_text(json.dumps(check, indent=1) + '\n')

    sys.path.insert(0, str(WS / 'scripts/state_recovery_b3'))
    argv = sys.argv
    import analyze_b3 as A
    A.CAMPAIGN = view
    sys.argv = ['analyze_b3.py', '--tag', 'main', '--out', str(out), '--plot']
    A.main()
    import plot_paper
    sys.argv = ['plot_paper.py', '--tag', 'main', '--out', str(out)]
    plot_paper.main()
    import analyze_mechanism as M
    M.RUNS = A.CAMPAIGN / 'runs'
    sys.argv = ['analyze_mechanism.py', '--out', str(out / 'mechanism.md')]
    M.main()
    sys.argv = argv

    # 5. README numbers (same recipe as analyze_b3_hpfix.py)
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
    (out / 'readme_numbers.json').write_text(json.dumps(numbers, indent=1) + '\n')
    print('B3 analysis written to', out, flush=True)

    if self_test:  # every text output must equal the published HP-fix analysis
        published = BATCH / 'results/b3'
        names = sorted(p.name for p in published.iterdir()
                       if p.is_file() and p.suffix in ('.json', '.md', '.csv', '.txt'))
        diff = [n for n in names if not (out / n).is_file() or not filecmp.cmp(out / n, published / n, shallow=False)]
        print(f'self-test: {len(names) - len(diff)}/{len(names)} text outputs identical to {published}'
              + (f'; differ: {diff}' if diff else ''), flush=True)
        if diff:
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
