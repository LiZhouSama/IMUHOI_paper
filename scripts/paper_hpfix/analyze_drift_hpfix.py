#!/usr/bin/env python
"""tab:drift / fig:drift (B1) from the HP-fix batch.

The drift evaluations are the main-table runs with --frame_errors_npz (runs/main/<row>/<ds>/frames.npz; IMUHOI++ on
OMOMO comes from runs/drift/full/omomo).  Same steps as scripts/drift_b1 on 2026-11-16:
  1. view <batch>/drift_view/<ds>/<rundir>/{frames.npz, verify.json}; verify.json re-averages the per-frame errors
     and compares them with the eval.json of the same run (|d| <= 1e-3 cm)
  2. analyze_drift.py  -> <batch>/results/drift/{drift_metrics.json, drift_*.pdf, drift_tables.md, *.tex}
  3. make_paper_drift.py -> <batch>/results/drift/{drift_long_horizon.pdf, paper_table.tex, paper_table.md}

    python scripts/paper_hpfix/analyze_drift_hpfix.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / 'outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118'
VIEW = BATCH / 'drift_view'
RUNDIR = {'full': 'ours_newfull', 'imuhoivc': 'imuhoivc_newfull', 'imuhoi': 'imuhoi3b', 'ourvc_imuhoiot': 'ourvc_imuhoiot'}
DATASETS = ('omomo', 'imhd', 'behave', 'hodome', 'pahoi')


def run_of(row, ds):
    return BATCH / 'runs/drift/full/omomo' if (row, ds) == ('full', 'omomo') else BATCH / 'runs/main' / row / ds


def build_view():
    ready = []
    for ds in DATASETS:
        runs = {row: run_of(row, ds) for row in RUNDIR}
        if not all((r / 'job.done').is_file() and (r / 'frames.npz').is_file() for r in runs.values()):
            print(f'{ds}: frames pending', flush=True)
            continue
        for row, run in runs.items():
            z = np.load(run / 'frames.npz')
            off = z[f'{ds}/offsets']
            obj = z[f'{ds}/obj_err_cm'].astype(np.float64)
            rel = z[f'{ds}/hoi_rel_err_cm'].astype(np.float64)
            gc = z[f'{ds}/gt_contact'].astype(bool)
            seqs = list(zip(off[:-1], off[1:]))
            obj_cm = np.mean([obj[a:b].mean() for a, b in seqs])
            hoi_cm = np.mean([rel[a:b][gc[a:b]].mean() for a, b in seqs if gc[a:b].any()])
            res = json.loads((run / 'eval.json').read_text())['results'][ds]
            d_obj, d_hoi = obj_cm - res['obj_trans_err_fusion_refine'], hoi_cm - res['hoi_err_fusion']
            ok = abs(d_obj) <= 1e-3 and abs(d_hoi) <= 1e-3
            dst = VIEW / ds / RUNDIR[row]
            dst.mkdir(parents=True, exist_ok=True)
            link = dst / 'frames.npz'
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(os.path.relpath(run / 'frames.npz', dst), link)
            (dst / 'verify.json').write_text(json.dumps(dict(
                reproduced=bool(ok), source=str(run), obj_cm=res['obj_trans_err_fusion_refine'], hoi_cm=res['hoi_err_fusion'],
                delta_obj_cm=float(d_obj), delta_hoi_cm=float(d_hoi),
                check='frames.npz re-averaged per sequence vs eval.json of the same run'), indent=2) + '\n')
            if not ok:
                raise SystemExit(f'{ds}/{row}: frames do not reproduce eval.json ({d_obj:+.2e}, {d_hoi:+.2e})')
        ready.append(ds)
    return ready


def main():
    ready = build_view()
    paper = {'imhd', 'behave', 'hodome'}
    if not paper <= set(ready):
        raise SystemExit(f'paper datasets pending: {sorted(paper - set(ready))}')
    sys.path.insert(0, str(ROOT / 'scripts/drift_b1'))
    argv, sys.argv = sys.argv, ['analyze_drift.py']
    import analyze_drift as m
    m.RUN_ROOT, m.OUT_DIR = VIEW, BATCH / 'results/drift'
    m.DATASETS = tuple(ds for ds in m.DATASETS if ds in ready)
    print('analyze_drift datasets:', m.DATASETS, flush=True)
    m.main()
    import make_paper_drift as p
    p.OUT_DIR = BATCH / 'results/drift'
    p.METRICS = p.OUT_DIR / 'drift_metrics.json'
    p.main()
    sys.argv = argv
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
