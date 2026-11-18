#!/usr/bin/env python
"""Build only adopted paper evaluations, not historical exploratory queues.

Server: 5 reproduction checks + 4 cross-dataset evals + 135 sensitivity conditions.
Local: 2 full probability dumps + 5 IMUHOI-VC probability dumps (after their trainings).
Three existing new-full probability dumps are converted on CPU separately.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

from train_job import CAMPAIGN, DATASETS, VARIANT, atomic_json
from eval_job import paths


def make_job(source, runtime, python, kind, ds, condition='p00', row='full'):
    c = source / CAMPAIGN
    out = paths(c,kind,ds,condition,row)
    command = [python, str(runtime/'scripts/paper_newfull/eval_job.py'), kind, ds, '--gpu', '{gpu}',
               '--source', str(source), '--runtime', str(runtime), '--condition', condition, '--row', row]
    ready = []
    if kind == 'sensitivity':
        ready = [str(paths(c,'baseline',ds,'p00','full')['done'])]
    elif row == 'imuhoivc':
        ready = [str(c/'train'/f'imuhoivc_{ds}_s42'/VARIANT/f'eval_{ds}_final_records.json')]
    return dict(id=f'{kind}_{ds}_{row}_{condition}', kind=kind, dataset=ds, command=command,
                cwd=str(runtime), output=str(out['output'].parent), ready_paths=ready,
                # The .done marker contains the full verification payload. The separate
                # *_verification.json is retained for inspection, not a second metric file.
                required=[str(out[k]) for k in ('output','records','done')])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--host', choices=('local','server'), required=True)
    args = p.parse_args()
    s, r = args.source.resolve(), args.runtime.resolve()
    campaign = s / CAMPAIGN
    if args.host == 'server':
        jobs = [make_job(s,r,sys.executable,'baseline',ds) for ds in DATASETS]
        jobs += [make_job(s,r,sys.executable,'cross',ds) for ds in ('imhd','behave','hodome','pahoi')]
        conditions = ['s0'] + [f'{prefix}{k}' for prefix in ('on','rel') for k in (-30,-15,-10,-5,5,10,15,30)]
        conditions += [f'{prefix}{pct}' for prefix in ('f','p') for pct in ('01','02','05','10','20')]
        assert len(conditions) == 27
        # Complete one dose at a time over all five datasets.
        jobs += [make_job(s,r,sys.executable,'sensitivity',ds,cond) for cond in conditions for ds in DATASETS]
        name = 'server_eval_jobs.json'
    else:
        jobs = [make_job(s,r,sys.executable,'probs',ds) for ds in ('omomo','pahoi')]
        jobs += [make_job(s,r,sys.executable,'probs',ds,row='imuhoivc') for ds in DATASETS]
        name = 'local_eval_jobs.json'
    atomic_json(campaign/'queue'/name, jobs)
    print(f'{len(jobs)} paper-only eval jobs -> {campaign/"queue"/name}')


if __name__ == '__main__':
    main()
