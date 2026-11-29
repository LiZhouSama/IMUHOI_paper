#!/usr/bin/env python
"""Add the B3 state-recovery jobs (fig:perturbation, inventory/drift_b3_resp_jobs.json) to the HP-fix queue.

The inventory holds the original COMMAND lines with only --state_injection_out redirected.  Two PAHOI legacy
checks (old v_init layout) must reproduce the original npz arrays first.  Jobs are inserted before the
sensitivity group; the drift and IMUHOI-curve evaluations are covered by main__* (frames.npz) and probs__imuhoi__*.

    python scripts/paper_hpfix/merge_inventory.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/paper_hpfix'))
from build_jobs import BATCH, LEGACY, PY, RUN_JOB, atomic_write  # noqa: E402


def npz_spec(id_, ds, row, argv, out_npz, original_npz, legacy=False):
    out_dir = Path(out_npz).parent
    return dict(id=id_, group='legacy' if legacy else id_.split('__')[0], kind='npz', dataset=ds, row=row,
                argv=argv, out_dir=str(out_dir), outputs=dict(npz=str(out_npz)), original=dict(npz=str(original_npz)),
                reference=None, legacy=legacy, ready=[])


def main():
    inventory = json.loads((BATCH / 'inventory/drift_b3_resp_jobs.json').read_text())
    specs = []
    for job in inventory:
        if not job['id'].startswith(('b3__', 'b3mech__')) or not job.get('affected', True):
            continue
        assert len(job['new_outputs']) == 1 and len(job['original_outputs']) == 1, job['id']
        if job['id'] in ('b3__full__pahoi', 'b3__imuhoi__pahoi'):
            row = job['id'].split('__')[1]
            out = BATCH / 'runs/legacy' / f'b3_{row}_pahoi' / Path(job['new_outputs'][0]).name
            argv = [str(a) for a in job['argv']]
            argv = [PY, str(LEGACY)] + argv[1:]
            argv[argv.index('--state_injection_out') + 1] = str(out)
            specs.insert(0, npz_spec(f'legacy/b3_{row}_pahoi', 'pahoi', row, argv, out, job['original_outputs'][0],
                                     legacy=True))
        specs.append(npz_spec(job['id'], job['dataset'], job['row'], [str(a) for a in job['argv']],
                              job['new_outputs'][0], job['original_outputs'][0]))
    for s in specs:
        if not Path(s['original']['npz']).is_file():
            raise SystemExit(f"{s['id']}: missing original {s['original']['npz']}")
        if s['argv'][s['argv'].index('--state_injection_out') + 1] != s['outputs']['npz']:
            raise SystemExit(f"{s['id']}: output path mismatch")
    merged = []
    for s in specs:
        path = BATCH / 'specs' / (s['id'].replace('/', '__') + '.json')
        if not ((Path(s['out_dir']) / 'run.log').is_file() and path.is_file()):
            atomic_write(path, json.dumps(s, indent=1) + '\n')
        merged.append(dict(id=s['id'].replace('/', '__'), dataset=s['dataset'], command=[PY, str(RUN_JOB), str(path)],
                           cwd=str(ROOT), output=s['out_dir'], ready_paths=[], merged=True,
                           required=[s['outputs']['npz'], str(Path(s['out_dir']) / 'job.done')]))
    jobs = [j for j in json.loads((BATCH / 'jobs.json').read_text()) if not j.get('merged')]
    first_sens = next(i for i, j in enumerate(jobs) if j['id'].startswith('sens__'))
    jobs = jobs[:first_sens] + merged + jobs[first_sens:]
    atomic_write(BATCH / 'jobs.json', json.dumps(jobs, indent=1) + '\n')
    print(f'{len(merged)} B3 jobs merged before the sensitivity group; queue {len(jobs)} jobs')


if __name__ == '__main__':
    main()
