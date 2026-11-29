#!/usr/bin/env python
"""Progress of the HP-fix batch: per-group done / failed / pending, failures, and the latest verifications.

    python scripts/paper_hpfix/status.py                # summary
    python scripts/paper_hpfix/status.py --wait GROUPS  # block until GROUPS (comma list or 'all') are done or a job fails
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / 'outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118'


def snapshot():
    jobs = json.loads((BATCH / 'jobs.json').read_text())
    groups, failed, running = {}, [], []
    for job in jobs:
        group = job['id'].split('__')[0]
        g = groups.setdefault(group, dict(total=0, done=0))
        g['total'] += 1
        if (Path(job['output']) / 'job.done').is_file():
            g['done'] += 1
            continue
        state_path = BATCH / 'queue/state' / f"{job['id']}.json"
        state = json.loads(state_path.read_text()) if state_path.is_file() else {}
        if state.get('status') in ('failed', 'retry'):
            failed.append((job['id'], state.get('status'), (state.get('error_tail') or '')[-400:]))
        elif state.get('status') == 'running':
            running.append(job['id'])
    return groups, failed, running


def report():
    groups, failed, running = snapshot()
    print(' | '.join(f"{k} {v['done']}/{v['total']}" for k, v in groups.items()), '| running:', ', '.join(running) or '-')
    for job_id, status, tail in failed:
        print(f'{status.upper()} {job_id}: ...{tail}')
    done = sorted(BATCH.glob('runs/**/verification.json'), key=lambda p: p.stat().st_mtime)[-3:]
    for p in done:
        v = json.loads(p.read_text())
        d = v.get('delta_vs_original', {})
        brief = ', '.join(f"{k} {d[k]['old']:.2f}->{d[k]['new']:.2f}" for k in ('obj_trans_err_fusion_refine', 'hoi_err_fusion')
                          if k in d)
        print(f"  {v['id']}: passed={v['passed']} {v['minutes']} min; {brief}")
    return groups, failed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--wait', default=None)
    args = ap.parse_args()
    if not args.wait:
        report()
        return 0
    while True:
        groups, failed, _ = snapshot()
        wanted = groups if args.wait == 'all' else {k: groups[k] for k in args.wait.split(',') if k in groups}
        if failed or all(v['done'] == v['total'] for v in wanted.values()):
            report()
            return 1 if failed else 0
        time.sleep(30)


if __name__ == '__main__':
    raise SystemExit(main())
