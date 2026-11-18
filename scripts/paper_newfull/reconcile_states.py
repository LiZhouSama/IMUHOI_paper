#!/usr/bin/env python
"""Repair only the verified false failures caused by the eval_*_verification filename bug.

Requires exit 0, a passed verification and identical completion marker, and valid metric/record
outputs. Keeps the original failed state as an audit record; never reruns or changes predictions.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from worker import emit, save, valid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs', type=Path, required=True)
    p.add_argument('--queue', type=Path, required=True)
    p.add_argument('--job', action='append', required=True)
    args = p.parse_args()
    definitions = {j['id']:j for j in json.loads(args.jobs.read_text())}
    for job_id in args.job:
        job = definitions[job_id]
        state_path = args.queue/'state'/f'{job_id}.json'
        if not state_path.is_file():
            print(job_id, 'not attempted; no change'); continue
        state = json.loads(state_path.read_text())
        if state['status'] == 'complete':
            print(job_id, 'already complete'); continue
        if state['status'] != 'failed' or state.get('returncode') != 0:
            raise RuntimeError(f'{job_id}: not a zero-exit false failure; requires separate diagnosis')
        if job['kind'] not in ('cross','probs'):
            raise RuntimeError(f'{job_id}: unrelated job kind')
        done = next(Path(name) for name in job['required'] if name.endswith('.done'))
        verification = done.with_name(done.stem + '_verification.json')
        if not valid(job) or json.loads(done.read_text()) != json.loads(verification.read_text()):
            raise RuntimeError(f'{job_id}: outputs or verification are invalid')
        save(args.queue/'reconciled'/f'{job_id}.before.json', state)
        state.update(status='complete', reconciliation='Verified outputs; fixed verification-file misclassification')
        save(state_path,state)
        emit(args.queue,lane=state['lane'],job=job_id,event='STATUS_CORRECTED',
             old_status='failed',new_status='complete',returncode=0,reason=state['reconciliation'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
