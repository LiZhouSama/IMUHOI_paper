#!/usr/bin/env python
"""Read local/server queue state, or wait for completion/failure/stale-worker events.

The watcher has a durable event cursor, so a completion between checks is not lost.
SSH uses an already-authenticated control socket; credentials never enter reports.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

CAMPAIGN = 'outputs/IMUHOI++/RNN_cano/paper_newfull_20261113'
ROOT = Path(__file__).resolve().parents[2]
REMOTE = '/workspace/IMUHOI/' + CAMPAIGN
SCAN = r'''
from pathlib import Path
import json
root=Path(__ROOT__)
result={"events":[],"lanes":[],"jobs":[]}
definitions={}
if root.exists():
 for p in root.glob('*_jobs.json'):
  for job in json.loads(p.read_text()):
   definitions[job['id']]=job
 for p in root.glob('*/events.jsonl'):
  for line in p.read_text().splitlines():
   try: result['events'].append(json.loads(line))
   except ValueError: pass
 for p in root.glob('*/lanes/*.json'):
  result['lanes'].append(json.loads(p.read_text()))
 for p in root.glob('*/state/*.json'):
  j=json.loads(p.read_text()); j.pop('command',None); j.pop('error_tail',None)
  definition=definitions.get(j['job'],{})
  if j.get('status') == 'running':
   paths=[Path(j['log'])] if j.get('log') else []
   out=definition.get('output')
   if out and Path(out).is_dir():
    if definition.get('kind') in ('plugin','imuhoivc'): paths += list(Path(out).rglob('*.log'))
    elif definition.get('required'): paths.append(Path(definition['required'][0]).with_suffix('.log'))
   stamps=[x.stat().st_mtime for x in paths if x.is_file()]
   if stamps: j['last_progress_mtime']=max(stamps)
  result['jobs'].append(j)
print(json.dumps(result))
'''


def read_local(root):
    namespace = {}
    # Same read-only collector on both hosts.
    code = SCAN.replace('__ROOT__', repr(str(root))).replace('print(json.dumps(result))', '')
    exec(compile(code, '<queue collector>', 'exec'), namespace)
    return namespace['result']


def read_remote():
    code = SCAN.replace('__ROOT__', repr(REMOTE + '/queue'))
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o',
           'ControlPath=/home/l/.ssh/imuhoi-paper-%C', 'llz@202.120.59.70',
           'docker exec -i mmzhou_imuhoi /workspace/envs/IMUHOI/bin/python -']
    p = subprocess.run(cmd, input=code, text=True, capture_output=True, timeout=45)
    if p.returncode:
        return {'error': p.stderr.strip() or f'ssh exit {p.returncode}'}
    return json.loads(p.stdout)


def summary(host, data):
    if 'error' in data:
        return [f'{host}: CONNECTION_ERROR {data["error"]}']
    states = {}
    for j in data['jobs']:
        states[j['status']] = states.get(j['status'], 0) + 1
    out = [f'{host}: ' + ', '.join(f'{k}={v}' for k, v in sorted(states.items()))]
    for row in sorted(data['lanes'], key=lambda r:r['lane']):
        out.append(f"  {row['lane']} gpu{row['gpu']}: {row['status']} {row.get('job') or ''} (heartbeat {row['time']})")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait', action='store_true')
    p.add_argument('--interval', type=int, default=180)
    p.add_argument('--quiet-evals', action='store_true',
                   help='do not wake up for successful server evaluations; failures still do')
    args = p.parse_args()
    control = ROOT / CAMPAIGN / 'control'
    control.mkdir(parents=True, exist_ok=True)
    cursor_path = control / 'reported_events.json'
    cursor = set(json.loads(cursor_path.read_text())) if cursor_path.exists() else set()
    wait_path = control / 'resource_waits.json'
    waits = json.loads(wait_path.read_text()) if wait_path.exists() else {}
    terminals = {'COMPLETE', 'FAILED', 'RETRY', 'INTERRUPTED', 'LANE_ERROR', 'STATUS_CORRECTED'}
    while True:
        snapshot = {'local': read_local(ROOT / CAMPAIGN / 'queue'), 'server': read_remote()}
        (control / 'latest_status.json').write_text(json.dumps(snapshot, indent=2) + '\n')
        messages = []
        for host, data in snapshot.items():
            if 'error' in data:
                messages += summary(host, data)
                continue
            states = {job['job']:job for job in data['jobs']}
            for event in data['events']:
                key = host + ':' + json.dumps(event, sort_keys=True)
                if key in cursor:
                    continue
                state = states.get(event.get('job'), {})
                reconciled_false_failure = (event['event'] == 'FAILED' and state.get('status') == 'complete'
                                            and bool(state.get('reconciliation')))
                routine = (args.quiet_evals and event['event'] == 'COMPLETE'
                           and str(event.get('job', '')).startswith(('sensitivity_', 'cross_', 'baseline_')))
                if event['event'] in terminals and not reconciled_false_failure and not routine:
                    messages.append(host + ': ' + json.dumps(event, ensure_ascii=False))
                cursor.add(key)
            for lane in data['lanes']:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(lane['time'])).total_seconds()
                if lane['status'] in ('running','waiting_resources') and age > 600:
                    messages.append(f"{host}: STALE_WORKER {lane['lane']} last update {int(age)} seconds ago")
                wait_key = host + ':' + lane['lane']
                if lane['status'] == 'waiting_resources':
                    waits.setdefault(wait_key, time.time())
                    event_key = 'RESOURCE_WAIT:' + wait_key + ':' + str(waits[wait_key])
                    if time.time() - waits[wait_key] > 900 and event_key not in cursor:
                        messages.append(f"{host}: RESOURCE_WAIT {lane['lane']} blocked for more than 15 minutes")
                        cursor.add(event_key)
                else:
                    waits.pop(wait_key, None)
            for job in data['jobs']:
                stamp = job.get('last_progress_mtime')
                event_key = f"NO_PROGRESS:{host}:{job['job']}:{stamp}"
                if stamp and time.time() - stamp > 1200 and event_key not in cursor:
                    messages.append(f"{host}: NO_PROGRESS {job['job']} log unchanged for over 20 minutes")
                    cursor.add(event_key)
        wait_path.write_text(json.dumps(waits, indent=2) + '\n')
        cursor_path.write_text(json.dumps(sorted(cursor), indent=2) + '\n')
        if not args.wait or messages:
            for message in messages:
                print(message)
            for host, data in snapshot.items():
                print('\n'.join(summary(host, data)))
            return 0
        all_lanes = [lane for data in snapshot.values() for lane in data.get('lanes', [])]
        if all_lanes and all(lane['status'] in ('finished','stopped','error') for lane in all_lanes):
            print('All lanes stopped or finished; inspect job states for failures.')
            for host,data in snapshot.items():
                print('\n'.join(summary(host,data)))
            return 0
        time.sleep(args.interval)


if __name__ == '__main__':
    raise SystemExit(main())
