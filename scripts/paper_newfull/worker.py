#!/usr/bin/env python
"""Durable GPU lane for the seed-42 paper refresh. Jobs are data in a JSON list.

A file lock prevents duplicate claims; only validated outputs count as success.
Failed/resumed runs retain ALL checkpoints. No training recipe or batch size is changed.
Workers stop on a STOP file between jobs; STOP_<lane> retires just one lane.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def emit(root, **event):
    event = dict(time=now(), **event)
    line = json.dumps(event, ensure_ascii=False)
    with (root / 'events.jsonl').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(line + '\n')
    print(line, flush=True)


def valid(job):
    """A training manifest plus both checkpoint evals, or an eval job's required files."""
    try:
        for name in job['required']:
            p = Path(name)
            if not p.is_file() or p.stat().st_size == 0:
                return False
            if p.suffix in ('.json', '.done'):
                data = json.loads(p.read_text())
                if not isinstance(data, dict):
                    return False
                is_verification = (p.suffix == '.done' or p.name == 'verification.json'
                                   or p.name.endswith('_verification.json'))
                if is_verification:
                    if data.get('passed') is not True:
                        return False
                    continue
                if p.name == 'experiment_manifest.json' and data.get('status') != 'complete':
                    return False
                if p.name.endswith('_records.json') or p.name == 'records.json':
                    if not data.get('datasets', {}).get(job['dataset']):
                        return False
                if p.name.startswith('eval_') and not p.name.endswith('_records.json'):
                    result = data.get('results', {}).get(job['dataset'], {})
                    for key in ('obj_trans_err_fusion_refine', 'hoi_err_fusion'):
                        if key not in result or not math.isfinite(float(result[key])):
                            return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def resources(gpu, path):
    try:
        raw = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
                                       '--format=csv,noheader,nounits'], text=True, timeout=15)
        gpu_free = int(raw.strip())
        mem = next(int(line.split()[1]) / 1024 / 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                   if line.startswith('MemAvailable:'))
        s = os.statvfs(path)
        return gpu_free, mem, s.f_bavail * s.f_frsize / (1024 ** 3)
    except (OSError, ValueError, subprocess.SubprocessError, StopIteration):
        return 0, 0, 0


def error_tail(job, launcher):
    chunks = []
    candidates = [launcher]
    output = job.get('output')
    if output and Path(output).is_dir():
        candidates += sorted(Path(output).rglob('*.log'), key=lambda p: p.stat().st_mtime)[-4:]
    for p in candidates:
        try:
            with p.open('rb') as f:
                f.seek(max(0, p.stat().st_size - 12000))
                text = f.read().decode('utf-8', errors='replace')
            chunks.append(text)
        except OSError:
            pass
    return '\n'.join(chunks)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs', type=Path, required=True)
    ap.add_argument('--queue', type=Path, required=True)
    ap.add_argument('--lane', required=True)
    ap.add_argument('--gpu', type=int, required=True)
    ap.add_argument('--gpu-free-mib', type=int, default=8500)
    ap.add_argument('--memory-free-gb', type=float, default=24)
    ap.add_argument('--disk-free-gb', type=float, default=4)
    ap.add_argument('--launch-spacing', type=int, default=120)
    ap.add_argument('--max-attempts', type=int, default=3)
    args = ap.parse_args()
    root = args.queue.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name in ('state', 'locks', 'logs', 'lanes'):
        (root / name).mkdir(exist_ok=True)
    lane_path = root / 'lanes' / f'{args.lane}.json'
    current = None
    child = None
    stop = False

    def on_signal(sig, _frame):
        nonlocal stop
        stop = True
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def heartbeat(status, **extra):
        save(lane_path, dict(lane=args.lane, gpu=args.gpu, pid=os.getpid(), time=now(), status=status,
                             job=current, **extra))

    def stopped():
        return stop or (root / 'STOP').exists() or (root / f'STOP_{args.lane}').exists()

    emit(root, lane=args.lane, gpu=args.gpu, event='LANE_START')
    try:
        while not stopped():
            selected = None
            for job in json.loads(args.jobs.read_text()):
                if not all(Path(p).is_file() for p in job.get('ready_paths', [])):
                    continue
                if valid(job):
                    continue
                state_path = root / 'state' / f"{job['id']}.json"
                state = json.loads(state_path.read_text()) if state_path.exists() else {}
                if state.get('status') == 'failed':
                    continue
                lock = (root / 'locks' / f"{job['id']}.lock").open('a')
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close()
                    continue
                if valid(job):
                    lock.close()
                    continue
                selected = job, lock, state_path, state
                break
            if selected is None:
                heartbeat('finished')
                emit(root, lane=args.lane, event='LANE_FINISHED')
                return 0
            job, lock, state_path, state = selected
            current = job['id']
            attempts = int(state.get('attempts', 0))
            while not stopped():
                r = resources(args.gpu, root)
                if r[0] >= args.gpu_free_mib and r[1] >= args.memory_free_gb and r[2] >= args.disk_free_gb:
                    break
                heartbeat('waiting_resources', free_gpu_mib=r[0], free_ram_gb=round(r[1], 1), free_disk_gb=round(r[2], 1))
                time.sleep(30)
            if stopped():
                lock.close()
                break
            # A per-GPU launch lock spaces allocator startups across lanes.
            with (root / 'locks' / f'gpu{args.gpu}.launch.lock').open('a') as gate:
                fcntl.flock(gate, fcntl.LOCK_EX)
                r = resources(args.gpu, root)
                if r[0] < args.gpu_free_mib:
                    lock.close()
                    time.sleep(10)
                    continue
                attempts += 1
                command = [str(args.gpu) if x == '{gpu}' else x for x in job['command']]
                env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
                env.update(job.get('env', {}))
                log_path = root / 'logs' / f"{current}.attempt{attempts}.log"
                state = dict(job=current, status='running', attempts=attempts, lane=args.lane, gpu=args.gpu,
                             started_at=now(), log=str(log_path), command=command)
                save(state_path, state)
                emit(root, lane=args.lane, gpu=args.gpu, job=current, event='START', attempt=attempts)
                with log_path.open('a') as output:
                    child = subprocess.Popen(command, cwd=job['cwd'], env=env, stdout=output,
                                             stderr=subprocess.STDOUT, start_new_session=True,
                                             pass_fds=(lock.fileno(),))
                state['pid'] = child.pid
                save(state_path, state)
                heartbeat('running', child_pid=child.pid)
                started = time.monotonic()
                while child.poll() is None and time.monotonic() - started < args.launch_spacing and not stop:
                    time.sleep(3)
            while child.poll() is None:
                heartbeat('running', child_pid=child.pid)
                time.sleep(15)
            rc = child.returncode
            child = None
            ok = rc == 0 and valid(job)
            state.update(returncode=rc, ended_at=now())
            if ok:
                state['status'] = 'complete'
                event = 'COMPLETE'
            elif stop:
                state['status'] = 'interrupted'
                event = 'INTERRUPTED'
            else:
                text = error_tail(job, log_path)
                transient = any(x in text for x in ('OutOfMemoryError', 'CUDA out of memory',
                                   'CUBLAS_STATUS', 'unspecified launch failure')) or rc in (-9, 137, 143)
                state['status'] = 'retry' if transient and attempts < args.max_attempts else 'failed'
                state['error_tail'] = text[-6000:]
                event = 'RETRY' if state['status'] == 'retry' else 'FAILED'
            save(state_path, state)
            emit(root, lane=args.lane, gpu=args.gpu, job=current, event=event, returncode=rc, attempt=attempts,
                 log=str(log_path))
            lock.close()
            current = None
            if not ok and not stopped():
                time.sleep(60)
        heartbeat('stopped')
        emit(root, lane=args.lane, event='LANE_STOPPED')
        return 0
    except Exception as exc:
        heartbeat('error', error=repr(exc))
        emit(root, lane=args.lane, job=current, event='LANE_ERROR', error=repr(exc))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
