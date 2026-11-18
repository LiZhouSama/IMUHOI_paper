"""Smoke, retrain and replace only the corrected learned_gate rows."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ot_ablation import run_matrix as matrix
from scripts.ot_ablation.run_concurrent import logged_losses

REVISION = matrix.OUT / 'revisions/learned_gate_three_heads_20261104'
STATE = matrix.OUT / 'learned_gate_revision.json'


def command_for(ds, gpu, smoke=False, retry=False):
    _, command = matrix.train_command(ds, 'learned_gate', gpu, smoke=smoke)
    directory = REVISION / ('smoke' if smoke else 'formal') / ds
    if retry:
        directory = directory.parent / (ds + '_isolated_retry')
    command[command.index('--experiment_root') + 1] = str(directory)
    command[command.index('--run_tag') + 1] = 'learned_3heads_20261104' + ('_smoke' if smoke else '')
    return directory, command


def execute(ds, gpu, smoke):
    directory, command = command_for(ds, gpu, smoke)
    if directory.exists():
        raise FileExistsError('Refusing automatic resume: ' + str(directory))
    log = REVISION / 'logs' / (ds + ('_smoke' if smoke else '_formal') + '.log')
    matrix.run(command, log, gpu, 'three_heads_smoke' if smoke else 'three_heads_formal', ds + '/learned_gate',
               slot='three_heads_%d' % gpu)
    for tag in ('best', 'final'):
        matrix.check_eval(directory / matrix.ROWS['learned_gate'], ds, tag)
    for path in (directory / matrix.ROWS['learned_gate']).glob('*.log'):
        if path.name.startswith(('object_trans_joint_train', 'eval_')):
            if 'IMU noise keys re-rooted to the reference checkout:' not in path.read_text(errors='replace'):
                raise RuntimeError('Missing reference noise key in ' + str(path))
    return directory


def formal(ds, gpu):
    try:
        return execute(ds, gpu, False)
    except Exception as error:
        # One task per GPU: the first run has exited before the fresh isolated retry.
        original, _ = command_for(ds, gpu)
        matrix.write_json(REVISION / 'logs' / (ds + '_first_failure.json'), dict(error=str(error), output=str(original)))
        target, command = command_for(ds, gpu, retry=True)
        if target.exists():
            raise FileExistsError('Isolated attempt already exists: ' + str(target))
        log = REVISION / 'logs' / (ds + '_isolated_retry.log')
        try:
            matrix.run(command, log, gpu, 'three_heads_isolated_retry', ds + '/learned_gate',
                       slot='three_heads_%d' % gpu, deterministic=True)
            for tag in ('best', 'final'):
                matrix.check_eval(target / matrix.ROWS['learned_gate'], ds, tag)
        finally:
            a, b = logged_losses(original), logged_losses(target)
            n = min(len(a), len(b))
            matrix.write_json(REVISION / 'logs' / (ds + '_loss_comparison.json'), dict(
                compared_epochs=n, equal_at_logged_precision=a[:n] == b[:n] if n else None,
                first_mismatch=next((i for i in range(n) if a[i] != b[i]), None),
                note='Four-decimal logs; not a bitwise equality proof.'))
        return target


def phase_status(phase):
    state = json.loads(STATE.read_text())
    state.update(phase=phase, status='running', pid=os.getpid())
    matrix.write_json(STATE, state)
    matrix.write_json(matrix.OUT / 'matrix_status.json', dict(phase=phase, status='running', pid=os.getpid(),
                      revision='learned_gate_three_heads_20261104', datasets=['omomo', 'behave']))


def main():
    locks = []
    try:
        for gpu in (0, 1):
            lock = open('/tmp/imuhoi_ot_ablation_gpu%d.lock' % gpu, 'w')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(lock)
        phase_status('three_heads_smoke')
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(execute, ds, gpu, True) for gpu, ds in enumerate(('omomo', 'behave'))]
            for job in jobs:
                job.result()
        matrix.write_json(REVISION / 'smoke_complete.json', dict(passed=True, datasets=['omomo', 'behave']))
        phase_status('three_heads_formal')
        with ThreadPoolExecutor(2) as pool:
            jobs = {ds: pool.submit(formal, ds, gpu) for gpu, ds in enumerate(('omomo', 'behave'))}
            completed = {ds: job.result() for ds, job in jobs.items()}
        # Publish only after both datasets pass all checks; old runs already archived.
        state = json.loads(STATE.read_text())
        for ds, directory in completed.items():
            canonical = matrix.OUT / ds / 'learned_gate'
            if canonical.exists() or canonical.is_symlink():
                raise FileExistsError(canonical)
            canonical.symlink_to(directory, target_is_directory=True)
            state['datasets'][ds].update(status='complete', output=str(directory))
        state.update(status='complete', phase='complete', finished_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
        matrix.write_json(STATE, state)
        subprocess.run([matrix.PYTHON, str(ROOT / 'scripts/ot_ablation/finalize_report.py')], cwd=ROOT, check=True)
        matrix.write_json(matrix.OUT / 'complete.json', dict(passed=True, datasets=['omomo', 'behave'],
                          revision='learned_gate_three_heads_20261104'))
        matrix.write_json(matrix.OUT / 'matrix_status.json', dict(status='complete', phase='complete', pid=os.getpid(),
                          revision='learned_gate_three_heads_20261104'))
    finally:
        for lock in locks:
            lock.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        state = json.loads(STATE.read_text())
        state.update(status='failed', error=str(error))
        matrix.write_json(STATE, state)
        matrix.write_json(matrix.OUT / 'matrix_status.json', dict(status='failed', phase=state.get('phase'),
                          pid=os.getpid(), error=str(error)))
        raise
