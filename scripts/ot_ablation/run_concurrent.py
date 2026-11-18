"""User-authorized two jobs per GPU, adopting existing full runs in place."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ot_ablation import run_matrix as matrix


def logged_losses(directory):
    values = []
    for path in sorted(directory.rglob('*train.log')):
        text = path.read_text(errors='replace').replace('\r', '\n')
        values.extend(re.findall(r'^Epoch (\d+), Train Loss: ([^\s]+)', text, re.M))
    return values


def run_row(ds, row, gpu, slot, adoption=None, retry=False):
    canonical, command = matrix.train_command(ds, row, gpu)
    output = canonical
    log = matrix.OUT / 'logs' / (ds + '_' + row + '.log')
    archived = None
    if retry:
        stamp = time.strftime('%Y%m%d_%H%M%S')
        archived = matrix.OUT / 'failed_attempts' / ds / row / stamp
        archived.parent.mkdir(parents=True, exist_ok=True)
        canonical.rename(archived)
        output = matrix.OUT / 'isolated_retries' / ds / row / stamp
        output.parent.mkdir(parents=True, exist_ok=True)
        command[command.index('--experiment_root') + 1] = str(output)
        log = matrix.OUT / 'logs' / (ds + '_' + row + '_isolated_' + stamp + '.log')
    elif adoption is None and output.exists():
        raise FileExistsError('Refusing to overwrite experiment: ' + str(output))
    if adoption:
        command = adoption['command']
        log = Path(adoption['log'])
    try:
        matrix.run(command, log, gpu, 'isolated_retry' if retry else 'formal_concurrent', ds + '/' + row,
                   slot='%d_%d' % (gpu, slot), adopted_pid=adoption['pid'] if adoption else None,
                   deterministic=retry, original_started_at=adoption.get('started_at') if adoption else None)
        for tag in ('best', 'final'):
            matrix.check_eval(output / matrix.ROWS[row], ds, tag)
    except Exception as error:
        matrix.write_json(log.with_suffix('.failure.json'), dict(
            row=ds + '/' + row, gpu=gpu, output=str(output), error=str(error), isolated_retry=retry))
        raise
    finally:
        if archived is not None:
            previous = logged_losses(archived)
            repeated = logged_losses(output) if output.exists() else []
            count = min(len(previous), len(repeated))
            matrix.write_json(log.with_suffix('.loss_comparison.json'), dict(
                failed_output=str(archived), isolated_output=str(output), compared_epochs=count,
                failed_logged_epochs=len(previous), rerun_logged_epochs=len(repeated),
                equal_at_logged_precision=previous[:count] == repeated[:count] if count else None,
                first_mismatch=next((i for i in range(count) if previous[i] != repeated[i]), None),
                note='Logs round losses to four decimals; equality is not a bitwise proof.'))
    if retry:
        canonical.symlink_to(output, target_is_directory=True)
    return row


def gpu_queue(gpu, ds, adoption):
    pending = list(matrix.ROWS)[1:6]
    retries = []
    complete = []
    active = {}
    isolated_mode = False
    status_path = matrix.OUT / ('gpu%d_queue.json' % gpu)
    with ThreadPoolExecutor(2) as pool:
        active[pool.submit(run_row, ds, 'full', gpu, 0, adoption)] = ('full', 0)
        while pending or active or retries:
            # On failure drain healthy tasks, then retry from scratch alone.
            if not active and retries:
                row = retries.pop(0)
                matrix.write_json(status_path, dict(gpu=gpu, dataset=ds, mode='isolated_retry',
                    row=row, pending=pending, completed=complete, retry_queue=retries))
                run_row(ds, row, gpu, 0, retry=True)
                complete.append(row)
                continue
            limit = 1 if isolated_mode else 2
            while pending and not retries and len(active) < limit:
                row = pending.pop(0)
                used = {value[1] for value in active.values()}
                slot = next(i for i in range(2) if i not in used)
                active[pool.submit(run_row, ds, row, gpu, slot)] = (row, slot)
            matrix.write_json(status_path, dict(gpu=gpu, dataset=ds,
                mode='draining_for_isolated_retry' if retries else ('serial_after_failure' if isolated_mode else 'concurrent'),
                active=[dict(row=row, slot=slot) for row, slot in active.values()],
                pending=pending, completed=complete, retry_queue=retries))
            if not active:
                continue
            done, _ = wait(active, timeout=15, return_when=FIRST_COMPLETED)
            for future in done:
                row, slot = active.pop(future)
                try:
                    future.result()
                    complete.append(row)
                except Exception as error:
                    isolated_mode = True
                    retries.append(row)
                    print('%s/%s failed; drain GPU%d then rerun alone: %s' % (ds, row, gpu, error), flush=True)
        for row in ('full_oracle_eval', 'imuhoi3b_oracle_eval'):
            matrix.write_json(status_path, dict(gpu=gpu, dataset=ds, mode='oracle_eval', row=row,
                                               completed=complete))
            matrix.oracle_eval(ds, row, gpu)
        matrix.summarize(ds)
        matrix.write_json(status_path, dict(gpu=gpu, dataset=ds, mode='complete', completed=complete))


def guarded_queue(gpu, ds, adoption):
    try:
        gpu_queue(gpu, ds, adoption)
    except Exception as error:
        matrix.write_json(matrix.OUT / ('gpu%d_queue.json' % gpu), dict(
            gpu=gpu, dataset=ds, mode='failed_needs_diagnosis', error=str(error)))
        print('GPU%d queue stopped; independent queue may continue: %s' % (gpu, error), flush=True)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adopt-controller', type=int, required=True)
    args = parser.parse_args()
    if os.environ.get('IMUHOI_NOISE_KEY_MODE', 'reference').lower() == 'native':
        raise RuntimeError('Reference noise keys required')
    for relative in ('smoke_complete.json', 'preflight/postimplementation_evaluation/verification.json'):
        if not json.loads((matrix.OUT / relative).read_text()).get('passed'):
            raise RuntimeError('Preflight gate failed: ' + relative)
    with (matrix.OUT / 'concurrent_controller.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = json.loads((matrix.OUT / 'matrix_status.json').read_text())
        if old.get('pid') != args.adopt_controller or old.get('phase') != 'formal':
            raise RuntimeError('Unexpected controller; refusing takeover')
        controller_cmd = Path('/proc/%d/cmdline' % args.adopt_controller).read_bytes()
        if b'run_matrix.py' not in controller_cmd:
            raise RuntimeError('Unexpected controller executable')
        adopted = []
        for gpu, ds in enumerate(('omomo', 'behave')):
            state = json.loads((matrix.OUT / ('lane%d.json' % gpu)).read_text())
            if state['row'] != ds + '/full' or state['status'] != 'running':
                raise RuntimeError('Expected running full row for adoption')
            actual = Path('/proc/%d/cmdline' % state['pid']).read_bytes().rstrip(b'\0').split(b'\0')
            if [x.decode() for x in actual] != state['command']:
                raise RuntimeError('Adopted command mismatch')
            if matrix.AdoptedProcess(state['pid']).poll() is not None:
                raise RuntimeError('Full run has already exited')
            for row in list(matrix.ROWS)[1:6]:
                if (matrix.OUT / ds / row).exists():
                    raise RuntimeError('Pending output already exists: ' + ds + '/' + row)
            adopted.append(state)
        os.kill(args.adopt_controller, signal.SIGSTOP)
        matrix.write_json(matrix.OUT / 'preflight/concurrency_change_20261103.json', dict(
            authorized_by='User explicitly requested additional independent jobs on GPU0/1 and isolated reruns after crashes',
            controller_pid=os.getpid(), held_controller=args.adopt_controller, jobs_per_gpu=2,
            allowed_gpus=[0, 1], adopted=adopted, changed_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
            recovery='Drain affected GPU, archive failed output, deterministic fresh run once, then keep that GPU serial'))
        matrix.write_json(matrix.OUT / 'matrix_status.json', dict(phase='formal_concurrent', status='running',
            pid=os.getpid(), held_controller=args.adopt_controller, jobs_per_gpu=2, allowed_gpus=[0, 1]))
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(guarded_queue, gpu, ds, adopted[gpu]) for gpu, ds in enumerate(('omomo', 'behave'))]
            for future in futures:
                future.result()
        subprocess.run([matrix.PYTHON, str(ROOT / 'scripts/ot_ablation/finalize_report.py')], cwd=ROOT, check=True)
        matrix.write_json(matrix.OUT / 'complete.json', dict(passed=True, datasets=['omomo', 'behave']))
        matrix.write_json(matrix.OUT / 'matrix_status.json', dict(phase='complete', status='complete', pid=os.getpid()))
        # The old controller has remained stopped and all of its children are now reaped logically.
        os.kill(args.adopt_controller, signal.SIGKILL)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        matrix.write_json(matrix.OUT / 'concurrent_controller_failure.json', dict(error=str(error), pid=os.getpid()))
        raise
