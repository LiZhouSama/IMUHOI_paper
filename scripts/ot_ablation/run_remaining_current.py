"""Run the current seven-row matrix on BEHAVE, IMHD, PAHOI and HODome."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ot_ablation import run_matrix as matrix
from scripts.ot_ablation.current_settings import DATASETS, TRAIN_ROWS, MARKERS, REGISTRY
from scripts.ot_ablation.run_concurrent import logged_losses

REVISION = matrix.OUT / 'revisions/remaining4_new_settings_20261107'
RUNTIME = REVISION / 'runtime'
REPORT = ROOT / 'experiments/07_ot_module_ablation'
STATE_LOCK = threading.RLock()
RESOURCE_LOCK = threading.Lock()
RESERVATIONS = {}
HOST_NEED = dict(behave=20, imhd=10, pahoi=12, hodome=18)


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_update(ds=None, row=None, **values):
    with STATE_LOCK:
        state = json.loads(REGISTRY.read_text())
        (state['datasets'][ds]['rows'][row] if ds else state).update(values)
        state['updated_at'] = now()
        matrix.write_json(REGISTRY, state)


def assignments():
    # Every row stays on its assigned GPU, including smoke, formal and retry.
    jobs = []
    for index, row in enumerate(TRAIN_ROWS):
        for ds_index, ds in enumerate(DATASETS[1:]):
            jobs.append(dict(dataset=ds, row=row, gpu=(index + ds_index) % 2))
    return jobs


def command_for(ds, row, gpu, phase, retry=False):
    _, command = matrix.train_command(ds, row, gpu, smoke=phase == 'smoke')
    output = REVISION / phase / ds / (row + ('_isolated_retry' if retry else ''))
    command[2] = str(RUNTIME / 'scripts/run_behave_full_pipeline_trust.py')
    command[command.index('--experiment_root') + 1] = str(output)
    command[command.index('--run_tag') + 1] = 'current4_' + ds + '_' + row + '_' + phase
    command[command.index('--variants') + 1] = TRAIN_ROWS[row]
    command += ['--cfg', str(RUNTIME / 'configs/current_ablation_runtime.yaml')]
    return output, command


def snapshot():
    import yaml
    if RUNTIME.exists():
        raise FileExistsError('Runtime snapshot already exists')
    sources = subprocess.check_output(['rg', '--files', '--hidden', '-g', '*.py', '-g', '*.yaml',
                                      'model', 'utils', 'dataset', 'train', 'scripts', 'configs', 'test'], cwd=ROOT, text=True).splitlines()
    sources += [p.name for p in ROOT.glob('*.py')]
    sources += [str(p.relative_to(ROOT)) for p in (ROOT / 'process').glob('*.py')]
    hashes = {}
    for relative in sources:
        source, target = ROOT / relative, RUNTIME / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[relative] = digest(target)
        if digest(source) != hashes[relative]:
            raise RuntimeError('Source changed while snapshotting: ' + relative)
    for directory in ('datasets', 'outputs'):
        (RUNTIME / directory).symlink_to(ROOT / directory, target_is_directory=True)
    (RUNTIME / 'process/IMUHOI++cano').symlink_to(ROOT / 'process/IMUHOI++cano', target_is_directory=True)
    cfg = yaml.safe_load((RUNTIME / 'configs/IMUHOI_train_rnn.yaml').read_text())
    # Absolute original data paths preserve sequence identities and noise keys.
    for spec in cfg['datasets'].values():
        for key, value in spec.items():
            if key.endswith('_path') and isinstance(value, str):
                spec[key] = str((ROOT / value).resolve())
    cfg['body_model_path'] = str((ROOT / cfg['body_model_path']).resolve())
    cfg['body_model_paths'] = {k: str((ROOT / v).resolve()) for k, v in cfg['body_model_paths'].items()}
    (RUNTIME / 'configs/current_ablation_runtime.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    hashes['configs/current_ablation_runtime.yaml'] = digest(RUNTIME / 'configs/current_ablation_runtime.yaml')
    matrix.write_json(REVISION / 'source_hashes.json', hashes)


def refresh_report():
    subprocess.run([matrix.PYTHON, str(ROOT / 'scripts/ot_ablation/finalize_report.py')], cwd=ROOT, check=True)


def prepare():
    if REGISTRY.exists():
        raise FileExistsError('Active revision exists; refusing implicit restart')
    if os.environ.get('IMUHOI_NOISE_KEY_MODE', 'reference') != 'reference':
        raise RuntimeError('Reference noise keys required')
    REVISION.mkdir(parents=True, exist_ok=True)
    if not (REVISION / 'previous_report').exists():
        shutil.copytree(REPORT, REVISION / 'previous_report')
    snapshot()
    checkpoints = {}
    for ds in DATASETS[1:]:
        for old in (False, True):
            for path in matrix.upstream(ds, old):
                checkpoints[str(path)] = digest(path)
    matrix.write_json(REVISION / 'upstream_hashes.json', checkpoints)
    state = dict(revision=REVISION.name, status='prepared', phase='preflight', prepared_at=now(),
                 allowed_gpus=[0, 1], maximum_jobs_per_gpu=2, noise_key_mode='reference',
                 python=matrix.PYTHON, runtime=str(RUNTIME), datasets={})
    jobs = {(j['dataset'], j['row']): j for j in assignments()}
    for ds in DATASETS:
        specs = {}
        for row, variant in TRAIN_ROWS.items():
            output = (matrix.OUT / ds / row).resolve() if ds == 'omomo' else command_for(ds, row, jobs[ds, row]['gpu'], 'formal')[0]
            if ds == 'omomo':
                for tag in ('best', 'final'):
                    matrix.check_eval(output / variant, ds, tag)
            specs[row] = dict(variant=variant, marker=MARKERS[row], output=str(output),
                              status='complete' if ds == 'omomo' else 'pending',
                              reused=ds == 'omomo', gpu=None if ds == 'omomo' else jobs[ds, row]['gpu'])
        state['datasets'][ds] = dict(rows=specs)
    for job in assignments():
        ds, row, gpu = job['dataset'], job['row'], job['gpu']
        for phase in ('smoke', 'formal'):
            _, command = command_for(ds, row, gpu, phase)
            result = subprocess.run(command + ['--dry_run'], cwd=RUNTIME, check=True, capture_output=True, text=True)
            dry = json.loads(result.stdout)
            cfg = dry['resolved_configs'][TRAIN_ROWS[row]]
            if cfg.get('external_hp') or cfg.get('hp_plugin') or cfg.get('hp_cache_path'):
                raise RuntimeError('Unexpected external HP configuration')
            matrix.write_json(REVISION / 'dry_run' / (ds + '_' + row + '_' + phase + '.json'), dry)
    matrix.write_json(REGISTRY, state)
    refresh_report()


def resource_snapshot(gpu):
    free = int(subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
                                      '--format=csv,noheader,nounits'], text=True).strip()) / 1024
    memory = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    available = int(memory['MemAvailable'].split()[0]) / 1024 ** 2
    return dict(gpu_free_gib=free, host_available_gib=available, disk_free_gib=shutil.disk_usage(REVISION).free / 2 ** 30)


def resource_acquire(ds, row, gpu, phase, output):
    key = ds + '/' + row
    while True:
        with RESOURCE_LOCK:
            for name, reservation in list(RESERVATIONS.items()):
                logs = list(Path(reservation['output']).glob('*/object_trans_joint_train.log'))
                warm = any('Epoch 0, Train Loss:' in p.read_text(errors='replace') for p in logs)
                if warm or time.monotonic() - reservation['started'] > 600:
                    del RESERVATIONS[name]
            resources = resource_snapshot(gpu)
            gpu_reserved = 12 * sum(v['gpu'] == gpu for v in RESERVATIONS.values())
            host_reserved = sum(HOST_NEED[v['dataset']] for v in RESERVATIONS.values())
            ready = (resources['gpu_free_gib'] - gpu_reserved >= 14 and
                     resources['host_available_gib'] - host_reserved >= HOST_NEED[ds] + 24 and
                     resources['disk_free_gib'] >= 20)
            if ready:
                RESERVATIONS[key] = dict(dataset=ds, gpu=gpu, output=str(output), started=time.monotonic())
                state_update(ds, row, status='running', phase=phase, resources=resources, resource_wait=None)
                return
        state_update(ds, row, status='waiting_resources', phase=phase, resources=resources,
                     resource_wait='Require GPU>=14GiB, host>=dataset preload+24GiB, disk>=20GiB after pending reservations')
        time.sleep(30)


def validate_run(directory, ds, row):
    # Validation runs from the same frozen source tree as training.
    subprocess.run([matrix.PYTHON, str(RUNTIME / 'scripts/ot_ablation/validate_current.py'),
                    '--directory', str(directory), '--dataset', ds, '--row', row], cwd=RUNTIME, check=True)


def execute(job, retry=False):
    ds, row, gpu = job['dataset'], job['row'], job['gpu']
    for phase in ('smoke', 'formal'):
        original, _ = command_for(ds, row, gpu, phase)
        # A successful smoke need not repeat after a failed formal run.
        if retry and (original / 'verification.json').exists():
            continue
        output, command = command_for(ds, row, gpu, phase, retry)
        if output.exists():
            raise FileExistsError('Refusing overwrite or crash resume: ' + str(output))
        resource_acquire(ds, row, gpu, phase, output)
        log = REVISION / 'logs' / (ds + '_' + row + '_' + phase + ('_isolated_retry' if retry else '') + '.log')
        state_update(ds, row, phase=phase, active_output=str(output), isolated_retry=retry, log=str(log), started_at=now())
        try:
            matrix.run(command, log, gpu, phase, ds + '/' + row, slot='current4_' + ds + '_' + row, deterministic=retry)
            validate_run(output, ds, row)
        except Exception as error:
            state_update(ds, row, status='failed', error=str(error), failed_phase=phase)
            matrix.write_json(log.with_suffix('.failure.json'), dict(dataset=ds, row=row, phase=phase,
                              output=str(output), isolated_retry=retry, error=str(error)))
            raise
        finally:
            with RESOURCE_LOCK:
                RESERVATIONS.pop(ds + '/' + row, None)
            if retry:
                a, b = logged_losses(original), logged_losses(output)
                n = min(len(a), len(b))
                matrix.write_json(log.with_suffix('.loss_comparison.json'), dict(compared_epochs=n,
                    equal_at_logged_precision=a[:n] == b[:n] if n else None,
                    first_mismatch=next((i for i in range(n) if a[i] != b[i]), None),
                    note='Original output preserved; fresh deterministic isolated run; loss logs rounded to four decimals.'))
        if phase == 'formal':
            with STATE_LOCK:
                canonical = matrix.OUT / ds / row
                if canonical.exists() or canonical.is_symlink():
                    archive = REVISION / 'superseded' / ds / row
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    canonical.rename(archive)
                canonical.parent.mkdir(parents=True, exist_ok=True)
                canonical.symlink_to(output, target_is_directory=True)
                state_update(ds, row, status='complete', phase='complete', output=str(output), completed_at=now())
            refresh_report()
    return ds + '/' + row


def gpu_queue(gpu):
    pending = [job for job in assignments() if job['gpu'] == gpu]
    active, retries, completed = {}, [], []
    serial = False
    status_path = REVISION / ('gpu%d_queue.json' % gpu)
    with ThreadPoolExecutor(2) as pool:
        while pending or active or retries:
            if not active and retries:
                job = retries.pop(0)
                matrix.write_json(status_path, dict(gpu=gpu, mode='isolated_retry', job=job, pending=pending, completed=completed))
                completed.append(execute(job, retry=True))
                continue
            while pending and not retries and len(active) < (1 if serial else 2):
                job = pending.pop(0)
                active[pool.submit(execute, job)] = job
            matrix.write_json(status_path, dict(gpu=gpu, mode='draining_for_isolated_retry' if retries else ('serial_after_failure' if serial else 'concurrent'),
                                               active=list(active.values()), pending=pending, retries=retries, completed=completed))
            done, _ = wait(active, timeout=15, return_when=FIRST_COMPLETED)
            for future in done:
                job = active.pop(future)
                try:
                    completed.append(future.result())
                except Exception as error:
                    serial = True
                    retries.append(job)
                    print('Failure; drain this GPU then retry alone:', job, error, flush=True)
    matrix.write_json(status_path, dict(gpu=gpu, mode='complete', completed=completed))


def progress_loop(stop):
    while not stop.is_set():
        state = json.loads(REGISTRY.read_text())
        lines = ['# 当前消融进度', '', '更新时间：' + now(), '',
                 'OMOMO复用已验收的新设置7项；BEHAVE、IMHD、PAHOI、HODome本轮各7项。', '',
                 '| 数据集 | 正式完成 | 运行/资源等待 | 待排队/失败 |', '|---|---:|---|---|']
        for ds, spec in state['datasets'].items():
            rows = spec['rows']
            complete = sum(s['status'] == 'complete' for s in rows.values())
            active = ', '.join(r + ':' + s.get('phase', '') + '/' + s['status'] for r, s in rows.items() if s['status'] in ('running', 'waiting_resources')) or '—'
            other = ', '.join(r + ':' + s['status'] for r, s in rows.items() if s['status'] not in ('running', 'waiting_resources', 'complete')) or '—'
            lines.append('| %s | %d/7 | %s | %s |' % (ds.upper(), complete, active, other))
        lines += ['', '控制器：`' + str(os.getpid()) + '`；状态：' + state['status'] + '；仅GPU0/1，每卡最多两项。', '',
                  '每5分钟自动刷新；独立gpt-6.1-sol high-effort监视记录见[monitor.md](monitor.md)。', '',
                  '当前表格见[paper_table.md](paper_table.md)，GT接触另见[gtc_table.md](gtc_table.md)。']
        temporary = REPORT / 'progress.tmp'
        temporary.write_text('\n'.join(lines) + '\n')
        temporary.replace(REPORT / 'progress.md')
        stop.wait(300)


def run():
    os.environ.update(IMUHOI_PYTHON=matrix.PYTHON, IMUHOI_NOISE_KEY_MODE='reference', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    state = json.loads(REGISTRY.read_text())
    if state['status'] != 'prepared':
        raise RuntimeError('Only a prepared, never-started queue may launch')
    tests = json.loads((REVISION / 'tests.json').read_text())
    invariant = json.loads((REVISION / 'default_invariance.json').read_text())
    if not tests['passed'] or len(invariant) != 10 or not all(x['published_checkpoint_forward_bitwise_equal'] for x in invariant):
        raise RuntimeError('Preflight gates not passed')
    for relative, expected in json.loads((REVISION / 'source_hashes.json').read_text()).items():
        if digest(RUNTIME / relative) != expected:
            raise RuntimeError('Runtime source changed after snapshot: ' + relative)
    for path, expected in json.loads((REVISION / 'upstream_hashes.json').read_text()).items():
        if digest(Path(path)) != expected:
            raise RuntimeError('Upstream checkpoint changed: ' + path)
    locks = []
    stop = threading.Event()
    try:
        for gpu in (0, 1):
            lock = open('/tmp/imuhoi_ot_ablation_gpu%d.lock' % gpu, 'w')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(lock)
        state_update(status='running', phase='smoke_then_formal', pid=os.getpid(), started_at=now())
        thread = threading.Thread(target=progress_loop, args=(stop,), daemon=True)
        thread.start()
        errors = []
        with ThreadPoolExecutor(2) as pool:
            futures = {pool.submit(gpu_queue, gpu): gpu for gpu in (0, 1)}
            for future, gpu in futures.items():
                try:
                    future.result()
                except Exception as error:
                    errors.append(str(error))
                    matrix.write_json(REVISION / ('gpu%d_queue_failure.json' % gpu), dict(error=str(error), time=now()))
        if errors:
            raise RuntimeError('; '.join(errors))
        state_update(status='complete', phase='complete', finished_at=now())
        refresh_report()
        matrix.write_json(REVISION / 'complete.json', dict(passed=True, formal_jobs=28, datasets=list(DATASETS[1:])))
    except Exception as error:
        state_update(status='failed_needs_diagnosis', error=str(error))
        raise
    finally:
        stop.set()
        for lock in locks:
            lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    prepare() if args.prepare else run()
