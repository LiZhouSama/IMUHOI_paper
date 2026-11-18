"""Two fixed GPU lanes, fail closed, and never automatically resume a crash."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ot_ablation.summarize_ot_ablation import ROWS, METRICS, summarize

PYTHON = '/workspace/envs/IMUHOI/bin/python'
OUT = ROOT / 'outputs/IMUHOI++/RNN_cano/ot_ablation_20261102'
ARCHIVE = ROOT / 'outputs/IMUHOI++/RNN_cano'
STOP = threading.Event()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def upstream(ds, old):
    if ds == 'omomo':
        hp = ARCHIVE / 'omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt'
    elif ds == 'behave':
        hp = ARCHIVE / 'behave_full_trust_20260911/hp/human_pose_09111505_behave_hp_20260911/best.pt'
    elif ds in ('imhd', 'pahoi', 'hodome'):
        dataset_root = ARCHIVE / 'remaining3_v5ar_vs_imuhoi3b_20261010' / ds
        hps = list((dataset_root / 'proposed/hp').glob('*/best.pt'))
        vc_root = dataset_root / ('imuhoi3b/vc_imuhoi' if old else 'proposed/vc_v5')
        vcs = list(vc_root.glob('*/best.pt'))
        if len(hps) != 1 or len(vcs) != 1:
            raise RuntimeError('Ambiguous or missing dataset-specific upstream: ' + ds)
        return hps[0], vcs[0]
    else:
        raise ValueError('Unsupported dataset: ' + ds)
    vc_root = ARCHIVE / ('imuhoi3b_20261008_%s/vc_imuhoi' % ds if old else 'vc_v5_20260930/%s_v5ar' % ds)
    vcs = list(vc_root.glob('*/best.pt'))
    if len(vcs) != 1 or not hp.is_file():
        raise RuntimeError('Ambiguous or missing upstream checkpoints')
    return hp, vcs[0]


def train_command(ds, row, gpu, smoke=False):
    old = row.startswith('imuhoi3b')
    hp, vc = upstream(ds, old)
    directory = OUT / ('smoke' if smoke else ds) / row
    cmd = [PYTHON, '-u', str(ROOT / 'scripts/run_behave_full_pipeline_trust.py'),
           '--dataset', ds, '--experiment_root', str(directory), '--run_tag', 'abl_' + row + ('_smoke' if smoke else ''),
           '--vc_arch', 'imuhoi' if old else 'v5', '--skip_hp', str(hp), '--skip_vc', str(vc),
           '--max_parallel', '1', '--max_attempts', '1', '--variants', ROWS[row],
           '--gpu', str(gpu), '--seed', '42', '--num_workers', '2', '--eval_batch_size', '48', '--check_gpu_before_stage', '--eval_records']
    values = dict(human_pose_smoothing_half_width=7, online_obj_vel_init_diff_frames=3)
    if not old:
        values.update(v2_fk_filter_alpha=.35, v2_fk_filter_beta=.05, v5_heading_normalize_imu=False,
                      v5_init_noise_prob=.5, v5_obj_vel_init_noise_std=.2, v5_hand_vel_init_noise_std=.2,
                      v5_contact_init_flip_prob=0.)
    if smoke:
        values.update(epochs=2, joint_train_epochs=1, eval_interval=1, joint_train_eval_interval=1)
    for key, value in values.items():
        cmd += ['--set', key + '=' + str(value).lower()]
    return directory, cmd


def resource_gate(gpu):
    while True:
        free = int(subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
                                          '--format=csv,noheader,nounits'], text=True).strip())
        disk = shutil.disk_usage(OUT).free / 2 ** 30
        if disk < 20:
            raise RuntimeError('Less than 20 GiB disk remains; stopping before next stage')
        if free >= 10000:
            return
        print('GPU%d waiting for 10000 MiB; free=%d MiB' % (gpu, free), flush=True)
        time.sleep(30)


class AdoptedProcess:
    """Observe a child of a suspended controller without restarting training."""
    def __init__(self, pid):
        self.pid = pid
        self.start_ticks = self._fields()[19]

    def _fields(self):
        return Path('/proc/%d/stat' % self.pid).read_text().rsplit(') ', 1)[1].split()

    def poll(self):
        fields = self._fields()
        if fields[19] != self.start_ticks:
            raise RuntimeError('Adopted PID was reused')
        if fields[0] != 'Z':
            return None
        status = int(fields[49])
        return -os.WTERMSIG(status) if os.WIFSIGNALED(status) else os.WEXITSTATUS(status)

    def wait(self, timeout=None):
        start = time.monotonic()
        while True:
            code = self.poll()
            if code is not None:
                return code
            if timeout is not None and time.monotonic() - start >= timeout:
                raise subprocess.TimeoutExpired(str(self.pid), timeout)
            time.sleep(.2)


def run(cmd, log, gpu, phase, row, slot=None, adopted_pid=None, deterministic=False, original_started_at=None):
    if adopted_pid is None:
        resource_gate(gpu)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    if deterministic:
        env.update(PYTHONHASHSEED='42', CUBLAS_WORKSPACE_CONFIG=':4096:8', CUDA_LAUNCH_BLOCKING='1')
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a' if adopted_pid is not None else 'w') as handle:
        if adopted_pid is None:
            handle.write(json.dumps(cmd) + '\n'); handle.flush()
            child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        else:
            child = AdoptedProcess(adopted_pid)
        state = dict(phase=phase, row=row, gpu=gpu, pid=child.pid, log=str(log), command=cmd,
                     status='running', started_at=original_started_at or time.strftime('%Y-%m-%dT%H:%M:%S'),
                     monitored_since=time.strftime('%Y-%m-%dT%H:%M:%S'),
                     adopted=adopted_pid is not None, deterministic_rerun=deterministic)
        status_file = OUT / ('slot_%s.json' % slot if slot is not None else 'lane%d.json' % gpu)
        write_json(status_file, state)
        watched = Path(cmd[cmd.index('--experiment_root') + 1]) if '--experiment_root' in cmd else log.parent
        last_progress = time.time()
        sizes = {}
        anomaly = None
        while child.poll() is None:
            paths = {log, *watched.rglob('*.log')}
            for path in paths:
                if not path.is_file():
                    continue
                size = path.stat().st_size
                if size != sizes.get(str(path), 0):
                    last_progress = time.time()
                    with path.open('rb') as stream:
                        stream.seek(max(0, sizes.get(str(path), 0) - 200))
                        recent = stream.read().decode('utf-8', errors='replace')
                    sizes[str(path)] = size
                    if re.search(r'(?<![\w])(?:loss|ot)\s*[=:]\s*[-+]?(?:nan|inf)\b', recent, re.I):
                        anomaly = 'Non-finite training loss in ' + str(path)
                    if re.search(r'CUDA (?:error|out of memory)|CUBLAS_STATUS_\w+|device-side assert triggered', recent):
                        anomaly = 'CUDA runtime error in ' + str(path)
                    for token in re.findall(r'(?<![\w])(?:loss|ot)\s*[=:]\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)', recent, re.I):
                        value = float(token)
                        if 0 < abs(value) < 1e-30:
                            anomaly = 'Suspicious subnormal training loss in ' + str(path)
            if time.time() - last_progress > 1800:
                anomaly = 'No log progress for 30 minutes; diagnosis required'
            if shutil.disk_usage(OUT).free < 5 * 2 ** 30:
                anomaly = 'Disk free space fell below 5 GiB'
            if anomaly:
                write_json(log.with_suffix('.anomaly.json'), dict(reason=anomaly, pid=child.pid, command=cmd))
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(15)
        rc = child.wait()
        state.update(status='complete' if rc == 0 and not anomaly else 'failed', exit_code=rc,
                     anomaly=anomaly, finished_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
        write_json(status_file, state)
        write_json(log.with_suffix('.status.json'), state)
    if rc or anomaly:
        STOP.set()
        raise RuntimeError('%s failed (rc=%d); inspect and rerun deterministically in a fresh directory, no automatic resume' % (row, rc))


def check_eval(directory, ds, tag='best'):
    actual = json.loads((directory / ('eval_%s_%s.json' % (ds, tag))).read_text())['results'][ds]
    records = json.loads((directory / ('eval_%s_%s_records.json' % (ds, tag))).read_text())['datasets'][ds]
    reference = json.loads((OUT / 'preflight' / (ds + '_full_records.json')).read_text())['datasets'][ds]
    paths = [r['seq_path'] for r in records]
    if len(paths) != len(set(paths)) or set(paths) != {r['seq_path'] for r in reference}:
        raise RuntimeError('Evaluation has incomplete or duplicate sequence coverage: ' + str(directory))
    for key in ('obj_trans_err_fusion_refine', 'hoi_err_fusion', 'obj_jitter'):
        if not math.isfinite(actual[key]):
            raise RuntimeError('Non-finite aggregate ' + key)
    for record in records:
        for metric, (_, key) in METRICS.items():
            if key not in record:
                raise RuntimeError('Missing record metric: ' + key)
            count_key = ('n_bimanual_frames' if 'bimanual' in metric else
                         'n_single_hand_frames' if 'single_hand' in metric else None)
            empty_contact = metric == 'hoi_err_fusion' and record['n_bimanual_frames'] + record['n_single_hand_frames'] == 0
            empty_jitter = metric == 'obj_jitter' and record['num_frames'] < 3
            expected_empty = empty_contact or empty_jitter or (count_key is not None and record[count_key] == 0)
            if expected_empty:
                if not math.isnan(record[key]):
                    raise RuntimeError('Empty subset must have NaN metric: ' + key)
            elif not math.isfinite(record[key]):
                raise RuntimeError('Unexpected non-finite sequence metric: ' + key + ': ' + record['seq_path'])


def oracle_eval(ds, row, gpu):
    baseline = 'imuhoi3b' if row.startswith('imuhoi3b') else 'full'
    old = baseline == 'imuhoi3b'
    pipe = OUT / ds / baseline / ROWS[baseline]
    stages = list(pipe.glob('object_trans_*/best_object_trans.pt'))
    if len(stages) != 1:
        raise RuntimeError('Ambiguous trained stage: ' + str(pipe))
    stage = stages[0].parent
    hp, vc = upstream(ds, old)
    for name, fallback in [('hp', hp), ('vc', vc)]:
        candidate = stage / ('best_human_pose.pt' if name == 'hp' else 'best_velocity_contact.pt')
        if name == 'hp': hp = candidate if candidate.is_file() else fallback
        else: vc = candidate if candidate.is_file() else fallback
    directory = OUT / ds / row
    directory.mkdir(parents=True, exist_ok=False)
    target = directory / ('eval_%s_best.json' % ds)
    cmd = [PYTHON, '-u', str(ROOT / 'eval_batch_online.py'), '--config', str(pipe / 'config.yaml'),
           '--dataset', ds, '--hp_ckpt', str(hp), '--vc_ckpt', str(vc), '--ot_ckpt', str(stages[0]),
           '--velocity_contact_arch', 'imuhoi' if old else 'v5', '--object_trans_arch', 'imuhoi' if old else 'v2',
           '--simulate_imu_noise', '--simulate_imu_noise_seed', '42', '--seed', '42',
           '--num_workers', '2', '--online_batch_size', '48', '--per_joint_rot_error', '--oracle_vc_contact', 'all',
           '--output_json', str(target), '--sequence_records_json', str(target.with_name(target.stem + '_records.json'))]
    run(cmd, directory / 'eval.log', gpu, 'oracle_eval', ds + '/' + row)
    check_eval(directory, ds)


def lane(gpu, ds, rows, smoke=False):
    with open('/tmp/imuhoi_ot_ablation_gpu%d.lock' % gpu, 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for row in rows:
            if STOP.is_set():
                raise RuntimeError('Peer lane failed; no new job will be dispatched')
            directory, cmd = train_command(ds, row, gpu, smoke)
            # Existing output requires a human/agent diagnosis; never resume it here.
            if directory.exists():
                status_file = OUT / 'logs' / (('smoke' if smoke else ds) + '_' + row + '.status.json')
                if status_file.is_file() and json.loads(status_file.read_text()).get('status') == 'complete':
                    check_eval(directory / ROWS[row], ds)
                    check_eval(directory / ROWS[row], ds, 'final')
                    print('Verified completed job; skipping: ' + str(directory), flush=True)
                    continue
                raise FileExistsError('Refusing automatic resume of incomplete job: ' + str(directory))
            run(cmd, OUT / 'logs' / (('smoke' if smoke else ds) + '_' + row + '.log'),
                gpu, 'smoke' if smoke else 'formal', ds + '/' + row)
            check_eval(directory / ROWS[row], ds)
            check_eval(directory / ROWS[row], ds, 'final')
        if not smoke:
            for row in ('full_oracle_eval', 'imuhoi3b_oracle_eval'):
                if STOP.is_set():
                    raise RuntimeError('Peer lane failed; stopping before oracle evaluation')
                oracle_eval(ds, row, gpu)
            summarize(ds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['dry_run', 'smoke', 'formal', 'smoke_then_formal'], required=True)
    args = parser.parse_args()
    if os.environ.get('IMUHOI_NOISE_KEY_MODE', 'reference').strip().lower() == 'native':
        raise RuntimeError('Published noise realization requires reference noise keys')
    if args.phase == 'dry_run':
        for gpu, ds in enumerate(('omomo', 'behave')):
            for row in list(ROWS)[:6]:
                directory, cmd = train_command(ds, row, gpu)
                output = subprocess.check_output(cmd + ['--dry_run'], cwd=ROOT, text=True)
                target = OUT / 'preflight' / ('dry_run_' + ds + '_' + row + '.json')
                target.write_text(output)
        return
    receipt = json.loads((OUT / 'preflight/reproduction_results.json').read_text())
    if len(receipt) != 10 or not all(row['passed'] for row in receipt):
        raise RuntimeError('Published reproduction gate has not passed')
    if not (OUT / 'preflight/implementation_verified.json').is_file():
        raise RuntimeError('Implementation verification gate has not passed')
    if not json.loads((OUT / 'preflight/noise_key_check_20261103.json').read_text())['passed']:
        raise RuntimeError('Noise key verification has not passed')
    if args.phase in ('smoke', 'smoke_then_formal'):
        write_json(OUT / 'matrix_status.json', dict(phase='smoke', status='running', pid=os.getpid()))
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(lane, 0, 'omomo', ['no_closedloop', 'gtc'], True),
                    pool.submit(lane, 1, 'omomo', ['learned_gate', 'imuhoi3b_gtc'], True)]
            for job in jobs: job.result()
        write_json(OUT / 'smoke_complete.json', dict(passed=True, rows=['no_closedloop', 'learned_gate', 'gtc', 'imuhoi3b_gtc']))
    if args.phase in ('formal', 'smoke_then_formal'):
        if not (OUT / 'smoke_complete.json').is_file():
            raise RuntimeError('Smoke tests have not passed')
        metric_receipt = OUT / 'preflight/postimplementation_evaluation/verification.json'
        if not metric_receipt.is_file():
            raise RuntimeError('Published-checkpoint metric invariance has not passed')
        metric_verification = json.loads(metric_receipt.read_text())
        if not metric_verification.get('passed') or len(metric_verification.get('results', [])) != 10:
            raise RuntimeError('Incomplete published-checkpoint metric invariance verification')
        write_json(OUT / 'matrix_status.json', dict(phase='formal', status='running', pid=os.getpid()))
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(lane, gpu, ds, list(ROWS)[:6]) for gpu, ds in enumerate(('omomo', 'behave'))]
            for job in jobs: job.result()
        subprocess.run([PYTHON, str(ROOT / 'scripts/ot_ablation/finalize_report.py')], cwd=ROOT, check=True)
        write_json(OUT / 'complete.json', dict(passed=True, datasets=['omomo', 'behave']))
        write_json(OUT / 'matrix_status.json', dict(phase='complete', status='complete', pid=os.getpid()))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        write_json(OUT / 'matrix_status.json', dict(status='failed', error=str(exc), pid=os.getpid()))
        raise
