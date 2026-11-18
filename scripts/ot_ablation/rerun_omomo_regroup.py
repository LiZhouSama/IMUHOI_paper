"""OMOMO-only biclose regrouping and VC-v5/original-OT comparison."""
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from scripts.ot_ablation.run_concurrent import logged_losses

REVISION = matrix.OUT / 'revisions/omomo_biclose_regroup_20261105'
STATE = matrix.OUT / 'omomo_regroup_revision.json'
REPORT = ROOT / 'experiments/07_ot_module_ablation'
JOBS = {
    'no_closedloop': dict(variant='v2abl_no_closedloop_biclose', gpu=0, marker=33),
    'learned_gate': dict(variant='v2abl_learned_gate64_nobiclose', gpu=1, marker=86),
    'our_vc_imuhoi3b_ot': dict(variant='vc_v5_ot_3branch', gpu=1, marker=0),
}
STATE_LOCK = threading.Lock()


def update_state(**values):
    with STATE_LOCK:
        state = json.loads(STATE.read_text())
        state.update(values)
        matrix.write_json(STATE, state)


def row_state(row, **values):
    with STATE_LOCK:
        state = json.loads(STATE.read_text())
        state['rows'][row].update(values)
        matrix.write_json(STATE, state)


def command_for(row, phase, retry=False):
    spec = JOBS[row]
    _, command = matrix.train_command('omomo', 'full', spec['gpu'], smoke=phase == 'smoke')
    directory = REVISION / phase / (row + ('_isolated_retry' if retry else ''))
    command[command.index('--experiment_root') + 1] = str(directory)
    command[command.index('--variants') + 1] = spec['variant']
    command[command.index('--run_tag') + 1] = 'omomo_regroup_20261105_' + row + '_' + phase
    return directory, command


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    if STATE.exists():
        raise FileExistsError('Revision already registered; no implicit resume: ' + str(STATE))
    if os.environ.get('IMUHOI_NOISE_KEY_MODE', 'reference') != 'reference':
        raise RuntimeError('Published reference noise keys required')
    invariant = json.loads((REVISION / 'default_invariance.json').read_text())
    if len(invariant) != 10 or not all(x['published_checkpoint_forward_bitwise_equal'] for x in invariant):
        raise RuntimeError('Default invariance check missing')
    tests = json.loads((REVISION / 'tests.json').read_text())
    if not tests.get('passed'):
        raise RuntimeError('Unit tests must pass before training')
    shutil.copytree(REPORT, REVISION / 'previous_report')
    protected = list((REPORT / 'behave').rglob('*')) + [REPORT / 'gtc_table.md', REPORT / 'gtc_table.tex']
    matrix.write_json(REVISION / 'protected_hashes.json', {str(p): digest(p) for p in protected if p.is_file()})
    sources = ['model/rnn/ot_ablation.py', 'model/rnn/object_trans_v2.py', 'model/rnn/object_trans.py',
               'scripts/run_behave_full_pipeline_trust.py', 'train/rnn/train_object_trans.py',
               'utils/utils.py', 'dataset/dataset_IMUHOI.py', 'test/test_rnn_ot_omomo_regroup.py']
    sources += [str(p.relative_to(ROOT)) for p in (ROOT / 'scripts/ot_ablation').glob('*.py')]
    for relative in sources:
        target = REVISION / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    matrix.write_json(REVISION / 'source_hashes.json', {p: digest(ROOT / p) for p in sources})
    state = dict(revision=REVISION.name, dataset='omomo', phase='preflight', status='running',
                 pid=os.getpid(), started_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
                 allowed_gpus=[0, 1], maximum_jobs_per_gpu=2, tests=tests,
                 rows={row: dict(spec, status='pending') for row, spec in JOBS.items()},
                 definition='Biclose belongs to fixed fusion: A retains biclose, B removes it and uses 64x1 gate; C swaps original VC for VC-v5 with original OT/HP+OT recipe')
    matrix.write_json(STATE, state)
    for row in JOBS:
        for phase in ('smoke', 'formal'):
            _, command = command_for(row, phase)
            result = subprocess.run(command + ['--dry_run'], cwd=ROOT, check=True, text=True, capture_output=True)
            matrix.write_json(REVISION / ('dry_run_' + row + '_' + phase + '.json'), json.loads(result.stdout))
    subprocess.run([matrix.PYTHON, str(ROOT / 'scripts/ot_ablation/finalize_report.py')], cwd=ROOT, check=True)


def validate_run(directory, row):
    import torch
    from utils.utils import load_config
    from model.rnn import build_object_trans_module
    spec = JOBS[row]
    pipeline = directory / spec['variant']
    for tag in ('best', 'final'):
        matrix.check_eval(pipeline, 'omomo', tag)
    for path in pipeline.glob('*.log'):
        if path.name.startswith(('object_trans_joint_train', 'eval_')):
            if 'IMU noise keys re-rooted to the reference checkout:' not in path.read_text(errors='replace'):
                raise RuntimeError('Missing reference noise keys: ' + str(path))
    cfg = load_config(str(pipeline / 'config.yaml'))
    model = build_object_trans_module(cfg)
    manifest = json.loads((directory / 'experiment_manifest.json').read_text())
    run = manifest['pipelines'][spec['variant']]
    state = torch.load(run['joint_ot_ckpt'], map_location='cpu')['model_state_dict']
    model.load_state_dict(state)
    assert model.ot_ablation_code == spec['marker']
    assert cfg.velocity_contact_arch == 'v5'
    if row == 'no_closedloop':
        assert model.bimanual_closure_enabled and not model._state_feedback_enabled()
        assert not model.fk_filter_enabled and not model.forearm_obj_rotation_enabled
        assert len(model.object_trans_head.heads) == 2
    elif row == 'learned_gate':
        assert not model.bimanual_closure_enabled and model._state_feedback_enabled()
        assert model.fk_filter_enabled and model.forearm_obj_rotation_enabled
        assert [(h.n_hidden, h.n_rnn_layer) for h in model.object_trans_head.heads] == [(192, 2), (192, 2), (64, 1)]
    else:
        assert cfg.object_trans_arch == 'imuhoi'
        assert [(h.n_hidden, h.n_rnn_layer) for h in
                (model.lhand_fk_head, model.rhand_fk_head, model.gating_head)] == [(128, 2), (128, 2), (64, 1)]
        assert Path(run['joint_vc_ckpt']) == matrix.upstream('omomo', False)[1]
        assert Path(run['joint_hp_ckpt']).parent == Path(run['stage_dir'])
    matrix.write_json(directory / 'verification.json', dict(passed=True, row=row,
                      marker=spec['marker'], parameters=sum(p.numel() for p in model.parameters()),
                      best_and_final_full_sequence_coverage=True, reference_noise_keys=True))


def execute(row, phase, retry=False):
    directory, command = command_for(row, phase, retry)
    if directory.exists():
        raise FileExistsError('Refusing overwrite or resume: ' + str(directory))
    log = REVISION / 'logs' / (row + '_' + phase + ('_isolated_retry' if retry else '') + '.log')
    row_state(row, status='running', phase=phase, output=str(directory), isolated_retry=retry)
    try:
        matrix.run(command, log, JOBS[row]['gpu'], phase, 'omomo/' + row,
                   slot='regroup_' + row, deterministic=retry)
        validate_run(directory, row)
    except Exception as error:
        row_state(row, status='failed', error=str(error))
        matrix.write_json(log.with_suffix('.failure.json'), dict(row=row, phase=phase, error=str(error),
                          output=str(directory), isolated_retry=retry))
        raise
    row_state(row, status=phase + '_complete', output=str(directory))
    return directory


def gpu_phase(gpu, phase):
    # At most two initial independent tasks. All finish before any fresh retry.
    rows = [row for row, spec in JOBS.items() if spec['gpu'] == gpu]
    complete, failed = {}, []
    with ThreadPoolExecutor(len(rows)) as pool:
        futures = {pool.submit(execute, row, phase): row for row in rows}
        for future in as_completed(futures):
            row = futures[future]
            try:
                complete[row] = future.result()
            except Exception:
                failed.append(row)
    for row in failed:
        original, _ = command_for(row, phase)
        retry, _ = command_for(row, phase, True)
        try:
            complete[row] = execute(row, phase, retry=True)
        finally:
            a, b = logged_losses(original), logged_losses(retry)
            n = min(len(a), len(b))
            matrix.write_json(REVISION / 'logs' / (row + '_' + phase + '.loss_comparison.json'), dict(
                compared_epochs=n, equal_at_logged_precision=a[:n] == b[:n] if n else None,
                first_mismatch=next((i for i in range(n) if a[i] != b[i]), None),
                note='Original failed output retained; fresh deterministic isolated run, never resumed.'))
    return complete


def publish(completed):
    for row, directory in completed.items():
        canonical = matrix.OUT / 'omomo' / row
        if canonical.exists() or canonical.is_symlink():
            archived = REVISION / 'superseded' / row
            archived.parent.mkdir(parents=True, exist_ok=True)
            if archived.exists() or archived.is_symlink():
                raise FileExistsError(archived)
            canonical.rename(archived)
        canonical.symlink_to(directory, target_is_directory=True)
        row_state(row, status='complete', output=str(directory))
    update_state(status='complete', phase='complete', finished_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    subprocess.run([matrix.PYTHON, str(ROOT / 'scripts/ot_ablation/finalize_report.py')], cwd=ROOT, check=True)
    for path, expected in json.loads((REVISION / 'protected_hashes.json').read_text()).items():
        if digest(Path(path)) != expected:
            raise RuntimeError('Protected BEHAVE/GTC report changed: ' + path)
    matrix.write_json(REVISION / 'complete.json', dict(passed=True, rows=list(completed), behave_unchanged=True))


def main():
    locks = []
    try:
        for gpu in (0, 1):
            lock = open('/tmp/imuhoi_ot_ablation_gpu%d.lock' % gpu, 'w')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(lock)
        prepare()
        for phase in ('smoke', 'formal'):
            update_state(phase=phase)
            with ThreadPoolExecutor(2) as pool:
                futures = [pool.submit(gpu_phase, gpu, phase) for gpu in (0, 1)]
                completed = {}
                for future in futures:
                    completed.update(future.result())
            matrix.write_json(REVISION / (phase + '_complete.json'), dict(passed=True, outputs={k: str(v) for k,v in completed.items()}))
        publish(completed)
    except Exception as error:
        if STATE.exists():
            update_state(status='failed', error=str(error))
        raise
    finally:
        for lock in locks:
            lock.close()


if __name__ == '__main__':
    main()
