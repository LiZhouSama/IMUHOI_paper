"""Apply a reviewed snapshot only after all ten reproductions pass, then run the matrix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/IMUHOI++/RNN_cano/ot_ablation_20261102'
PYTHON = '/workspace/envs/IMUHOI/bin/python'
TESTS = ['test_rnn_object_trans_v2.py', 'test_rnn_ot_v2_armrot_biclose.py',
         'test_rnn_ot_known_prefix_fast_path.py', 'test_rnn_ot_bimanual_closure.py',
         'test_rnn_ot_forearm_obj_rotation.py', 'test_eval_hoi_metric.py', 'test_rnn_online_inference.py',
         'test_rnn_vc_ot_compat.py', 'test_rnn_ot_arch_loss_weights.py', 'test_rnn_vc_v5.py',
         'test_rnn_imuhoi_arch.py', 'test_sequence_noise_key.py', 'test_rnn_ot_ablation.py']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def state(phase, **extra):
    payload = dict(phase=phase, pid=os.getpid(), updated_at=time.strftime('%Y-%m-%dT%H:%M:%S'), **extra)
    file = OUT / 'continuation_status.json'
    temporary = file.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(file)
    print(json.dumps(payload), flush=True)


def checked(cmd, name, cpu=False):
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    if cpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    target = OUT / 'preflight' / name
    with target.open('w') as log:
        process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        state('running_check', command=cmd, child_pid=process.pid, log=str(target))
        rc = process.wait()
    if rc:
        raise RuntimeError('%s exited %d; see %s' % (cmd, rc, target))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reproduction-pid', type=int, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args()
    receipt = OUT / 'preflight/reproduction_results.json'
    state('waiting_for_all_ten_reproductions', reproduction_pid=args.reproduction_pid)
    while not receipt.is_file():
        try:
            cmdline = (Path('/proc') / str(args.reproduction_pid) / 'cmdline').read_bytes()
        except FileNotFoundError:
            raise RuntimeError('Reproduction process exited without a passing ten-pipeline receipt')
        if b'reproduce_published.py' not in cmdline:
            raise RuntimeError('Reproduction PID no longer belongs to the expected process')
        time.sleep(15)
    records = json.loads(receipt.read_text())
    expected = {ds + '_' + model for ds in ('omomo', 'behave', 'imhd', 'pahoi', 'hodome') for model in ('full', 'imuhoi3b')}
    if {r['job'] for r in records} != expected or len(records) != 10 or not all(r['passed'] for r in records):
        raise RuntimeError('Reproduction gate did not pass all ten exact jobs')
    manifest = json.loads((args.snapshot / 'manifest.json').read_text())
    # Verify the entire snapshot and destination before the first edit.
    for name, hashes in manifest['files'].items():
        if digest(args.snapshot / name) != hashes['new_sha256'] or digest(ROOT / name) != hashes['previous_sha256']:
            raise RuntimeError('Code changed after snapshot review: ' + name)
    for name, expected_hash in manifest['noise_fix_sha256'].items():
        if digest(ROOT / name) != expected_hash:
            raise RuntimeError('Noise-key fix changed: ' + name)
    state('applying_verified_implementation_snapshot')
    for name in manifest['files']:
        target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.snapshot / name, target)
    checked([PYTHON, '-m', 'pytest', '-q', *['test/' + name for name in TESTS]], 'post_apply_tests.log', cpu=True)
    checked([PYTHON, 'scripts/ot_ablation/verify_defaults.py', '--output',
             str(OUT / 'preflight/defaults_bitwise_applied.json')], 'post_apply_bitwise.log', cpu=True)
    checked([PYTHON, 'scripts/ot_ablation/run_matrix.py', '--phase', 'dry_run'], 'post_apply_dry_run.log', cpu=True)
    for ds in ('omomo', 'behave'):
        for row in ('full', 'no_closedloop', 'learned_gate', 'gtc', 'imuhoi3b', 'imuhoi3b_gtc'):
            config = json.loads((OUT / 'preflight' / ('dry_run_%s_%s.json' % (ds, row))).read_text())['resolved_configs']
            cfg, = config.values()
            assert cfg['human_pose_smoothing_half_width'] == 7 and cfg['online_obj_vel_init_diff_frames'] == 3
            if row == 'no_closedloop':
                assert cfg['object_trans_per_hand_heads'] and not cfg['object_trans_state_feedback']
                assert not cfg['object_trans_bimanual_closure'] and not cfg['object_trans_forearm_obj_rotation']
                assert cfg['v2_fk_filter_alpha'] == 1. and cfg['v2_fk_filter_beta'] == 0.
            if row == 'learned_gate':
                assert cfg['object_trans_v2_fusion'] == 'learned' and cfg['object_trans_static_gate'] == 'none'
                assert not cfg['object_trans_static_candidate'] and cfg['object_trans_bimanual_closure']
                assert cfg['loss_weights']['hoi_fused_l'] == cfg['loss_weights']['hoi_fused_r'] == 10.
                assert cfg['loss_weights']['gate_weak'] == 0.
            if row.endswith('gtc'):
                assert cfg['ot_train_oracle_contact']
    (OUT / 'preflight/implementation_verified.json').write_text(json.dumps(dict(
        passed=True, tests=125, snapshot=str(args.snapshot), default_forward='bitwise_equal_all_10_checkpoints',
        dry_runs=12, noise_fix_preserved=True), indent=2) + '\n')
    state('starting_smoke_then_formal')
    checked([PYTHON, '-u', 'scripts/ot_ablation/run_matrix.py', '--phase', 'smoke_then_formal'], 'matrix.log')
    state('complete')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        state('failed', error=str(exc))
        traceback.print_exc()
        raise SystemExit(1)
