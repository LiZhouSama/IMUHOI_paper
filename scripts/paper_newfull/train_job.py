#!/usr/bin/env python
"""Rebuild a paper row with the new OT, reusing its original HP/VC-stage inputs.

Only plugin (20 rows) and imuhoivc (5 rows) are trained. Original outputs are read-only.
Every job is checked against its original resolved config before it is allowed to train.
Use the campaign's frozen runtime as --runtime on the server; --source is the data checkout.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import yaml

VARIANT = 'v2c_lg_static_biclose'
OLD_VARIANT = 'v2_armrot_biclose'
DATASETS = ('omomo', 'behave', 'imhd', 'pahoi', 'hodome')
DATES = dict(omomo='20261030', behave='20261031', imhd='20261101', pahoi='20261101', hodome='20261101')
OLD_ROOTS = ('/workspace/IMUHOI', '/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI')
CAMPAIGN = 'outputs/IMUHOI++/RNN_cano/paper_newfull_20261113'


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def relocate(value, source):
    if isinstance(value, dict):
        return {k: relocate(v, source) for k, v in value.items()}
    if isinstance(value, list):
        return [relocate(v, source) for v in value]
    if isinstance(value, str):
        for prefix in OLD_ROOTS:
            if value.startswith(prefix + '/'):
                return str(source / value[len(prefix) + 1:])
        if value.startswith(('process/', 'datasets/', 'outputs/')):
            return str(source / value)
    return value


def flatten(value, prefix=''):
    out = {}
    for k, v in value.items():
        if isinstance(v, dict):
            out.update(flatten(v, prefix + k + '.'))
        else:
            out[prefix + k] = v
    return out


def prepare(args):
    source, runtime = args.source.resolve(), args.runtime.resolve()
    runs = source / 'outputs/IMUHOI++/RNN_cano'
    ds = args.dataset
    if args.kind == 'plugin':
        if args.method not in ('dip18', 'tip', 'transpose', 'globalpose'):
            raise ValueError('plugin requires --method dip18|tip|transpose|globalpose')
        old_root = runs / 'hp_plugin_20261105' / ds / args.method / 'pipeline'
        job_id = f'plugin_{ds}_{args.method}_s42'
    else:
        old_root = runs / f'vc_ablation_{ds}_{DATES[ds]}' / 'imuhoivc/pipeline'
        job_id = f'imuhoivc_{ds}_s42'
    manifest_path = old_root / 'experiment_manifest.json'
    manifest = relocate(json.loads(manifest_path.read_text()), source)
    if manifest.get('seed') != 42:
        raise ValueError(f'{job_id}: reference is not training seed 42')
    hp = Path(manifest['stages']['human_pose']['checkpoint']).resolve()
    vc = Path(manifest['stages']['velocity_contact']['checkpoint']).resolve()
    for path in (hp, vc):
        if not path.is_file():
            raise FileNotFoundError(path)
    overrides = copy.deepcopy(manifest.get('shared_overrides', {}))
    if args.kind == 'plugin':
        cache = json.loads(hp.read_text())
        if cache.get('status') != 'complete' or cache.get('method') != args.method:
            raise ValueError(f'{job_id}: incomplete or mismatched HP cache')
        overrides.update(external_hp_method=args.method, external_hp_cache_dir=str(hp.parent))
    base_path = Path(manifest['source_config'])
    base = relocate(yaml.safe_load(base_path.read_text()), source)
    out_root = source / CAMPAIGN
    cfg_path = out_root / 'inputs' / f'{job_id}.yaml'
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_text = yaml.safe_dump(base, sort_keys=False)
    if cfg_path.exists() and cfg_path.read_text() != cfg_text:
        raise RuntimeError(f'{job_id}: input recipe changed after preparation; refusing overwrite')
    if not cfg_path.exists():
        cfg_path.write_text(cfg_text)
    output = out_root / 'train' / job_id
    cmd = [sys.executable, str(runtime / 'scripts/run_behave_full_pipeline_trust.py'),
           '--cfg', str(cfg_path), '--experiment_root', str(output), '--dataset', ds,
           '--variants', VARIANT, '--run_tag', job_id, '--seed', '42', '--eval_seed', '42',
           '--vc_arch', 'v5' if args.kind == 'plugin' else 'imuhoi',
           '--skip_hp', str(hp), '--skip_vc', str(vc), '--gpu', str(args.gpu),
           '--num_workers', '2', '--eval_batch_size', '48', '--max_parallel', '1',
           '--max_attempts', '1', '--schedule_scale', 'auto', '--resume', '--eval_records',
           '--check_gpu_before_stage']
    for k, v in sorted(overrides.items()):
        cmd += ['--set', f'{k}={json.dumps(v)}']
    env = dict(os.environ, IMUHOI_PYTHON=sys.executable, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               PYTHONUNBUFFERED='1', CUDA_VISIBLE_DEVICES='')
    result = subprocess.run(cmd + ['--dry_run'], cwd=runtime, env=env, capture_output=True, text=True, check=True)
    dry = json.loads(result.stdout)
    reference = relocate(yaml.safe_load((old_root / OLD_VARIANT / 'config.yaml').read_text()), source)
    expected = copy.deepcopy(reference)
    orchestrator = runpy.run_path(str(runtime / 'scripts/run_behave_full_pipeline_trust.py'))
    orchestrator['deep_update'](expected, orchestrator['VARIANTS'][VARIANT]['overrides'])
    actual = relocate(dry['resolved_configs'][VARIANT], source)
    ignored = {'save_dir', 'early_stopping_patience_epochs', 'early_stopping_min_epochs',
               'joint_train_early_stopping_patience_epochs', 'joint_train_early_stopping_min_epochs'}
    a, b = flatten(expected), flatten(actual)
    diffs = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b))
             if k not in ignored and a.get(k) != b.get(k)}
    schedule_diff = {k: [manifest['schedule'].get(k), v] for k, v in dry['schedule'].items()
                     if manifest['schedule'].get(k) != v}
    check = dict(job_id=job_id, reference_manifest=str(manifest_path), reference_sha256=sha(manifest_path),
                 source_config=str(base_path), config=str(cfg_path), output=str(output),
                 hp=str(hp), hp_sha256=sha(hp), vc=str(vc), vc_sha256=sha(vc),
                 training_seed=42, evaluation_seed=42, reporting_checkpoint='final',
                 command=cmd, schedule=dry['schedule'], unexpected_config_differences=diffs,
                 schedule_differences=schedule_diff, passed=not diffs and not schedule_diff)
    atomic_json(out_root / 'preflight' / f'{job_id}.json', check)
    if not check['passed']:
        raise RuntimeError(json.dumps({'job': job_id, 'config_differences': diffs,
                                       'schedule_differences': schedule_diff}, ensure_ascii=False))
    return job_id, cmd, output, env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=('plugin', 'imuhoivc'))
    p.add_argument('dataset', choices=DATASETS)
    p.add_argument('--method')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--runtime', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--preflight', action='store_true')
    args = p.parse_args()
    job_id, cmd, out, env = prepare(args)
    print(f'{job_id}: config and schedule preflight PASS', flush=True)
    if args.preflight:
        return 0
    env.pop('CUDA_VISIBLE_DEVICES', None)  # orchestrator maps its selected physical GPU to device 0
    result = subprocess.run(cmd, cwd=args.runtime.resolve(), env=env)
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
