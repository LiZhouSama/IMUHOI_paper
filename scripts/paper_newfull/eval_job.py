#!/usr/bin/env python
"""One paper-only inference job (new full or the retrained IMUHOI-VC row).

Reuses existing evaluators without changing runtime/model code. Baseline replay gates all
server sensitivity jobs against the frozen local seed-42 final reference. A .done marker is
written only after protocol, sequence-set and numerical checks pass.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import yaml

from train_job import CAMPAIGN, DATASETS, VARIANT, atomic_json, relocate, sha


def paths(campaign, kind, ds, condition, row):
    if kind in ('baseline', 'sensitivity'):
        stem = campaign / 'sensitivity/runs' / f'{ds}_ours_{condition}'
    elif kind == 'cross':
        stem = campaign / 'cross' / f'eval_{ds}'
    else:
        stem = campaign / 'vc' / ds / row / 'eval_dump'
    return dict(output=stem.with_suffix('.json'), records=stem.with_name(stem.name + '_records.json'),
                log=stem.with_suffix('.log'), done=stem.with_suffix('.done'),
                verify=stem.with_name(stem.name + '_verification.json'))


def full_source(source, campaign, ds):
    refs = json.loads((campaign / 'inputs/full_sources.json').read_text())
    info = refs[ds]
    assets = campaign / info['asset_dir']
    for name in ('config.yaml', 'hp_stage.pt', 'final_velocity_contact.pt', 'final_object_trans.pt'):
        if sha(assets / name) != info['sha256'][name]:
            raise RuntimeError(f'Corrupt frozen asset: {ds}/{name}')
    cfg = relocate(yaml.safe_load((assets / 'config.yaml').read_text()), source)
    cfg_path = campaign / 'inputs' / f'full_eval_{ds}.yaml'
    text = yaml.safe_dump(cfg, sort_keys=False)
    if cfg_path.exists() and cfg_path.read_text() != text:
        raise RuntimeError(f'Evaluation config changed: {cfg_path}')
    if not cfg_path.exists():
        tmp = cfg_path.with_name(cfg_path.name + f'.{os.getpid()}.tmp')
        tmp.write_text(text); tmp.replace(cfg_path)
    return dict(config=cfg_path, hp=assets/'hp_stage.pt', vc=assets/'final_velocity_contact.pt',
                ot=assets/'final_object_trans.pt', vc_arch='v5', reference=assets/'reference.json',
                reference_records=assets/'reference_records.json')


def imuhoivc_source(source, campaign, ds):
    base = campaign / 'train' / f'imuhoivc_{ds}_s42' / VARIANT
    record_path = base / f'eval_{ds}_final_records.json'
    data = json.loads(record_path.read_text())
    p = data['protocol']
    if p['velocity_contact_arch'] != 'imuhoi':
        raise RuntimeError('Expected the retrained IMUHOI-VC row')
    vc, ot = Path(p['velocity_contact_checkpoint']), Path(p['object_trans_checkpoint'])
    if vc.name != 'final_velocity_contact.pt' or ot.name != 'final_object_trans.pt':
        raise RuntimeError('Refusing non-final VC/OT checkpoints')
    return dict(config=Path(data['config']), hp=Path(p['human_pose_checkpoint']), vc=vc, ot=ot,
                vc_arch='imuhoi', reference=base/f'eval_{ds}_final.json', reference_records=record_path)


def perturb(condition):
    if condition == 's0':
        return [], ['--oracle_vc_contact', 'all']
    for prefix, flag in [('on', '--onset_shift'), ('rel', '--release_shift')]:
        if condition.startswith(prefix):
            shift = int(condition[len(prefix):])
            if shift not in (-30,-15,-10,-5,5,10,15,30):
                raise ValueError(condition)
            return [flag, str(shift)], ['--oracle_vc_contact', 'all']
    if condition[:1] in ('f','p') and condition[1:] in ('01','02','05','10','20'):
        frac = int(condition[1:]) / 100
        if condition[0] == 'f':
            return ['--flip_frac', str(frac)], ['--oracle_vc_contact', 'all']
        return ['--flip_pred_frac', str(frac)], []
    raise ValueError(f'Unexpected paper sensitivity condition: {condition}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=('baseline','sensitivity','cross','probs'))
    p.add_argument('dataset', choices=DATASETS)
    p.add_argument('--condition', default='p00')
    p.add_argument('--row', choices=('full','imuhoivc'), default='full')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--runtime', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    source, runtime = args.source.resolve(), args.runtime.resolve()
    campaign = source / CAMPAIGN
    target_ds = args.dataset
    source_ds = 'omomo' if args.kind == 'cross' else target_ds
    spec = (imuhoivc_source(source, campaign, source_ds) if args.row == 'imuhoivc'
            else full_source(source, campaign, source_ds))
    out = paths(campaign, args.kind, target_ds, args.condition, args.row)
    if args.kind == 'sensitivity' and not args.dry_run:
        gate = paths(campaign, 'baseline', target_ds, 'p00', 'full')['done']
        if not gate.is_file():
            raise RuntimeError(f'Baseline replay has not been verified: {gate}')
    common = ['--config', str(spec['config']), '--dataset', target_ds,
              '--hp_ckpt', str(spec['hp']), '--vc_ckpt', str(spec['vc']), '--ot_ckpt', str(spec['ot']),
              '--velocity_contact_arch', spec['vc_arch'], '--object_trans_arch', 'v2',
              '--simulate_imu_noise', '--simulate_imu_noise_seed', '42', '--seed', '42',
              '--num_workers', '2', '--online_batch_size', '48', '--online_window', '60',
              '--online_lookahead', '10', '--human_pose_smoothing_half_width', '7',
              '--online_obj_vel_init_diff_frames', '3', '--per_joint_rot_error',
              '--output_json', str(out['output']), '--sequence_records_json', str(out['records'])]
    if args.kind == 'sensitivity':
        wrapper, extra = perturb(args.condition)
        cmd = [sys.executable, str(runtime/'scripts/vc_probe/dump_contact_oracle.py'), *wrapper, '--', *common, *extra]
    elif args.kind == 'probs':
        cmd = [sys.executable, str(runtime/'scripts/vc_probe/dump_vc_features.py'),
               '--feature_dir', str(out['output'].parent/'probs'), '--probs_only', '--', *common]
    else:
        cmd = [sys.executable, str(runtime/'eval_batch_online.py'), *common]
    if args.dry_run:
        print(json.dumps(cmd)); return 0
    out['output'].parent.mkdir(parents=True, exist_ok=True)
    # A resumed evaluation overwrites only this task's incomplete outputs, never source results.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               PYTHONUNBUFFERED='1')
    with out['log'].open('a') as f:
        print('COMMAND ' + json.dumps(cmd), file=f, flush=True)
        r = subprocess.run(cmd, cwd=runtime, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        return r.returncode
    result = json.loads(out['output'].read_text())['results'][target_ds]
    records = json.loads(out['records'].read_text())
    protocol = records['protocol']
    for key, expected in dict(seed=42, simulate_imu_noise=True, simulate_imu_noise_seed=42,
                               online_window=60, online_lookahead=10, online_batch_size=48).items():
        if protocol.get(key) != expected:
            raise RuntimeError(f'{out["output"]}: protocol {key} != {expected}')
    expected_records = (spec['reference_records'] if args.kind != 'cross' else
                        campaign/'assets/full'/target_ds/'reference_records.json')
    expected_names = {x['seq_name'] for x in json.loads(expected_records.read_text())['datasets'][target_ds]}
    actual_records = records['datasets'][target_ds]
    actual_names = {x['seq_name'] for x in actual_records}
    if actual_names != expected_names or len(actual_records) != len(expected_names):
        raise RuntimeError(f'{out["output"]}: sequence set or count mismatch')
    for key in ('obj_trans_err_fusion_refine','hoi_err_fusion'):
        if not math.isfinite(float(result[key])):
            raise RuntimeError(f'{out["output"]}: nonfinite {key}')
    verification = dict(passed=True, dataset=target_ds, kind=args.kind, condition=args.condition,
                        row=args.row, num_sequences=len(actual_records), seed=42, checkpoint='final',
                        source_machine='local', eval_machine='local' if str(source).startswith('/mnt/') else 'server',
                        command=cmd, checkpoint_sha256={k:sha(spec[k]) for k in ('hp','vc','ot')})
    if args.kind in ('baseline','probs'):
        ref = json.loads(spec['reference'].read_text())['results'][target_ds]
        limits = {'obj_trans_err_fusion_refine': 0.01, 'hoi_err_fusion': 0.01,
                  'contact_f1_lhand': 1e-4, 'contact_f1_rhand': 1e-4, 'contact_f1_obj': 1e-4}
        delta = {k: float(result[k] - ref[k]) for k in limits}
        verification.update(delta_vs_reference=delta, tolerances=limits)
        verification['passed'] = all(abs(delta[k]) <= limits[k] for k in limits)
    atomic_json(out['verify'], verification)
    if not verification['passed']:
        raise RuntimeError(f'Reference reproduction failed: {out["verify"]}')
    atomic_json(out['done'], verification)
    print(f'{args.kind}/{target_ds}/{args.condition}/{args.row}: verified {len(actual_records)} sequences', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
