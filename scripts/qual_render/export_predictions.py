#!/usr/bin/env python3
"""Export evaluator outputs without modifying any existing evaluation code.

Usage: python scripts/qual_render/export_predictions.py --dataset omomo --method ours
Run one process at a time; each invocation enforces the 6 GiB GPU memory gate.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse
import json
import torch
from common import OUT, candidates, gpu_gate, save_gt, save_payload


def export_rnn(rows, method):
    import eval_batch_online as ev
    from eval_IMUHOI import _to_smpl24_joint_positions, _build_published_object_trans, _global_to_local_rotmat
    from utils.human_pose import SMPL_PARENTS
    from utils.rotation_conversions import rotation_6d_to_matrix
    ds = rows[0]['dataset']
    run = 'ours_newfull' if method == 'ours' else 'imuhoi3b'
    job_path = ROOT / f'outputs/IMUHOI++/RNN_cano/drift_b1_20261110/{ds}/{run}/job.json'
    job = json.loads(job_path.read_text())
    argv = job['command'][2:]
    for flag in ('--output_json', '--sequence_records_json', '--frame_errors_npz'):
        i = argv.index(flag)
        argv[i+1] = str(OUT / 'raw' / ds / method / Path(argv[i+1]).name)
    # Preserve all online flags, noise seed and checkpoint paths exactly.
    for row in rows:
        argv.extend(['--sequence_path', row['seq_path']])
    predict = ev._batched_online_predict_dataset
    by_path = {str(Path(r['seq_path']).resolve()): r for r in rows}
    def capture(model, dataset, config, device, **kwargs):
        cache, samples = predict(model, dataset, config, device, **kwargs)
        for sample in samples:
            row = by_path[sample['_cache_key']]
            save_gt(row, sample)
            pred = cache[sample['_cache_key']]
            n = pred['root_trans_pred'].shape[1]
            def field(key):
                value = pred.get(key)
                return value[0,:n].to(device) if isinstance(value, torch.Tensor) else None
            joints = field('pred_joints_global')
            palms = _to_smpl24_joint_positions(joints)[:,22:24]
            stage1 = field('stage1_pred_palm_glb_pos')
            if stage1 is None:
                stage1 = palms
            obj = _build_published_object_trans(field('pred_obj_trans'), stage1, palms,
                *[field(k) for k in ('pred_lhand_obj_trans','pred_rhand_obj_trans',
                'pred_imu_obj_trans','pred_static_obj_trans','gating_weights')])
            local = _global_to_local_rotmat(field('pred_full_pose_rotmat'), list(SMPL_PARENTS))
            rotation = rotation_6d_to_matrix(sample['obj_imu'][:n,3:9])
            save_payload(row, method, local, field('root_trans_pred'), joints, obj, rotation,
                sample, {'job_json': str(job_path), 'job': job, 'export_command': argv,
                'object_rotation_source': 'measured noisy object IMU orientation, obj_imu[:,3:9]; not predicted; not GT substitution',
                'object_translation_source': 'eval_IMUHOI._build_published_object_trans',
                'joints_source': 'pred_joints_global (exact metric output)',
                'human_pose_smoothing_half_width': config.get('human_pose_smoothing_half_width',0),
                'online_obj_vel_init_diff_frames': config.get('online_obj_vel_init_diff_frames',0)})
        return cache, samples
    ev._batched_online_predict_dataset = capture
    sys.argv = ['eval_batch_online.py'] + argv
    return ev.main()


def export_baseline(rows, method):
    import Comparisons.eval_comparison as ev
    from utils.rotation_conversions import rotation_6d_to_matrix
    ds = rows[0]['dataset']
    reference = Path(rows[0][f'{method}_eval_json'])
    if method == 'dip18':
        reference = reference.with_name(reference.stem + '_gtroot.json')
    report = json.loads(reference.read_text())
    selected = {r['seq_name']:r for r in rows}
    original_dataset = ev.IMUDataset
    # TIP has stochastic SBP inference: keep full original loader order/RNG consumption.
    def dataset_factory(*args, **kwargs):
        if method != 'tip':
            kwargs['sequence_paths'] = [r['seq_path'] for r in rows]
        return original_dataset(*args, **kwargs)
    ev.IMUDataset = dataset_factory
    def serialize(destination, batch, prediction, method):
        name = ev._sequence_name(batch)
        if name not in selected:
            return
        sample = {k:(v[0].cpu() if isinstance(v, torch.Tensor) else v) for k,v in batch.items()}
        p = {k:v[0] for k,v in prediction.items() if isinstance(v,torch.Tensor)}
        save_payload(selected[name], method, p['local_rot'], p['root_trans'], p['joints'],
            p['obj_trans'], rotation_6d_to_matrix(sample['obj_imu'][:,3:9]), sample,
            {'reference_json':str(reference), 'checkpoint':report['checkpoint'],
             'reference_protocol':{k:v for k,v in report.items() if k not in ('per_sequence','metrics','metric_counts')},
             'object_rotation_source':'measured noisy object IMU orientation, obj_imu[:,3:9]; comparison model has no rotation output',
             'DIP_reference_exception':'User approved GT-root paper reference instead of fixed-root CSV' if method=='dip18' else None,
             'TIP_rng_order':'full dataset original loader order, seed 42' if method=='tip' else None})
    ev._serialize_predictions = serialize
    argv = ['--method',method,'--checkpoint',report['checkpoint'],'--dataset',ds,
        '--cfg', str(ROOT/'configs/IMUHOI_train_rnn.yaml'), '--simulate_imu_noise',
        '--simulate_imu_noise_seed','42','--seed','42','--num_workers','0',
        '--physics_workers','0','--save_predictions',str(OUT/'raw'/ds/method),
        '--output_json',str(OUT/'raw'/ds/method/'eval.json')]
    if method == 'dip18':
        argv.append('--gt_root_trans')
    sys.argv = ['eval_comparison.py'] + argv
    ev.main()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--method',required=True, choices=['ours','imuhoi','dip18','tip','transpose','globalpose'])
    args = parser.parse_args()
    rows = [r for r in candidates() if r['dataset']==args.dataset]
    if not rows:
        parser.error('No selected candidates for dataset')
    (OUT/'raw'/args.dataset/args.method).mkdir(parents=True,exist_ok=True)
    gpu_gate()
    torch.set_num_threads(4)
    return export_rnn(rows,args.method) if args.method in ('ours','imuhoi') else export_baseline(rows,args.method)


if __name__ == '__main__':
    raise SystemExit(main())
