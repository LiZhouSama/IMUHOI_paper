"""Re-evaluate archived seed-42 four-branch checkpoints for the ablation table."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ot_ablation import run_matrix as matrix


def local_checkpoint(path):
    relative = path.split('/outputs/', 1)[1]
    result = ROOT / 'outputs' / relative
    if not result.is_file():
        raise FileNotFoundError(result)
    return result


def evaluate(gpu, ds):
    archive = matrix.ARCHIVE / 'imuhoi4h_all5_20261026' / ds
    pipeline = archive / 'vc_imuhoi_ot_4heads'
    manifest = json.loads((archive / 'experiment_manifest.json').read_text())['pipelines']['vc_imuhoi_ot_4heads']
    assert manifest['status'] == 'complete'
    checkpoints = {name: local_checkpoint(manifest['joint_' + name + '_ckpt']) for name in ('hp', 'vc', 'ot')}
    output = matrix.OUT / ds / 'imuhoi4b'
    output.mkdir(parents=True, exist_ok=False)
    command = [matrix.PYTHON, '-u', str(ROOT / 'eval_batch_online.py'), '--config', str(pipeline / 'config.yaml'),
               '--dataset', ds, '--velocity_contact_arch', 'imuhoi', '--object_trans_arch', 'imuhoi_4heads',
               '--simulate_imu_noise', '--simulate_imu_noise_seed', '42', '--seed', '42', '--num_workers', '2',
               '--online_batch_size', '48', '--human_pose_smoothing_half_width', '7',
               '--online_obj_vel_init_diff_frames', '3', '--per_joint_rot_error',
               '--output_json', str(output / ('eval_%s_best.json' % ds)),
               '--sequence_records_json', str(output / ('eval_%s_best_records.json' % ds))]
    for name, path in checkpoints.items():
        command += ['--' + name + '_ckpt', str(path)]
    provenance = dict(row='imuhoi4b', dataset=ds, evaluation_only=True, source_pipeline=str(pipeline),
                      config=str(pipeline / 'config.yaml'), checkpoint_seed=42,
                      checkpoints={name: dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                                   for name, path in checkpoints.items()}, command=command)
    matrix.write_json(output / 'provenance.json', provenance)
    matrix.run(command, output / 'eval.log', gpu, 'imuhoi4b_evaluation', ds + '/imuhoi4b', slot='4b_%d' % gpu)
    matrix.check_eval(output, ds)
    assert 'IMU noise keys re-rooted to the reference checkout:' in (output / 'eval.log').read_text()
    actual = json.loads((output / ('eval_%s_best.json' % ds)).read_text())
    previous = json.loads((pipeline / ('eval_%s_best.json' % ds)).read_text())
    for key in ('hoi_metric_protocol', 'hoi_hand_anchor', 'hoi_aggregation', 'inference_mode',
                'resolved_online_window', 'resolved_online_lookahead', 'online_batch_size',
                'human_pose_smoothing_half_width', 'online_obj_vel_init_diff_frames',
                'contact_init_frame', 'velocity_contact_arch', 'object_trans_arch', 'seed',
                'simulate_imu_noise', 'simulate_imu_noise_seed', 'eval_oracle_vc'):
        assert actual[key] == previous[key], key
    deltas = {key: actual['results'][ds][key] - previous['results'][ds][key]
              for key in ('obj_trans_err_fusion_refine', 'hoi_err_fusion', 'root_trans_err')}
    assert all(math.isfinite(value) and abs(value) <= .05 for value in deltas.values()), deltas
    matrix.write_json(output / 'verification.json', dict(passed=True, deltas_from_archived_evaluation=deltas,
                                                       protocol_matches=True, sequence_coverage_complete=True))
    print(json.dumps(dict(dataset=ds, passed=True, deltas=deltas)), flush=True)


if __name__ == '__main__':
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(evaluate, gpu, ds) for gpu, ds in enumerate(('omomo', 'behave'))]
        for job in jobs:
            job.result()
