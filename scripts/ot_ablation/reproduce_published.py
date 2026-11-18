"""Reproduce published metrics on two fixed GPU lanes, with no retries."""
import json
import math
import os
from pathlib import Path
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
PYTHON = '/workspace/envs/IMUHOI/bin/python'
OUT = ROOT / 'outputs/IMUHOI++/RNN_cano/ot_ablation_20261102/preflight'
KEYS = ['obj_trans_err_fusion_refine', 'hoi_err_fusion', 'root_trans_err']
STOP = threading.Event()


def lane(gpu, jobs):
    results = []
    for job in jobs:
        if STOP.is_set():
            return results
        ds = job['dataset']
        tag = ds + '_' + job['model']
        target = OUT / (tag + '.json')
        if target.exists():
            raise FileExistsError('Refusing to overwrite an existing reproduction: ' + str(target))
        cmd = [PYTHON, '-u', 'eval_batch_online.py', '--config', job['pipeline'] + '/config.yaml',
               '--dataset', ds, '--hp_ckpt', job['hp'], '--vc_ckpt', job['vc'], '--ot_ckpt', job['ot'],
               '--velocity_contact_arch', job['vc_arch'], '--object_trans_arch', job['ot_arch'],
               '--simulate_imu_noise', '--simulate_imu_noise_seed', '42', '--seed', '42',
               '--num_workers', '2', '--online_batch_size', '48', '--per_joint_rot_error',
               '--output_json', str(target), '--sequence_records_json', str(target.with_name(tag + '_records.json'))]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        with (OUT / (tag + '.log')).open('w') as log:
            log.write(json.dumps(cmd) + '\n'); log.flush()
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            (OUT / ('lane%d.json' % gpu)).write_text(json.dumps(dict(job=tag, pid=p.pid, command=cmd), indent=2))
            rc = p.wait()
        if rc:
            STOP.set()
            raise RuntimeError('%s exited %d; inspect log before retry' % (tag, rc))
        if 'IMU noise keys re-rooted to the reference checkout:' not in (OUT / (tag + '.log')).read_text():
            STOP.set()
            raise RuntimeError('%s did not report reference noise keys' % tag)
        actual = json.loads(target.read_text())['results'][ds]
        expected = json.loads((ROOT / job['pipeline'] / ('eval_%s_best.json' % ds)).read_text())['results'][ds]
        deltas = {k: actual[k] - expected[k] for k in KEYS}
        result = dict(job=tag, gpu=gpu, deltas=deltas, passed=all(math.isfinite(v) and abs(v) <= .05 for v in deltas.values()))
        results.append(result)
        (OUT / ('lane%d_results.json' % gpu)).write_text(json.dumps(results, indent=2))
        print(json.dumps(result), flush=True)
        if not result['passed']:
            STOP.set()
            raise RuntimeError('%s exceeded 0.05 cm tolerance' % tag)
    return results


if __name__ == '__main__':
    if os.environ.get('IMUHOI_NOISE_KEY_MODE', 'reference').strip().lower() == 'native':
        raise RuntimeError('Native noise keys invalidate published reproduction')
    jobs = json.loads((OUT / 'published_jobs.json').read_text())
    # OMOMO first on GPU0, BEHAVE first on GPU1; no GPU hosts two jobs.
    lanes = [[j for j in jobs if j['dataset'] in ('omomo', 'imhd', 'hodome')],
             [j for j in jobs if j['dataset'] in ('behave', 'pahoi')]]
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(lane, gpu, assigned) for gpu, assigned in enumerate(lanes)]
        results = [r for f in futures for r in f.result()]
    (OUT / 'reproduction_results.json').write_text(json.dumps(results, indent=2))
