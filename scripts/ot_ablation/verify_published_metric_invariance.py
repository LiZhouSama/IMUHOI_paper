"""Replay published checkpoints after adding metrics, then release a held queue."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ot_ablation import run_matrix as matrix


def compare_existing(expected, actual, path='root'):
    """Require exact equality of every existing value, allowing paired NaNs."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            if key not in actual:
                raise AssertionError('Missing existing key: ' + path + '.' + key)
            compare_existing(value, actual[key], path + '.' + key)
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            raise AssertionError('Length changed: ' + path)
        for index, (left, right) in enumerate(zip(expected, actual)):
            compare_existing(left, right, path + '[%d]' % index)
    elif isinstance(expected, float) and math.isnan(expected):
        if not isinstance(actual, (int, float)) or not math.isnan(actual):
            raise AssertionError('NaN changed: ' + path)
    elif expected != actual:
        raise AssertionError('%s changed: %r -> %r' % (path, expected, actual))


def lane(gpu, jobs, target):
    reports = []
    for job in jobs:
        if matrix.STOP.is_set():
            raise RuntimeError('Peer validation failed; stopping scheduling')
        ds = job['dataset']
        tag = ds + '_' + job['model']
        directory = target / tag
        directory.mkdir(exist_ok=False)
        previous = matrix.OUT / 'preflight' / tag
        command = json.loads(previous.with_suffix('.log').read_text().splitlines()[0])
        command[command.index('--output_json') + 1] = str(directory / ('eval_%s_best.json' % ds))
        command[command.index('--sequence_records_json') + 1] = str(directory / ('eval_%s_best_records.json' % ds))
        try:
            matrix.run(command, directory / 'eval.log', gpu, 'metric_invariance', tag)
            actual = json.loads((directory / ('eval_%s_best.json' % ds)).read_text())
            expected = json.loads(previous.with_suffix('.json').read_text())
            compare_existing(expected, actual)
            old_records = json.loads(previous.with_name(tag + '_records.json').read_text())
            new_records = json.loads((directory / ('eval_%s_best_records.json' % ds)).read_text())
            compare_existing(old_records, new_records)
            matrix.check_eval(directory, ds)
            if 'IMU noise keys re-rooted to the reference checkout:' not in (directory / 'eval.log').read_text():
                raise AssertionError('Missing reference noise-key log')
            report = dict(job=tag, gpu=gpu, passed=True, existing_values_exactly_equal=True,
                          sequences=len(new_records['datasets'][ds]))
            matrix.write_json(directory / 'verification.json', report)
            reports.append(report)
            print(json.dumps(report), flush=True)
        except Exception:
            matrix.STOP.set()
            raise
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--held-controller', type=int, required=True)
    parser.add_argument('--smoke-pids', nargs=2, type=int, required=True)
    args = parser.parse_args()
    controller_stat = Path('/proc/%d/stat' % args.held_controller)
    if controller_stat.read_text().split()[2] != 'T':
        raise RuntimeError('Queue controller must be held before validation')
    # The held controller retains its lane locks. Its evaluators finish normally;
    # only this validation process uses those lanes until the controller resumes.
    for pid in args.smoke_pids:
        started = time.monotonic()
        while True:
            fields = Path('/proc/%d/stat' % pid).read_text().split()
            if fields[2] == 'Z':
                if int(fields[51]) != 0:
                    raise RuntimeError('Smoke subprocess failed: %d, exit=%s' % (pid, fields[51]))
                break
            if time.monotonic() - started > 1800:
                raise RuntimeError('Smoke completion timeout; controller remains held')
            time.sleep(15)
    for row in ('no_closedloop', 'learned_gate', 'gtc', 'imuhoi3b_gtc'):
        for tag in ('best', 'final'):
            matrix.check_eval(matrix.OUT / 'smoke' / row / matrix.ROWS[row], 'omomo', tag)
    target = matrix.OUT / 'preflight' / 'postimplementation_evaluation'
    target.mkdir(exist_ok=False)
    matrix.write_json(matrix.OUT / 'matrix_status.json', dict(
        phase='metric_invariance', status='running', pid=os.getpid(), held_controller=args.held_controller))
    jobs = json.loads((matrix.OUT / 'preflight/published_jobs.json').read_text())
    lanes = [[j for j in jobs if j['dataset'] in ('omomo', 'imhd', 'hodome')],
             [j for j in jobs if j['dataset'] in ('behave', 'pahoi')]]
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(lane, gpu, assigned, target) for gpu, assigned in enumerate(lanes)]
        results = [result for future in futures for result in future.result()]
    assert len(results) == 10 and all(result['passed'] for result in results)
    matrix.write_json(target / 'verification.json', dict(passed=True, results=results))
    os.kill(args.held_controller, signal.SIGCONT)
    print('All 10 published checkpoints preserve every existing metric exactly; queue released.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        matrix.write_json(matrix.OUT / 'preflight/metric_invariance_failure.json', dict(error=str(error)))
        raise
