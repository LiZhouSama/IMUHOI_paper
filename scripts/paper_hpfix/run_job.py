#!/usr/bin/env python
"""Run one HP-fix batch job (specs/<id>.json from build_jobs.py) and verify it.

Checks, all against the job's original output: identical evaluation protocol (paths re-rooted), identical
sequence set, finite Obj / HOI.  Jobs with a reference (legacy reproductions, the fixed IMUHOI++ vs the
experiments/12 runtime-remap measurement, probability dumps and the p00 sensitivity replay vs their
main-table run) must also match it within the tolerances in the spec.  job.done is written only when every
check passes; verification.json always records the deltas to the original output.

    python scripts/paper_hpfix/run_job.py <batch>/specs/<id>.json [--verify-only]

--verify-only re-checks the outputs of a finished run (no re-run).  Protocol values that name files compare equal
when they resolve to the same file or to byte-identical files (checkpoint copies, relative vs absolute paths).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVER_ROOT = '/workspace/IMUHOI'
REPORT_KEYS = ('obj_trans_err_fusion_refine', 'hoi_err_fusion', 'obj_jitter', 'hoi_err_bimanual', 'mpjpe',
               'mpjre_angle', 'root_trans_err', 'jitter', 'contact_f1_lhand', 'contact_f1_rhand', 'contact_f1_obj')


def load(path):
    return json.loads(Path(path).read_text())


def rerooted(value):
    if isinstance(value, dict):
        return {k: rerooted(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rerooted(v) for v in value]
    if isinstance(value, str):
        return value.replace(SERVER_ROOT, str(ROOT))
    return value


_DIGESTS = {}


def _file(value):
    """Existing file named by a protocol string (absolute, or relative to the repository root), else None."""
    if not isinstance(value, str) or not value or '\n' in value:
        return None
    path = Path(value) if os.path.isabs(value) else ROOT / value
    return path if path.is_file() else None


def _digest(path):
    key = os.path.realpath(path)
    if key not in _DIGESTS:
        h = hashlib.sha256()
        with open(key, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        _DIGESTS[key] = h.hexdigest()
    return _DIGESTS[key]


def same(a, b):
    """Protocol values are equal, or name the same file content (a checkpoint copy, a relative vs absolute path)."""
    if a == b:
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    fa, fb = _file(a), _file(b)
    return fa is not None and fb is not None and (os.path.realpath(fa) == os.path.realpath(fb)
                                                  or _digest(fa) == _digest(fb))


def seq_names(records, ds):
    rows = records['datasets'][ds]
    return [r.get('seq_name') or Path(r['seq_path']).name for r in rows]


def deltas(new, old, keys):
    out = {}
    for k in keys:
        a, b = new.get(k), old.get(k)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(a) and math.isfinite(b):
            out[k] = dict(new=a, old=b, delta=a - b)
    return out


def verify_npz(spec, minutes):
    """B3 state-injection runs write only an npz: same keys and row kinds as the original; legacy runs must
    reproduce the original arrays."""
    import numpy as np
    new, old = np.load(spec['outputs']['npz']), np.load(spec['original']['npz'])
    failures = []
    if set(new.files) != set(old.files):
        failures.append(f'npz keys differ: {sorted(set(new.files) ^ set(old.files))}')
    kinds = set(map(str, new['rows/kind'])) if 'rows/kind' in new.files else set()
    if not {'baseline', 'event'} <= kinds:
        failures.append(f'rows/kind lacks baseline/event: {kinds}')
    report = {}
    for key in ('rows/obj_err_seq_cm', 'rows/hoi_err_seq_cm'):
        if key in new.files and key in old.files and new[key].shape == old[key].shape:
            report[key] = dict(new_mean=float(np.nanmean(new[key])), old_mean=float(np.nanmean(old[key])))
    if spec.get('legacy'):
        # wall time and command line are run metadata, not results (the event spec meta/spec is compared)
        shared = [k for k in sorted(set(new.files) & set(old.files)) if k not in ('meta/elapsed_s', 'meta/argv')]
        bad = [k for k in shared
               if new[k].dtype.kind in 'fiub' and (new[k].shape != old[k].shape
                                                   or not np.allclose(new[k], old[k], rtol=1e-5, atol=1e-4, equal_nan=True))]
        bad += [k for k in shared if new[k].dtype.kind not in 'fiub' and not np.array_equal(new[k], old[k])]
        if bad:
            failures.append(f'legacy run does not reproduce the original arrays: {bad[:8]}')
    return failures, report


def main():
    verify_only = '--verify-only' in sys.argv[1:]  # re-check the outputs of a finished run without re-running it
    spec = load([a for a in sys.argv[1:] if a != '--verify-only'][0])
    ds, out = spec['dataset'], Path(spec['out_dir'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'job.done').unlink(missing_ok=True)
    if verify_only:
        previous = load(out / 'verification.json') if (out / 'verification.json').is_file() else {}
        minutes = previous.get('minutes', float('nan'))
    else:
        for key in spec['outputs']:
            Path(spec['outputs'][key]).unlink(missing_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '0'), OMP_NUM_THREADS='4',
                   MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
        env.update(spec.get('env') or {})
        started = time.time()
        with (out / 'run.log').open('w') as log:
            print('COMMAND ' + json.dumps(spec['argv']), file=log, flush=True)
            rc = subprocess.run(spec['argv'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        minutes = (time.time() - started) / 60
        if rc:
            print(f"{spec['id']}: command failed rc={rc} after {minutes:.1f} min (see {out / 'run.log'})", flush=True)
            return rc

    if spec.get('kind') == 'npz':
        failures, report = verify_npz(spec, minutes)
        verification = dict(id=spec['id'], group=spec['group'], dataset=ds, row=spec['row'], legacy=spec['legacy'],
                            passed=not failures, failures=failures, minutes=round(minutes, 2), npz=report,
                            command=spec['argv'])
        (out / 'verification.json').write_text(json.dumps(verification, indent=1) + '\n')
        if failures:
            print(f"{spec['id']}: FAILED ({minutes:.1f} min) {failures}", flush=True)
            return 1
        (out / 'job.done').write_text(json.dumps(verification, indent=1) + '\n')
        print(f"{spec['id']}: npz verified in {minutes:.1f} min", flush=True)
        return 0

    failures = []
    new = load(spec['outputs']['eval'])['results'][ds]
    records = load(spec['outputs']['records'])
    old = load(spec['original']['eval'])['results'][ds]
    old_records = load(spec['original']['records'])
    proto, old_proto = rerooted(records.get('protocol', {})), rerooted(old_records.get('protocol', {}))
    proto_diff = {k: (proto.get(k), old_proto.get(k)) for k in set(proto) | set(old_proto)
                  if not same(proto.get(k), old_proto.get(k))}
    if proto_diff:
        failures.append(f'protocol differs from the original: {proto_diff}')
    names, old_names = seq_names(records, ds), seq_names(old_records, ds)
    if sorted(names) != sorted(old_names):
        failures.append(f'sequence set differs: {len(names)} vs {len(old_names)}')
    for key in ('obj_trans_err_fusion_refine', 'hoi_err_fusion'):
        if not math.isfinite(float(new[key])):
            failures.append(f'nonfinite {key}')
    if '--frame_errors_npz' in spec['argv']:
        frames = Path(spec['argv'][spec['argv'].index('--frame_errors_npz') + 1])
        if not frames.is_file() or frames.stat().st_size == 0:
            failures.append(f'missing per-frame errors {frames}')
    ref_check = None
    if spec.get('reference'):
        ref = load(spec['reference']['eval'])['results'][ds]
        tol = spec['reference']['tol']
        ref_check = {k: dict(new=new[k], ref=ref[k], delta=new[k] - ref[k], tol=t) for k, t in tol.items()}
        bad = {k: v['delta'] for k, v in ref_check.items() if not abs(v['delta']) <= v['tol']}
        if bad:
            failures.append(f"reference mismatch vs {spec['reference']['eval']}: {bad}")
    verification = dict(id=spec['id'], group=spec['group'], dataset=ds, row=spec['row'], legacy=spec['legacy'],
                        passed=not failures, failures=failures, minutes=round(minutes, 2),
                        num_sequences=len(names), reference=ref_check,
                        delta_vs_original=deltas(new, old, REPORT_KEYS), command=spec['argv'])
    (out / 'verification.json').write_text(json.dumps(verification, indent=1) + '\n')
    d = verification['delta_vs_original']
    brief = ' '.join(f"{k.split('_')[0]}{v['delta']:+.3f}" for k, v in d.items()
                     if k in ('obj_trans_err_fusion_refine', 'hoi_err_fusion', 'mpjpe'))
    if failures:
        print(f"{spec['id']}: FAILED ({minutes:.1f} min) {failures}", flush=True)
        return 1
    (out / 'job.done').write_text(json.dumps(verification, indent=1) + '\n')
    print(f"{spec['id']}: verified {len(names)} sequences in {minutes:.1f} min; vs original {brief}", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
