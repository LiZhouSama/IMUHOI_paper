#!/usr/bin/env python
"""Verify every PAHOI evaluation of the PAHOI fix campaign against its HP-fix spec (2026-11-20).

The checks are those of scripts/paper_hpfix/run_job.py, with the retrained checkpoints and the fixed corpus taken
into account:
  * evaluation protocol identical to the published run of the same spec (the HP-fix output, i.e. the value in
    docs/latex.tex), except the three checkpoint entries;
    each of those must name the checkpoint of the row's retrained run (make_local_jobs.ROWS), or, for rows that
    are not retrained (the OMOMO-trained cross-dataset model), the original checkpoint itself;
  * identical sequence set; finite Obj / HOI;
  * jobs with a reference (the p00 sensitivity replay and the probability dumps) match the campaign's own
    main-table IMUHOI++ evaluation within the spec tolerances.
B3 state-injection jobs write NPZ series and are checked by analyze_b3_pahoifix.py (unperturbed rows vs records).

    python scripts/pahoifix/verify_evals.py   # -> outputs/pahoifix_20261120/paper/verification/{<id>.json, summary.md}

Comparisons are against the HP-fix outputs (spec "outputs"), not the spec "original" (the pre-HP-fix run).

Each passed job gets <id>.json with passed=true and dataset=pahoi, the marker format the HP-fix analysis
scripts read; summary.md lists the deltas to the published (pre-fix) values.
"""
from __future__ import annotations

import fnmatch
import glob
import json
import math
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / 'scripts/paper_hpfix'))
sys.path.insert(0, str(WS / 'scripts/pahoifix'))
import run_job as R  # noqa: E402
import make_local_jobs as L  # noqa: E402

CAMP = WS / L.CAMP
MAIN = L.MAIN
OLD_RUNS = L.OLD_RUNS.rstrip('/')
OUT = CAMP / 'paper/verification'
CKPT_KEYS = {'human_pose_checkpoint': '--hp_ckpt', 'velocity_contact_checkpoint': '--vc_ckpt',
             'object_trans_checkpoint': '--ot_ckpt'}
ROW_ARGS = ('--config', '--hp_ckpt', '--vc_ckpt', '--ot_ckpt')


def reroot_published(value):
    """Server paths of runs mirrored from the server name files of the main tree (not of this workspace)."""
    if isinstance(value, dict):
        return {k: reroot_published(v) for k, v in value.items()}
    if isinstance(value, list):
        return [reroot_published(v) for v in value]
    if isinstance(value, str) and value.startswith(R.SERVER_ROOT + '/'):
        return str(MAIN) + value[len(R.SERVER_ROOT):]
    return value


def mapped(path: str) -> Path:
    if not path.startswith(OLD_RUNS + '/'):
        raise ValueError(f'not under the HP-fix runs: {path}')
    return CAMP / 'evals' / path[len(OLD_RUNS) + 1:]


def expected_checkpoints(spec_id: str):
    """Glob of each checkpoint the job had to use (relative to the workspace), or None = the original one."""
    row = L.spec_row(spec_id)
    if row is None:
        return None
    _, hp, vc, ot, _ = L.ROWS[row]
    return dict(zip(('--hp_ckpt', '--vc_ckpt', '--ot_ckpt'), (hp, vc, ot)))


def verify(spec_id: str):
    spec = json.loads((L.SPECS / f'{spec_id}.json').read_text())
    ds = spec['dataset']
    out_eval, out_records = mapped(spec['outputs']['eval']), mapped(spec['outputs']['records'])
    failures = []
    new, records = R.load(out_eval)['results'][ds], R.load(out_records)
    old, old_records = R.load(spec['outputs']['eval'])['results'][ds], R.load(spec['outputs']['records'])
    proto, old_proto = records.get('protocol', {}), reroot_published(old_records.get('protocol', {}))
    expected = expected_checkpoints(spec_id)
    for key in set(proto) | set(old_proto):
        if key in CKPT_KEYS and expected is not None:
            value = proto.get(key)
            pattern = expected[CKPT_KEYS[key]]
            if not (isinstance(value, str) and (fnmatch.fnmatch(value, pattern) or R.same(value, pattern))):
                failures.append(f'{key} = {value} is not the retrained checkpoint {pattern}')
            elif '*' in pattern and len(glob.glob(str(WS / pattern))) != 1:
                failures.append(f'{key}: {pattern} does not name exactly one file')
        elif not R.same(proto.get(key), old_proto.get(key)):
            failures.append(f'protocol {key} differs: {proto.get(key)} vs {old_proto.get(key)}')
    names, old_names = R.seq_names(records, ds), R.seq_names(old_records, ds)
    if sorted(names) != sorted(old_names):
        failures.append(f'sequence set differs: {len(names)} vs {len(old_names)}')
    for key in ('obj_trans_err_fusion_refine', 'hoi_err_fusion'):
        if not math.isfinite(float(new[key])):
            failures.append(f'nonfinite {key}')
    ref_check = None
    if spec.get('reference') and not spec['reference']['eval'].startswith(OLD_RUNS + '/'):
        # e.g. main__full: the HP-fix run was checked against the experiments/12 runtime-remap measurement, a
        # measurement on the pre-fix data that no PAHOI-fix run can reproduce
        ref_check = dict(skipped=f"external reference on the pre-fix data: {spec['reference']['eval']}")
    elif spec.get('reference'):
        ref_path = mapped(spec['reference']['eval'])
        ref = R.load(ref_path)['results'][ds]
        ref_check = {k: dict(new=new[k], ref=ref[k], delta=new[k] - ref[k], tol=t)
                     for k, t in spec['reference']['tol'].items()}
        bad = {k: v['delta'] for k, v in ref_check.items() if not abs(v['delta']) <= v['tol']}
        if bad:
            failures.append(f'reference mismatch vs {ref_path}: {bad}')
    return dict(id=spec['id'], group=spec['group'], dataset=ds, row=spec['row'], passed=not failures,
                failures=failures, num_sequences=len(names), reference=ref_check,
                checkpoints={k: proto.get(k) for k in CKPT_KEYS},
                delta_vs_original=R.deltas(new, old, R.REPORT_KEYS), eval=str(out_eval), records=str(out_records))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = sorted(p.stem for p in L.SPECS.glob('*__pahoi*.json')
                   if not p.stem.startswith(('legacy__', 'b3__')))
    lines = ['# PAHOI fix: verification of the re-run evaluations', '',
             'Deltas are new (fixed corpus, retrained checkpoints) minus the published pre-fix value.', '',
             '| job | status | Obj | HOI | MPJPE | root | F1 L / R / obj |', '|---|---|---|---|---|---|---|']
    counts = dict(passed=0, failed=0, pending=0)
    for spec_id in specs:
        done = CAMP / 'local/state' / f'eval_{spec_id}.done'
        if not done.is_file():
            counts['pending'] += 1
            lines.append(f'| {spec_id} | pending | | | | | |')
            continue
        result = verify(spec_id)
        name = spec_id.replace('/', '__')
        (OUT / f'{name}.json').write_text(json.dumps(result, indent=1) + '\n')
        counts['passed' if result['passed'] else 'failed'] += 1
        d = result['delta_vs_original']

        def cell(key, fmt='{:.2f}'):
            if key not in d:
                return '-'
            return (fmt + ' ({:+' + fmt[2:]).format(d[key]['new'], d[key]['delta']) + ')'
        f1 = ' / '.join(f"{d[k]['new']:.3f}" for k in ('contact_f1_lhand', 'contact_f1_rhand', 'contact_f1_obj')
                        if k in d)
        status = 'ok' if result['passed'] else 'FAILED: ' + '; '.join(result['failures'])
        lines.append(f"| {spec_id} | {status} | {cell('obj_trans_err_fusion_refine')} | {cell('hoi_err_fusion')} | "
                     f"{cell('mpjpe')} | {cell('root_trans_err')} | {f1} |")
    lines += ['', f"passed {counts['passed']}, failed {counts['failed']}, pending {counts['pending']}"]
    (OUT / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[-1:]), flush=True)
    return 1 if counts['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
