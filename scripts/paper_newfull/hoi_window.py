#!/usr/bin/env python
"""Contact-window HOI (HOI@K) for every row of tab:sota_object_metrics (and so tab:vc_ablation).

HOI@K: palm-relative object error on GT hand-contact frames grown by K frames before each onset and after
each release (utils.hoi_metrics.hoi_window_errors); K = 0 is the published HOI Err. trans@K keeps only the
added approach / release frames. Aggregation as the published HOI: per-sequence mean, sequences weighted
equally, sequences without any window frame skipped.

Each row is re-evaluated with the exact command that produced its table number:
  pipeline rows   the RUN line of eval_batch_online.py in the run's orchestrator.log, with new outputs and
                  --frame_errors_npz (per-frame palm-relative errors + GT contact; windows computed offline)
  baseline rows   python -m Comparisons.eval_comparison with the recorded checkpoint (selected.pt), as in
                  scripts/run_comparison_chain_20261023.sh (DIP* = --gt_root_trans); windows computed inline
A job passes only if its Obj Err and HOI@0 reproduce the table source within --tol cm.

    python scripts/paper_newfull/hoi_window.py list
    python scripts/paper_newfull/hoi_window.py run [--only ROW[/DS] ...]
    python scripts/paper_newfull/hoi_window.py summary
"""
from __future__ import annotations
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils.hoi_metrics import hoi_window_errors  # noqa: E402

RUNS = ROOT / 'outputs/IMUHOI++/RNN_cano'
C = RUNS / 'paper_newfull_20261113'
OUT = C / 'hoiwin'
DS = ('omomo', 'imhd', 'behave', 'hodome', 'pahoi')
WINDOWS = (0, 15, 30)
ABL_DATE = {'omomo': '20261030', 'behave': '20261031', 'imhd': '20261101', 'pahoi': '20261101', 'hodome': '20261101'}
ROWS = (('dip', 'DIP*'), ('tip', 'TIP*'), ('transpose', 'TransPose*'), ('globalpose', 'GlobalPose*'),
        ('imuhoi', 'IMUHOI'), ('imuhoivc', 'IMUHOI VC + Our OT'), ('ourvc_imuhoiot', 'Our VC + IMUHOI OT'),
        ('full', 'IMUHOI++'))
BASELINE = {'dip': 'dip18', 'tip': 'tip', 'transpose': 'transpose', 'globalpose': 'globalpose'}


def all5_sources():
    rows = json.loads((ROOT / 'outputs/Comparisons/all5_baselines_vs_imuhoi_20261023/metrics.json').read_text())
    name = {'IMUHOI (3-branch)': 'imuhoi', 'DIP (GT root trans.)': 'dip', 'TIP': 'tip', 'TransPose': 'transpose',
            'GlobalPose': 'globalpose'}
    return {(name[r['method']], r['dataset']): ROOT / r['source'] for r in rows if r['method'] in name}


def source_eval(row, ds, all5):
    if row in BASELINE or row == 'imuhoi':
        return all5[(row, ds)]
    if row == 'full':
        return RUNS / f'ot_combo_20261110/local/{ds}/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/eval_{ds}_final.json'
    if row == 'imuhoivc':
        return C / f'train/imuhoivc_{ds}_s42/v2c_lg_static_biclose/eval_{ds}_final.json'
    return RUNS / f'vc_ablation_{ds}_{ABL_DATE[ds]}/ourvc_imuhoiot/pipeline/vc_imuhoi_ot_3branch/eval_{ds}_best.json'


def table_values(row, path, ds):
    data = json.loads(path.read_text())
    if row in BASELINE:
        m = data['metrics']
        return m['obj_err_cm'], m['hoi_err_cm']
    r = data['results'][ds]
    return r['obj_trans_err_fusion_refine'], r['hoi_err_fusion']


def orchestrator_command(eval_json: Path):
    """The eval_batch_online.py RUN line whose --output_json is eval_json (searched upwards)."""
    for parent in list(eval_json.parents)[:4]:
        log = parent / 'orchestrator.log'
        if not log.is_file():
            continue
        hits = []
        for line in log.read_text(errors='replace').splitlines():
            if ' RUN ' in line and 'eval_batch_online.py' in line:
                argv = shlex.split(line.split(' RUN ', 1)[1])
                if '--output_json' in argv and Path(argv[argv.index('--output_json') + 1]) == eval_json:
                    hits.append(argv)
        if hits:
            return hits[-1]
    raise FileNotFoundError(f'No eval_batch_online RUN line for {eval_json}')


def replace_flag(argv, flag, value):
    argv = list(argv)
    if flag in argv:
        argv[argv.index(flag) + 1] = value
    else:
        argv += [flag, value]
    return argv


def job(row, ds, all5):
    src = source_eval(row, ds, all5)
    out = OUT / row / ds
    if row in BASELINE:
        recorded = json.loads(src.read_text())
        ckpt = Path(recorded['checkpoint'])
        if not ckpt.is_absolute():
            ckpt = ROOT / ckpt
        cmd = [sys.executable, '-m', 'Comparisons.eval_comparison', '--method', BASELINE[row], '--checkpoint', str(ckpt),
               '--dataset', ds, '--split', 'test', '--simulate_imu_noise', '--simulate_imu_noise_seed', '42',
               '--output_json', str(out / 'eval.json')]
        if row == 'dip':
            cmd.append('--gt_root_trans')
    else:
        cmd = orchestrator_command(src)
        cmd[0] = sys.executable
        cmd = replace_flag(cmd, '--output_json', str(out / 'eval.json'))
        cmd = replace_flag(cmd, '--sequence_records_json', str(out / 'records.json'))
        cmd = replace_flag(cmd, '--frame_errors_npz', str(out / 'frames.npz'))
    return dict(row=row, dataset=ds, source=str(src), out=str(out), command=cmd)


def window_means_from_npz(npz: Path, ds: str):
    data = np.load(npz, allow_pickle=False)
    rel, contact, offsets = data[f'{ds}/hoi_rel_err_cm'], data[f'{ds}/gt_contact'], data[f'{ds}/offsets']
    per_seq = {f'{kind}{k}': [] for k in WINDOWS for kind in ('win', 'trans')}
    for a, b in zip(offsets[:-1], offsets[1:]):
        obs = hoi_window_errors(torch.from_numpy(rel[a:b].astype(np.float64)), torch.from_numpy(contact[a:b, 0]),
                                torch.from_numpy(contact[a:b, 1]), windows=WINDOWS)
        for key, values in obs.items():
            if values.numel():
                per_seq[key].append(values.mean().item())
    return {key: float(np.mean(v)) if v else float('nan') for key, v in per_seq.items()}, int(len(offsets) - 1)


def finish(spec, tol):
    out, row, ds = Path(spec['out']), spec['row'], spec['dataset']
    table_obj, table_hoi = table_values(row, Path(spec['source']), ds)
    if row in BASELINE:
        m = json.loads((out / 'eval.json').read_text())['metrics']
        obj, hoi0 = m['obj_err_cm'], m['hoi_err_cm']
        windows = {f'{kind}{k}': m.get(f'hoi_err_{kind}{k}_cm') for k in WINDOWS[1:] for kind in ('win', 'trans')}
        windows['win0'] = hoi0
        n = json.loads((out / 'eval.json').read_text()).get('num_sequences')
    else:
        r = json.loads((out / 'eval.json').read_text())['results'][ds]
        obj, hoi0 = r['obj_trans_err_fusion_refine'], r['hoi_err_fusion']
        windows, n = window_means_from_npz(out / 'frames.npz', ds)
        if abs(windows['win0'] - hoi0) > 1e-3:  # float32 per-frame storage
            raise RuntimeError(f'{row}/{ds}: offline HOI@0 {windows["win0"]:.5f} != eval {hoi0:.5f}')
    result = dict(row=row, dataset=ds, num_sequences=n, obj=obj, hoi0=hoi0, table_obj=table_obj, table_hoi=table_hoi,
                  delta_obj=obj - table_obj, delta_hoi=hoi0 - table_hoi, windows=windows, source=spec['source'],
                  command=spec['command'])
    result['reproduced'] = abs(result['delta_obj']) <= tol and abs(result['delta_hoi']) <= tol
    (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('list', 'run', 'summary'))
    ap.add_argument('--only', nargs='*', default=None, help='ROW or ROW/DS filters')
    ap.add_argument('--tol', type=float, default=0.01)
    args = ap.parse_args()
    all5 = all5_sources()
    specs = [job(row, ds, all5) for row, _ in ROWS for ds in DS]
    if args.only:
        specs = [s for s in specs if s['row'] in args.only or f"{s['row']}/{s['dataset']}" in args.only]
    if args.action == 'list':
        for s in specs:
            print(s['row'], s['dataset'], s['source'], '\n   ', ' '.join(s['command'][1:6]), '...')
        return 0
    if args.action == 'run':
        env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        for s in specs:
            out = Path(s['out'])
            if (out / 'result.json').is_file():
                continue
            out.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            with (out / 'run.log').open('a') as log:
                print('COMMAND ' + json.dumps(s['command']), file=log, flush=True)
                rc = subprocess.run(s['command'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc:
                print(f"FAILED {s['row']}/{s['dataset']} rc={rc} (see {out / 'run.log'})", flush=True)
                continue
            r = finish(s, args.tol)
            print(f"{'OK  ' if r['reproduced'] else 'DIFF'} {s['row']}/{s['dataset']} {time.time() - t0:.0f}s "
                  f"obj {r['obj']:.2f} (table {r['table_obj']:.2f}) HOI@0 {r['hoi0']:.2f} (table {r['table_hoi']:.2f}) "
                  f"HOI@15 {r['windows']['win15']:.2f} trans15 {r['windows']['trans15']:.2f}", flush=True)
        return 0
    rows = {}
    for s in specs:
        p = Path(s['out']) / 'result.json'
        if p.is_file():
            rows[(s['row'], s['dataset'])] = json.loads(p.read_text())
    summary = OUT / 'summary.md'
    lines = ['# Contact-window HOI (HOI@K)', '',
             'Palm-relative object error on GT hand-contact frames grown by K frames before each onset / after each '
             'release (K = 0: published HOI Err). trans = only the added frames. cm; per-sequence means, sequences '
             'equal. Every row re-evaluated with its original command; Δ = rerun − table value.', '',
             '| Row | Dataset | Obj | HOI@0 | HOI@15 | trans@15 | HOI@30 | trans@30 | Δobj | ΔHOI@0 |', '|' + '---|' * 10]
    for row, label in ROWS:
        for ds in DS:
            r = rows.get((row, ds))
            if r is None:
                lines.append(f'| {label} | {ds} | pending |||||||| ')
                continue
            w = r['windows']
            lines.append(f"| {label} | {ds} | {r['obj']:.2f} | {r['hoi0']:.2f} | {w['win15']:.2f} | {w['trans15']:.2f} | "
                         f"{w['win30']:.2f} | {w['trans30']:.2f} | {r['delta_obj']:+.3f} | {r['delta_hoi']:+.3f} |")
    summary.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
