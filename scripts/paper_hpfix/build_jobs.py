#!/usr/bin/env python
"""Re-evaluation batch after the online HP v_init fix (2026-11-18).

Every paper evaluation that runs HumanPoseModule online is re-run with its original command; only the
output paths change.  Groups, in queue order:
  legacy  PAHOI spot checks with the old v_init layout (legacy_vinit.py): the current tree must reproduce
          the original output of each row type before its fixed numbers are trusted
  main    tab:sota_object_metrics / tab:sota_human_metrics / tab:plug_backbone pipeline rows
          (IMUHOI++, IMUHOI VC + Our OT, Our VC + IMUHOI OT, IMUHOI) x 5 datasets
  abl     tab:ablation_heads (w/o adaptive expert fusion, w/o object-state modelling) x 5
  cross   tab:cross_dataset (OMOMO-trained IMUHOI++ on the four other datasets)
  probs   tab:vc_ablation / fig:vc_response contact-probability dumps (IMUHOI++, IMUHOI VC + Our OT) x 5
  sens    fig:contact_sensitivity (p00 + 27 perturbations) x 5
Drift / state-recovery / IMUHOI response-curve jobs are added from inventory/ by merge_inventory.py.

Original commands: pipeline rows from their orchestrator.log RUN lines (scripts/paper_newfull/hoi_window.py),
w/o fusion from scripts/ot_combo/eval_extra.py, cross / probs / sens rebuilt exactly as
scripts/paper_newfull/eval_job.py builds them.  External baselines (Comparisons/) and the plug-in rows
(ExternalHumanPoseModule ignores v_init) are not affected and are not re-run.

    python scripts/paper_hpfix/build_jobs.py      # -> <batch>/jobs.json (worker queue) + <batch>/specs/<id>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/paper_newfull'))
sys.path.insert(0, str(ROOT / 'scripts/ot_combo'))

import eval_job  # noqa: E402  (scripts/paper_newfull)
import eval_extra  # noqa: E402  (scripts/ot_combo)
import hoi_window  # noqa: E402  (scripts/paper_newfull)

PY = '/home/l/anaconda3/envs/SAGE/bin/python'
RUNS = ROOT / 'outputs/IMUHOI++/RNN_cano'
OLD = RUNS / 'paper_newfull_20261113'
BATCH = RUNS / 'paper_hpfix_20261118'
FIXED = ROOT / 'experiments/12_hp_online_vinit_bug/results'
LEGACY = ROOT / 'scripts/paper_hpfix/legacy_vinit.py'
RUN_JOB = ROOT / 'scripts/paper_hpfix/run_job.py'
DATASETS = ('omomo', 'behave', 'imhd', 'pahoi', 'hodome')
MAIN_ROWS = ('full', 'imuhoivc', 'ourvc_imuhoiot', 'imuhoi')
TOL = {'obj_trans_err_fusion_refine': 0.01, 'hoi_err_fusion': 0.01,
       'contact_f1_lhand': 1e-4, 'contact_f1_rhand': 1e-4, 'contact_f1_obj': 1e-4}
CONDITIONS = (['s0'] + [f'{p}{k}' for p in ('on', 'rel') for k in (-30, -15, -10, -5, 5, 10, 15, 30)]
              + [f'{p}{pct}' for p in ('f', 'p') for pct in ('01', '02', '05', '10', '20')])
assert len(CONDITIONS) == 27


def records_of(eval_json: Path) -> Path:
    return eval_json.with_name(eval_json.stem + '_records.json')


def with_outputs(argv, out_dir: Path, frames=False):
    if '--frame_errors_npz' in argv:
        raise ValueError('unexpected --frame_errors_npz in a table command')
    argv = [PY] + list(argv[1:])
    argv = hoi_window.replace_flag(argv, '--output_json', str(out_dir / 'eval.json'))
    argv = hoi_window.replace_flag(argv, '--sequence_records_json', str(out_dir / 'records.json'))
    if frames:  # per-frame errors for tab:drift / fig:drift (B1); does not change any metric
        argv = hoi_window.replace_flag(argv, '--frame_errors_npz', str(out_dir / 'frames.npz'))
    return argv


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def spec(id_, group, ds, row, argv, original_eval, original_records, reference=None, legacy=False,
         ready=(), extra=None):
    out = BATCH / 'runs' / id_
    if legacy:
        argv = [PY, str(LEGACY)] + list(argv[1:])
    return dict(id=id_, group=group, dataset=ds, row=row, argv=argv, out_dir=str(out),
                outputs=dict(eval=str(out / 'eval.json'), records=str(out / 'records.json')),
                original=dict(eval=str(original_eval), records=str(original_records)),
                reference=(dict(eval=str(reference), tol=TOL) if reference else None),
                legacy=legacy, ready=[str(BATCH / 'runs' / r / 'job.done') for r in ready], **(extra or {}))


def eval_job_command(kind, ds, out_dir: Path, condition='p00', row='full'):
    """eval_job.py's command (local paths, frozen seed-42 assets) with this batch's outputs."""
    source_ds = 'omomo' if kind == 'cross' else ds
    src = (eval_job.imuhoivc_source(ROOT, OLD, source_ds) if row == 'imuhoivc'
           else eval_job.full_source(ROOT, OLD, source_ds))
    common = ['--config', str(src['config']), '--dataset', ds,
              '--hp_ckpt', str(src['hp']), '--vc_ckpt', str(src['vc']), '--ot_ckpt', str(src['ot']),
              '--velocity_contact_arch', src['vc_arch'], '--object_trans_arch', 'v2',
              '--simulate_imu_noise', '--simulate_imu_noise_seed', '42', '--seed', '42',
              '--num_workers', '2', '--online_batch_size', '48', '--online_window', '60',
              '--online_lookahead', '10', '--human_pose_smoothing_half_width', '7',
              '--online_obj_vel_init_diff_frames', '3', '--per_joint_rot_error',
              '--output_json', str(out_dir / 'eval.json'), '--sequence_records_json', str(out_dir / 'records.json')]
    if kind == 'sensitivity':
        wrapper, extra = eval_job.perturb(condition)
        return [PY, str(ROOT / 'scripts/vc_probe/dump_contact_oracle.py'), *wrapper, '--', *common, *extra]
    if kind == 'probs':
        return [PY, str(ROOT / 'scripts/vc_probe/dump_vc_features.py'), '--feature_dir', str(out_dir / 'probs'),
                '--probs_only', '--', *common]
    return [PY, str(ROOT / 'eval_batch_online.py'), *common]


def main():
    specs = []
    all5 = hoi_window.all5_sources()

    def main_argv(row, ds, out_dir, frames=False):
        return with_outputs(hoi_window.orchestrator_command(hoi_window.source_eval(row, ds, all5)), out_dir, frames)

    def abl_argv(row, ds, out_dir):
        if row == 'wo_fusion':
            argv, _ = eval_extra.published_job(ds, 'final')
            return with_outputs(argv, out_dir)
        src = RUNS / f'ot_combo_20261110/local/{ds}/v2n_wo_state_s42/v2n_wo_state/eval_{ds}_final.json'
        return with_outputs(hoi_window.orchestrator_command(src), out_dir)

    def abl_original(row, ds):
        if row == 'wo_fusion':
            return RUNS / f'ot_combo_20261110/local_ref/{ds}/eval_{ds}_final.json'
        return RUNS / f'ot_combo_20261110/local/{ds}/v2n_wo_state_s42/v2n_wo_state/eval_{ds}_final.json'

    def hoiwin(row, ds):  # verified re-runs of the table commands (2026-11-14): same numbers, full records
        base = OLD / 'hoiwin' / row / ds
        return base / 'eval.json', base / 'records.json'

    # legacy: PAHOI, old v_init layout, must reproduce the original numbers (full already reproduced on
    # OMOMO / BEHAVE on 2026-11-17, experiments/12).
    for row in ('imuhoivc', 'ourvc_imuhoiot', 'imuhoi'):
        id_ = f'legacy/main_{row}_pahoi'
        ev, rec = hoiwin(row, 'pahoi')
        specs.append(spec(id_, 'legacy', 'pahoi', row, main_argv(row, 'pahoi', BATCH / 'runs' / id_), ev, rec,
                          reference=ev, legacy=True))
    for row in ('wo_fusion', 'wo_state'):
        id_ = f'legacy/abl_{row}_pahoi'
        ev = abl_original(row, 'pahoi')
        specs.append(spec(id_, 'legacy', 'pahoi', row, abl_argv(row, 'pahoi', BATCH / 'runs' / id_), ev,
                          records_of(ev), reference=ev, legacy=True))
    id_ = 'legacy/cross_pahoi'
    ev = OLD / 'server_results/cross/eval_pahoi.json'
    specs.append(spec(id_, 'legacy', 'pahoi', 'cross', eval_job_command('cross', 'pahoi', BATCH / 'runs' / id_),
                      ev, records_of(ev), reference=ev, legacy=True))

    # main table rows; the fixed IMUHOI++ must equal the experiments/12 measurement (runtime remap)
    for row in MAIN_ROWS:
        for ds in DATASETS:
            id_ = f'main/{row}/{ds}'
            ev, rec = hoiwin(row, ds)
            ref = FIXED / f'{ds}_fix.json' if row == 'full' else None
            specs.append(spec(id_, 'main', ds, row, main_argv(row, ds, BATCH / 'runs' / id_, frames=True), ev, rec,
                              reference=ref))
    # main__full__omomo started before --frame_errors_npz was added; experiments/08 (5-dataset drift docs) needs it
    id_ = 'drift/full/omomo'
    ev, rec = hoiwin('full', 'omomo')
    specs.append(spec(id_, 'drift', 'omomo', 'full', main_argv('full', 'omomo', BATCH / 'runs' / id_, frames=True),
                      ev, rec, reference=BATCH / 'runs/main/full/omomo/eval.json', ready=['main/full/omomo']))
    for row in ('wo_fusion', 'wo_state'):
        for ds in DATASETS:
            id_ = f'abl/{row}/{ds}'
            ev = abl_original(row, ds)
            specs.append(spec(id_, 'abl', ds, row, abl_argv(row, ds, BATCH / 'runs' / id_), ev, records_of(ev)))
    for ds in ('imhd', 'behave', 'hodome', 'pahoi'):
        id_ = f'cross/{ds}'
        ev = OLD / f'server_results/cross/eval_{ds}.json'
        specs.append(spec(id_, 'cross', ds, 'cross', eval_job_command('cross', ds, BATCH / 'runs' / id_),
                          ev, records_of(ev)))
    for row in ('full', 'imuhoivc'):
        for ds in DATASETS:
            id_ = f'probs/{row}/{ds}'
            ev = OLD / f'vc/{ds}/{row}/eval_dump.json'
            specs.append(spec(id_, 'probs', ds, row, eval_job_command('probs', ds, BATCH / 'runs' / id_, row=row),
                              ev, OLD / f'vc/{ds}/{row}/eval_dump_records.json',
                              reference=BATCH / 'runs' / f'main/{row}/{ds}' / 'eval.json', ready=[f'main/{row}/{ds}']))
    for ds in ('omomo', 'behave', 'hodome'):  # IMUHOI curves of fig:vc_response
        id_ = f'probs/imuhoi/{ds}'
        out = BATCH / 'runs' / id_
        eval_argv = main_argv('imuhoi', ds, out)
        argv = [PY, str(ROOT / 'scripts/vc_probe/dump_vc_features.py'), '--feature_dir', str(out / 'probs'),
                '--probs_only', '--', *eval_argv[2:]]
        ev, rec = hoiwin('imuhoi', ds)
        specs.append(spec(id_, 'probs', ds, 'imuhoi', argv, ev, rec,
                          reference=BATCH / 'runs' / f'main/imuhoi/{ds}' / 'eval.json', ready=[f'main/imuhoi/{ds}']))
    for ds in DATASETS:
        id_ = f'sens/{ds}_p00'
        ev = OLD / f'server_results/sensitivity/runs/{ds}_ours_p00.json'
        specs.append(spec(id_, 'sens', ds, 'p00', eval_job_command('baseline', ds, BATCH / 'runs' / id_), ev,
                          records_of(ev), reference=BATCH / 'runs' / f'main/full/{ds}' / 'eval.json',
                          ready=[f'main/full/{ds}']))
    for cond in CONDITIONS:  # one dose at a time over all five datasets
        for ds in DATASETS:
            id_ = f'sens/{ds}_{cond}'
            ev = OLD / f'server_results/sensitivity/runs/{ds}_ours_{cond}.json'
            specs.append(spec(id_, 'sens', ds, cond,
                              eval_job_command('sensitivity', ds, BATCH / 'runs' / id_, condition=cond),
                              ev, records_of(ev), ready=[f'sens/{ds}_p00']))

    ids = [s['id'] for s in specs]
    assert len(ids) == len(set(ids)), 'duplicate job ids'
    for s in specs:
        for key in ('eval', 'records'):
            if not Path(s['original'][key]).is_file():
                raise SystemExit(f"{s['id']}: missing original {key} {s['original'][key]}")
    (BATCH / 'specs').mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in specs:
        path = BATCH / 'specs' / (s['id'].replace('/', '__') + '.json')
        if (Path(s['out_dir']) / 'run.log').is_file() and path.is_file():
            s = json.loads(path.read_text())  # started: its spec is the record of what ran
        else:
            atomic_write(path, json.dumps(s, indent=1) + '\n')
        jobs.append(dict(id=s['id'].replace('/', '__'), dataset=s['dataset'], command=[PY, str(RUN_JOB), str(path)],
                         cwd=str(ROOT), output=s['out_dir'], ready_paths=s['ready'],
                         required=[s['outputs']['records'], str(Path(s['out_dir']) / 'job.done')]))
    existing = BATCH / 'jobs.json'
    if existing.is_file():  # keep jobs merged from inventory/ (drift, b3, resp) after the core groups
        merged = [j for j in json.loads(existing.read_text()) if j.get('merged')]
        jobs = jobs[:len(jobs) - 140] + merged + jobs[len(jobs) - 140:]
    atomic_write(BATCH / 'jobs.json', json.dumps(jobs, indent=1) + '\n')
    counts = {}
    for s in specs:
        counts[s['group']] = counts.get(s['group'], 0) + 1
    print(f'{len(jobs)} jobs -> {BATCH / "jobs.json"}  {counts}')


if __name__ == '__main__':
    main()
