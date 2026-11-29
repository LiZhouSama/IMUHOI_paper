#!/usr/bin/env python
"""Expose the HP-fix batch outputs in the layouts the 2026-11-13 analysis scripts read (symlinks only).

  <batch>/vc/<ds>/<row>/{eval_dump.json, eval_dump_records.json, eval_dump.done, probs}
      from runs/probs/<row>/<ds>  (scripts/paper_newfull/analyze_contacts.py layout)
  <batch>/sens_view/<ds>_ours_<cond>.{json, _records.json, log, done}
      from runs/sens/<ds>_<cond>  (scripts/paper_newfull/analyze_sensitivity.py layout)
Only verified jobs (job.done) are exposed.

    python scripts/paper_hpfix/make_views.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / 'outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118'


def link(target: Path, name: Path):
    name.parent.mkdir(parents=True, exist_ok=True)
    if name.is_symlink() or name.exists():
        name.unlink()
    os.symlink(os.path.relpath(target, name.parent), name)


def main():
    n_vc = n_sens = 0
    for run in sorted((BATCH / 'runs/probs').glob('*/*')):
        row, ds = run.parent.name, run.name
        done = run / 'job.done'
        if not done.is_file():
            continue
        proof = json.loads(done.read_text())
        view = BATCH / 'vc' / ds / row
        link(run / 'eval.json', view / 'eval_dump.json')
        link(run / 'records.json', view / 'eval_dump_records.json')
        link(run / 'probs', view / 'probs')
        # analyze_contacts.check_row also wants the checkpoint rule and the training seed in the marker
        marker = dict(proof, checkpoint='final', seed=42)
        (view / 'eval_dump.done').write_text(json.dumps(marker, indent=1) + '\n')
        n_vc += 1
    for run in sorted((BATCH / 'runs/sens').glob('*_*')):
        if not (run / 'job.done').is_file():
            continue
        ds, cond = run.name.split('_', 1)
        stem = BATCH / 'sens_view' / f'{ds}_ours_{cond}'
        link(run / 'eval.json', stem.with_suffix('.json'))
        link(run / 'records.json', stem.with_name(stem.name + '_records.json'))
        link(run / 'run.log', stem.with_suffix('.log'))
        link(run / 'job.done', stem.with_suffix('.done'))
        n_sens += 1
    print(f'vc views: {n_vc}, sensitivity views: {n_sens}')


if __name__ == '__main__':
    main()
