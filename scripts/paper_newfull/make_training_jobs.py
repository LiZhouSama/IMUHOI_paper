#!/usr/bin/env python
"""Write an explicit, reproducible training queue for the paper's adopted rows."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

CAMPAIGN = 'outputs/IMUHOI++/RNN_cano/paper_newfull_20261113'
VARIANT = 'v2c_lg_static_biclose'


def make_job(source, runtime, python, kind, ds, method=None):
    job_id = f'plugin_{ds}_{method}_s42' if kind == 'plugin' else f'imuhoivc_{ds}_s42'
    out = source / CAMPAIGN / 'train' / job_id
    command = [python, str(runtime / 'scripts/paper_newfull/train_job.py'), kind, ds,
               '--source', str(source), '--runtime', str(runtime), '--gpu', '{gpu}']
    if method:
        command += ['--method', method]
    required = [str(out / 'experiment_manifest.json')]
    for tag in ('best', 'final'):
        required += [str(out / VARIANT / f'eval_{ds}_{tag}{suffix}.json') for suffix in ('', '_records')]
    return dict(id=job_id, kind=kind, dataset=ds, method=method, command=command, cwd=str(runtime),
                output=str(out), required=required)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--kind', choices=('plugin', 'imuhoivc'), required=True)
    args = p.parse_args()
    source, runtime = args.source.resolve(), args.runtime.resolve()
    if args.kind == 'plugin':
        # Interleave datasets to avoid all lanes loading the largest corpus together.
        jobs = [make_job(source, runtime, args.python, 'plugin', ds, method)
                for method in ('dip18', 'transpose', 'globalpose', 'tip')
                for ds in ('behave', 'omomo', 'hodome', 'pahoi', 'imhd')]
    else:
        jobs = [make_job(source, runtime, args.python, 'imuhoivc', ds)
                for ds in ('behave', 'omomo', 'hodome', 'pahoi', 'imhd')]
    out = source / CAMPAIGN / 'queue' / f'{args.kind}_jobs.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(jobs, indent=2) + '\n'
    if out.exists() and out.read_text() != text:
        raise RuntimeError(f'Refusing to overwrite an existing queue: {out}')
    out.write_text(text)
    print(out)


if __name__ == '__main__':
    main()
