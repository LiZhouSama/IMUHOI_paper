#!/usr/bin/env python
"""Contact-error sensitivity of the new full (fig:contact_sensitivity) from this campaign's runs only.

Reuses the experiments/05 table and figure code unchanged, re-pointed at the verified server mirror:
- runs: <campaign>/server_results/sensitivity/runs/<ds>_ours_<condition>.{json,_records.json,log}
- p00 is the server replay of the local seed-42 final model; it passed the cross-machine check against the
  local reference (|obj|, |HOI| <= 0.01 cm, F1 <= 1e-4) before any condition ran, so increases are taken
  within the server runs (s0 / p00 references), never across machines.
- conditions: exact GT (s0), real VC (p00), onsets / releases shifted +-5/10/15/30 f, GT flicker and
  prediction flicker at 1/2/5/10/20 %. The uniform-shift and shrink/extend groups of the old study are not
  part of the paper figure and were not rerun.
Outputs go to <campaign>/results/sensitivity; nothing under experiments/05 is touched.

    python scripts/paper_newfull/analyze_sensitivity.py [--datasets omomo,behave] [--plot]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / 'outputs/IMUHOI++/RNN_cano/paper_newfull_20261113'
RUNS = C / 'server_results/sensitivity/runs'
OUT = C / 'results/sensitivity'
sys.path.insert(0, str(ROOT / 'scripts/vc_probe'))
import make_contact_sensitivity_ours_table as T  # noqa: E402
import plot_flicker_dose_response as F  # noqa: E402
import plot_event_shift_response as E  # noqa: E402
import plot_contact_sensitivity as P  # noqa: E402

O = T.O
KEEP_GROUPS = ('onset', 'release', 'GT flicker', 'predicted flicker')


def conditions():
    return [name for _, _, rows in T.GROUPS for name, _, _ in rows]


def verified(ds, name):
    stem = RUNS / f'{ds}_ours_{name}'
    marker = stem.with_suffix('.done')
    if not marker.is_file():
        return False
    proof = json.loads(marker.read_text())
    if proof.get('passed') is not True or proof.get('dataset') != ds:
        raise ValueError(f'{marker}: not a passed verification of {ds}')
    for path in (stem.with_suffix('.json'), stem.with_name(stem.name + '_records.json'), stem.with_suffix('.log')):
        if not path.is_file():
            raise FileNotFoundError(path)
    return True


def wire():
    for module in (T, F, E, P):
        module.OUT = OUT
    O.RUN_ROOTS = (RUNS,)
    # Self-reference: the cross-machine agreement of p00 with the local final eval was verified separately.
    O.real_eval = lambda pipe, ds: O.run_path(ds, pipe, 'p00')
    # The reference group (s0, p00) has no title; uniform shifts and shrink/extend are dropped.
    T.GROUPS = tuple(g for g in T.GROUPS if g[0] is None or g[1] in KEEP_GROUPS)
    T.TABLE_GROUPS = tuple(g for g in T.GROUPS if g[1] not in T.TABLE_SKIP)
    assert len(conditions()) == 28, conditions()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', default=','.join(T.DATASETS))
    ap.add_argument('--plot', action='store_true', help='draw the figure (needs all five datasets)')
    args = ap.parse_args()
    wire()
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = [ds for ds in T.DATASETS if ds in args.datasets.split(',')]
    status = {ds: [name for name in conditions() if not verified(ds, name)] for ds in wanted}
    for ds, missing in status.items():
        print(f'{ds}: {28 - len(missing)}/28 conditions verified' + (f'; missing {",".join(missing)}' if missing else ''))
    ready = [ds for ds, missing in status.items() if not missing]
    if not ready:
        return 0
    sys.argv = [sys.argv[0], '--datasets', ','.join(ready)]
    T.main()
    # The template sentence describes the old study; here p00 is the server replay of the local model.
    old = '与已发表的真实 VC 评估逐项一致。'
    new = ('为服务器对本机 seed-42 final 模型的复现，与本机评测的物体/HOI 差 ≤0.0033 cm、接触 F1 差 ≤4.1e-5'
           '（复现检查通过后才运行各扰动条件）。')
    for name in ('paper_table_full.md', 'paper_table_main.md'):
        path = OUT / name
        text = path.read_text()
        if old not in text:
            raise RuntimeError(f'{path}: provenance sentence not found')
        path.write_text(text.replace(old, new))
    if args.plot:
        if len(ready) != len(T.DATASETS):
            raise SystemExit('figure needs all five datasets')
        P.main()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
