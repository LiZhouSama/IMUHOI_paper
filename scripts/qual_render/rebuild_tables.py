#!/usr/bin/env python3
"""Markdown tables of the 2026-11-29 rebuild from ``verify_predictions.json`` (CPU only, prints to stdout).

    QUAL_OUT=outputs/qualitative_20261129 QUAL_CANDIDATES=experiments/11_qualitative_selection/candidates_20261129.csv \
    python scripts/qual_render/rebuild_tables.py [--picks omomo:1 imhd:2 behave:1 hodome:3 pahoi:1]

Tables: (1) verification outcome per dataset and method, (2) Obj Err / HOI Err of every method over the
candidate window of all 25 rows, (3) with --picks, the picked rows with sequence, object, window and the
keyframes shown.  All numbers are recomputed from the exported tensors; a baseline publishes ten more
frames than the recurrent models, which does not matter inside a window.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse
import json

from common import OUT, candidates
from compose_paper_figure import DATASETS, LABELS, ORDER

METHODS = [m for m in ORDER if m != 'gt']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--picks', nargs='+')
    parser.add_argument('--overlay-dir', default='overlay')
    args = parser.parse_args()
    report = json.loads((OUT / 'verify_predictions.json').read_text())
    results = {(r['dataset'], r['seq_name'], r['method']): r for r in report['results']}
    rows = candidates()
    source = {(row['dataset'], m): ('re-exported' if row['dataset'] == 'pahoi' or m in ('ours', 'imuhoi') else 'copied from 2026-11-17')
              for row in rows for m in METHODS}
    print(f"Verification status: **{report['status']}** ({report['policy']}).\n")
    print('| Dataset | Method | Export | Pass | Max per-sequence mean difference (cm) | Max window mean difference (cm) | Max per-frame difference (cm) |')
    print('|---|---|---|---:|---:|---:|---:|')
    for ds in DATASETS:
        for m in METHODS:
            items = [results[(row['dataset'], row['seq_name'], m)] for row in rows if row['dataset'] == ds]
            ok = sum(i.get('outcome') == 'PASS' for i in items)
            worst = max((i.get('max_sequence_mean_diff_cm', float('nan')) for i in items), default=float('nan'))
            window = [abs(v) for i in items for k, v in i.get('info', {}).items() if k.endswith('_minus_paper_frames')]
            frame = [v for i in items for k, v in i.get('info', {}).items() if k.startswith('max_frame_diff')]
            print(f"| {DATASETS[ds]} | {LABELS[m]} | {source[(ds, m)]} | {ok}/{len(items)} | {worst:.4f} | "
                  f"{max(window):.4f} | {max(frame):.4f} |" if window else
                  f"| {DATASETS[ds]} | {LABELS[m]} | {source[(ds, m)]} | {ok}/{len(items)} | {worst:.4f} | n/a | n/a |")
    failed = [r for r in report['results'] if r.get('outcome') != 'PASS']
    print(f"\nItems not PASS: {len(failed)}" + ''.join(f"\n- {r['dataset']} `{r['seq_name']}` {r['method']}: {r.get('outcome')} {r.get('error', '')}" for r in failed))
    gt = [r.get('gt_identical_to_reference') for r in report['results'] if 'gt_identical_to_reference' in r]
    print(f"\nGround-truth files compared with the 2026-11-17 export: {len(gt)} checks, {sum(bool(x) for x in gt)} identical.\n")

    def cells(row, key):
        return ' | '.join(f"{results[(row['dataset'], row['seq_name'], m)]['metrics'][key]:.2f}" for m in METHODS)

    header = ' | '.join(LABELS[m] for m in METHODS)
    for key, title in (('obj_window_cm', 'Obj Err'), ('hoi_window_cm', 'HOI Err')):
        print(f'### {title} over the candidate window (cm)\n')
        print(f'| Dataset | Rank | Sequence / object | Window | {header} |')
        print('|---|---:|---|---|' + '---:|' * len(METHODS))
        for ds in DATASETS:
            for row in rows:
                if row['dataset'] == ds:
                    print(f"| {DATASETS[ds]} | {row['rank']} | `{row['seq_name']}` / {row['obj_name']} | {row['window_start']}–{row['window_end']} | {cells(row, key)} |")
        print()
    if args.picks:
        print('### Picks\n')
        print(f'| Dataset | Rank | Sequence | Object | Window (inclusive) | Keyframes shown | Metric | {header} |')
        print('|---|---:|---|---|---|---|---|' + '---:|' * len(METHODS))
        for pick in args.picks:
            ds, rank = pick.split(':')
            row = next(r for r in rows if r['dataset'] == ds and r['rank'] == rank)
            overlay = json.loads((OUT / args.overlay_dir / ds / f"{rank}_{row['seq_name']}" / 'overlay.json').read_text())
            frames = ', '.join(map(str, overlay['frames']))
            for key, title in (('obj_window_cm', 'Obj Err'), ('hoi_window_cm', 'HOI Err')):
                print(f"| {DATASETS[ds]} | {rank} | `{row['seq_name']}` | {row['obj_name']} | {row['window_start']}–{row['window_end']} | {frames} | {title} | {cells(row, key)} |")


if __name__ == '__main__':
    main()
