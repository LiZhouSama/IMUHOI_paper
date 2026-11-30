#!/usr/bin/env python3
"""Candidate list of the 2026-11-29 rebuild of the qualitative figure; NumPy/CPU only.

    python -I scripts/qual_select/refresh_candidates.py

The 20 candidate rows of OMOMO / BEHAVE / IMHD / HODOME keep their 2026-11-17 identity (sequence, window,
keyframes, rank, baseline columns).  Their IMUHOI++ / IMUHOI error columns are recomputed over the unchanged
window from the per-frame errors of the current paper evaluation (``paper_hpfix_20261118``, after the online
HP initializer fix), with the formulas of ``select_candidates.py``.  The five PAHOI rows are copied from the
re-screen on the fixed corpus (``pahoi_fixed_20261129/candidates.csv``).

Added columns: ``screen`` (which screen chose the row and its window), ``ours_records_json`` /
``imuhoi_records_json`` (per-sequence records of the main-table job, the reference of the export check).
``raw_score_cm`` / ``selection_score_cm`` are left empty for rows that were not re-screened.
Refuses to overwrite its output.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_candidates import close, finite_mean, load_npz, read_json, stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HPFIX = ROOT / 'outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs'
KEEP = ('omomo', 'behave', 'imhd', 'hodome')


def frames_dir(dataset, method):
    """Run directory that holds the per-frame errors of a main-table row."""
    row = 'full' if method == 'ours' else 'imuhoi'
    main = HPFIX / 'main' / row / dataset
    if (main / 'frames.npz').is_file():
        return main
    # main/full/omomo was run without --frame_errors_npz; drift/full/omomo is the same command with it.
    drift = HPFIX / 'drift' / row / dataset
    if not (drift / 'frames.npz').is_file():
        raise FileNotFoundError(f'no post-fix frames.npz for {dataset}/{method}')
    a, b = read_json(drift / 'eval.json')['results'][dataset], read_json(main / 'eval.json')['results'][dataset]
    for key in ('obj_trans_err_fusion_refine', 'hoi_err_fusion', 'root_trans_err', 'mpjpe'):
        close(a[key], b[key], f'{dataset}/{method} drift vs main {key}', 1e-9)
    return drift


def refresh(row, cache):
    ds = row['dataset']
    out = dict(row)
    out['screen'] = '2026-11-17 screen on pre-fix errors; window kept, errors recomputed post-fix'
    out['raw_score_cm'] = out['selection_score_cm'] = ''
    for method in ('ours', 'imuhoi'):
        key = (ds, method)
        if key not in cache:
            folder = frames_dir(ds, method)
            main = HPFIX / 'main' / ('full' if method == 'ours' else 'imuhoi') / ds
            records = {r['seq_name']: r for r in read_json(main / 'records.json')['datasets'][ds]}
            cache[key] = (folder, load_npz(folder / 'frames.npz', ds), main / 'records.json', records)
        folder, data, records_path, records = cache[key]
        index = data['seq_name'].astype(str).tolist().index(row['seq_name'])
        lo, hi = map(int, data['offsets'][index:index + 2])
        if hi - lo != int(row['num_frames']):
            raise ValueError(f'{ds}/{row["seq_name"]}: published length changed')
        contact = data['gt_contact'][lo:hi]
        start, stop = int(row['window_start']), int(row['window_end']) + 1
        bimanual = contact.all(1)
        scored = bimanual if row['contact_mode'] == 'bimanual' else np.logical_xor(contact[:, 0], contact[:, 1])
        if not scored[start:stop].all() or int(bimanual.sum()) != int(row['num_bimanual_frames']):
            raise ValueError(f'{ds}/{row["seq_name"]}: ground-truth contact of the kept window changed')
        for subset, mask in (('all_bimanual', bimanual), ('all_scored', scored)):
            result = stats(data, lo, hi, mask)
            for metric in ('hoi', 'obj'):
                out[f'{method}_{metric}_{subset}_cm'] = result[metric]
        result = stats(data, lo + start, lo + stop, np.ones(stop - start, dtype=bool))
        for metric in ('hoi', 'obj', 'root', 'hand'):
            out[f'{method}_{metric}_window_cm'] = result[metric]
        out[f'{method}_obj_sequence_cm'] = float(data['obj_err_seq_cm'][index])
        out[f'{method}_hoi_sequence_cm'] = float(data['hoi_err_seq_cm'][index])
        # The per-frame file and the main-table per-sequence record describe the same evaluation.
        record = records[row['seq_name']]
        close(out[f'{method}_obj_sequence_cm'], record['obj_trans_err_fusion_published_cm'], f'{ds}/{row["seq_name"]}/{method} obj record', 1e-4)
        close(out[f'{method}_hoi_sequence_cm'], record['hoi_err_fusion_cm'], f'{ds}/{row["seq_name"]}/{method} HOI record', 1e-4)
        close(finite_mean(data['obj_err_cm'][lo:hi]), out[f'{method}_obj_sequence_cm'], f'{ds}/{row["seq_name"]}/{method} obj frames', 1e-4)
        out[f'{method}_frames_npz'] = str(folder / 'frames.npz')
        out[f'{method}_records_json'] = str(records_path)
    for metric in ('hoi', 'obj'):
        out[f'{metric}_gap_window_cm'] = out[f'imuhoi_{metric}_window_cm'] - out[f'ours_{metric}_window_cm']
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--old', type=Path, default=ROOT / 'experiments/11_qualitative_selection/candidates.csv')
    parser.add_argument('--pahoi', type=Path, default=ROOT / 'experiments/11_qualitative_selection/pahoi_fixed_20261129/candidates.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments/11_qualitative_selection/candidates_20261129.csv')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Refusing to overwrite {args.output}')
    old = list(csv.DictReader(args.old.open()))
    pahoi = list(csv.DictReader(args.pahoi.open()))
    cache, rows = {}, []
    for ds in ('omomo', 'imhd', 'behave', 'hodome'):
        rows += [refresh(row, cache) for row in old if row['dataset'] == ds]
    for row in pahoi:
        if row['dataset'] != 'pahoi':
            raise ValueError('unexpected dataset in the PAHOI re-screen')
        out = dict(row)
        out['screen'] = '2026-11-29 screen on the fixed corpus (pahoi_fixed_20261129)'
        for method in ('ours', 'imuhoi'):
            out[f'{method}_records_json'] = str(Path(row[f'{method}_frames_npz']).with_name('records.json'))
        rows.append(out)
    if sorted({r['dataset'] for r in rows}) != sorted(KEEP + ('pahoi',)) or len(rows) != 25:
        raise ValueError('expected five candidates for each of the five datasets')
    fields = list(old[0].keys()) + ['ours_records_json', 'imuhoi_records_json', 'screen']
    with args.output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['dataset']:7s} {row['rank']} {row['seq_name'][:44]:44s} {row['window_start']:>5}-{row['window_end']:<5} "
              f"HOI {float(row['ours_hoi_window_cm']):6.2f} / {float(row['imuhoi_hoi_window_cm']):7.2f}  "
              f"Obj {float(row['ours_obj_window_cm']):6.2f} / {float(row['imuhoi_obj_window_cm']):7.2f}")
    print(f'Wrote {len(rows)} rows to {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
