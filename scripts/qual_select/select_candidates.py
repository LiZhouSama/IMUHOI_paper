#!/usr/bin/env python3
"""Select qualitative windows from existing per-frame errors; NumPy/CPU only.

Never imports the project/model, torch, or CUDA. Only writes candidates.csv and
README.md in a new output directory (exclusive creation, no overwrites).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
from collections import Counter
from pathlib import Path

import numpy as np

DATASETS = ('omomo', 'behave', 'imhd', 'pahoi', 'hodome')
METHODS = ('dip18', 'globalpose', 'tip', 'transpose')
DEFAULT_RUNS = {'ours_newfull': '{dataset}/ours_newfull', 'imuhoi3b': '{dataset}/imuhoi3b'}
# README audit paragraph of the default (2026-11-17) sources, kept verbatim.
AUDIT_DEFAULT = 'The source of current **ours** is `outputs/IMUHOI++/RNN_cano/paper_newfull_20261113/inputs/full_sources.json`, whose `original_files.reference.json` resolves the final `v2c_lg_static_biclose_s42` paper row. The `imuhoi++` rows in `experiments/01_all5_imuhoipp_vs_imuhoi3b/metrics.csv` are **obsolete old-full** rows and intentionally not used as the current ours reference. This is a version difference, not a mismatch in the requested frame caches. IMUHOI uses the **best** `imuhoi3b` rows of that CSV. All current NPZs\' sequence names, frame counts, CSR offsets and GT contacts are required to be byte-for-byte equal across the two methods. All sequences\' object/contact-HOI means are reconstructed; macro means and obj/HOI/root/MPJPE are compared to the corresponding authoritative references. **Historical MPJRE mismatch found and resolved:** the October IMUHOI reference JSONs use the old noncanonical axis-angle conversion, while the current drift JSONs use canonical float64 conversion. Current IMUHOI MPJRE is therefore checked against the current paper human table (`docs/latex.tex:804-809`, rounded to two decimals), not the obsolete October angular values. Exact old/current values are reported below. This affects angular metric bookkeeping only: object/HOI/root/MPJPE match the original reference exactly. Current ours MPJRE also matches its current reference. Any unresolved failing dataset is stopped and omitted, never silently replaced.'
SERIES = ('obj_err_cm', 'root_err_cm', 'hand_err_cm', 'hoi_rel_err_cm', 'gt_contact')


def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2]))


def finite_mean(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.mean(values[np.isfinite(values)])) if np.isfinite(values).any() else math.nan


def close(a, b, context, atol):
    a = math.nan if a is None else a
    b = math.nan if b is None else b
    if not np.allclose(a, b, atol=atol, rtol=0, equal_nan=True):
        raise ValueError(f'{context}: {a} != {b} (atol={atol})')


def load_npz(path, dataset):
    with np.load(path, allow_pickle=False) as source:
        return {key[len(dataset) + 1:]: source[key] for key in source.files if key.startswith(dataset + '/')}


def paper_table_row(latex, label, row_pattern, width):
    """Numbers of one method row of a five-dataset paper table (docs/latex.tex)."""
    import re
    marker = latex.index('\\label{' + label + '}')
    match = re.search(r'(?m)^' + row_pattern + r'\s*\n(.*?)\\\\', latex[marker:], re.S)
    if match is None:
        raise ValueError(f'{label}: missing paper row {row_pattern}')
    values = [float(x) for x in re.findall(r'(?<![A-Za-z])\d+\.\d+', match.group(1))]
    if len(values) != 5 * width:
        raise ValueError(f'{label}: cannot resolve paper row {row_pattern}')
    return values


def validate_explicit(a, b, ds, run_dirs, refs, args):
    """Reference check for explicitly given post-fix paper rows (--ours-reference/--imuhoi-reference).

    Both the current evaluation and its reference use the canonical float64
    axis-angle conversion, so every metric including MPJRE is compared directly.
    """
    report = []
    metric_names = ('obj_trans_err_fusion_refine', 'hoi_err_fusion', 'root_trans_err', 'mpjpe', 'mpjre_angle')
    order = ('omomo', 'imhd', 'behave', 'hodome', 'pahoi').index(ds)
    latex = (args.repo / 'docs/latex.tex').read_text() if args.check_paper_tables else None
    for method, data in (('ours_newfull', a), ('imuhoi3b', b)):
        payload = read_json(run_dirs[method] / 'eval.json')
        ref_payload = read_json(refs[method])
        if payload.get('hoi_metric_protocol') != 'contact_palm':
            raise ValueError(f'{method}: frame-array scoring requires contact_palm')
        current, reference = payload['results'][ds], ref_payload['results'][ds]
        for key in metric_names:
            close(current[key], reference[key], f'{method} vs reference {key}', args.metric_atol)
        for protocol in ('online_window', 'online_lookahead', 'human_pose_smoothing_half_width',
                         'online_obj_vel_init_diff_frames', 'seed', 'simulate_imu_noise', 'simulate_imu_noise_seed'):
            if payload.get(protocol) != ref_payload.get(protocol):
                raise ValueError(f'{method}: paper protocol differs for {protocol}')
        close(finite_mean(data['obj_err_seq_cm']), current['obj_trans_err_fusion_refine'], f'{method} NPZ obj macro', args.metric_atol)
        close(finite_mean(data['hoi_err_seq_cm']), current['hoi_err_fusion'], f'{method} NPZ HOI macro', args.metric_atol)
        for i, (lo, hi) in enumerate(zip(data['offsets'][:-1], data['offsets'][1:])):
            close(finite_mean(data['obj_err_cm'][lo:hi]), data['obj_err_seq_cm'][i], f'{method}/{data["seq_name"][i]} obj reconstruction', args.metric_atol)
            contact = data['gt_contact'][lo:hi]
            close(finite_mean(data['hoi_rel_err_cm'][lo:hi][contact]), data['hoi_err_seq_cm'][i], f'{method}/{data["seq_name"][i]} HOI reconstruction', args.metric_atol)
        report.append(f'{method}: obj {current["obj_trans_err_fusion_refine"]:.8f}, HOI {current["hoi_err_fusion"]:.8f} cm; frames `{run_dirs[method] / "frames.npz"}`; reference `{refs[method]}`')
        if latex is not None:
            pattern = r'(?:\\textbf\{)?IMUHOI\+\+\}?' if method == 'ours_newfull' else r'IMUHOI'
            obj_row = paper_table_row(latex, 'tab:sota_object_metrics', pattern, 3)
            human_row = paper_table_row(latex, 'tab:sota_human_metrics', pattern, 4)
            paper = {'obj_trans_err_fusion_refine': obj_row[3 * order], 'hoi_err_fusion': obj_row[3 * order + 1],
                     'mpjre_angle': human_row[4 * order], 'mpjpe': human_row[4 * order + 1], 'root_trans_err': human_row[4 * order + 2]}
            for key, value in paper.items():
                close(current[key], value, f'{method} vs docs/latex.tex {key} (2 decimals)', 0.0051)
            report.append(f'{method}: obj/HOI/MPJRE/MPJPE/root equal the current docs/latex.tex tables to two decimals ({paper["obj_trans_err_fusion_refine"]:.2f} / {paper["hoi_err_fusion"]:.2f} / {paper["mpjre_angle"]:.2f} / {paper["mpjpe"]:.2f} / {paper["root_trans_err"]:.2f}).')
    return report


def validate(a, b, ds, drift, source, paper_rows, args, run_dirs=None, refs=None):
    """Fail closed per dataset: no candidate generation after a failed check."""
    if run_dirs is None:
        run_dirs = {'ours_newfull': drift / ds / 'ours_newfull', 'imuhoi3b': drift / ds / 'imuhoi3b'}
    for method, data in (('ours_newfull', a), ('imuhoi3b', b)):
        names = data['seq_name'].tolist()
        if len(set(names)) != len(names):
            raise ValueError(f'{method}: duplicate sequence names')
        offsets = data['offsets']
        if offsets[0] != 0 or not np.array_equal(np.diff(offsets), data['num_frames']):
            raise ValueError(f'{method}: invalid CSR offsets')
        for key in SERIES:
            if len(data[key]) != offsets[-1]:
                raise ValueError(f'{method}/{key}: invalid series length')
        for key in ('obj_err_cm', 'root_err_cm', 'hand_err_cm', 'hoi_rel_err_cm'):
            if not np.isfinite(data[key]).all():
                raise ValueError(f'{method}/{key}: non-finite frame errors')
    # These files are currently identically ordered; fail rather than silently realign.
    for key in ('seq_name', 'num_frames', 'offsets', 'gt_contact'):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f'ours vs IMUHOI {key} differs')
    if refs is not None:
        return validate_explicit(a, b, ds, run_dirs, refs, args)
    best = [row for row in paper_rows if row['dataset'] == ds and row['method'] == 'imuhoi3b' and row['checkpoint'] == 'best']
    if len(best) != 1:
        raise ValueError('Missing/ambiguous IMUHOI best paper row')
    refs = {
        'ours_newfull': Path(source['original_files']['reference.json']),
        'imuhoi3b': args.repo / best[0]['eval_json'],
    }
    report = []
    metric_names = ('obj_trans_err_fusion_refine', 'hoi_err_fusion', 'root_trans_err', 'mpjpe')
    # The October IMUHOI JSON predates canonical float64 axis-angle conversion.
    # Its angular values are obsolete; audit current angular values against the
    # current paper's human table instead of treating them as interchangeable.
    import re
    latex = (args.repo / 'docs/latex.tex').read_text()
    marker = latex.index('\\label{tab:sota_human_metrics}')
    match = re.search(r'(?m)^IMUHOI\s*\n(.*?)\\\\', latex[marker:], re.S)
    if match is None:
        raise ValueError('Missing current paper IMUHOI human row')
    angular_fields = [float(x) for x in re.findall(r'(?<![A-Za-z])\d+\.\d+', match.group(1))]
    if len(angular_fields) != 20:
        raise ValueError('Cannot resolve current paper IMUHOI human-metric row')
    corrected_paper_angle = angular_fields[4 * ('omomo', 'imhd', 'behave', 'hodome', 'pahoi').index(ds)]
    for method, data in (('ours_newfull', a), ('imuhoi3b', b)):
        payload = read_json(drift / ds / method / 'eval.json')
        ref_payload = read_json(refs[method])
        if payload.get('hoi_metric_protocol') != 'contact_palm':
            raise ValueError(f'{method}: frame-array scoring requires contact_palm')
        current, reference = payload['results'][ds], ref_payload['results'][ds]
        for key in metric_names:
            close(current[key], reference[key], f'{method} vs paper {key}', args.metric_atol)
        if method == 'ours_newfull':
            close(current['mpjre_angle'], reference['mpjre_angle'], 'ours current-reference MPJRE', args.metric_atol)
        else:
            close(current['mpjre_angle'], corrected_paper_angle, 'IMUHOI corrected paper MPJRE (2 decimals)', 0.0051)
            report.append(f'Historical IMUHOI MPJRE JSON {reference["mpjre_angle"]:.8f} deg differs from current {current["mpjre_angle"]:.8f}; current paper docs/latex.tex:804-809 reports {corrected_paper_angle:.2f}. This is the documented axis-angle conversion correction, not a trajectory/HOI mismatch.')
        for protocol in ('online_window', 'online_lookahead', 'human_pose_smoothing_half_width',
                         'online_obj_vel_init_diff_frames', 'seed', 'simulate_imu_noise', 'simulate_imu_noise_seed'):
            if payload.get(protocol) != ref_payload.get(protocol):
                raise ValueError(f'{method}: paper protocol differs for {protocol}')
        close(finite_mean(data['obj_err_seq_cm']), current['obj_trans_err_fusion_refine'], f'{method} NPZ obj macro', args.metric_atol)
        close(finite_mean(data['hoi_err_seq_cm']), current['hoi_err_fusion'], f'{method} NPZ HOI macro', args.metric_atol)
        for i, (lo, hi) in enumerate(zip(data['offsets'][:-1], data['offsets'][1:])):
            close(finite_mean(data['obj_err_cm'][lo:hi]), data['obj_err_seq_cm'][i], f'{method}/{data["seq_name"][i]} obj reconstruction', args.metric_atol)
            contact = data['gt_contact'][lo:hi]
            close(finite_mean(data['hoi_rel_err_cm'][lo:hi][contact]), data['hoi_err_seq_cm'][i], f'{method}/{data["seq_name"][i]} HOI reconstruction', args.metric_atol)
        report.append(f'{method}: obj {current["obj_trans_err_fusion_refine"]:.8f}, HOI {current["hoi_err_fusion"]:.8f} cm; reference `{refs[method]}`')
    if len(a['seq_name']) != source['num_sequences'] or len(a['seq_name']) != int(best[0]['num_full_sequences']):
        raise ValueError('Sequence count differs from paper source')
    return report


def stats(data, lo, hi, frame_mask):
    """Contact-observation HOI, not unmasked non-contact-hand error."""
    contact = data['gt_contact'][lo:hi] & frame_mask[:, None]
    return {
        'hoi': finite_mean(data['hoi_rel_err_cm'][lo:hi][contact]),
        'obj': finite_mean(data['obj_err_cm'][lo:hi][frame_mask]),
        'root': finite_mean(data['root_err_cm'][lo:hi][frame_mask]),
        'hand': finite_mean(data['hand_err_cm'][lo:hi][contact]),
    }


def thresholds(data, mode, args):
    contact = data['gt_contact']
    mask = contact.all(1) if mode == 'bimanual' else np.logical_xor(contact[:, 0], contact[:, 1])
    if not mask.any():
        return None
    # Average the two contacting hands within bimanual frames before taking
    # the frame-balanced median. Single-hand fallback uses only the contact hand.
    per_frame_hoi = np.sum(data['hoi_rel_err_cm'] * contact, axis=1) / np.maximum(contact.sum(1), 1)
    med_hoi = float(np.median(per_frame_hoi[mask]))
    med_obj = float(np.median(data['obj_err_cm'][mask]))
    root_q = float(np.quantile(data['root_err_cm'][mask], args.root_quantile))
    return dict(hoi_median=med_hoi, obj_median=med_obj, root_quantile=root_q,
                hoi_limit=min(med_hoi, args.max_ours_hoi_cm),
                obj_limit=min(med_obj, args.max_ours_obj_cm),
                root_limit=min(root_q, args.max_ours_root_cm))


def window_candidates(a, b, metadata, mode, limits, args):
    if limits is None:
        return []
    candidates = []
    lengths = sorted(set(int(round(seconds * args.fps)) for seconds in args.window_seconds))
    min_run = math.ceil(args.min_run_seconds * args.fps)
    for i, name in enumerate(a['seq_name'].tolist()):
        lo, hi = map(int, a['offsets'][i:i + 2])
        contact = a['gt_contact'][lo:hi]
        mask = contact.all(1) if mode == 'bimanual' else np.logical_xor(contact[:, 0], contact[:, 1])
        segments = [(s, e) for s, e in runs(mask) if e - s >= min_run]
        if not segments:
            continue
        # Single-hand segments may switch hands; every frame must still have
        # exactly one GT contact. Per-frame HOI uses that frame's contacting hand.
        frame_hoi = []
        for data in (a, b):
            c = data['gt_contact'][lo:hi]
            frame_hoi.append(np.sum(data['hoi_rel_err_cm'][lo:hi] * c, axis=1) / np.maximum(c.sum(1), 1))
        values = np.stack((frame_hoi[0], frame_hoi[1], a['obj_err_cm'][lo:hi], b['obj_err_cm'][lo:hi], a['root_err_cm'][lo:hi]), axis=1)
        prefix = np.vstack((np.zeros((1, 5)), np.cumsum(values, axis=0, dtype=np.float64)))
        best = None
        for start, stop in segments:
            start = max(start, args.min_start_frame)
            for length in lengths:
                starts = np.arange(start, stop - length + 1, dtype=np.int64)
                if not len(starts):
                    continue
                means = (prefix[starts + length] - prefix[starts]) / length
                oh, ih, oo, io, root = means.T
                gh, go = ih - oh, io - oo
                ok = ((oh <= limits['hoi_limit']) & (oo <= limits['obj_limit']) &
                      (root <= limits['root_limit']) & (gh >= args.min_hoi_gap_cm) &
                      (go >= args.min_obj_gap_cm) & (ih >= args.min_ratio * oh) &
                      (io >= args.min_ratio * oo))
                if not ok.any():
                    continue
                # Harmonic mean rewards a large gap in BOTH metrics; root and
                # ours' absolute errors are hard gates, never traded for a gap.
                score = 2 * gh * go / np.maximum(gh + go, 1e-12)
                index = int(np.argmax(np.where(ok, score, -np.inf)))
                row = dict(score=float(score[index]), start=int(starts[index]), end_exclusive=int(starts[index] + length))
                if best is None or (row['score'], -row['start']) > (best['score'], -best['start']):
                    best = row
        if best is None:
            continue
        meta = metadata[name]
        row = dict(dataset=args.dataset, seq_name=name, seq_path=meta['seq_path'], obj_name=meta.get('obj_name', ''),
                   num_frames=hi - lo, num_bimanual_frames=int(contact.all(1).sum()),
                   num_single_hand_frames=int(np.logical_xor(contact[:, 0], contact[:, 1]).sum()),
                   num_scored_frames=int(mask.sum()), fallback=mode != 'bimanual', contact_mode=mode,
                   window_start=best['start'], window_end=best['end_exclusive'] - 1,
                   window_num_frames=best['end_exclusive'] - best['start'], raw_score_cm=best['score'])
        row['keyframes'] = ';'.join(str(int(x)) for x in np.linspace(row['window_start'], row['window_end'], args.keyframes).round().astype(int))
        for method, data in (('ours', a), ('imuhoi', b)):
            bi = contact.all(1)
            for subset, subset_mask in (('all_bimanual', bi), ('all_scored', mask)):
                result = stats(data, lo, hi, subset_mask)
                for metric in ('hoi', 'obj'):
                    row[f'{method}_{metric}_{subset}_cm'] = result[metric]
            result = stats(data, lo + row['window_start'], lo + best['end_exclusive'], np.ones(row['window_num_frames'], dtype=bool))
            for metric in ('hoi', 'obj', 'root', 'hand'):
                row[f'{method}_{metric}_window_cm'] = result[metric]
            row[f'{method}_obj_sequence_cm'] = float(data['obj_err_seq_cm'][i])
            row[f'{method}_hoi_sequence_cm'] = float(data['hoi_err_seq_cm'][i])
        for metric in ('hoi', 'obj'):
            row[f'{metric}_gap_window_cm'] = row[f'imuhoi_{metric}_window_cm'] - row[f'ours_{metric}_window_cm']
        candidates.append(row)
    return candidates


def diverse_select(rows, count, penalty, selected=None):
    selected = [] if selected is None else list(selected)
    used = {row['seq_name'] for row in selected}
    counts = Counter(row['obj_name'] for row in selected)
    remaining = [row for row in rows if row['seq_name'] not in used]
    while remaining and len(selected) < count:
        def score(row):
            return row['raw_score_cm'] / (1 + penalty * counts[row['obj_name']])
        remaining.sort(key=lambda row: (-score(row), row['seq_name']))
        row = remaining.pop(0)
        row['selection_score_cm'] = score(row)
        selected.append(row)
        counts[row['obj_name']] += 1
    return selected


def baseline_rows(repo, ds):
    base = repo / 'outputs/Comparisons' / ('omomo_cano_20261023' if ds == 'omomo' else 'all4_cano_20261023/' + ds)
    result = {}
    for method in METHODS:
        directory = base / method
        path = directory / f'eval_{ds}_test_online.json'
        if not path.exists():
            result[method] = (directory, {}, 'missing full evaluation')
            continue
        payload = read_json(path)
        records = payload['per_sequence']
        by_name = {row['seq_name']: row for row in records}
        if len(records) != len(by_name):
            raise ValueError(f'{path}: duplicate baseline names')
        subset_path = directory / 'eval_vis_subset.json'
        status = 'no subset provenance'
        if subset_path.exists():
            subset = read_json(subset_path)
            fields = ('checkpoint', 'checkpoint_epoch', 'protocol', 'globalpose_physics_applied')
            if all(payload.get(field) == subset.get(field) for field in fields):
                # Cached prediction exports are tied to this subset evaluation.
                for record in subset['per_sequence']:
                    full_record = by_name[record['seq_name']]
                    if record['num_frames'] != full_record['num_frames']:
                        raise ValueError(f'{subset_path}: subset/full length differs')
                    for metric in ('obj_err_cm', 'hoi_err_cm'):
                        close(record['metrics'][metric], full_record['metrics'][metric], f'{subset_path}/{record["seq_name"]}/{metric}', 0.001)
                status = 'subset/full checkpoint+epoch+protocol+physics match; obj/HOI within 0.001 cm'
            else:
                status = 'WARNING subset/full provenance differs'
        result[method] = directory, by_name, status
    return result


def add_baselines(rows, baselines):
    for row in rows:
        for method, (directory, lookup, status) in baselines.items():
            record = lookup.get(row['seq_name'])
            row[f'{method}_seq_name'] = row['seq_name'] if record else ''
            row[f'{method}_eval_json'] = str(directory / f'eval_{row["dataset"]}_test_online.json')
            row[f'{method}_num_frames'] = record['num_frames'] if record else ''
            # Baselines evaluate full source length; strict-lookahead RNN rows
            # publish only [0, source_length - 10), not a shifted/cropped prefix.
            # See eval_batch_online.py:411-420 and eval_IMUHOI.py:621-628.
            if record and record['num_frames'] != row['num_frames'] + 10:
                raise ValueError(f'{row["dataset"]}/{row["seq_name"]}/{method}: unexpected baseline length (expected published+10)')
            row[f'{method}_frame_mapping'] = 'same zero-based source frame; baseline includes 10 extra tail frames' if record else ''
            metrics = record['metrics'] if record else {}
            row[f'{method}_obj_sequence_cm'] = metrics.get('obj_err_cm', math.nan)
            row[f'{method}_hoi_sequence_cm'] = metrics.get('hoi_err_cm', math.nan)
            path = directory / 'predictions_vis' / (row['seq_name'].replace('/', '_').replace('\\', '_') + '.pt')
            row[f'{method}_prediction_exists'] = path.is_file()
            row[f'{method}_prediction_path'] = str(path) if path.is_file() else ''
            row[f'{method}_prediction_provenance'] = status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output-dir', type=Path, default=Path('experiments/11_qualitative_selection'))
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--min-run-seconds', type=float, default=2)
    parser.add_argument('--window-seconds', type=float, nargs='+', default=[2, 3, 4, 5])
    parser.add_argument('--min-start-frame', type=int, default=70, help='Avoid teacher-forced warmup (history 60 + lookahead 10)')
    parser.add_argument('--keyframes', type=int, choices=[3, 4, 5], default=5)
    parser.add_argument('--min-hoi-gap-cm', type=float, default=5)
    parser.add_argument('--min-obj-gap-cm', type=float, default=5)
    parser.add_argument('--min-ratio', type=float, default=1.5)
    parser.add_argument('--max-ours-hoi-cm', type=float, default=12)
    parser.add_argument('--max-ours-obj-cm', type=float, default=20)
    parser.add_argument('--max-ours-root-cm', type=float, default=15)
    parser.add_argument('--root-quantile', type=float, default=0.75)
    parser.add_argument('--diversity-penalty', type=float, default=0.5)
    parser.add_argument('--metric-atol', type=float, default=0.0001)
    parser.add_argument('--no-single-hand-fallback', action='store_true')
    # Optional source overrides (added 2026-11-29). The defaults reproduce the 2026-11-17 run.
    parser.add_argument('--frames-root', type=Path, default=None,
                        help='Root of the per-frame error runs (default: outputs/IMUHOI++/RNN_cano/drift_b1_20261110)')
    parser.add_argument('--ours-run', default=DEFAULT_RUNS['ours_newfull'],
                        help='Run directory of ours below --frames-root; {dataset} is substituted')
    parser.add_argument('--imuhoi-run', default=DEFAULT_RUNS['imuhoi3b'],
                        help='Run directory of IMUHOI below --frames-root; {dataset} is substituted')
    parser.add_argument('--ours-reference', default=None,
                        help='Reference eval JSON of ours ({dataset} substituted); requires --imuhoi-reference')
    parser.add_argument('--imuhoi-reference', default=None,
                        help='Reference eval JSON of IMUHOI ({dataset} substituted); requires --ours-reference')
    parser.add_argument('--check-paper-tables', action='store_true',
                        help='With explicit references: also require the rows to equal docs/latex.tex to two decimals')
    args = parser.parse_args()
    if (args.ours_reference is None) != (args.imuhoi_reference is None):
        parser.error('--ours-reference and --imuhoi-reference must be given together')
    if args.check_paper_tables and args.ours_reference is None:
        parser.error('--check-paper-tables requires explicit references')
    if args.fps != 30:
        parser.error('The stored evaluation is 30 fps; do not rescale frame indices')
    if not 0 <= args.root_quantile <= 1 or min(args.window_seconds) < args.min_run_seconds:
        parser.error('Invalid root quantile or windows shorter than the eligibility run')
    args.repo = args.repo.resolve()
    output = args.output_dir if args.output_dir.is_absolute() else args.repo / args.output_dir
    for filename in ('candidates.csv', 'README.md'):
        if (output / filename).exists():
            parser.error(f'Refusing to overwrite existing {output / filename}; choose a new output directory')
    def in_repo(path):
        path = Path(path)
        return path if path.is_absolute() else args.repo / path

    drift = in_repo(args.frames_root) if args.frames_root is not None else args.repo / 'outputs/IMUHOI++/RNN_cano/drift_b1_20261110'
    explicit = args.ours_reference is not None
    sources, paper_rows = {}, []
    if not explicit:
        sources = read_json(args.repo / 'outputs/IMUHOI++/RNN_cano/paper_newfull_20261113/inputs/full_sources.json')
        with (args.repo / 'experiments/01_all5_imuhoipp_vs_imuhoi3b/metrics.csv').open() as stream:
            paper_rows = list(csv.DictReader(stream))
    all_rows, sections, errors = [], [], []
    for ds in args.datasets:
        args.dataset = ds
        try:
            run_dirs = {'ours_newfull': drift / args.ours_run.format(dataset=ds),
                        'imuhoi3b': drift / args.imuhoi_run.format(dataset=ds)}
            refs = None
            if explicit:
                refs = {'ours_newfull': in_repo(args.ours_reference.format(dataset=ds)),
                        'imuhoi3b': in_repo(args.imuhoi_reference.format(dataset=ds))}
            a = load_npz(run_dirs['ours_newfull'] / 'frames.npz', ds)
            b = load_npz(run_dirs['imuhoi3b'] / 'frames.npz', ds)
            verification = validate(a, b, ds, drift, None if explicit else sources[ds], paper_rows, args, run_dirs, refs)
            records = read_json(run_dirs['ours_newfull'] / 'records.json')['datasets'][ds]
            metadata = {row['seq_name']: row for row in records}
            if set(metadata) != set(a['seq_name'].tolist()):
                raise ValueError('records.json sequence set differs')
            min_run = math.ceil(args.min_run_seconds * args.fps)
            eligible = 0
            for lo, hi in zip(a['offsets'][:-1], a['offsets'][1:]):
                eligible += any(e - s >= min_run for s, e in runs(a['gt_contact'][lo:hi].all(1)))
            limits = thresholds(a, 'bimanual', args)
            pool = window_candidates(a, b, metadata, 'bimanual', limits, args)
            selected = diverse_select(pool, args.top_k, args.diversity_penalty)
            fallback_limits = None
            fallback_pool = []
            if len(selected) < args.top_k and not args.no_single_hand_fallback:
                fallback_limits = thresholds(a, 'single_hand', args)
                fallback_pool = window_candidates(a, b, metadata, 'single_hand', fallback_limits, args)
                selected = diverse_select(fallback_pool, args.top_k, args.diversity_penalty, selected)
            baselines = baseline_rows(args.repo, ds)
            add_baselines(selected, baselines)
            for rank, row in enumerate(selected, 1):
                row['rank'] = rank
                row['ours_frames_npz'] = str(run_dirs['ours_newfull'] / 'frames.npz')
                row['imuhoi_frames_npz'] = str(run_dirs['imuhoi3b'] / 'frames.npz')
                if not Path(row['seq_path']).is_file():
                    raise ValueError(f'Missing render input {row["seq_path"]}')
            all_rows.extend(selected)
            text = [f'## {ds}', '', f'- Verified {len(a["seq_name"])} identical sequences, counts, offsets and GT contact labels.',
                    f'- Bimanual-eligible sequences (a contiguous >= {min_run}-frame GT run): **{eligible}**. Total bimanual frames: {int(a["gt_contact"].all(1).sum())}.',
                    f'- Strict bimanual candidate sequences after all quality/gap gates: **{len(pool)}**; selected {sum(not x["fallback"] for x in selected)} bimanual + {sum(x["fallback"] for x in selected)} single-hand fallback.',
                    '- Bimanual dataset thresholds (cm): `' + json.dumps(limits, sort_keys=True) + '`.',
                    '- All per-sequence frame reconstructions, NPZ macro means and reference metric/protocol checks passed (absolute tolerance ' + str(args.metric_atol) + ' cm).',
                    *['- ' + line for line in verification], '']
            if fallback_limits:
                text += ['- Not enough sequences pass the strict bimanual quality gates; using the explicitly flagged single-hand pool without relaxing absolute/gap gates.',
                         '- Single-hand thresholds (cm): `' + json.dumps(fallback_limits, sort_keys=True) + f'`; qualifying sequences: {len(fallback_pool)}.', '']
            if len(selected) < args.top_k:
                text += [f'**Only {len(selected)} / {args.top_k} candidates meet the declared constraints; no silent relaxation or duplication.**', '']
            text += ['|Rank|Sequence / object|Contact|Window (inclusive)|HOI ours / IMUHOI|Object ours / IMUHOI|Root ours|Saved baseline predictions|',
                     '|---:|---|---|---|---:|---:|---:|---|']
            for row in selected:
                available = ', '.join(m for m in METHODS if row[f'{m}_prediction_exists']) or 'none'
                text.append(f'|{row["rank"]}|`{row["seq_name"]}` / {row["obj_name"]}|{row["contact_mode"]}|{row["window_start"]}–{row["window_end"]}|{row["ours_hoi_window_cm"]:.2f} / {row["imuhoi_hoi_window_cm"]:.2f}|{row["ours_obj_window_cm"]:.2f} / {row["imuhoi_obj_window_cm"]:.2f}|{row["ours_root_window_cm"]:.2f}|{available}|')
            text += ['', 'Baseline full evaluations contain per-sequence errors for every selected sequence with identical identifiers. Baseline length is always the RNN published length + 10: strict lookahead discards the RNN final 10 frames, so the same zero-based source-frame indices align directly. Full-sequence baseline scores include that extra tail. Prediction files only exist for a pre-existing visual subset; they did not affect ranking.', '']
            for method, (_, lookup, provenance) in baselines.items():
                text.append(f'- {method}: {len(lookup)} per-sequence records; {sum(row[f"{method}_prediction_exists"] for row in selected)}/{len(selected)} selected prediction files; {provenance}.')
            sections.append('\n'.join(text))
            print(ds, 'eligible', eligible, 'strict_pool', len(pool), 'selected', len(selected))
            for row in selected:
                print(' ', row['rank'], row['seq_name'], row['window_start'], row['window_end'], 'HOI', round(row['ours_hoi_window_cm'], 2), round(row['imuhoi_hoi_window_cm'], 2), 'OBJ', round(row['ours_obj_window_cm'], 2), round(row['imuhoi_obj_window_cm'], 2), row['contact_mode'])
        except (ValueError, KeyError, OSError) as exc:
            error = f'{ds}: STOPPED (no candidates emitted): {exc}'
            errors.append(error)
            sections.append(f'## {ds}\n\n**{error}**\n')
            print(error)
    command_args = [str(args.repo / 'scripts/qual_select/select_candidates.py')]
    # Reproduction uses the explicitly recorded settings; output must be new.
    command_args += ['--repo', str(args.repo), '--output-dir', 'experiments/11_qualitative_selection_reproduction', '--datasets', *args.datasets]
    # Source overrides are recorded (and added to the reproduction command) only when used,
    # so a default run writes exactly the 2026-11-17 text.
    overrides = {'frames_root': None, 'ours_run': DEFAULT_RUNS['ours_newfull'], 'imuhoi_run': DEFAULT_RUNS['imuhoi3b'],
                 'ours_reference': None, 'imuhoi_reference': None, 'check_paper_tables': False}
    settings = {key: value for key, value in vars(args).items() if key not in ('repo', 'output_dir', 'dataset', 'datasets')
                and not (key in overrides and value == overrides[key])}
    for key in overrides:
        if key in settings:
            settings[key] = settings[key] if isinstance(settings[key], bool) else str(settings[key])
            command_args += ['--' + key.replace('_', '-')] + ([] if isinstance(settings[key], bool) else [settings[key]])
    audit = AUDIT_DEFAULT
    if explicit:
        audit = (f'Explicit post-fix sources (added 2026-11-29). Per-frame errors, `eval.json` and `records.json` of **ours** are read from `{drift}/{args.ours_run}` and of **IMUHOI** from `{drift}/{args.imuhoi_run}`; '
                 f'the references are `{args.ours_reference}` and `{args.imuhoi_reference}` (`{{dataset}}` substituted). Both runs and both references use the canonical float64 axis-angle conversion, '
                 'so obj/HOI/root/MPJPE/MPJRE are all compared directly with the reference (absolute tolerance above), together with the online protocol fields. '
                 + ('The same five metrics are also required to equal the IMUHOI++ and IMUHOI rows of `tab:sota_object_metrics` and `tab:sota_human_metrics` in the current `docs/latex.tex` to two decimals. ' if args.check_paper_tables else '')
                 + 'All NPZ sequence names, frame counts, CSR offsets and GT contacts are required to be equal across the two methods, and every per-sequence object/contact-HOI mean is reconstructed from the frame series. Any failing dataset is stopped and omitted, never silently replaced.')
    intro = f'''# Qualitative comparison candidate selection

CPU-only selection from existing paper-row errors. No rendering, inference, training, network or GPU use. All distances are **cm**. These are metric-screened candidates, not visually inspected final figure panels.

## Reproduce

```bash
/home/l/anaconda3/envs/SAGE/bin/python -I {shlex.join(command_args)}
```

The command above uses defaults. Exact settings for this run (pass changed values as CLI flags when reproducing a non-default run):

```json
{json.dumps(settings, indent=2, sort_keys=True)}
```

Only `candidates.csv` and this README are written. The script refuses to overwrite either existing file. Python/NumPy suffices; no project modules or torch are imported.

## Definitions verified in the evaluator

- `hoi_rel_err_cm[t,h] = 100 * norm((pred_object - pred_palm_h) - (GT_object - GT_palm_h))`. Palms are SMPL-24 anchors **22/23**, not wrists. `eval_IMUHOI.py:926-944,979-1009`; `utils/human_pose.py:163-174`.
- `hand_err_cm[t,h] = 100 * norm(pred_palm_h - GT_palm_h)`: **global palm position** error. This is not the hand-object error; common global translation can cancel in relative HOI. Both hand arrays are finite and stored on **every frame**, including non-contact frames. They are not zeroed or NaN-masked off contact (`eval_IMUHOI.py:995-1009`).
- Published contact-palm sequence HOI is the mean of `left_error[left_GT_contact]` concatenated with `right_error[right_GT_contact]`; a bimanual frame contributes **two** observations, single-hand contributes **one**, no-contact contributes **zero**. A sequence without either-hand contact is NaN, excluded from the macro mean. Dataset HOI is the equal-weight mean of finite sequence HOIs, not a pooled-frame mean (`utils/hoi_metrics.py:113-141,79-86`). It is NOT the separate egoimu/root-at-no-contact protocol.
- Sequence object error is the mean global object translation error over **all frames**. Dataset object error is the equal-weight mean of sequence means. NPZ sequence values and aggregate metrics were re-derived and checked.
- Window/all-bimanual HOI uses exactly those same contact observations on the chosen subset; object and root use frame means. `*_all_bimanual_cm` always refers to every both-contact frame of that sequence, even for fallback rows. `*_all_scored_cm` refers to all frames of that row's contact mode. Single-hand fallback HOI includes **only the contacting hand**, not the deliberately different two-hands-on-single-hand-frame ablation metric in `utils/hoi_metrics.py:89-109`.
- `root_err_cm` is `100 * norm(root_trans_pred - GT_trans)` (`eval_IMUHOI.py:665-674,995`), not MPJPE. The CSV also reports global palm error for the window as a useful independent body-alignment check.
- Frames are **zero-based indices into the full published sequence**, not seconds, CSR global offsets, or post-warmup-cropped indices. Window start and end are both **inclusive**. Five keyframes are uniformly spaced inside each window; they have not been visually inspected.

## Selection and ranking (predeclared, identical across datasets)

1. A meaningful bimanual sequence has at least one uninterrupted both-GT-contact run >= {args.min_run_seconds:g} s ({math.ceil(args.min_run_seconds * args.fps)} frames at 30 fps). No gap closing or contact-label smoothing. Eligibility counts include the complete sequence; scored windows start at frame >= {args.min_start_frame} to exclude warmup/history.
2. Exhaustively scan every start frame for lengths {args.window_seconds} seconds, entirely inside uninterrupted contact runs. First choose each sequence's highest scoring valid window. The global best window can be 2 s; longer windows are not artificially favored.
3. Good-in-absolute-terms gates: our window HOI <= dataset median of per-bimanual-frame mean hand HOI and <= {args.max_ours_hoi_cm:g}; object <= dataset bimanual-frame object median and <= {args.max_ours_obj_cm:g}; root <= dataset bimanual-frame {args.root_quantile:g} quantile and <= {args.max_ours_root_cm:g}. These dataset distributions pool frames, not equally weighted sequences (long sequences have more weight). Reported per-dataset thresholds expose that choice. Gates are on window **means**, not worst frames.
4. Both HOI and object gaps (IMUHOI minus ours) >= {args.min_hoi_gap_cm:g} / {args.min_obj_gap_cm:g} cm, respectively, and IMUHOI/ours >= {args.min_ratio:g} for both. Raw score is the harmonic mean of the two positive gaps. It cannot trade our poor absolute quality for an arbitrarily large opponent error.
5. Greedy diversity-aware ranking: adjusted score = raw score / (1 + {args.diversity_penalty:g} * number of previously selected sequences of the same object). Stable ties use sequence identifier. Objects come from `records.json.obj_name`; action diversity is not invented when unavailable. At most one row per sequence.
6. If fewer than {args.top_k} bimanual sequences pass **all** gates, retain them first, then fill from uninterrupted exactly-one-hand-contact runs using that dataset's single-hand medians/quantile with identical absolute/gap caps. Every such row is explicitly `fallback=True`. No duplicate sequence and no arbitrary threshold relaxation. A fallback run may change which hand contacts, but always has exactly one contacting hand.

## Paper-row and sequence alignment audit

{audit}

## Rendering identifiers and baseline availability

- `seq_path` is the canonical test `.pt` input recorded by the evaluator, checked to exist. `seq_name` is the input filename stem (`dataset/dataset_IMUHOI.py:419-425`). In OMOMO and PAHOI, numeric stems are opaque: use `obj_name` for object diversity; do not infer actions from numbers.
- The baseline full JSON contains `per_sequence` rows keyed by exactly the same stem; match by name, **not list order** (baseline list order differs). Every selected baseline row is verified to have exactly **10 extra tail frames** compared with the NPZ. This is explained by RNN strict lookahead: `eval_batch_online.py:411-420` returns `[0, source_length-10)`, and `eval_IMUHOI.py:621-628` compares with the same GT prefix. No start offset is introduced; use the exact CSV frame indices for all methods. Per-baseline sequence-level object and contact-palm HOI (`Comparisons/common/metrics.py:144-187`) are included in CSV; these are **full-source-sequence** numbers including the extra tail, not window estimates or precisely equal-length RNN sequence comparisons, and did not affect ranking.
- Existing baseline predictions are `predictions_vis/<stem>.pt` with slash/backslash sanitized to underscore (`Comparisons/eval_comparison.py:674-705`). Payload includes `seq_name`, `local_rot`, `root_trans`, `joints`, `obj_trans` and their targets. Availability columns check real files; missing paths are blank, not fabricated. Full evaluations cover all sequences, whereas prediction caches cover only 24 per dataset (15 on IMHD). Missing files would require a separate later prediction-export step; this selection task does not run one.
- Existing `eval_vis_subset.json` is checked against full-evaluation checkpoint path/epoch, protocol, GlobalPose physics flags, and every subset sequence's obj/HOI scores (0.001 cm tolerance). It is provenance evidence, not a cryptographic guarantee that a `.pt` was never overwritten. The selection script does not deserialize prediction tensors.

## Caveats

This is deliberate best-case qualitative screening, not an unbiased quantitative benchmark. Metrics do not certify a good camera angle, a visible manipulation action, object orientation correctness, mesh penetration, plausible finger placement or visually separated poses. Bimanual contact alone may include resting on objects. Inspect GT motion and all methods together before committing the panel. Root/palm constraints reduce but cannot eliminate body-alignment concerns. Large IMUHOI drift is real within these rows, but may need a shared wide camera or an inset to show both methods fairly. No candidate is prioritized just because baseline predictions are already saved.

'''
    output.mkdir(parents=True, exist_ok=True)
    if all_rows:
        preferred = ['dataset', 'rank', 'seq_name', 'seq_path', 'obj_name', 'num_frames', 'num_bimanual_frames', 'window_start', 'window_end', 'keyframes', 'fallback']
        fields = preferred + [key for key in all_rows[0] if key not in preferred]
    else:
        fields = ['dataset', 'rank', 'seq_name']
    with (output / 'candidates.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    with (output / 'README.md').open('x') as stream:
        stream.write(intro + '\n\n'.join(sections))
    print(f'Wrote {len(all_rows)} candidates to {output}; stopped datasets: {len(errors)}')
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
