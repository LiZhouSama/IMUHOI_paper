"""Current five-dataset matrix, with paired bootstrap and explicit pending rows."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ot_ablation.current_settings import OUT, DATASETS, TRAIN_ROWS, TABLE_ROWS, GTC_ROWS

ROWS = dict(TRAIN_ROWS)
METRICS = {
    'obj_trans_err_fusion_refine': ('物体', 'obj_trans_err_fusion_published_cm'),
    'hoi_err_fusion': ('HOI', 'hoi_err_fusion_cm'),
    'obj_trans_err_bimanual': ('双手物体', 'obj_trans_err_bimanual'),
    'hoi_err_bimanual': ('双手HOI', 'hoi_err_bimanual'),
    'obj_trans_err_single_hand': ('单手物体', 'obj_trans_err_single_hand'),
    'hoi_err_single_hand': ('单手HOI', 'hoi_err_single_hand'),
    'obj_jitter': ('物体抖动', 'obj_jitter'),
}
TABLE_METRICS = {k: v for k, v in METRICS.items() if 'single_hand' not in k}


def comparison_table_view(report, ds, out=OUT):
    return report['metrics'], list(TABLE_ROWS), {r: r for r in TABLE_ROWS}


def table_values(metrics, row, latex=False, displayed_rows=TABLE_ROWS):
    if row not in metrics:
        return ['--' if latex else '—'] * len(TABLE_METRICS)
    values = []
    for key in TABLE_METRICS:
        value = metrics[row][key]
        if not np.isfinite(value):
            values.append('--' if latex else '—')
            continue
        text = '%.2f' % value
        candidates = [metrics[r][key] for r in displayed_rows if r in metrics and np.isfinite(metrics[r][key])]
        if value == min(candidates):
            text = r'\textbf{' + text + '}' if latex else '**' + text + '**'
        values.append(text)
    return values


def summarize(ds, out=OUT, registry=None):
    registry = registry or json.loads((out / 'current_matrix_revision.json').read_text())
    specs = registry['datasets'][ds]['rows']
    reference = json.loads((out / 'preflight' / (ds + '_full_records.json')).read_text())['datasets'][ds]
    identities = sorted(r['seq_path'] for r in reference)
    data = {}
    for row, variant in ROWS.items():
        spec = specs[row]
        if spec['variant'] != variant:
            raise ValueError('Stale variant in current registry: ' + ds + '/' + row)
        if spec['status'] != 'complete':
            continue
        directory = Path(spec['output']) / variant
        aggregate = json.loads((directory / ('eval_%s_best.json' % ds)).read_text())['results'][ds]
        records = json.loads((directory / ('eval_%s_best_records.json' % ds)).read_text())['datasets'][ds]
        by_path = {r['seq_path']: r for r in records}
        if len(by_path) != len(records) or set(by_path) != set(identities):
            raise ValueError('Duplicate or unpaired sequences: ' + ds + '/' + row)
        data[row] = dict(aggregate=aggregate, records=by_path)
    rng = np.random.default_rng(42)
    bootstrap, samples_by_mask = {}, {}
    for metric, (_, record_key) in METRICS.items():
        valid = np.ones(len(identities), dtype=bool)
        for entry in data.values():
            valid &= np.isfinite([entry['records'][p][record_key] for p in identities])
        names = [p for p, ok in zip(identities, valid) if ok]
        n = len(names)
        if n and tuple(names) not in samples_by_mask:
            samples_by_mask[tuple(names)] = rng.integers(n, size=(1000, n))
        samples = samples_by_mask.get(tuple(names))
        bootstrap[metric] = {}
        for row in data:
            ref = 'imuhoi3b' if row.startswith('imuhoi3b') or row == 'our_vc_imuhoi3b_ot' else 'full'
            if ref not in data:
                continue
            delta = np.array([data[row]['records'][p][record_key] - data[ref]['records'][p][record_key] for p in names])
            ci = np.quantile(delta[samples].mean(1), [.025, .975]).tolist() if n else [None, None]
            bootstrap[metric][row] = dict(reference=ref, n=n, delta=float(delta.mean()) if n else None, ci95=ci)
    first_records = next(iter(data.values()))['records'].values() if data else []
    counts = {kind: dict(frames=sum(r['n_%s_frames' % kind] for r in first_records),
                        sequences=sum(r['n_%s_frames' % kind] > 0 for r in first_records)) if data else None
              for kind in ('bimanual', 'single_hand')}
    publication, original = {}, {}
    jobs = json.loads((out / 'preflight/published_jobs.json').read_text())
    for row in ('full', 'imuhoi3b'):
        if row not in data:
            continue
        published = json.loads((out / 'preflight' / (ds + '_' + row + '.json')).read_text())['results'][ds]
        publication[row] = {k: data[row]['aggregate'][k] - published[k] for k in METRICS if k in published}
        job = next(j for j in jobs if j['dataset'] == ds and j['model'] == row)
        archived = json.loads((ROOT / job['pipeline'] / ('eval_%s_best.json' % ds)).read_text())['results'][ds]
        original[row] = {k: data[row]['aggregate'][k] - archived[k] for k in METRICS if k in archived}
    report = dict(dataset=ds, revision=registry['revision'], sequences=len(identities), counts=counts,
                  metrics={r: d['aggregate'] for r, d in data.items()}, paired_bootstrap=bootstrap,
                  retrained_minus_published_reproduction=publication, retrained_minus_published=original,
                  bootstrap_seed=42, bootstrap_samples=1000, row_variants=ROWS,
                  row_status={r: s['status'] for r, s in specs.items()},
                  row_outputs={r: s.get('output') for r, s in specs.items()},
                  pending_rows=[r for r in ROWS if r not in data])
    directory = out / ds
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    lines = ['# ' + ds.upper() + ' OT 消融', '', '误差单位 cm；按序列等权平均。主表和 GTC 表分别按未舍入数值加粗最优值。待完成行不使用历史数值。', '']
    for name, rows in [('paper', TABLE_ROWS), ('gtc', GTC_ROWS)]:
        table = ['| 行 | ' + ' | '.join(v[0] for v in TABLE_METRICS.values()) + ' |', '|---|' + '---:|' * len(TABLE_METRICS)]
        latex = [r'\begin{tabular}{lrrrrr}', r'\toprule', r'Row & Obj. & HOI & Bi. obj. & Bi. HOI & Jitter \\', r'\midrule']
        for row in rows:
            label = row if row in data else row + '（' + specs[row]['status'] + '）'
            table.append('| ' + label + ' | ' + ' | '.join(table_values(report['metrics'], row, displayed_rows=rows)) + ' |')
            latex.append(row.replace('_', r'\_') + ' & ' + ' & '.join(table_values(report['metrics'], row, True, rows)) + r' \\')
        latex += [r'\bottomrule', r'\end{tabular}']
        (directory / (name + '_table.tex')).write_text('\n'.join(latex) + '\n')
        lines += ['## ' + ('主表' if name == 'paper' else 'GT 接触实验'), '', *table, '']
        if name == 'gtc':
            (directory / 'gtc_table.md').write_text('# ' + ds.upper() + ' GT 接触实验\n\n' + '\n'.join(table) + '\n')
    lines += ['## 相对参考行的配对 bootstrap 95% CI', '', '| 行 | 参考 | 指标 | Δ | 95% CI | 序列数 |', '|---|---|---|---:|---|---:|']
    for metric, rows in bootstrap.items():
        if metric not in TABLE_METRICS:
            continue
        for row, value in rows.items():
            if row == value['reference']:
                continue
            lines.append('| %s | %s | %s | %s | %s | %d |' % (row, value['reference'], METRICS[metric][0],
                         '%.3f' % value['delta'] if value['n'] else 'NaN',
                         '[%.3f, %.3f]' % tuple(value['ci95']) if value['n'] else 'NaN', value['n']))
    lines += ['', '接触帧覆盖：`' + json.dumps(counts, ensure_ascii=False) + '`。', '',
              '服务器重训减发表版：`' + json.dumps(original, ensure_ascii=False) + '`。', '',
              '服务器重训减发表检查点本机复现：`' + json.dumps(publication, ensure_ascii=False) + '`。', '',
              '单种子；best 和早停延续发表流程，按测试窗口损失选择。待参考行完成后再计算对应差值区间。']
    if ds == 'imhd':
        lines.append('IMHD 只有15条完整测试序列，置信区间可能较宽。')
    (directory / 'summary.md').write_text('\n'.join(lines) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS))
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    for dataset in args.datasets:
        summarize(dataset, args.out)
