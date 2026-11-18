#!/usr/bin/env python
"""Paper tables of the new full (seed 42, final checkpoints) as drop-in LaTeX table blocks.

Rows that this campaign did not rerun (DIP*/TIP*/TransPose*/GlobalPose*, IMUHOI, Our VC + IMUHOI OT) are
parsed from docs/latex.tex and kept verbatim; only our rows get new numbers and the bold marks are
recomputed with the manuscript's rule (best of the column, or of each X* / X* + Plug-in pair).

Sources (all checked for seed 42, test-noise seed 42, online 60/10, final VC/OT checkpoints):
  new full                <campaign>/assets/full/<ds>/reference.json (hash-locked copy of the local run)
  IMUHOI VC + our OT      <campaign>/train/imuhoivc_<ds>_s42 (local)
  X* + plug-in            <campaign>/server_results/train/plugin_<ds>_<m>_s42 (server, hashed mirror)
                          or <campaign>/train/plugin_<ds>_<m>_s42 (the two TIP rows moved to the local GPU)
  OT ablation (option A)  outputs/IMUHOI++/RNN_cano/ot_combo_20261110 local seed-42 final runs
Writes <campaign>/results/paper/{<label>.tex, summary.md, sources.json}; never edits the manuscript.

    python scripts/paper_newfull/make_paper_tables.py [--allow-missing]
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'outputs/IMUHOI++/RNN_cano'
C = RUNS / 'paper_newfull_20261113'
OUT = C / 'results/paper'
TEX = ROOT / 'docs/latex.tex'
ORDER = ('omomo', 'imhd', 'behave', 'hodome', 'pahoi')  # column order of every paper table
VARIANT = 'v2c_lg_static_biclose'
METHODS = {'DIP': 'dip18', 'TIP': 'tip', 'TransPose': 'transpose', 'GlobalPose': 'globalpose'}
OBJ, HOI, OJIT = 'obj_trans_err_fusion_refine', 'hoi_err_fusion', 'obj_jitter'
ANG, POS, ROOTE, JIT = 'mpjre_angle', 'mpjpe', 'root_trans_err', 'jitter'
BI_HOI = 'hoi_err_bimanual'  # HOI Err on frames with both hands in GT contact (utils.hoi_metrics)
SOURCES = {}


def check_protocol(records_path: Path, ds: str, vc_arch: str | None = 'v5'):
    protocol = json.loads(records_path.read_text())['protocol']
    expect = dict(seed=42, simulate_imu_noise=True, simulate_imu_noise_seed=42, online_window=60,
                  online_lookahead=10, object_trans_arch='v2')
    if vc_arch:
        expect['velocity_contact_arch'] = vc_arch
    for key, value in expect.items():
        if protocol.get(key) != value:
            raise ValueError(f'{records_path}: {key}={protocol.get(key)!r}, expected {value!r}')
    for key, name in (('velocity_contact_checkpoint', 'final_velocity_contact.pt'),
                      ('object_trans_checkpoint', 'final_object_trans.pt')):
        if Path(protocol[key]).name != name:
            raise ValueError(f'{records_path}: {key} is not a final checkpoint')


def load(tag: str, path: Path, ds: str, vc_arch: str | None = 'v5') -> dict | None:
    if not path.is_file():
        return None
    records = path.with_name(path.stem + '_records.json')
    check_protocol(records, ds, vc_arch)
    SOURCES[tag] = str(path.relative_to(ROOT))
    return json.loads(path.read_text())['results'][ds]


def full(ds):
    return load(f'full/{ds}', C / 'assets/full' / ds / 'reference.json', ds)


def imuhoivc(ds):
    return load(f'imuhoivc/{ds}', C / 'train' / f'imuhoivc_{ds}_s42' / VARIANT / f'eval_{ds}_final.json', ds, 'imuhoi')


def plugin(ds, method):
    name = f'plugin_{ds}_{method}_s42'
    for base in (C / 'server_results/train', C / 'train'):
        manifest = base / name / 'experiment_manifest.json'
        if manifest.is_file() and json.loads(manifest.read_text()).get('status') == 'complete':
            return load(f'plugin/{ds}/{method}', base / name / VARIANT / f'eval_{ds}_final.json', ds)
    return None


def ablation(row, ds):
    combo = RUNS / 'ot_combo_20261110'
    path = {'full': combo / 'local' / ds / f'{VARIANT}_s42' / VARIANT / f'eval_{ds}_final.json',
            'wo_fusion': combo / 'local_ref' / ds / f'eval_{ds}_final.json',
            'wo_state': combo / 'local' / ds / 'v2n_wo_state_s42/v2n_wo_state' / f'eval_{ds}_final.json'}[row]
    return load(f'ablation/{row}/{ds}', path, ds)


# ----------------------------------------------------------------------------------------------- LaTeX
def table_block(text: str, label: str) -> tuple[int, int]:
    at = text.index(rf'\label{{{label}}}')
    start = text.rindex(r'\begin{table*}', 0, at)
    end = text.index(r'\end{table*}', at) + len(r'\end{table*}')
    return start, end


def strip(cell: str) -> str:
    cell = cell.strip().rstrip('\\').strip()
    match = re.fullmatch(r'\\textbf\{(.*)\}', cell)
    return match.group(1) if match else cell


def parse_rows(block: str):
    """Body between the header's \\midrule and \\bottomrule -> list of rows / '\\midrule' separators."""
    head_end = block.index(r'\midrule') + len(r'\midrule')
    body_end = block.index(r'\bottomrule')
    items, name, cells = [], None, []
    for line in block[head_end:body_end].splitlines():
        s = line.strip()
        if not s:
            continue
        if s == r'\midrule':
            items.append(s)
            continue
        if s.startswith('&'):
            cells += [strip(c) for c in s[1:].split('&')]
            if s.endswith('\\\\'):
                items.append((name, cells))
                name, cells = None, []
        else:
            name = s
    return block[:head_end], items, block[body_end:]


def fmt(v):
    return '-' if v is None else f'{v:.2f}'


def render(head, items, tail, groups, bold):
    """groups: cells per dataset group (3 or 4). bold(i_row, j_col) -> bool."""
    lines = [head, '']
    rows = [it for it in items if it != r'\midrule']
    r = 0
    for it in items:
        if it == r'\midrule':
            lines.append(r'\midrule')
            continue
        name, cells = it
        lines.append(name)
        shown = [rf'\textbf{{{c}}}' if c not in ('-', '--') and bold(r, j) else c for j, c in enumerate(cells)]
        for g in range(0, len(shown), groups):
            lines.append('& ' + ' & '.join(shown[g:g + groups]) + (r' \\' if g + groups >= len(shown) else ''))
        lines.append('')
        r += 1
    return '\n'.join(lines).rstrip() + '\n\n' + tail.lstrip('\n')


def number(c):
    try:
        return float(c)
    except ValueError:
        return None


def column_min_bold(rows):
    def bold(i, j):
        values = [number(cells[j]) for _, cells in rows]
        valid = [v for v in values if v is not None]
        return values[i] is not None and valid and round(values[i], 2) == round(min(valid), 2)
    return bold


def replace_row(items, name_pattern, cells):
    hits = [k for k, it in enumerate(items) if it != r'\midrule' and re.search(name_pattern, it[0])]
    if len(hits) != 1:
        raise ValueError(f'row {name_pattern!r}: {len(hits)} matches')
    k = hits[0]
    if len(items[k][1]) != len(cells):
        raise ValueError(f'row {name_pattern!r}: {len(cells)} cells, table has {len(items[k][1])}')
    items[k] = (items[k][0], cells)


def object_table(text):
    s, e = table_block(text, 'tab:sota_object_metrics')
    head, items, tail = parse_rows(text[s:e])
    cells_full = [fmt(full(ds)[k]) for ds in ORDER for k in (OBJ, HOI, OJIT)]
    replace_row(items, r'IMUHOI\+\+', cells_full)
    vc = [imuhoivc(ds) for ds in ORDER]
    if all(vc):
        replace_row(items, r'^IMUHOI VC \+ Our OT', [fmt(v[k]) for v in vc for k in (OBJ, HOI, OJIT)])
    rows = [it for it in items if it != r'\midrule']
    return render(head, items, tail, 3, column_min_bold(rows)), all(vc)


def human_table(text):
    s, e = table_block(text, 'tab:sota_human_metrics')
    block = text[s:e]
    head, items, tail = parse_rows(block)
    replace_row(items, r'IMUHOI\+\+', [fmt(full(ds)[k]) for ds in ORDER for k in (ANG, POS, ROOTE, JIT)])
    rows = [it for it in items if it != r'\midrule']
    return render(head, items, tail, 4, column_min_bold(rows))


def plug_table(text):
    s, e = table_block(text, 'tab:plug_backbone')
    head, items, tail = parse_rows(text[s:e])
    complete = True
    for label, method in METHODS.items():
        values = [plugin(ds, method) for ds in ORDER]
        if not all(values):
            complete = False
            continue
        cells = []
        for v in values:
            cells += [fmt(v[OBJ]), fmt(v[HOI]), fmt(v[POS]), '-' if method == 'dip18' else fmt(v[ROOTE])]
        replace_row(items, rf'^{label}\* \+\s+Plug-in', cells)
    replace_row(items, r'IMUHOI\+\+', [fmt(full(ds)[k]) for ds in ORDER for k in (OBJ, HOI, POS, ROOTE)])
    rows = [it for it in items if it != r'\midrule']
    names = [n for n, _ in rows]

    def bold(i, j):  # better of each (X*, X* + Plug-in) pair; the reference row is never bold
        name = names[i]
        if 'Plug-in' in name:
            partner = names.index(name.split('+')[0].strip())
        elif name.rstrip('*').strip() in METHODS or name.endswith('*'):
            partner = next(k for k, n in enumerate(names) if 'Plug-in' in n and n.startswith(name.split()[0]))
        else:
            return False
        a, b = number(rows[i][1][j]), number(rows[partner][1][j])
        return a is not None and b is not None and round(a, 2) <= round(b, 2)
    return render(head, items, tail, 4, bold), complete


def cross_table(text):
    s, e = table_block(text, 'tab:cross_dataset')
    block = text[s:e]
    metrics = json.loads((C / 'results/cross/metrics.json').read_text())['rows']
    keys = (OBJ, HOI, POS, ANG, ROOTE, JIT, OJIT)
    label = dict(omomo='OMOMO', imhd='IMHD', behave='BEHAVE', hodome='HODome', pahoi='PAHOI')
    for ds in ORDER:
        new = label[ds] + ' & ' + ' & '.join(f'{metrics[ds][k]:.2f}' for k in keys) + r' \\'
        block, n = re.subn(rf'^{label[ds]} &[^\n]*\\\\$', lambda _m: new, block, flags=re.M)
        if n != 1:
            raise ValueError(f'cross table row {ds}: {n} matches')
    return block


def vc_table(text):
    s, e = table_block(text, 'tab:vc_ablation')
    new = (C / 'results/contact_panel/paper_table_panel.tex').read_text().strip()
    old_caption = re.search(r'\\caption\{.*?\}\n', text[s:e], flags=re.S).group(0)
    return re.sub(r'\\caption\{.*?\}\n', lambda _m: old_caption, new, count=1, flags=re.S)


def ablation_table(text):
    """Option A (user, 2026-11-13): two grouped ablations covering all OT contributions; seed-42 values.
    IMUHOI reference cells are the IMUHOI row of tab:sota_object_metrics (same numbers as the main table)."""
    s, e = table_block(text, 'tab:sota_object_metrics')
    _, items, _ = parse_rows(text[s:e])
    main = next(cells for it in items if it != r'\midrule' for name, cells in [it] if name.strip() == 'IMUHOI')
    imuhoi = []
    for i, ds in enumerate(ORDER):
        # Bi-HOI of the main-table IMUHOI run: its re-evaluation reproduced Obj / HOI exactly (hoiwin, 2026-11-14).
        rerun = C / 'hoiwin/imuhoi' / ds
        check = json.loads((rerun / 'result.json').read_text())
        if not check['reproduced'] or [fmt(check['obj']), fmt(check['hoi0'])] != main[3 * i:3 * i + 2]:
            raise ValueError(f'IMUHOI {ds}: re-evaluation does not match the main table')
        protocol = json.loads((rerun / 'records.json').read_text())['protocol']
        for key, value in dict(seed=42, simulate_imu_noise_seed=42, online_window=60, online_lookahead=10).items():
            if protocol.get(key) != value:
                raise ValueError(f'IMUHOI {ds}: {key}={protocol.get(key)!r}')
        # The IMUHOI baseline keeps its original checkpoint rule (best), as in the main table.
        SOURCES[f'imuhoi_bimanual/{ds}'] = str((rerun / 'eval.json').relative_to(ROOT))
        bi = json.loads((rerun / 'eval.json').read_text())['results'][ds][BI_HOI]
        imuhoi += [main[3 * i], main[3 * i + 1], fmt(bi), main[3 * i + 2]]
    cols = (OBJ, HOI, BI_HOI, OJIT)
    rows = [('IMUHOI', imuhoi),
            ('w/o adaptive expert fusion', [fmt(ablation('wo_fusion', ds)[k]) for ds in ORDER for k in cols]),
            ('w/o object-state modelling', [fmt(ablation('wo_state', ds)[k]) for ds in ORDER for k in cols]),
            (r'\textbf{IMUHOI++}', [fmt(ablation('full', ds)[k]) for ds in ORDER for k in cols])]
    s2, e2 = table_block(text, 'tab:ablation_heads')
    old = text[s2:e2]
    head = old[:old.index(r'\begin{tabular}')]
    head = re.sub(r'\\caption\{.*?\}\n', lambda _m: (
        r'\caption{Ablation of the OT module on five HOI datasets. Lower is better; best in \textbf{bold}. '
        r'w/o adaptive expert fusion: a shared predictor with fixed closed-form fusion weights replaces the '
        r'per-hand FK experts, the learned four-way gate guided by the closed-form physical prior, and the '
        r'fused-HOI loss. w/o object-state modelling: no closed-loop object-state feedback (forearm--object '
        r'rotation, FK $\alpha$--$\beta$ filter), no static candidate with its IMU stationarity gate, and no '
        r'bimanual closure. Bi-HOI: HOI Err on the frames in which both hands are in GT contact. IMUHOI as in '
        r'Table~\ref{tab:sota_object_metrics}.}' + '\n'), head, count=1, flags=re.S)
    per = len(cols)
    metric_header = '& Obj Err & HOI Err & Bi-HOI & Jitter'
    lines = [head.rstrip('\n'), rf'\begin{{tabular}}{{l*{{{5 * per}}}{{c}}}}', r'\toprule',
             ' '.join(rf'& \multicolumn{{{per}}}{{c}}{{{n}}}' for n in
                      ('OMOMO', '$IMHD^{2}$', 'BEHAVE', 'HODOME', 'PAHOI')) + r' \\']
    lines += [rf'\cmidrule(lr){{{2 + per * i}-{1 + per * (i + 1)}}}' for i in range(5)]
    lines += [r'\textbf{Methods}', *([metric_header] * 4), metric_header + r' \\', r'\midrule']
    bold = column_min_bold(rows)
    for i, (name, cells) in enumerate(rows):
        if i == 1:
            lines.append(r'\midrule')
        lines.append(name)
        shown = [rf'\textbf{{{c}}}' if bold(i, j) else c for j, c in enumerate(cells)]
        for g in range(0, 5 * per, per):
            lines.append('& ' + ' & '.join(shown[g:g + per]) + (r' \\' if g == 4 * per else ''))
    lines += [r'\bottomrule', r'\end{tabular}%', '}', r'\vspace{-0.6em}', r'\end{table*}']
    return '\n'.join(lines) + '\n', rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--allow-missing', action='store_true', help='write partial tables while runs are pending')
    args = ap.parse_args()
    text = TEX.read_text()
    OUT.mkdir(parents=True, exist_ok=True)
    obj, obj_complete = object_table(text)
    plug, plug_complete = plug_table(text)
    if not (obj_complete and plug_complete) and not args.allow_missing:
        raise SystemExit('runs pending: object table complete=%s, plug-in table complete=%s' % (obj_complete, plug_complete))
    abl, abl_rows = ablation_table(text)
    blocks = {'tab_sota_object_metrics': obj, 'tab_sota_human_metrics': human_table(text), 'tab_plug_backbone': plug,
              'tab_vc_ablation': vc_table(text), 'tab_cross_dataset': cross_table(text), 'tab_ablation_heads': abl}
    for name, block in blocks.items():
        (OUT / f'{name}.tex').write_text(block if block.endswith('\n') else block + '\n')
    (OUT / 'sources.json').write_text(json.dumps(SOURCES, indent=2) + '\n')
    print('wrote', ', '.join(f'{n}.tex' for n in blocks), '| object table complete:', obj_complete,
          '| plug-in table complete:', plug_complete)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
