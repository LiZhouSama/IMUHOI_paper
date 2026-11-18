#!/usr/bin/env python
"""Drop-in versions of tab:sota_object_metrics (+ an HOI@15 column per dataset) and tab:vc_ablation
(+ an HOI@15 row) built from docs/latex.tex and the verified re-evaluations in <campaign>/hoiwin.

Every table HOI cell must equal the re-evaluated HOI@0 (2 decimals) before a column is added; bold marks
follow the manuscript's rules (column minimum; better of the two VC columns). Never edits the manuscript.

    python scripts/paper_newfull/make_hoiwin_tables.py
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_paper_tables as P  # noqa: E402

H = P.C / 'hoiwin'
OUT = P.C / 'results/paper'
ROW_KEY = {'DIP*': 'dip', 'TIP*': 'tip', 'TransPose*': 'transpose', 'GlobalPose*': 'globalpose', 'IMUHOI': 'imuhoi',
           'IMUHOI VC + Our OT': 'imuhoivc', 'Our VC + IMUHOI OT': 'ourvc_imuhoiot', r'\textbf{IMUHOI++}': 'full'}
DEFINITION = (r'HOI@15: HOI Err over the GT hand-contact frames extended by 15 frames (0.5\,s) before every onset and '
              r'after every release, so that approach and release are included.')


def result(row, ds):
    r = json.loads((H / row / ds / 'result.json').read_text())
    if not r['reproduced']:
        raise RuntimeError(f'{row}/{ds} did not reproduce the table')
    return r


def object_table(text):
    s, e = P.table_block(text, 'tab:sota_object_metrics')
    head, items, tail = P.parse_rows(text[s:e])
    new_items = []
    for it in items:
        if it == r'\midrule':
            new_items.append(it)
            continue
        name, cells = it
        row = ROW_KEY[name.strip()]
        out = []
        for i, ds in enumerate(P.ORDER):
            obj, hoi, jit = cells[3 * i:3 * i + 3]
            r = result(row, ds)
            if f"{r['hoi0']:.2f}" != hoi or f"{r['obj']:.2f}" != obj:
                raise RuntimeError(f'{row}/{ds}: table {obj}/{hoi} vs re-evaluation {r["obj"]:.2f}/{r["hoi0"]:.2f}')
            out += [obj, hoi, f"{r['windows']['win15']:.2f}", jit]
        new_items.append((name, out))
    head = head.replace(r'\begin{tabular}{L*{15}{C}}', r'\begin{tabular}{L*{20}{C}}')
    head = head.replace(r'\multicolumn{3}{c}', r'\multicolumn{4}{c}')
    for i in range(5):
        head = head.replace(rf'\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}', rf'\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}')
    head = head.replace('& Obj Err & HOI Err & Jitter', '& Obj Err & HOI Err & HOI@15 & Jitter')
    head = re.sub(r'(\\caption\{.*?)\}\n', lambda m: m.group(1) + ' ' + DEFINITION + '}\n', head, count=1, flags=re.S)
    rows = [it for it in new_items if it != r'\midrule']
    return P.render(head, new_items, tail, 4, P.column_min_bold(rows))


def vc_table(text):
    s, e = P.table_block(text, 'tab:vc_ablation')
    block = text[s:e]
    lines = block.splitlines()
    at = next(i for i, line in enumerate(lines) if line.strip().startswith('HOI Err (cm)'))
    body = lines[at + 1:at + 6]
    cells = []
    for ds, line in zip(P.ORDER, body):
        theirs, ours = result('imuhoivc', ds), result('full', ds)
        shown = [P.strip(c) for c in line.lstrip('&').split('&')]
        if shown != [f"{theirs['hoi0']:.2f}", f"{ours['hoi0']:.2f}"]:
            raise RuntimeError(f'VC table {ds}: {shown} vs re-evaluation')
        a, b = theirs['windows']['win15'], ours['windows']['win15']
        fa, fb = f'{a:.2f}', f'{b:.2f}'
        cells.append((rf'\textbf{{{fa}}}' if round(a, 2) <= round(b, 2) else fa,
                      rf'\textbf{{{fb}}}' if round(b, 2) <= round(a, 2) else fb))
    new = ['', r'HOI@15 Err (cm) $\downarrow$'] + [f'& {a} & {b}' for a, b in cells]
    new[-1] += r' \\'
    lines[at + 6:at + 6] = new
    block = '\n'.join(lines)
    return re.sub(r'(\\caption\{.*?)\}\n', lambda m: m.group(1) + ' ' + DEFINITION + '}\n', block, count=1, flags=re.S)


def main():
    text = P.TEX.read_text()
    obj = object_table(text)
    vc = vc_table(text)
    (OUT / 'tab_sota_object_metrics_hoi15.tex').write_text(obj if obj.endswith('\n') else obj + '\n')
    (OUT / 'tab_vc_ablation_hoi15.tex').write_text(vc + '\n')
    print('wrote', OUT / 'tab_sota_object_metrics_hoi15.tex', OUT / 'tab_vc_ablation_hoi15.tex')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
