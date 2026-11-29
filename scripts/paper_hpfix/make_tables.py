#!/usr/bin/env python
"""Paper tables from the HP-fix batch (online HP v_init fix, 2026-11-18).

Every row whose numbers come from an online run of HumanPoseModule is replaced by its re-evaluation
(runs/<group>/<row>/<ds>/eval.json, verified by run_job.py).  External-baseline rows (X*) and the plug-in rows
(ExternalHumanPoseModule ignores v_init) are kept exactly as in the manuscript.  Bold marks follow the
2026-11-14 rules of scripts/paper_newfull/make_paper_tables.py (column minimum; plug-in table: better of each
X* / X* + Plug-in pair).  Before a row is replaced, its current cells must equal the original evaluation that
the batch re-ran, so a row is never mapped to the wrong source.

    python scripts/paper_hpfix/make_tables.py [--allow-missing]
Writes <batch>/results/paper/{<label>.tex, changes.md, sources.json}; never edits the manuscript.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/paper_newfull'))
import make_paper_tables as M  # noqa: E402

BATCH = ROOT / 'outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118'
OUT = BATCH / 'results/paper'
ORDER = M.ORDER
OBJ, HOI, OJIT, ANG, POS, ROOTE, JIT, BI_HOI = M.OBJ, M.HOI, M.OJIT, M.ANG, M.POS, M.ROOTE, M.JIT, M.BI_HOI
SOURCES, CHANGES, MISSING = {}, [], []
LABEL = dict(omomo='OMOMO', imhd='IMHD', behave='BEHAVE', hodome='HODome', pahoi='PAHOI')


class Missing(Exception):
    pass


def run(job: str, ds: str) -> dict:
    """New results of a verified batch job, e.g. run('main/full', 'omomo') or run('cross', 'imhd')."""
    base = BATCH / 'runs' / job / ds
    if not (base / 'job.done').is_file():
        MISSING.append(f'{job}/{ds}')
        raise Missing(f'{job}/{ds}')
    SOURCES[f'{job}/{ds}'] = str((base / 'eval.json').relative_to(ROOT))
    return json.loads((base / 'eval.json').read_text())['results'][ds]


def original(job: str, ds: str) -> dict:
    spec = json.loads((BATCH / 'specs' / (f'{job}/{ds}'.replace('/', '__') + '.json')).read_text())
    return json.loads(Path(spec['original']['eval']).read_text())['results'][ds]


def replace(items, table, pattern, job, keys, datasets=ORDER):
    """Replace one row's cells by the new values of `job`; check the current cells against the original run."""
    hits = [k for k, it in enumerate(items) if it != r'\midrule' and re.search(pattern, it[0])]
    if len(hits) != 1:
        raise ValueError(f'{table}: row {pattern!r} has {len(hits)} matches')
    name, cells = items[hits[0]]
    new_cells = []
    for i, ds in enumerate(datasets):
        try:
            new = run(job, ds)
        except Missing:
            new_cells += cells[len(keys) * i:len(keys) * (i + 1)]
            continue
        old = original(job, ds)
        for j, key in enumerate(keys):
            current = cells[len(keys) * i + j]
            # the manuscript holds the original run (before sync_latex.py) or already the new value (after it)
            if M.strip(current) not in (M.fmt(old[key]), M.fmt(new[key])):
                raise ValueError(f'{table}/{name.strip()}/{ds}/{key}: manuscript {current} != original run '
                                 f'{M.fmt(old[key])} ({job})')
            new_cells.append(M.fmt(new[key]))
            CHANGES.append((table, M.strip(name), ds, key, M.fmt(old[key]), M.fmt(new[key])))
    items[hits[0]] = (name, new_cells)


def grouped_table(text, label, groups, rows):
    s, e = M.table_block(text, label)
    head, items, tail = M.parse_rows(text[s:e])
    for pattern, job, keys in rows:
        replace(items, label, pattern, job, keys)
    return M.render(head, items, tail, groups, M.column_min_bold([it for it in items if it != r'\midrule']))


def plug_table(text):
    s, e = M.table_block(text, 'tab:plug_backbone')
    head, items, tail = M.parse_rows(text[s:e])
    replace(items, 'tab:plug_backbone', r'IMUHOI\+\+', 'main/full', (OBJ, HOI, POS, ROOTE))
    rows = [it for it in items if it != r'\midrule']
    names = [n for n, _ in rows]

    def bold(i, j):  # better of each (X*, X* + Plug-in) pair; the reference row is never bold
        name = names[i]
        if 'Plug-in' in name:
            partner = names.index(name.split('+')[0].strip())
        elif name.rstrip('*').strip() in M.METHODS or name.endswith('*'):
            partner = next(k for k, n in enumerate(names) if 'Plug-in' in n and n.startswith(name.split()[0]))
        else:
            return False
        a, b = M.number(rows[i][1][j]), M.number(rows[partner][1][j])
        return a is not None and b is not None and round(a, 2) <= round(b, 2)
    return M.render(head, items, tail, 4, bold)


def cross_table(text):
    s, e = M.table_block(text, 'tab:cross_dataset')
    block = text[s:e]
    keys = (OBJ, HOI, POS, ANG, ROOTE, JIT, OJIT)
    for ds in ORDER:
        job = 'main/full' if ds == 'omomo' else 'cross'  # the OMOMO row is the in-domain main-table run
        try:
            new = run(job, ds)
        except Missing:
            continue
        old = original(job, ds)
        line =re.search(rf'^{LABEL[ds]} &[^\n]*\\\\$', block, flags=re.M)
        current = [M.strip(c) for c in line.group(0).split('&')[1:]]
        for key, cell in zip(keys, current):
            if cell not in (M.fmt(old[key]), M.fmt(new[key])):  # original run, or already synced
                raise ValueError(f'tab:cross_dataset/{ds}/{key}: manuscript {cell} != original run {M.fmt(old[key])}')
            CHANGES.append(('tab:cross_dataset', LABEL[ds], ds, key, M.fmt(old[key]), M.fmt(new[key])))
        new_line = LABEL[ds] + ' & ' + ' & '.join(M.fmt(new[k]) for k in keys) + r' \\'
        block = block[:line.start()] + new_line + block[line.end():]
    return block


def vc_table(text):
    s, e = M.table_block(text, 'tab:vc_ablation')
    path = BATCH / 'results/contact_panel/paper_table_panel.tex'
    if not path.is_file():
        MISSING.append('contact_panel')
        return text[s:e]
    SOURCES['contact_panel'] = str(path.relative_to(ROOT))
    old_caption = re.search(r'\\caption\{.*?\}\n', text[s:e], flags=re.S).group(0)
    return re.sub(r'\\caption\{.*?\}\n', lambda _m: old_caption, path.read_text().strip(), count=1, flags=re.S)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--allow-missing', action='store_true', help='write partial tables while runs are pending')
    args = ap.parse_args()
    text = M.TEX.read_text()
    blocks = {
        'tab_sota_object_metrics': grouped_table(text, 'tab:sota_object_metrics', 3, [
            (r'^\s*IMUHOI\s*$', 'main/imuhoi', (OBJ, HOI, OJIT)),
            (r'^\s*IMUHOI VC \+ Our OT', 'main/imuhoivc', (OBJ, HOI, OJIT)),
            (r'^\s*Our VC \+ IMUHOI OT', 'main/ourvc_imuhoiot', (OBJ, HOI, OJIT)),
            (r'IMUHOI\+\+', 'main/full', (OBJ, HOI, OJIT))]),
        'tab_sota_human_metrics': grouped_table(text, 'tab:sota_human_metrics', 4, [
            (r'^\s*IMUHOI\s*$', 'main/imuhoi', (ANG, POS, ROOTE, JIT)),
            (r'IMUHOI\+\+', 'main/full', (ANG, POS, ROOTE, JIT))]),
        'tab_plug_backbone': plug_table(text),
        'tab_vc_ablation': vc_table(text),
        'tab_cross_dataset': cross_table(text),
        'tab_ablation_heads': grouped_table(text, 'tab:ablation_heads', 4, [
            (r'^\s*IMUHOI\s*$', 'main/imuhoi', (OBJ, HOI, BI_HOI, OJIT)),
            (r'^\s*w/o adaptive expert fusion', 'abl/wo_fusion', (OBJ, HOI, BI_HOI, OJIT)),
            (r'^\s*w/o object-state modelling', 'abl/wo_state', (OBJ, HOI, BI_HOI, OJIT)),
            (r'IMUHOI\+\+', 'main/full', (OBJ, HOI, BI_HOI, OJIT))]),
    }
    if MISSING and not args.allow_missing:
        raise SystemExit('pending: ' + ', '.join(sorted(set(MISSING))))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, block in blocks.items():
        (OUT / f'{name}.tex').write_text(block if block.endswith('\n') else block + '\n')
    (OUT / 'sources.json').write_text(json.dumps(SOURCES, indent=2) + '\n')
    md = ['# Paper table cells changed by the HP v_init fix', '', '| Table | Row | Dataset | Metric | Before | After |',
          '|---|---|---|---|---|---|']
    md += [f'| {t} | {r} | {d} | {k} | {a} | {b} |' for t, r, d, k, a, b in CHANGES]
    (OUT / 'changes.md').write_text('\n'.join(md) + '\n')
    print(f"wrote {len(blocks)} tables, {len(CHANGES)} cells checked against their original runs"
          + (f"; pending: {', '.join(sorted(set(MISSING)))}" if MISSING else ''))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
