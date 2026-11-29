#!/usr/bin/env python
"""Contact panel (tab:vc_ablation) and response curves (fig:vc_response) from the HP-fix batch.

Same analysis as scripts/paper_newfull/analyze_contacts.py (2026-11-13), with every input re-evaluated after the
online HP v_init fix (2026-11-18):
  IMUHOI++ and IMUHOI VC + Our OT   runs/probs/<full|imuhoivc>/<ds>, exposed under <batch>/vc by make_views.py
  IMUHOI curves                     runs/probs/imuhoi/<ds>: the main-table IMUHOI command (original best
                                    checkpoint rule) with the probability dump
Outputs: <batch>/results/contact_panel/{paper_table_panel.tex,.md, metrics.json, pairs.md},
         <batch>/results/response/{<ds>.json, <ds>_slopes.md, <ds>_source.json}.

    python scripts/paper_hpfix/make_views.py
    python scripts/paper_hpfix/analyze_contacts_hpfix.py
    python scripts/vc_probe/plot_response_curves.py --grid omomo,behave,hodome --out <batch>/results/response
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/paper_newfull'))
import analyze_contacts as ac  # noqa: E402

BATCH = ROOT / 'outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118'
ac.C = BATCH


def main():
    sources = {ds: {row: ac.check_row(ds, row) for row in ('full', 'imuhoivc')} for ds in ac.DATASETS}
    ready = [ds for ds in ac.DATASETS if all(sources[ds].values())]
    for ds in ac.DATASETS:
        print(ds, {row: 'ready' if value else 'pending' for row, value in sources[ds].items()}, flush=True)
    ac.wire_panel()
    out = BATCH / 'results/contact_panel'
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for ds in ready:
        fingerprint = ac.source_fingerprint(sources[ds])
        cache = out / f'{ds}.json'
        prior = json.loads(cache.read_text()) if cache.is_file() else None
        if prior and prior.get('source_fingerprint') == fingerprint:
            result = prior['result']
        else:
            result = ac.panel.evaluate(ds, W_seed=0)
            ac.write_json(cache, dict(source_fingerprint=fingerprint, sources=sources[ds], result=result))
        results[ds] = result
    if len(results) == len(ac.DATASETS):
        ac.write_json(out / 'metrics.json', results)
        ac.panel.write_pairs(results, out / 'pairs.md')
        ac.write_panel_table(results, out)
        print('Complete five-dataset VC table written', flush=True)
    else:
        print('VC table pending:', ','.join(ds for ds in ac.DATASETS if ds not in results), flush=True)

    def run_dir(model, ds):
        if model == 'imuhoi3b':
            return BATCH / 'runs/probs/imuhoi' / ds / 'probs'
        return BATCH / 'vc' / ds / ('full' if model == 'v5ar' else 'imuhoivc') / 'probs'
    ac.response.run_dir = run_dir
    response_out = BATCH / 'results/response'
    response_out.mkdir(parents=True, exist_ok=True)
    for ds in ac.RESPONSE_DATASETS:
        baseline = run_dir('imuhoi3b', ds).parent
        if ds not in ready or not (baseline / 'job.done').is_file():
            print(f'{ds}: response curves pending', flush=True)
            continue
        protocol = json.loads((baseline / 'records.json').read_text())['protocol']
        provenance = {**sources[ds], 'imuhoi3b': dict(directory=str(baseline), checkpoint_rule='original baseline best',
                      protocol=protocol, records_sha256=ac.digest(baseline / 'records.json'))}
        fingerprint = ac.source_fingerprint(provenance)
        audit, cache = response_out / f'{ds}_source.json', response_out / f'{ds}.json'
        if audit.is_file() and cache.is_file() and json.loads(audit.read_text()).get('source_fingerprint') == fingerprint:
            continue
        result = ac.response.compute(ds)
        result['checkpoint_provenance'] = {'v5ar': 'seed 42 / final', 'imuhoivc': 'seed 42 / final',
                                           'imuhoi3b': 'original baseline best'}
        ac.write_json(cache, result)
        ac.write_json(audit, dict(source_fingerprint=fingerprint, sources=provenance))
        ac.response.write_table(result, response_out / f'{ds}_slopes.md')
        print(f'{ds}: response data and slopes written', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
