#!/usr/bin/env python
"""Source-locked CPU analysis for the two adopted VC rows and contact-response data.

Reuses existing metric definitions. No old-full fallbacks, no extra ablation rows, and no old
response cache reuse. This prepares data/tables only; figure rendering is a separate step.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
C=ROOT/'outputs/IMUHOI++/RNN_cano/paper_newfull_20261113'
sys.path.insert(0,str(ROOT/'scripts/vc_probe'))
import contact_metric_panel as panel
import make_vc_ablation_paper_table as table
import plot_response_curves as response

DATASETS=('omomo','imhd','behave','hodome','pahoi')
RESPONSE_DATASETS=('omomo','behave','hodome')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_row(ds,row):
    base=C/'vc'/ds/row
    marker=base/'eval_dump.done'
    if not marker.is_file():
        return None
    proof=json.loads(marker.read_text())
    if proof.get('passed') is not True or proof.get('checkpoint')!='final':
        raise ValueError(f'{ds}/{row}: export is unverified or not final')
    if proof.get('seed',proof.get('training_seed'))!=42:
        raise ValueError(f'{ds}/{row}: wrong seed')
    record_path=base/'eval_dump_records.json'
    records=json.loads(record_path.read_text())
    expected={r['seq_name']:r for r in records['datasets'][ds]}
    files={p.stem:p for p in (base/'probs').glob('*.pt')}
    if set(files)!=set(expected):
        raise ValueError(f'{ds}/{row}: probability sequence set mismatch')
    protocol=records['protocol']
    for key,value in dict(seed=42,simulate_imu_noise_seed=42,online_window=60,online_lookahead=10,
                          velocity_contact_arch='v5' if row=='full' else 'imuhoi',object_trans_arch='v2').items():
        if protocol.get(key)!=value:
            raise ValueError(f'{ds}/{row}: wrong {key}')
    for key,filename in [('velocity_contact_checkpoint','final_velocity_contact.pt'),
                         ('object_trans_checkpoint','final_object_trans.pt')]:
        if Path(protocol[key]).name!=filename:
            raise ValueError(f'{ds}/{row}: non-final {key}')
    return dict(directory=str(base),num_sequences=len(expected),records_sha256=digest(record_path),
                eval_sha256=digest(base/'eval_dump.json'),proof_sha256=digest(marker),
                checkpoints={k:protocol[k] for k in ('human_pose_checkpoint','velocity_contact_checkpoint','object_trans_checkpoint')})


def source_fingerprint(sources):
    return hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n'); tmp.replace(path)


def wire_panel():
    panel.VARIANTS=(('full','New full'),('imuhoivc','IMUHOI VC + new OT'))
    for ds in DATASETS:
        panel.S.SETUPS[ds]={**panel.S.SETUPS[ds], 'abl':C/'vc'/ds,
                           'published':C/'vc'/ds/'full/eval_dump.json'}
    original_records=panel.S.records
    def read_records(path,files):
        path=Path(path)
        path.relative_to(C/'vc')
        if path.name!='records.json': raise ValueError(path)
        return original_records(path.with_name('eval_dump_records.json'),files)
    panel.S.records=read_records


def write_panel_table(results,out):
    blocks=[]
    for ds,md_name,tex_name in table.DATASETS:
        values=results[ds]['values']; deltas=results[ds]['deltas']
        blocks.append((md_name,tex_name,values,deltas,table.best_values(values,table.PANEL_METRICS,table.ROWS)))
    caption=r'Effect of the VC module. IMUHOI: our pipeline with the VC of IMUHOI. Best in \textbf{bold}.'
    lines=table.tex_by_metric(blocks,table.PANEL_METRICS,table.ROWS,caption)
    (out/'paper_table_panel.tex').write_text('\n'.join(lines)+'\n')
    header='| Metric | '+' | '.join(f'{name} — {label}' for _,name,_ in table.DATASETS
                                   for _,label,_ in table.ROWS)+' |'
    md=['# VC comparison with the new OT','',
        'Both rows: seed 42, joint final checkpoints; online 7/3. Event F1 uses all internal transitions, '
        'not just the event-alignment figure region. Confidence intervals cover test-sequence sampling only.','',
        header,'|'+'---|'*(1+len(blocks)*len(table.ROWS))]
    for metric in table.PANEL_METRICS:
        cells=[table.formatted(block,name,metric,False) for block in blocks for name,_,_ in table.ROWS]
        md.append('| '+metric[1]+' | '+' | '.join(cells)+' |')
    (out/'paper_table_panel.md').write_text('\n'.join(md)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    sources={ds:{row:check_row(ds,row) for row in ('full','imuhoivc')} for ds in DATASETS}
    ready=[ds for ds in DATASETS if all(sources[ds].values())]
    for ds in DATASETS:
        print(ds, {row:'ready' if value else 'pending' for row,value in sources[ds].items()},flush=True)
    if args.check_only: return 0
    wire_panel()
    out=C/'results/contact_panel'; out.mkdir(parents=True,exist_ok=True)
    results={}
    for ds in ready:
        fingerprint=source_fingerprint(sources[ds])
        cache=out/f'{ds}.json'
        prior=json.loads(cache.read_text()) if cache.is_file() else None
        if prior and prior.get('source_fingerprint')==fingerprint:
            result=prior['result']
        else:
            result=panel.evaluate(ds,W_seed=0)
            write_json(cache,dict(source_fingerprint=fingerprint,sources=sources[ds],result=result))
        results[ds]=result
    if len(results)==len(DATASETS):
        write_json(out/'metrics.json',results)
        panel.write_pairs(results,out/'pairs.md')
        write_panel_table(results,out)
        print('Complete five-dataset VC table written',flush=True)
    else:
        print('VC table pending:',','.join(ds for ds in DATASETS if ds not in results),flush=True)
    # New response data always comes from this campaign. Only the unchanged original baseline is reused.
    def run_dir(model,ds):
        if model=='imuhoi3b':
            return ROOT/'outputs/IMUHOI++/RNN_cano/vc_ablation_imuhoi3b_20261104'/ds/'probs'
        return C/'vc'/ds/('full' if model=='v5ar' else 'imuhoivc')/'probs'
    response.run_dir=run_dir
    response_out=C/'results/response'; response_out.mkdir(parents=True,exist_ok=True)
    for ds in RESPONSE_DATASETS:
        if ds not in ready: continue
        baseline=run_dir('imuhoi3b',ds).parent
        baseline_records=baseline/'records.json'
        if not baseline_records.is_file(): raise FileNotFoundError(baseline_records)
        protocol=json.loads(baseline_records.read_text())['protocol']
        provenance={**sources[ds], 'imuhoi3b':dict(directory=str(baseline),
                    checkpoint_rule='unchanged original baseline best',protocol=protocol,
                    records_sha256=digest(baseline_records))}
        fingerprint=source_fingerprint(provenance)
        audit=response_out/f'{ds}_source.json'; cache=response_out/f'{ds}.json'
        if audit.is_file() and cache.is_file() and json.loads(audit.read_text()).get('source_fingerprint')==fingerprint:
            continue
        result=response.compute(ds)
        result['checkpoint_provenance']={'v5ar':'seed 42 / final','imuhoivc':'seed 42 / final',
                                         'imuhoi3b':'original baseline best (unchanged)'}
        write_json(cache,result)
        write_json(audit,dict(source_fingerprint=fingerprint,sources=provenance))
        response.write_table(result,response_out/f'{ds}_slopes.md')
        print(f'{ds}: fresh response data and slopes written',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
