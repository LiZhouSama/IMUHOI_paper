#!/usr/bin/env python
"""Validate and summarize the four adopted OMOMO-to-target generalization evaluations.

Outputs a paper table fragment and an audit-friendly JSON/Markdown summary. Does not touch
manuscript text or recompute any predictions. Requires complete, hashed server mirrors.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
C=ROOT/'outputs/IMUHOI++/RNN_cano/paper_newfull_20261113'
ORDER=('omomo','imhd','behave','hodome','pahoi')
LABEL=dict(omomo='OMOMO',imhd='IMHD',behave='BEHAVE',hodome='HODome',pahoi='PAHOI')
METRICS=(('Obj Err','obj_trans_err_fusion_refine'),('HOI Err','hoi_err_fusion'),('MPJPE','mpjpe'),
         ('MPJRE','mpjre_angle'),('Root Err','root_trans_err'),('Jitter','jitter'),('Obj Jitter','obj_jitter'))


def main():
    source=json.loads((C/'inputs/full_sources.json').read_text())
    source_hashes=source['omomo']['sha256']
    expected_hashes={'hp':source_hashes['hp_stage.pt'],'vc':source_hashes['final_velocity_contact.pt'],
                     'ot':source_hashes['final_object_trans.pt']}
    rows={}
    provenance={}
    for ds in ORDER:
        if ds=='omomo':
            result_path=C/'assets/full/omomo/reference.json'
            record_path=C/'assets/full/omomo/reference_records.json'
            if hashlib.sha256(result_path.read_bytes()).hexdigest()!=source_hashes['reference.json']:
                raise RuntimeError('Source reference changed')
            proof={'source':'existing local seed-42 final in-domain evaluation'}
        else:
            result_path=C/'server_results/cross'/f'eval_{ds}.json'
            record_path=result_path.with_name(f'eval_{ds}_records.json')
            marker=result_path.with_suffix('.done')
            proof=json.loads(marker.read_text())
            if (proof.get('passed') is not True or proof.get('kind')!='cross'
                    or proof.get('dataset')!=ds or proof.get('checkpoint')!='final'
                    or proof.get('checkpoint_sha256')!=expected_hashes):
                raise RuntimeError(f'{ds}: cross-dataset source/checkpoint verification failed')
        records=json.loads(record_path.read_text())
        protocol=records['protocol']
        for key,value in dict(seed=42,simulate_imu_noise=True,simulate_imu_noise_seed=42,
                              online_window=60,online_lookahead=10,online_batch_size=48,
                              velocity_contact_arch='v5',object_trans_arch='v2').items():
            if protocol.get(key)!=value:
                raise RuntimeError(f'{ds}: wrong {key}')
        if len(records['datasets'][ds])!=source[ds]['num_sequences']:
            raise RuntimeError(f'{ds}: wrong sequence count')
        result=json.loads(result_path.read_text())['results'][ds]
        rows[ds]={key:result[key] for _,key in METRICS}
        provenance[ds]={'result':str(result_path),'records':str(record_path),'num_sequences':len(records['datasets'][ds]),
                        'verification':proof}
    out=C/'results/cross'
    out.mkdir(parents=True,exist_ok=True)
    summary={'training_dataset':'omomo','training_seed':42,'checkpoint':'final','variant':'v2c_lg_static_biclose',
             'source_training_machine':'local','rows':rows,'provenance':provenance}
    (out/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    md=['# OMOMO-trained new full','',
        'Seed 42, joint final VC/OT; frozen HP stage unchanged. Target datasets receive no fine-tuning. '
        'OMOMO is the existing local in-domain evaluation; target evaluations replay the same checkpoint hashes on the server.','',
        '| Dataset | '+ ' | '.join(label for label,_ in METRICS)+' | Sequences |',
        '|'+'---|'*(len(METRICS)+2)]
    tex=[r'\begin{table*}[t]',r'\centering',
         r'\caption{Cross-dataset generalization of our method: trained on OMOMO only and tested without fine-tuning. Lower is better.}',
         r'\label{tab:cross_dataset}',r'\setlength{\tabcolsep}{4pt}',r'\renewcommand{\arraystretch}{1.06}',r'\small',
         r'\begin{tabular}{l*{7}{c}}',r'\toprule',
         r'Dataset & Obj Err & HOI Err & MPJPE & MPJRE & Root Err & Jitter & Obj Jitter \\',
         r'& (cm) & (cm) & (cm) & (deg) & (cm) & (mm/f$^2$) & (mm/f$^2$) \\',r'\midrule']
    for ds in ORDER:
        cells=[f'{rows[ds][key]:.2f}' for _,key in METRICS]
        md.append(f'| {LABEL[ds]} | '+' | '.join(cells)+f" | {provenance[ds]['num_sequences']} |")
        tex.append(LABEL[ds]+' & '+' & '.join(cells)+r' \\')
    tex += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
    (out/'summary.md').write_text('\n'.join(md)+'\n')
    (out/'paper_table.tex').write_text('\n'.join(tex)+'\n')
    print('\n'.join(md))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
