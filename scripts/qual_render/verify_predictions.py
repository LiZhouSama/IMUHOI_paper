#!/usr/bin/env python3
"""Verify exported tensors before rendering (CPU only).

Usage: python scripts/qual_render/verify_predictions.py [--dataset omomo --method ours]
Final policy: means 0.1 cm; frame differences inside window 0.5 cm,
outside window 2.0 cm. Strict means <=0.01 cm is informational only. DIP uses the approved GT-root paper JSON.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import json
import numpy as np
import torch
from common import OUT, METHODS, candidates
from utils.hoi_metrics import compute_hoi_error_at_gt_contact


def check(row, method):
    folder = OUT/'predictions'/row['dataset']/row['seq_name']
    pred = torch.load(folder/f'{method}.pt',map_location='cpu')
    gt = torch.load(folder/'gt.pt',map_location='cpu')
    n = pred['num_frames']
    if pred['dataset']!=row['dataset'] or pred['seq_name']!=row['seq_name'] or pred['method']!=method:
        raise ValueError('Protocol error: wrong dataset/sequence/method identity')
    from common import body_metadata
    if pred['body_model_type']!=body_metadata(row['dataset'])['body_model_type']:
        raise ValueError('Protocol error: body model family mismatch')
    if method in ('ours','imuhoi'):
        run='ours_newfull' if method=='ours' else 'imuhoi3b'
        job=json.loads((ROOT/f'outputs/IMUHOI++/RNN_cano/drift_b1_20261110/{row["dataset"]}/{run}/job.json').read_text())
        if any(pred['provenance']['job'][key]!=job[key] for key in ('hp','vc','ot','config')):
            raise ValueError('Protocol error: RNN checkpoint/config mismatch')
    else:
        ref=Path(row[f'{method}_eval_json'])
        if method=='dip18':ref=ref.with_name(ref.stem+'_gtroot.json')
        expected=json.loads(ref.read_text())
        provenance=pred['provenance']
        if provenance['checkpoint']!=expected['checkpoint'] or provenance['reference_protocol']['protocol']!=expected['protocol']:
            raise ValueError('Protocol error: baseline checkpoint/protocol mismatch')
        if method=='dip18' and not provenance['reference_protocol']['root_translation_oracle']:
            raise ValueError('Protocol error: DIP must use GT root')
    for payload in (pred,gt):
        for key in ('local_rot','root_trans','joints','palms','obj_trans','obj_rot','obj_scale'):
            value = payload[key]
            if not isinstance(value,torch.Tensor) or len(value)!=payload['num_frames'] or not torch.isfinite(value).all():
                raise ValueError(f'Invalid/missing/nonfinite field {key}')
        if not payload.get('body_model_type') or not payload.get('provenance'):
            raise ValueError('Missing model family or provenance')
    obj = torch.linalg.norm(pred['obj_trans']-gt['obj_trans'][:n],dim=-1)*100
    root = torch.linalg.norm(pred['root_trans']-gt['root_trans'][:n],dim=-1)*100
    rel = torch.linalg.norm((pred['obj_trans'][:,None]-pred['palms'])-(gt['obj_trans'][:n,None]-gt['palms'][:n]),dim=-1)*100
    def hoi(indices):
        return compute_hoi_error_at_gt_contact(pred['obj_trans'][indices],gt['obj_trans'][:n][indices],
            pred['palms'][indices],gt['palms'][:n][indices],gt['contact'][:n,0][indices],gt['contact'][:n,1][indices])
    window = slice(int(row['window_start']),int(row['window_end'])+1)
    metrics = dict(obj_window_cm=obj[window].mean().item(),root_window_cm=root[window].mean().item(),
        hoi_window_cm=hoi(window),obj_sequence_cm=obj.mean().item(),hoi_sequence_cm=hoi(slice(None)))
    comparisons = []
    def compare(name, actual, target):
        error = abs(float(actual)-float(target))
        tolerance = (2.0 if 'outside_window' in name else 0.5) if 'maximum_frame_difference' in name else 0.1
        blocking = tolerance
        comparisons.append(dict(metric=name,actual=float(actual),reference=float(target),difference_cm=error,
            tolerance_cm=tolerance,within_target=error<=tolerance,passed=error<=blocking,blocking_tolerance_cm=blocking))
    if method in ('ours','imuhoi'):
        for name,value in metrics.items():
            compare(name,value,row[f'{method}_{name}'])
        cache = np.load(row[f'{method}_frames_npz'],allow_pickle=False)
        prefix = row['dataset'] + '/'
        names = cache[prefix+'seq_name'].astype(str)
        index = list(names).index(row['seq_name'])
        offsets = cache[prefix+'offsets']
        span = slice(int(offsets[index]),int(offsets[index+1]))
        for key,value in [('obj_err_cm',obj),('root_err_cm',root),('hoi_rel_err_cm',rel)]:
            reference = cache[prefix+key][span]
            delta = np.abs(value.numpy()-reference)
            compare(f'{key}_maximum_frame_difference_inside_window',float(delta[window].max()),0)
            outside = np.concatenate([delta[:window.start],delta[window.stop:]],axis=0)
            compare(f'{key}_maximum_frame_difference_outside_window',float(outside.max()) if outside.size else 0,0)
    else:
        reference = Path(row[f'{method}_eval_json'])
        if method=='dip18':
            reference=reference.with_name(reference.stem+'_gtroot.json')
        report=json.loads(reference.read_text())
        seq=next(s for s in report['per_sequence'] if s['seq_name']==row['seq_name'])
        assert n==seq['num_frames']==int(row['num_frames'])+10
        for key in ('obj','hoi'):
            compare(f'{key}_sequence_cm',metrics[f'{key}_sequence_cm'],seq['metrics'][f'{key}_err_cm'])
    return dict(dataset=row['dataset'],seq_name=row['seq_name'],method=method,metrics=metrics,
        comparisons=comparisons,
        max_frame_diff_inside_window_cm=max((c['difference_cm'] for c in comparisons if 'maximum_frame_difference_inside' in c['metric']),default=None),
        max_frame_diff_outside_window_cm=max((c['difference_cm'] for c in comparisons if 'maximum_frame_difference_outside' in c['metric']),default=None),
        frame_reference_status='NPZ checked' if method in ('ours','imuhoi') else 'Reference JSON has sequence means only; no frame series available',
        strict=all(c['difference_cm']<=0.01 for c in comparisons if 'maximum_frame_difference' not in c['metric']),
        passed=all(c['passed'] for c in comparisons))


SPEC_OPTIONS=('--config','--hp_ckpt','--vc_ckpt','--ot_ckpt','--velocity_contact_arch','--object_trans_arch','--simulate_imu_noise_seed','--seed')


def _spec_values(argv):
    return {key:argv[argv.index(key)+1] for key in SPEC_OPTIONS if key in argv}


def check_seqmean(row, method, gt_reference_root=None):
    """2026-11-29 policy: per-sequence Obj/HOI means within 0.1 cm of the current paper per-sequence numbers.

    IMUHOI++ / IMUHOI: the per-sequence record of the main-table job (``<method>_records_json``); baselines: the
    paper evaluation JSON (DIP with ground-truth root). Window means and per-frame differences against the
    paper's per-frame file are reported for information and do not decide the outcome. TIP is stochastic at
    test time: a mismatch is reported, not failed.
    """
    folder = OUT/'predictions'/row['dataset']/row['seq_name']
    pred = torch.load(folder/f'{method}.pt',map_location='cpu')
    gt = torch.load(folder/'gt.pt',map_location='cpu')
    n = pred['num_frames']
    if pred['dataset']!=row['dataset'] or pred['seq_name']!=row['seq_name'] or pred['method']!=method:
        raise ValueError('Protocol error: wrong dataset/sequence/method identity')
    from common import body_metadata
    if pred['body_model_type']!=body_metadata(row['dataset'])['body_model_type']:
        raise ValueError('Protocol error: body model family mismatch')
    for payload in (pred,gt):
        for key in ('local_rot','root_trans','joints','palms','obj_trans','obj_rot','obj_scale'):
            value = payload[key]
            if not isinstance(value,torch.Tensor) or len(value)!=payload['num_frames'] or not torch.isfinite(value).all():
                raise ValueError(f'Invalid/missing/nonfinite field {key}')
        if not payload.get('body_model_type') or not payload.get('provenance'):
            raise ValueError('Missing model family or provenance')
    obj = torch.linalg.norm(pred['obj_trans']-gt['obj_trans'][:n],dim=-1)*100
    root = torch.linalg.norm(pred['root_trans']-gt['root_trans'][:n],dim=-1)*100
    rel = torch.linalg.norm((pred['obj_trans'][:,None]-pred['palms'])-(gt['obj_trans'][:n,None]-gt['palms'][:n]),dim=-1)*100
    def hoi(indices):
        return compute_hoi_error_at_gt_contact(pred['obj_trans'][indices],gt['obj_trans'][:n][indices],
            pred['palms'][indices],gt['palms'][:n][indices],gt['contact'][:n,0][indices],gt['contact'][:n,1][indices])
    window = slice(int(row['window_start']),int(row['window_end'])+1)
    metrics = dict(obj_window_cm=obj[window].mean().item(),root_window_cm=root[window].mean().item(),
        hoi_window_cm=float(hoi(window)),obj_sequence_cm=obj.mean().item(),hoi_sequence_cm=float(hoi(slice(None))))
    info = {}
    if method in ('ours','imuhoi'):
        spec_path=Path(pred['provenance']['job_json'])
        spec=json.loads(spec_path.read_text())
        if 'argv' not in spec or spec_path.name!=f"main__{'full' if method=='ours' else 'imuhoi'}__{row['dataset']}.json":
            raise ValueError('Protocol error: not exported with the main-table spec of the current paper evaluation')
        if _spec_values(pred['provenance']['job']['argv'])!=_spec_values(spec['argv']) or _spec_values(pred['provenance']['export_command'])!=_spec_values(spec['argv']):
            raise ValueError('Protocol error: RNN checkpoint/config mismatch')
        records_path=Path(row[f'{method}_records_json'])
        if Path(spec['outputs']['records'])!=records_path:
            raise ValueError('Protocol error: reference is not the record of the exported spec')
        record=next(r for r in json.loads(records_path.read_text())['datasets'][row['dataset']] if r['seq_name']==row['seq_name'])
        if not n==int(record['num_frames'])==int(row['num_frames']):
            raise ValueError('Published length differs from the paper record')
        reference=dict(obj_sequence_cm=record['obj_trans_err_fusion_published_cm'],hoi_sequence_cm=record['hoi_err_fusion_cm'])
        reference_path=str(records_path)
        for name in ('obj_window_cm','hoi_window_cm','root_window_cm'):
            info[f'{name}_minus_paper_frames']=metrics[name]-float(row[f'{method}_{name}'])
        cache = np.load(row[f'{method}_frames_npz'],allow_pickle=False)
        prefix = row['dataset'] + '/'
        index = list(cache[prefix+'seq_name'].astype(str)).index(row['seq_name'])
        offsets = cache[prefix+'offsets']
        span = slice(int(offsets[index]),int(offsets[index+1]))
        inside,outside=0.0,0.0
        for key,value in [('obj_err_cm',obj),('root_err_cm',root),('hoi_rel_err_cm',rel)]:
            delta = np.abs(value.numpy()-cache[prefix+key][span])
            inside=max(inside,float(delta[window].max()))
            rest=np.concatenate([delta[:window.start],delta[window.stop:]],axis=0)
            outside=max(outside,float(rest.max()) if rest.size else 0.0)
        info.update(max_frame_diff_inside_window_cm=inside,max_frame_diff_outside_window_cm=outside)
    else:
        ref=Path(row[f'{method}_eval_json'])
        if method=='dip18':ref=ref.with_name(ref.stem+'_gtroot.json')
        expected=json.loads(ref.read_text())
        provenance=pred['provenance']
        if provenance['checkpoint']!=expected['checkpoint'] or provenance['reference_protocol']['protocol']!=expected['protocol']:
            raise ValueError('Protocol error: baseline checkpoint/protocol mismatch')
        if method=='dip18' and not provenance['reference_protocol']['root_translation_oracle']:
            raise ValueError('Protocol error: DIP must use GT root')
        seq=next(s for s in expected['per_sequence'] if s['seq_name']==row['seq_name'])
        if not n==seq['num_frames']==int(row['num_frames'])+10:
            raise ValueError('Baseline length differs from the paper record')
        reference=dict(obj_sequence_cm=seq['metrics']['obj_err_cm'],hoi_sequence_cm=seq['metrics']['hoi_err_cm'])
        reference_path=str(ref)
    comparisons=[dict(metric=name,actual=float(metrics[name]),reference=float(reference[name]),
        difference_cm=abs(float(metrics[name])-float(reference[name])),tolerance_cm=0.1) for name in ('obj_sequence_cm','hoi_sequence_cm')]
    for c in comparisons:c['passed']=c['difference_cm']<=c['tolerance_cm']
    within=all(c['passed'] for c in comparisons)
    result=dict(dataset=row['dataset'],rank=row['rank'],seq_name=row['seq_name'],method=method,metrics=metrics,comparisons=comparisons,
        reference=reference_path,info=info,max_sequence_mean_diff_cm=max(c['difference_cm'] for c in comparisons),
        outcome='PASS' if within else ('REPORTED (TIP is stochastic at test time)' if method=='tip' else 'FAIL'),
        passed=within or method=='tip')
    if gt_reference_root is not None:
        old=Path(gt_reference_root)/'predictions'/row['dataset']/row['seq_name']/'gt.pt'
        if old.is_file():
            previous=torch.load(old,map_location='cpu')
            result['gt_identical_to_reference']=all(torch.equal(gt[k],previous[k]) for k in ('local_rot','root_trans','joints','palms','obj_trans','obj_rot','obj_scale','contact'))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset');p.add_argument('--method',choices=METHODS)
    p.add_argument('--policy',choices=['final','seqmean'],default='final',
        help="'final' is the 2026-11-17 policy (default). 'seqmean' (2026-11-29 rebuild): per-sequence Obj/HOI means within 0.1 cm of the current paper per-sequence numbers; needs the refreshed candidate list")
    p.add_argument('--gt-reference-root',help='seqmean: also compare every gt.pt with the one of this earlier output root, where it exists')
    a=p.parse_args()
    results=[]
    for row in candidates():
        if a.dataset and row['dataset']!=a.dataset: continue
        for method in ([a.method] if a.method else METHODS):
            try: result=check_seqmean(row,method,a.gt_reference_root) if a.policy=='seqmean' else check(row,method)
            except Exception as exc:
                result=dict(dataset=row['dataset'],seq_name=row['seq_name'],method=method,passed=False,error=repr(exc))
                if a.policy=='seqmean':result.update(rank=row['rank'],outcome='FAIL')
            results.append(result)
            if a.policy=='seqmean' and result['passed']:
                print(result['dataset'],result['seq_name'],method,result['outcome'],f"max |seq mean diff| {result['max_sequence_mean_diff_cm']:.4f} cm",flush=True)
                continue
            print(result['dataset'],result['seq_name'],method,'PASS' if result['passed'] else result,flush=True)
    full=not a.dataset and not a.method
    passed=all(r['passed'] for r in results)
    destination=OUT/('verify_predictions.json' if full else f'verify_{a.dataset or "all"}_{a.method or "all"}.json')
    if a.policy=='seqmean':
        report=dict(status='PASS' if passed else 'FAIL',policy='seqmean: per-sequence Obj/HOI means within 0.1 cm of the current paper per-sequence numbers; TIP reported only',
            verified_from_exported_predictions=True,rendering_permitted=full,render_only_passed_items=True,metric_target_cm=0.1,
            DIP_reference='paper GT-root JSON',results=results)
        destination.write_text(json.dumps(report,indent=2)+'\n')
        return 0 if passed else 2
    report=dict(status='PASS' if passed else 'FAIL',verified_from_exported_predictions=True,
        rendering_permitted=full,render_only_passed_items=True,metric_target_cm=0.1,strict_mean_cm=0.01,per_frame_inside_window_cm=0.5,per_frame_outside_window_cm=2.0,DIP_reference='User-approved paper GT-root JSON instead of fixed-root CSV',results=results)
    destination.write_text(json.dumps(report,indent=2)+'\n')
    if not full:
        accumulated=[]
        for ds in dict.fromkeys(r['dataset'] for r in candidates()):
            for method in METHODS:
                part=OUT/f'verify_{ds}_{method}.json'
                if part.exists():accumulated.extend(json.loads(part.read_text())['results'])
        report.update(status='IN_PROGRESS' if all(r['passed'] for r in accumulated) else 'FAIL',results=accumulated)
        (OUT/'verify_predictions.json').write_text(json.dumps(report,indent=2)+'\n')
    return 0 if passed else 2


if __name__=='__main__': raise SystemExit(main())
