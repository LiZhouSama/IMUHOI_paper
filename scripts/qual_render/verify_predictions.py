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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset');p.add_argument('--method',choices=METHODS)
    a=p.parse_args()
    results=[]
    for row in candidates():
        if a.dataset and row['dataset']!=a.dataset: continue
        for method in ([a.method] if a.method else METHODS):
            try: result=check(row,method)
            except Exception as exc: result=dict(dataset=row['dataset'],seq_name=row['seq_name'],method=method,passed=False,error=repr(exc))
            results.append(result)
            print(result['dataset'],result['seq_name'],method,'PASS' if result['passed'] else result,flush=True)
    full=not a.dataset and not a.method
    passed=all(r['passed'] for r in results)
    destination=OUT/('verify_predictions.json' if full else f'verify_{a.dataset or "all"}_{a.method or "all"}.json')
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
