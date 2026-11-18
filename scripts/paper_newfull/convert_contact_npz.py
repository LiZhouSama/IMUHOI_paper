#!/usr/bin/env python
"""Reuse existing new-full frame NPZs as CPU-only contact probability exports.

Checks sequence names, the 10-frame publication crop, probability bounds, and all three
sequence-mean F1 scores against the exact final reference before writing a success marker.
"""
from __future__ import annotations
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from train_job import CAMPAIGN, VARIANT, atomic_json, sha


def main():
    root = Path(__file__).resolve().parents[2]
    campaign = root / CAMPAIGN
    combos = root / 'outputs/IMUHOI++/RNN_cano/ot_combo_20261110'
    for ds in ('behave','hodome','imhd'):
        src = combos / 'local_diag' / ds / f'{VARIANT}_s42_final/frames.npz'
        records = campaign/'assets/full'/ds/'reference_records.json'
        reference = campaign/'assets/full'/ds/'reference.json'
        expected = json.loads(records.read_text())['datasets'][ds]
        by = {r['seq_name']:r for r in expected}
        out = campaign/'vc'/ds/'full'
        (out/'probs').mkdir(parents=True, exist_ok=True)
        scores = [[],[],[]]
        with np.load(src, allow_pickle=False) as z:
            names, offsets, all_probs = z[f'{ds}/seq_name'], z[f'{ds}/offsets'], z[f'{ds}/x_pred_contact']
            if set(map(str,names)) != set(by) or len(names) != len(by):
                raise ValueError(f'{ds}: NPZ sequence mismatch')
            if len(offsets) != len(names)+1 or offsets[0] != 0 or offsets[-1] != len(all_probs):
                raise ValueError(f'{ds}: invalid offsets')
            if not np.isfinite(all_probs).all() or (all_probs < 0).any() or (all_probs > 1).any():
                raise ValueError(f'{ds}: invalid probabilities')
            for i,name in enumerate(map(str,names)):
                probabilities = all_probs[offsets[i]:offsets[i+1]]
                r = by[name]
                gt = torch.load(r['seq_path'],map_location='cpu')
                length = len(probabilities)
                if length != r['num_frames'] or length != len(gt['lhand_contact'])-10:
                    raise ValueError(f'{ds}/{name}: publication crop mismatch')
                if probabilities.shape != (length,3):
                    raise ValueError(f'{ds}/{name}: wrong probability shape')
                for channel,key,threshold in ((0,'lhand_contact',0.15),(1,'rhand_contact',0.15),(2,'obj_contact',0.5)):
                    y = np.asarray(gt[key][:length]).reshape(-1).astype(int)
                    pred = probabilities[:,channel] > threshold
                    if np.unique(y).size <= 1:
                        continue  # evaluator excludes constant-GT sequences from binary metrics
                    truth = y.astype(bool)
                    tp = np.count_nonzero(pred & truth)
                    denom = np.count_nonzero(pred) + np.count_nonzero(truth)
                    scores[channel].append(2*tp/denom if denom else 0.0)
                p = out/'probs'/f'{name}.pt'
                tmp = p.with_suffix('.pt.tmp')
                torch.save({'pred_hand_contact_prob':torch.from_numpy(probabilities.copy())}, tmp)
                tmp.replace(p)
        ref = json.loads(reference.read_text())['results'][ds]
        keys = ('contact_f1_lhand','contact_f1_rhand','contact_f1_obj')
        actual = {key:float(np.mean(scores[i])) for i,key in enumerate(keys)}
        differences = {key:actual[key]-ref[key] for key in keys}
        verified = dict(passed=all(abs(v)<1e-7 for v in differences.values()), source=str(src),
                        source_sha256=sha(src), reference=str(reference), n_sequences=len(by),
                        training_seed=42, checkpoint='final', contact_f1=actual, differences=differences,
                        method='CPU split of x_pred_contact using NPZ offsets')
        atomic_json(out/'eval_dump_verification.json', verified)
        if not verified['passed']:
            raise RuntimeError(f'{ds}: exported probabilities do not reproduce F1: {differences}')
        shutil.copy2(reference,out/'eval_dump.json')
        shutil.copy2(records,out/'eval_dump_records.json')
        atomic_json(out/'eval_dump.done',verified)
        print(ds,'PASS',len(by),'sequences',differences, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
