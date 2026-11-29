#!/usr/bin/env python
"""Claims of experiments/05 README for the new full, before (11-14, server runs) or after (11-18) the HP v_init fix.

Recomputes from results_ours.json and the per-sequence records: exact-GT errors and the real-VC gap with its
equivalent GT-flicker fraction, the largest +-5-frame increase, the most expensive single-event timing error at
15 / 30 frames, flicker vs real VC and vs the largest +-10-frame timing error, the same-F1 GT flicker cost, and the
paired (predicted - GT) flicker difference with a sequence bootstrap (seed 0, 1000 draws).

    python scripts/paper_hpfix/sensitivity_claims.py pre    # paper_newfull_20261113/results/sensitivity
    python scripts/paper_hpfix/sensitivity_claims.py post   # paper_hpfix_20261118/results/sensitivity
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI')
sys.path.insert(0, str(ROOT / 'scripts/paper_newfull'))
import analyze_sensitivity as S  # noqa: E402

which = sys.argv[1]
if which == 'post':
    B = ROOT / 'outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118'
    S.C, S.RUNS, S.OUT = B, B / 'sens_view', B / 'results/sensitivity'
S.wire()
T, O = S.T, S.O
res = json.loads((S.OUT / 'results_ours.json').read_text())
DS = ('omomo', 'behave', 'imhd', 'pahoi', 'hodome')
OBJ, HOI = 'obj_trans_err_fusion_refine', 'hoi_err_fusion'
LEV = ('01', '02', '05', '10', '20')


def d(ds, cond, key):
    return res['datasets'][ds][cond][key]['delta']


def interp_equiv(ds, key, target):
    x = [0.0] + list(res['flip_fraction'][f'{ds}|f'])
    y = [0.0] + [d(ds, f'f{l}', key) for l in LEV]
    for i in range(len(x) - 1):
        lo, hi = y[i], y[i + 1]
        if (lo <= target <= hi) or (hi <= target <= lo):
            return 100 * (x[i] + (target - lo) / (hi - lo) * (x[i + 1] - x[i])) if hi != lo else 100 * x[i]
    return float('nan') if target > max(y) else 0.0


print(f'===== {which} =====')
for ds in DS:
    r = res['datasets'][ds]
    p00 = r['p00']
    print(f"{ds:7s} exactGT {r['s0'][OBJ]['value']:.2f}/{r['s0'][HOI]['value']:.2f} realVC gap {d(ds, 'p00', OBJ):+.2f}/{d(ds, 'p00', HOI):+.2f} "
          f"CI obj [{p00[OBJ]['ci'][0]:+.2f},{p00[OBJ]['ci'][1]:+.2f}] F1 {p00['f1']:.1f} jit {p00['obj_jitter']['delta']:+.2f} "
          f"| equiv GT flicker obj {interp_equiv(ds, OBJ, d(ds, 'p00', OBJ)):.1f}% HOI {interp_equiv(ds, HOI, d(ds, 'p00', HOI)):.1f}%")
# +-5 frames
for key in (OBJ, HOI):
    vals = [(d(ds, c, key), ds, c) for ds in DS for c in ('on-5', 'on5', 'rel-5', 'rel5')]
    print('max +-5', key, max(vals))
# most expensive single-event error, obj
for K in (15, 30):
    for ds in DS:
        cands = {c: d(ds, c, OBJ) for c in (f'on-{K}', f'on{K}', f'rel-{K}', f'rel{K}')}
        best = max(cands, key=cands.get)
        print(f"K={K} {ds:7s} most expensive {best} {cands[best]:+.2f} | " + ' '.join(f'{c} {v:+.2f}' for c, v in cands.items()))
# flicker vs real VC and vs timing
for ds in DS:
    f1, f2, f5 = (d(ds, f'f{l}', OBJ) for l in ('01', '02', '05'))
    t10 = max(d(ds, c, OBJ) for c in ('on-5', 'on5', 'rel-5', 'rel5', 'on-10', 'on10', 'rel-10', 'rel10'))
    real = d(ds, 'p00', OBJ)
    print(f"{ds:7s} f01 {f1:+.2f} (x{f1 / real:.1f} of real VC {real:+.2f}) f02 {f2:+.2f} f05 {f5:+.2f} max+-10 {t10:+.2f} "
          f"f02>max10 {f2 > t10} f05/max10 {f5 / t10:.1f} | f20 {d(ds, 'f20', OBJ):+.2f}/{d(ds, 'f20', HOI):+.2f}")
# OMOMO release early 30 vs 20 % flicker
for ds in DS:
    print(f"{ds:7s} rel-30 {d(ds, 'rel-30', OBJ):+.2f}/{d(ds, 'rel-30', HOI):+.2f} F1 {res['datasets'][ds]['rel-30']['f1']:.1f} | "
          f"on30 {d(ds, 'on30', OBJ):+.2f}/{d(ds, 'on30', HOI):+.2f} | f20 F1 {res['datasets'][ds]['f20']['f1']:.1f}")
# same-F1 GT flicker
for ds in DS:
    r = res['datasets'][ds]
    x = [0.0] + list(res['flip_fraction'][f'{ds}|f'])
    f1s = [100.0] + [r[f'f{l}']['f1'] for l in LEV]
    target = r['p00']['f1']
    frac = np.interp(-target, [-v for v in f1s], x)
    cost = [np.interp(frac, x, [0.0] + [d(ds, f'f{l}', k) for l in LEV]) for k in (OBJ, HOI)]
    real = (d(ds, 'p00', OBJ), d(ds, 'p00', HOI))
    print(f"{ds:7s} same-F1 ({target:.1f}) GT flicker {100 * frac:.1f}% cost {cost[0]:+.2f}/{cost[1]:+.2f} vs real VC "
          f"{real[0]:+.2f}/{real[1]:+.2f} ratio obj {cost[0] / real[0]:.1f}")
# predicted vs GT flicker, paired per sequence: (p_k - p00) - (f_k - s0)
rng = np.random.default_rng(0)
for ds in DS:
    runs, keys = T.load(ds)
    n = len(keys)
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=1000).astype(float)
    cells = []
    for l in LEV:
        for key in (OBJ, HOI):
            field = T.REC_KEY[key]
            ps = lambda name: O.per_sequence(runs[name][1], keys, field)  # noqa: E731
            diff = (ps(f'p{l}') - ps('p00')) - (ps(f'f{l}') - ps('s0'))
            valid = (~np.isnan(diff)).astype(float)
            diff = np.nan_to_num(diff)
            mean = diff.sum() / valid.sum()
            draws = (W @ diff) / np.maximum(W @ valid, 1)
            lo, hi = np.percentile(draws, [2.5, 97.5])
            sig = '*' if lo > 0 or hi < 0 else ' '
            cells.append(f"{l}%{'O' if key == OBJ else 'H'} {mean:+.2f}{sig}[{lo:+.2f},{hi:+.2f}]")
    print(f"{ds:7s} pred-GT " + ' '.join(cells))
