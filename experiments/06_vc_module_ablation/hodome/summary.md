# VC module ablation on HODome (2026-11-01)

Full = the published IMUHOI++ pipeline (VC v5ar + OT v2_armrot_biclose; training is deterministic, a
re-run on OMOMO reproduced its checkpoints bit for bit). Every other row retrains its own VC (the recipe of
the published VC, seed 42), OT and joint stage with the published HP frozen; only the `vc_ablation_*` keys
differ (`model/rnn/velocity_contact_v5.py`).
w/o HP prior removes the pose prior together with every other v5ar addition except the conditional
contact factorization (coupling features, bidirectional object-motion head, initializer perturbation),
leaving IMU-HOI's contact evidence plus p_s = p_m * p_s|m; w/o pose prior only (supplementary) removes the
pose prior alone. Body-group rows remove one group from the pose prior (palm dynamics kept, as in A2).
IMUHOI (3-branch) is the original method's published pipeline of the five-dataset comparison (trained under
the same protocol, not retrained here; its joint stage fine-tunes HP), re-evaluated unchanged. IMUHOI VC +
our OT uses that baseline's VC-IMUHOI checkpoint with our OT and joint stage (same command as the full row).
Scored online with the unified protocol (HP smoothing 7, diff-3 velocity init) on the 36 test
sequences, best joint checkpoint, seed-42 Noitom test noise. F1 at the pipeline thresholds (hand 0.15,
object motion 0.5), per-sequence means; AP pools all published frames; event F1 matches GT and predicted
onsets / releases within ±10 frames in frames [90, T-30). Values in percent except errors (cm) and
over-segmentation. The sequence bootstrap does not cover training-seed variation (one seed per row).

## Main table

| Variant | L-hand F1 | R-hand F1 | Obj-motion F1 | Hand event F1 (±10 f) | Obj event F1 (±10 f) | Object err (cm) | HOI err (cm) |
|---|---|---|---|---|---|---|---|
| Full model (IMUHOI++ VC) | 92.1 | 92.7 | 94.0 | 36.4 | 48.4 | 26.66 | 17.99 |
| w/o HP prior | 81.6 | 88.1 | 89.0 | 17.6 | 29.7 | 26.89 | 17.84 |
| w/o conditional contact prob. | 90.7 | 90.6 | 93.4 | 30.2 | 46.8 | 26.03 | 17.42 |
| w/o left arm | 92.2 | 92.7 | 93.8 | 34.5 | 47.7 | 25.74 | 17.72 |
| w/o right arm | 88.8 | 91.9 | 93.7 | 32.1 | 44.4 | 26.48 | 17.78 |
| w/o torso | 90.0 | 92.6 | 93.3 | 33.7 | 47.9 | 27.35 | 19.11 |
| w/o legs | 90.7 | 92.7 | 93.7 | 32.1 | 47.8 | 26.38 | 17.95 |
| IMUHOI VC + our OT | 87.3 | 89.3 | 88.6 | 24.2 | 26.2 | 28.21 | 17.75 |
| IMUHOI (3-branch) | 86.1 | 89.3 | 88.9 | 21.2 | 25.8 | 81.24 | 58.91 |
| w/o pose prior only (suppl.) (pending) | – | – | – | – | – | – | – |

Difference to the full row, 95 % paired sequence-bootstrap CI (* = excludes 0):

| Variant | L-hand F1 | R-hand F1 | Obj-motion F1 | Hand event F1 (±10 f) | Obj event F1 (±10 f) | Object err (cm) | HOI err (cm) |
|---|---|---|---|---|---|---|---|
| w/o HP prior | -10.5 [-15.1, -7.2]* | -4.6 [-8.0, -1.9]* | -5.0 [-10.0, -1.5]* | -18.8 [-24.0, -13.8]* | -18.7 [-26.4, -11.0]* | +0.23 [-1.49, +1.85] | -0.16 [-1.54, +1.10] |
| w/o conditional contact prob. | -1.4 [-3.3, +0.2] | -2.1 [-4.4, -0.2]* | -0.6 [-1.4, +0.1] | -6.2 [-11.7, -0.7]* | -1.6 [-6.4, +3.3] | -0.63 [-1.40, +0.02] | -0.57 [-1.60, +0.36] |
| w/o left arm | +0.1 [-1.2, +1.4] | -0.1 [-2.1, +1.7] | -0.2 [-1.0, +0.6] | -1.9 [-6.0, +1.6] | -0.7 [-5.3, +4.0] | -0.92 [-1.74, -0.19]* | -0.27 [-1.74, +1.39] |
| w/o right arm | -3.3 [-7.7, -0.4]* | -0.9 [-3.6, +1.0] | -0.3 [-1.8, +0.9] | -4.3 [-8.3, +0.0] | -4.1 [-10.2, +2.1] | -0.18 [-1.04, +0.67] | -0.21 [-2.16, +1.81] |
| w/o torso | -2.1 [-4.6, -0.1]* | -0.1 [-0.8, +0.5] | -0.6 [-2.1, +0.3] | -2.7 [-7.6, +2.1] | -0.5 [-5.8, +5.5] | +0.69 [-0.31, +1.79] | +1.12 [-0.24, +2.59] |
| w/o legs | -1.4 [-4.0, +0.6] | -0.0 [-2.0, +2.4] | -0.3 [-1.1, +0.5] | -4.3 [-7.6, -0.8]* | -0.6 [-5.6, +4.7] | -0.28 [-1.25, +0.69] | -0.04 [-1.51, +1.43] |
| IMUHOI VC + our OT | -4.8 [-7.9, -2.3]* | -3.4 [-5.9, -1.5]* | -5.4 [-9.1, -2.4]* | -12.2 [-17.6, -6.9]* | -22.3 [-31.5, -13.7]* | +1.55 [-0.09, +3.20] | -0.25 [-2.05, +1.73] |
| IMUHOI (3-branch) | -6.0 [-9.2, -3.2]* | -3.5 [-6.0, -1.5]* | -5.1 [-8.6, -2.4]* | -15.3 [-21.2, -9.5]* | -22.6 [-31.7, -14.2]* | +54.58 [+37.99, +77.18]* | +40.92 [+24.27, +62.74]* |

## Threshold-free, precision / recall, event details

| Variant | L-hand AP | R-hand AP | Obj-motion AP | L-hand P | L-hand R | R-hand P | R-hand R | Hard-neg FP | Hand onset F1 | Hand release F1 | Obj start F1 | Obj stop F1 | Hand over-seg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full model (IMUHOI++ VC) | 97.9 | 98.8 | 99.7 | 90.2 | 95.2 | 91.1 | 95.6 | 45.2 | 42.2 | 30.7 | 53.6 | 43.2 | 2.513 |
| w/o HP prior | 96.3 | 97.8 | 99.2 | 86.8 | 80.7 | 86.6 | 92.9 | 36.2 | 21.5 | 13.7 | 36.1 | 23.4 | 5.751 |
| w/o conditional contact prob. | 97.5 | 98.4 | 99.7 | 87.5 | 95.7 | 88.0 | 94.9 | 39.9 | 36.9 | 23.5 | 49.7 | 43.9 | 2.959 |
| w/o left arm | 97.8 | 99.1 | 99.8 | 91.5 | 93.9 | 92.9 | 93.5 | 41.3 | 39.1 | 30.0 | 50.5 | 45.0 | 2.793 |
| w/o right arm | 98.1 | 99.0 | 99.8 | 90.4 | 90.6 | 92.3 | 93.2 | 43.3 | 38.1 | 26.1 | 44.8 | 43.9 | 2.668 |
| w/o torso | 97.5 | 99.0 | 99.8 | 86.5 | 96.1 | 91.3 | 95.0 | 50.1 | 39.6 | 27.8 | 54.1 | 41.8 | 2.321 |
| w/o legs | 97.9 | 99.0 | 99.8 | 90.9 | 92.3 | 94.2 | 92.4 | 34.7 | 37.2 | 27.0 | 51.1 | 44.5 | 3.093 |
| IMUHOI VC + our OT | 96.2 | 97.8 | 98.9 | 83.4 | 94.7 | 85.5 | 96.3 | 45.4 | 33.7 | 14.8 | 32.0 | 20.3 | 3.062 |
| IMUHOI (3-branch) | 96.0 | 97.9 | 98.9 | 80.4 | 96.2 | 84.8 | 96.9 | 48.6 | 32.0 | 10.4 | 32.9 | 18.8 | 3.021 |
| w/o pose prior only (suppl.) (pending) | – | – | – | – | – | – | – | – | – | – | – | – | – |

Difference to the full row, 95 % paired sequence-bootstrap CI (* = excludes 0):

| Variant | L-hand AP | R-hand AP | Obj-motion AP | L-hand P | L-hand R | R-hand P | R-hand R | Hard-neg FP | Hand onset F1 | Hand release F1 | Obj start F1 | Obj stop F1 | Hand over-seg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w/o HP prior | -1.6 [-3.1, -0.6]* | -1.0 [-1.8, -0.4]* | -0.6 [-1.0, -0.3]* | -3.4 [-8.3, -0.3]* | -14.5 [-20.3, -9.5]* | -4.5 [-9.0, -1.3]* | -2.7 [-5.0, -0.4]* | -9.0 [-21.4, +2.2] | -20.7 [-25.9, -15.9]* | -17.0 [-23.3, -10.6]* | -17.5 [-24.7, -10.2]* | -19.9 [-29.5, -11.0]* | +3.238 [+2.225, +4.474]* |
| w/o conditional contact prob. | -0.4 [-1.0, +0.2] | -0.4 [-1.0, +0.0] | -0.0 [-0.1, +0.0] | -2.7 [-4.9, -1.1]* | +0.5 [-1.8, +3.3] | -3.1 [-6.5, -0.5]* | -0.7 [-2.0, +0.3] | -5.3 [-15.8, +4.4] | -5.3 [-11.8, +1.0] | -7.2 [-12.8, -1.6]* | -3.9 [-9.1, +1.0] | +0.7 [-5.7, +6.8] | +0.446 [-0.007, +1.011] |
| w/o left arm | -0.1 [-0.9, +0.5] | +0.3 [+0.0, +0.7]* | +0.0 [+0.0, +0.1]* | +1.3 [-0.4, +3.0] | -1.3 [-2.7, +0.0] | +1.8 [+0.6, +3.3]* | -2.1 [-4.7, -0.4]* | -3.9 [-15.5, +4.8] | -3.1 [-7.8, +1.6] | -0.7 [-5.8, +3.6] | -3.2 [-8.9, +2.4] | +1.7 [-2.5, +6.4] | +0.280 [-0.045, +0.607] |
| w/o right arm | +0.2 [-0.2, +0.7] | +0.2 [+0.0, +0.6]* | +0.1 [-0.0, +0.2] | +0.2 [-1.3, +2.0] | -4.6 [-8.9, -1.5]* | +1.2 [-0.3, +2.9] | -2.4 [-5.9, -0.6]* | -1.9 [-9.1, +4.9] | -4.0 [-8.9, +1.0] | -4.6 [-9.2, +0.1] | -8.8 [-15.9, -1.6]* | +0.7 [-6.3, +7.7] | +0.155 [-0.246, +0.568] |
| w/o torso | -0.4 [-1.3, +0.2] | +0.2 [-0.1, +0.6] | +0.0 [-0.0, +0.1] | -3.7 [-7.0, -0.8]* | +0.9 [-0.0, +2.0] | +0.1 [-0.7, +1.0] | -0.6 [-1.6, +0.2] | +4.9 [-6.9, +16.6] | -2.6 [-7.8, +2.7] | -2.9 [-8.1, +2.3] | +0.4 [-5.4, +6.8] | -1.4 [-6.9, +4.7] | -0.192 [-0.518, +0.119] |
| w/o legs | +0.1 [-0.2, +0.4] | +0.2 [-0.2, +0.9] | +0.0 [+0.0, +0.1]* | +0.7 [-1.3, +2.6] | -2.9 [-5.7, -1.0]* | +3.0 [+0.9, +5.7]* | -3.2 [-5.2, -1.5]* | -10.5 [-21.0, -2.7]* | -5.0 [-8.5, -1.4]* | -3.7 [-7.7, +0.8] | -2.5 [-7.6, +2.8] | +1.3 [-5.6, +8.6] | +0.580 [+0.251, +0.941]* |
| IMUHOI VC + our OT | -1.7 [-3.0, -0.6]* | -1.0 [-2.3, -0.2]* | -0.9 [-1.6, -0.4]* | -6.7 [-10.5, -3.8]* | -0.5 [-3.0, +2.5] | -5.6 [-9.4, -3.0]* | +0.8 [-1.2, +3.2] | +0.2 [-11.6, +11.0] | -8.5 [-14.4, -2.7]* | -15.9 [-22.4, -9.8]* | -21.6 [-29.4, -13.4]* | -23.0 [-34.1, -13.3]* | +0.549 [+0.073, +1.030]* |
| IMUHOI (3-branch) | -1.9 [-3.2, -0.8]* | -0.8 [-1.8, -0.3]* | -0.8 [-1.5, -0.4]* | -9.8 [-14.3, -6.3]* | +1.0 [-1.8, +4.6] | -6.3 [-10.2, -3.5]* | +1.3 [-0.7, +3.9] | +3.4 [-8.8, +14.7] | -10.2 [-16.5, -4.4]* | -20.3 [-27.9, -13.0]* | -20.7 [-29.6, -11.5]* | -24.5 [-35.8, -14.9]* | +0.508 [-0.014, +1.046] |

## Sources

- runs: `outputs/IMUHOI++/RNN_cano/vc_ablation_hodome_20261101/<variant>/` (VC `vc/`, pipeline `pipeline/`, per-frame `probs/`, `records.json`, `eval_dump.json`)
- published pipeline (full row): `outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/v2_armrot_biclose/eval_hodome_best.json`
- script: `scripts/vc_probe/summarize_vc_ablation.py`
