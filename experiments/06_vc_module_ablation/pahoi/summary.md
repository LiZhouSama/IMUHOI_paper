# VC module ablation on PAHOI (2026-11-01)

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
Scored online with the unified protocol (HP smoothing 7, diff-3 velocity init) on the 113 test
sequences, best joint checkpoint, seed-42 Noitom test noise. F1 at the pipeline thresholds (hand 0.15,
object motion 0.5), per-sequence means; AP pools all published frames; event F1 matches GT and predicted
onsets / releases within ±10 frames in frames [90, T-30). Values in percent except errors (cm) and
over-segmentation. The sequence bootstrap does not cover training-seed variation (one seed per row).

## Main table

| Variant | L-hand F1 | R-hand F1 | Obj-motion F1 | Hand event F1 (±10 f) | Obj event F1 (±10 f) | Object err (cm) | HOI err (cm) |
|---|---|---|---|---|---|---|---|
| Full model (IMUHOI++ VC) | 94.1 | 93.5 | 96.3 | 54.6 | 70.7 | 9.95 | 8.06 |
| w/o HP prior | 92.3 | 93.0 | 94.7 | 50.0 | 49.3 | 10.73 | 8.20 |
| w/o conditional contact prob. | 93.5 | 92.2 | 95.9 | 53.7 | 57.4 | 9.80 | 7.68 |
| w/o left arm | 93.2 | 94.0 | 96.3 | 47.5 | 67.5 | 10.24 | 8.08 |
| w/o right arm | 93.3 | 93.6 | 95.5 | 47.4 | 55.9 | 10.40 | 8.07 |
| w/o torso | 92.8 | 94.2 | 95.8 | 49.8 | 62.9 | 9.75 | 7.87 |
| w/o legs | 93.5 | 94.4 | 95.3 | 43.2 | 62.1 | 9.10 | 7.80 |
| IMUHOI VC + our OT | 91.3 | 93.2 | 95.2 | 50.4 | 60.1 | 9.94 | 7.88 |
| IMUHOI (3-branch) | 92.0 | 93.2 | 95.2 | 55.2 | 68.4 | 12.72 | 11.02 |
| w/o pose prior only (suppl.) (pending) | – | – | – | – | – | – | – |

Difference to the full row, 95 % paired sequence-bootstrap CI (* = excludes 0):

| Variant | L-hand F1 | R-hand F1 | Obj-motion F1 | Hand event F1 (±10 f) | Obj event F1 (±10 f) | Object err (cm) | HOI err (cm) |
|---|---|---|---|---|---|---|---|
| w/o HP prior | -1.8 [-5.0, +1.8] | -0.5 [-3.4, +2.7] | -1.6 [-2.5, -0.8]* | -4.6 [-15.7, +9.2] | -21.4 [-36.3, -4.0]* | +0.78 [+0.30, +1.31]* | +0.15 [-0.38, +0.67] |
| w/o conditional contact prob. | -0.7 [-2.7, +2.0] | -1.4 [-5.2, +1.4] | -0.4 [-1.0, +0.2] | -0.9 [-8.8, +9.4] | -13.2 [-22.4, -3.3]* | -0.15 [-0.58, +0.26] | -0.38 [-0.94, +0.15] |
| w/o left arm | -0.9 [-3.6, +2.1] | +0.5 [-2.2, +3.6] | -0.0 [-0.6, +0.4] | -7.1 [-18.8, +6.7] | -3.1 [-24.3, +11.1] | +0.29 [-0.13, +0.71] | +0.03 [-0.54, +0.55] |
| w/o right arm | -0.8 [-3.8, +2.3] | +0.0 [-2.2, +2.5] | -0.9 [-1.5, -0.3]* | -7.2 [-16.4, +2.3] | -14.7 [-28.9, -2.4]* | +0.45 [-0.10, +1.02] | +0.01 [-0.76, +0.72] |
| w/o torso | -1.3 [-4.9, +2.4] | +0.7 [-1.9, +3.6] | -0.5 [-1.2, +0.1] | -4.8 [-12.8, +5.6] | -7.8 [-23.9, +13.6] | -0.20 [-0.54, +0.19] | -0.18 [-0.70, +0.31] |
| w/o legs | -0.6 [-4.1, +3.0] | +0.9 [-1.4, +3.7] | -1.0 [-1.5, -0.5]* | -11.4 [-17.4, -1.8]* | -8.5 [-27.7, +9.7] | -0.85 [-1.23, -0.45]* | -0.26 [-0.64, +0.13] |
| IMUHOI VC + our OT | -2.9 [-6.9, +1.4] | -0.3 [-3.1, +2.8] | -1.2 [-1.8, -0.5]* | -4.2 [-14.4, +8.4] | -10.6 [-23.9, +9.5] | -0.01 [-0.44, +0.41] | -0.18 [-0.81, +0.38] |
| IMUHOI (3-branch) | -2.1 [-5.4, +2.0] | -0.3 [-2.8, +2.6] | -1.2 [-1.8, -0.5]* | +0.6 [-8.4, +10.5] | -2.3 [-20.2, +19.6] | +2.77 [+1.99, +3.51]* | +2.96 [+1.97, +3.90]* |

## Threshold-free, precision / recall, event details

| Variant | L-hand AP | R-hand AP | Obj-motion AP | L-hand P | L-hand R | R-hand P | R-hand R | Hard-neg FP | Hand onset F1 | Hand release F1 | Obj start F1 | Obj stop F1 | Hand over-seg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full model (IMUHOI++ VC) | 98.8 | 98.9 | 99.6 | 93.3 | 95.7 | 93.8 | 95.1 | 17.7 | 32.1 | 77.0 | 50.0 | 91.3 | 4.091 |
| w/o HP prior | 94.7 | 94.6 | 99.1 | 90.8 | 95.5 | 90.2 | 96.3 | 21.3 | 29.6 | 70.4 | 10.5 | 88.1 | 3.909 |
| w/o conditional contact prob. | 98.4 | 99.1 | 99.6 | 93.5 | 95.4 | 92.3 | 94.2 | 16.2 | 28.6 | 78.7 | 30.0 | 84.8 | 3.455 |
| w/o left arm | 98.5 | 98.8 | 99.6 | 93.8 | 94.8 | 94.6 | 95.0 | 15.8 | 23.1 | 72.0 | 42.9 | 92.2 | 6.091 |
| w/o right arm | 98.5 | 97.7 | 99.5 | 91.8 | 96.3 | 93.0 | 96.1 | 17.7 | 19.0 | 75.8 | 25.0 | 86.9 | 4.727 |
| w/o torso | 98.9 | 99.2 | 99.6 | 92.6 | 94.0 | 94.0 | 95.3 | 16.2 | 22.6 | 77.0 | 38.1 | 87.7 | 4.636 |
| w/o legs | 98.6 | 98.6 | 99.5 | 93.7 | 94.7 | 94.5 | 95.3 | 16.2 | 16.5 | 69.9 | 42.1 | 82.2 | 6.727 |
| IMUHOI VC + our OT | 96.0 | 96.6 | 99.3 | 90.7 | 93.5 | 92.5 | 95.2 | 17.4 | 26.2 | 74.6 | 31.6 | 88.5 | 4.545 |
| IMUHOI (3-branch) | 96.6 | 96.4 | 99.3 | 91.5 | 94.7 | 91.2 | 96.1 | 20.9 | 37.5 | 73.0 | 46.2 | 90.6 | 3.364 |
| w/o pose prior only (suppl.) (pending) | – | – | – | – | – | – | – | – | – | – | – | – | – |

Difference to the full row, 95 % paired sequence-bootstrap CI (* = excludes 0):

| Variant | L-hand AP | R-hand AP | Obj-motion AP | L-hand P | L-hand R | R-hand P | R-hand R | Hard-neg FP | Hand onset F1 | Hand release F1 | Obj start F1 | Obj stop F1 | Hand over-seg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w/o HP prior | -4.1 [-9.8, +0.1] | -4.3 [-10.2, +0.0] | -0.5 [-0.6, -0.3]* | -2.5 [-5.5, +0.7] | -0.3 [-3.4, +3.6] | -3.5 [-6.4, -1.5]* | +1.2 [-1.6, +4.5] | +3.6 [+0.3, +6.7]* | -2.5 [-18.4, +17.8] | -6.6 [-14.9, +3.4] | -39.5 [-66.7, -6.1]* | -3.3 [-9.6, +3.1] | -0.182 [-3.201, +3.000] |
| w/o conditional contact prob. | -0.5 [-1.7, +0.3] | +0.2 [-0.2, +0.6] | -0.0 [-0.1, +0.0] | +0.2 [-1.8, +3.0] | -0.3 [-2.3, +1.9] | -1.5 [-4.4, +0.3] | -0.9 [-4.3, +1.7] | -1.5 [-4.1, +0.4] | -3.6 [-15.7, +11.9] | +1.7 [-4.2, +8.9] | -20.0 [-36.7, +0.0] | -6.5 [-13.5, +0.2] | -0.636 [-2.501, +1.250] |
| w/o left arm | -0.3 [-1.3, +0.4] | -0.1 [-0.8, +0.5] | +0.0 [-0.1, +0.1] | +0.5 [-1.5, +3.3] | -0.9 [-3.8, +2.3] | +0.9 [-0.2, +2.3] | -0.1 [-2.8, +3.1] | -1.9 [-4.7, +0.6] | -9.1 [-23.0, +8.6] | -5.1 [-15.6, +5.8] | -7.1 [-50.0, +20.5] | +0.8 [-3.4, +5.9] | +2.000 [-1.100, +7.892] |
| w/o right arm | -0.3 [-1.2, +0.5] | -1.2 [-3.2, +0.1] | -0.1 [-0.2, -0.0]* | -1.5 [-4.8, +2.0] | +0.6 [-2.1, +3.2] | -0.7 [-2.0, +0.3] | +1.0 [-0.9, +3.3] | +0.0 [-2.5, +2.8] | -13.1 [-27.5, -1.4]* | -1.2 [-8.0, +7.3] | -25.0 [-51.4, +0.0] | -4.5 [-9.6, +0.0] | +0.636 [-1.000, +3.000] |
| w/o torso | +0.1 [-0.5, +0.6] | +0.3 [-0.1, +0.8] | -0.0 [-0.1, +0.1] | -0.7 [-4.6, +3.2] | -1.7 [-5.1, +1.9] | +0.3 [-2.3, +2.1] | +0.2 [-2.2, +3.1] | -1.5 [-4.5, +1.2] | -9.6 [-20.6, +5.3] | -0.0 [-7.1, +7.7] | -11.9 [-41.8, +27.6] | -3.6 [-7.4, +0.0] | +0.545 [-1.700, +4.101] |
| w/o legs | -0.2 [-0.7, +0.3] | -0.3 [-0.9, +0.2] | -0.1 [-0.2, -0.0]* | +0.4 [-2.9, +3.6] | -1.0 [-4.3, +2.5] | +0.8 [-0.2, +1.9] | +0.2 [-2.3, +3.0] | -1.5 [-3.5, -0.0]* | -15.7 [-25.3, -3.5]* | -7.1 [-13.8, +1.5] | -7.9 [-44.4, +24.6] | -9.2 [-16.3, -2.4]* | +2.636 [-0.231, +9.404] |
| IMUHOI VC + our OT | -2.8 [-8.0, +0.3] | -2.3 [-6.4, +0.3] | -0.3 [-0.5, -0.2]* | -2.6 [-6.7, +1.5] | -2.2 [-6.2, +2.0] | -1.3 [-3.8, +0.7] | +0.0 [-2.5, +3.2] | -0.4 [-3.9, +2.9] | -5.9 [-19.7, +12.6] | -2.4 [-11.2, +7.0] | -18.4 [-43.5, +20.5] | -2.8 [-9.6, +3.3] | +0.455 [-2.078, +4.000] |
| IMUHOI (3-branch) | -2.3 [-7.0, +0.6] | -2.5 [-6.8, +0.3] | -0.3 [-0.4, -0.1]* | -1.8 [-5.1, +1.7] | -1.0 [-4.5, +2.9] | -2.6 [-5.1, -0.6]* | +1.0 [-1.4, +4.0] | +3.2 [+0.3, +6.1]* | +5.4 [-6.1, +20.3] | -4.1 [-12.2, +4.3] | -3.8 [-40.0, +39.4] | -0.7 [-7.9, +5.7] | -0.727 [-3.000, +1.000] |

## Sources

- runs: `outputs/IMUHOI++/RNN_cano/vc_ablation_pahoi_20261101/<variant>/` (VC `vc/`, pipeline `pipeline/`, per-frame `probs/`, `records.json`, `eval_dump.json`)
- published pipeline (full row): `outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/v2_armrot_biclose/eval_pahoi_best.json`
- script: `scripts/vc_probe/summarize_vc_ablation.py`
