# VC module ablation on IMHD (2026-11-01)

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
Scored online with the unified protocol (HP smoothing 7, diff-3 velocity init) on the 15 test
sequences, best joint checkpoint, seed-42 Noitom test noise. F1 at the pipeline thresholds (hand 0.15,
object motion 0.5), per-sequence means; AP pools all published frames; event F1 matches GT and predicted
onsets / releases within ±10 frames in frames [90, T-30). Values in percent except errors (cm) and
over-segmentation. The sequence bootstrap does not cover training-seed variation (one seed per row).

## Main table

| Variant | L-hand F1 | R-hand F1 | Obj-motion F1 | Hand event F1 (±10 f) | Obj event F1 (±10 f) | Object err (cm) | HOI err (cm) |
|---|---|---|---|---|---|---|---|
| Full model (IMUHOI++ VC) | 87.7 | 96.5 | 70.8 | 11.5 | 33.3 | 32.69 | 17.23 |
| w/o HP prior | 86.8 | 92.3 | 70.0 | 2.4 | 4.8 | 33.18 | 17.88 |
| w/o conditional contact prob. | 90.9 | 97.4 | 69.8 | 22.2 | 15.6 | 30.49 | 15.62 |
| w/o left arm | 81.8 | 94.0 | 70.6 | 9.4 | 22.0 | 33.81 | 18.88 |
| w/o right arm | 90.5 | 96.9 | 71.1 | 15.3 | 28.6 | 30.97 | 16.66 |
| w/o torso | 92.6 | 96.8 | 70.4 | 18.3 | 30.0 | 32.40 | 16.08 |
| w/o legs | 91.0 | 97.2 | 71.2 | 15.5 | 25.0 | 31.47 | 16.57 |
| IMUHOI VC + our OT | 73.3 | 92.8 | 69.5 | 3.0 | 0.0 | 34.28 | 20.12 |
| IMUHOI (3-branch) | 82.0 | 95.3 | 69.5 | 4.0 | 0.0 | 103.24 | 97.49 |
| w/o pose prior only (suppl.) (pending) | – | – | – | – | – | – | – |

Difference to the full row, 95 % paired sequence-bootstrap CI (* = excludes 0):

| Variant | L-hand F1 | R-hand F1 | Obj-motion F1 | Hand event F1 (±10 f) | Obj event F1 (±10 f) | Object err (cm) | HOI err (cm) |
|---|---|---|---|---|---|---|---|
| w/o HP prior | -0.8 [-6.3, +5.7] | -4.3 [-9.5, -0.3]* | -0.8 [-1.8, +0.1] | -9.1 [-20.8, -0.4]* | -28.6 [-45.8, +0.0] | +0.49 [-1.93, +2.57] | +0.65 [-1.50, +2.91] |
| w/o conditional contact prob. | +3.2 [+0.2, +7.1]* | +0.9 [-0.2, +3.1] | -1.0 [-2.4, +0.0] | +10.7 [-2.0, +22.0] | -17.7 [-36.4, +0.0] | -2.20 [-5.27, -0.26]* | -1.61 [-3.69, -0.05]* |
| w/o left arm | -5.9 [-16.4, +3.9] | -2.5 [-6.7, -0.2]* | -0.2 [-0.8, +0.4] | -2.1 [-14.3, +5.0] | -11.4 [-32.1, +20.0] | +1.12 [-2.39, +5.11] | +1.64 [-1.66, +5.58] |
| w/o right arm | +2.8 [-0.5, +7.0] | +0.3 [-0.8, +2.2] | +0.3 [+0.0, +0.9] | +3.8 [-7.9, +11.6] | -4.8 [-24.3, +14.3] | -1.72 [-5.68, +0.64] | -0.57 [-2.79, +1.14] |
| w/o torso | +4.9 [-0.2, +11.3] | +0.2 [-0.8, +1.9] | -0.4 [-0.9, +0.0] | +6.8 [-7.5, +16.6] | -3.3 [-12.5, +0.0] | -0.30 [-1.97, +0.96] | -1.15 [-2.67, -0.07]* |
| w/o legs | +3.3 [-0.6, +8.6] | +0.6 [-0.7, +2.9] | +0.4 [+0.0, +0.8] | +4.0 [-5.2, +13.5] | -8.3 [-22.0, +0.0] | -1.22 [-4.58, +0.86] | -0.66 [-2.21, +0.63] |
| IMUHOI VC + our OT | -14.4 [-26.1, -3.3]* | -3.7 [-8.3, -0.5]* | -1.3 [-2.2, +0.0] | -8.6 [-22.5, +0.3] | -33.3 [-50.0, +0.0] | +1.58 [-1.55, +4.96] | +2.89 [-0.09, +7.11] |
| IMUHOI (3-branch) | -5.7 [-13.8, -0.8]* | -1.3 [-3.8, +0.1] | -1.3 [-2.0, +0.0] | -7.6 [-19.3, -0.4]* | -33.3 [-50.0, +0.0] | +70.55 [+18.06, +157.24]* | +80.26 [+25.68, +170.55]* |

## Threshold-free, precision / recall, event details

| Variant | L-hand AP | R-hand AP | Obj-motion AP | L-hand P | L-hand R | R-hand P | R-hand R | Hard-neg FP | Hand onset F1 | Hand release F1 | Obj start F1 | Obj stop F1 | Hand over-seg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full model (IMUHOI++ VC) | 96.9 | 96.6 | 99.7 | 88.9 | 90.0 | 94.4 | 99.2 | 21.6 | 12.1 | 11.0 | 44.4 | 22.2 | 3.459 |
| w/o HP prior | 97.6 | 95.8 | 99.0 | 91.8 | 86.8 | 94.7 | 91.2 | 12.9 | 2.7 | 2.2 | 0.0 | 9.5 | 18.919 |
| w/o conditional contact prob. | 98.2 | 97.0 | 99.7 | 91.0 | 91.3 | 95.9 | 99.1 | 20.5 | 19.2 | 25.2 | 15.4 | 15.8 | 1.811 |
| w/o left arm | 97.0 | 97.2 | 99.8 | 92.3 | 81.4 | 95.2 | 93.3 | 9.2 | 10.8 | 8.0 | 29.3 | 14.6 | 4.486 |
| w/o right arm | 97.6 | 95.2 | 99.8 | 91.9 | 90.4 | 96.5 | 97.3 | 16.9 | 10.1 | 20.5 | 34.3 | 22.9 | 3.270 |
| w/o torso | 97.9 | 97.5 | 99.7 | 91.8 | 95.1 | 95.5 | 98.2 | 20.8 | 19.0 | 17.6 | 40.0 | 20.0 | 1.838 |
| w/o legs | 97.8 | 97.7 | 99.7 | 92.4 | 91.0 | 96.0 | 98.4 | 20.2 | 14.8 | 16.3 | 28.6 | 21.4 | 3.027 |
| IMUHOI VC + our OT | 95.3 | 95.6 | 97.3 | 87.5 | 72.0 | 94.7 | 91.7 | 8.7 | 3.5 | 2.4 | 0.0 | 0.0 | 12.784 |
| IMUHOI (3-branch) | 95.9 | 94.9 | 97.3 | 86.5 | 87.8 | 93.4 | 97.6 | 15.2 | 6.2 | 1.7 | 0.0 | 0.0 | 8.568 |
| w/o pose prior only (suppl.) (pending) | – | – | – | – | – | – | – | – | – | – | – | – | – |

Difference to the full row, 95 % paired sequence-bootstrap CI (* = excludes 0):

| Variant | L-hand AP | R-hand AP | Obj-motion AP | L-hand P | L-hand R | R-hand P | R-hand R | Hard-neg FP | Hand onset F1 | Hand release F1 | Obj start F1 | Obj stop F1 | Hand over-seg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w/o HP prior | +0.6 [-1.2, +2.2] | -0.8 [-6.0, +2.3] | -0.7 [-2.9, +0.0] | +2.9 [+0.2, +7.0]* | -3.2 [-10.4, +4.5] | +0.3 [-0.3, +1.1] | -8.0 [-16.9, -0.7]* | -8.8 [-23.5, -0.7]* | -9.4 [-23.8, +1.6] | -8.8 [-19.3, -1.1]* | -44.4 [-66.7, +0.0] | -12.7 [-25.0, +0.0] | +15.459 [+2.533, +52.182]* |
| w/o conditional contact prob. | +1.2 [+0.2, +2.7]* | +0.5 [-0.2, +1.1] | +0.0 [-0.1, +0.3] | +2.1 [+0.1, +4.6]* | +1.3 [-4.6, +7.4] | +1.5 [-0.0, +4.9] | -0.1 [-0.5, +0.3] | -1.2 [-3.6, +0.0] | +7.1 [-3.8, +13.5] | +14.3 [-4.0, +32.2] | -29.1 [-53.0, +0.0] | -6.4 [-19.7, +2.1] | -1.649 [-6.729, +0.200] |
| w/o left arm | +0.1 [-1.1, +1.1] | +0.6 [-0.3, +1.3] | +0.0 [-0.1, +0.2] | +3.4 [+0.2, +8.3]* | -8.5 [-18.0, +1.7] | +0.8 [-0.7, +3.6] | -5.9 [-13.6, -0.4]* | -12.4 [-29.4, -1.0]* | -1.3 [-15.7, +7.7] | -3.0 [-15.6, +3.8] | -15.2 [-46.2, +40.0] | -7.6 [-17.9, +0.0] | +1.027 [-4.185, +5.959] |
| w/o right arm | +0.7 [-0.1, +1.9] | -1.4 [-4.1, +0.3] | +0.1 [-0.0, +0.6] | +3.0 [+0.2, +7.1]* | +0.5 [-3.0, +5.9] | +2.2 [-0.0, +6.2] | -1.9 [-3.3, -0.7]* | -4.7 [-12.8, +0.0] | -2.0 [-14.9, +3.8] | +9.5 [-5.6, +23.4] | -10.2 [-38.1, +28.6] | +0.6 [-10.5, +6.3] | -0.189 [-4.819, +2.970] |
| w/o torso | +1.0 [+0.2, +2.3]* | +1.0 [+0.0, +2.4]* | -0.0 [-0.1, +0.0] | +2.9 [-0.1, +8.0] | +5.2 [-0.4, +12.5] | +1.2 [-0.0, +3.9] | -1.0 [-1.8, -0.3]* | -0.9 [-2.6, +0.0] | +6.9 [-7.8, +16.6] | +6.7 [-6.8, +17.7] | -4.4 [-16.7, +0.0] | -2.2 [-8.3, +0.0] | -1.622 [-8.157, +1.029] |
| w/o legs | +0.8 [-0.0, +2.1] | +1.2 [-0.2, +2.8] | +0.0 [-0.1, +0.2] | +3.6 [+0.1, +8.8]* | +1.1 [-2.4, +6.2] | +1.7 [-0.1, +5.6] | -0.8 [-1.9, -0.1]* | -1.4 [-4.2, +0.0] | +2.6 [-3.3, +6.8] | +5.4 [-8.0, +20.2] | -15.9 [-34.7, +0.0] | -0.8 [-9.3, +6.7] | -0.432 [-2.601, +0.934] |
| IMUHOI VC + our OT | -1.6 [-4.0, +0.0] | -1.0 [-3.7, +0.7] | -2.4 [-9.1, +0.0] | -1.4 [-7.8, +3.7] | -18.0 [-30.0, -4.6]* | +0.3 [-0.0, +0.7] | -7.5 [-16.8, -1.2]* | -12.9 [-31.2, -0.7]* | -8.6 [-25.7, +1.8] | -8.6 [-20.4, -0.5]* | -44.4 [-66.7, +0.0] | -22.2 [-33.3, +0.0] | +9.324 [+2.733, +28.136]* |
| IMUHOI (3-branch) | -1.1 [-3.4, +0.3] | -1.7 [-5.2, +0.2] | -2.4 [-8.6, +0.0] | -2.4 [-6.7, +0.1] | -2.2 [-10.5, +6.0] | -0.9 [-3.3, +0.2] | -1.6 [-4.3, +0.0] | -6.4 [-20.0, +0.8] | -5.9 [-20.3, +0.9] | -9.2 [-20.6, -1.2]* | -44.4 [-66.7, +0.0] | -22.2 [-33.3, +0.0] | +5.108 [+1.493, +16.650]* |

## Sources

- runs: `outputs/IMUHOI++/RNN_cano/vc_ablation_imhd_20261101/<variant>/` (VC `vc/`, pipeline `pipeline/`, per-frame `probs/`, `records.json`, `eval_dump.json`)
- published pipeline (full row): `outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/imhd/proposed/v2_armrot_biclose/eval_imhd_best.json`
- script: `scripts/vc_probe/summarize_vc_ablation.py`
