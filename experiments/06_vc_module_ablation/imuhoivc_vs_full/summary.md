# VC ablation: contact-metric panel (2026-11-04)

Same runs and frames as `summarize_vc_ablation.py` (online published frames, thresholds hand 0.15 / object
motion 0.5, best joint checkpoint, seed-42 test noise). Cells: advantage of the full model over the
ablated row (positive = full better; percentage points for scores and rates, cm for errors, switches per
hand-minute for flicker), in parentheses the relative change of the error (1 - score, or the rate) when the
component is removed; ▲ / ▼ = 95 % paired sequence-bootstrap CI excludes 0 in favour of / against the full
model. One training seed per row: the bootstrap covers test-set sampling only.

## Values of the full model

| Metric | OMOMO | BEHAVE | IMHD | PAHOI | HODome |
|---|---|---|---|---|---|
| Frame F1, L hand | 95.5 | 83.8 | 87.7 | 94.1 | 92.1 |
| Frame F1, R hand | 95.8 | 84.5 | 96.5 | 93.5 | 92.7 |
| Frame F1, object motion | 98.1 | 92.2 | 70.8 | 96.3 | 94.0 |
| Frame accuracy, L hand | 95.7 | 89.0 | 91.1 | 94.7 | 94.3 |
| Frame accuracy, R hand | 95.4 | 89.8 | 95.5 | 94.6 | 94.2 |
| Frame accuracy, object motion | 97.5 | 93.8 | 93.2 | 94.9 | 97.1 |
| Joint-state accuracy (L, R, obj) | 90.7 | 79.8 | 81.8 | 88.7 | 88.6 |
| AP, L hand | 99.2 | 93.3 | 96.9 | 98.8 | 97.9 |
| AP, R hand | 99.3 | 95.1 | 96.6 | 98.9 | 98.8 |
| Segmental F1@10, hands | 86.5 | 47.4 | 37.1 | 84.6 | 51.8 |
| Segmental F1@25, hands | 86.2 | 44.1 | 37.1 | 84.6 | 50.9 |
| Segmental F1@50, hands | 83.3 | 34.8 | 29.0 | 82.6 | 46.1 |
| Segmental F1@50, object motion | 93.3 | 54.4 | 73.5 | 85.4 | 55.7 |
| Edit score, hands | 89.8 | 50.5 | 55.4 | 88.1 | 50.1 |
| Edit score, object motion | 94.9 | 75.6 | 95.1 | 84.5 | 75.5 |
| Boundary-band accuracy ±15 f, hands | 89.1 | 67.4 | 58.7 | 85.6 | 73.0 |
| Boundary-band accuracy ±15 f, object motion | 93.4 | 79.0 | 60.2 | 87.3 | 82.4 |
| False contact before onset (15 f) | 16.0 | 34.9 | 61.3 | 20.6 | 34.9 |
| Missed contact after onset (15 f) | 6.2 | 28.9 | 26.1 | 13.7 | 14.4 |
| Missed contact before release (15 f) | 4.0 | 14.5 | 0.0 | 8.2 | 5.3 |
| Lingering contact after release (15 f) | 19.6 | 52.8 | 85.9 | 15.5 | 55.0 |
| Hard-negative FP (object moving, hand free) | 35.2 | 52.0 | 21.6 | 17.7 | 45.2 |
| Event F1 ±10 f, hands, all transitions | 80.8 | 30.2 | 18.5 | 77.5 | 36.7 |
| Event F1 ±10 f, object motion, all transitions | 91.0 | 52.0 | 29.0 | 80.9 | 49.7 |
| Event F1 ±10 f, hands, A1 region | 56.2 | 29.6 | 11.5 | 54.6 | 36.4 |
| Spurious contact switches / hand-min | 5.78 | 17.30 | 9.23 | 6.01 | 9.98 |
| Over-segmentation, hands (A1 region) | 2.91 | 2.98 | 3.46 | 4.09 | 2.51 |
| Object error (cm) | 13.34 | 22.93 | 32.69 | 9.95 | 26.66 |
| HOI error (cm) | 10.48 | 17.19 | 17.23 | 8.06 | 17.99 |

## IMUHOI VC + our OT

| Metric | OMOMO | BEHAVE | IMHD | PAHOI | HODome | ▲ / ▼ | median z |
|---|---|---|---|---|---|---|---|
| Frame F1, L hand | +4.9 (+109%) ▲ | +4.3 (+27%) ▲ | +14.4 (+117%) ▲ | +2.9 (+49%) | +4.8 (+61%) ▲ | 4 / 0 | +3.2 |
| Frame F1, R hand | +4.9 (+115%) ▲ | +4.7 (+30%) ▲ | +3.7 (+108%) ▲ | +0.3 (+5%) | +3.4 (+47%) ▲ | 4 / 0 | +3.1 |
| Frame F1, object motion | +3.1 (+167%) ▲ | +3.3 (+42%) ▲ | +1.3 (+4%) | +1.2 (+32%) ▲ | +5.4 (+90%) ▲ | 4 / 0 | +3.5 |
| Frame accuracy, L hand | +4.8 (+110%) ▲ | +5.2 (+47%) ▲ | +16.0 (+179%) ▲ | +0.7 (+14%) | +3.3 (+57%) ▲ | 4 / 0 | +3.7 |
| Frame accuracy, R hand | +5.2 (+114%) ▲ | +4.4 (+43%) ▲ | +3.7 (+82%) ▲ | +0.4 (+7%) | +3.7 (+64%) ▲ | 4 / 0 | +3.3 |
| Frame accuracy, object motion | +4.2 (+169%) ▲ | +3.8 (+61%) ▲ | +4.4 (+64%) ▲ | +1.7 (+33%) ▲ | +3.6 (+121%) ▲ | 5 / 0 | +3.6 |
| Joint-state accuracy (L, R, obj) | +8.9 (+96%) ▲ | +8.6 (+43%) ▲ | +16.3 (+89%) ▲ | +2.5 (+22%) ▲ | +5.3 (+47%) ▲ | 5 / 0 | +4.0 |
| AP, L hand | +2.0 (+240%) ▲ | +3.3 (+49%) ▲ | +1.6 (+52%) | +2.8 (+239%) | +1.7 (+80%) ▲ | 3 / 0 | +2.7 |
| AP, R hand | +2.1 (+288%) ▲ | +2.6 (+53%) ▲ | +1.0 (+29%) | +2.3 (+203%) | +1.0 (+81%) ▲ | 3 / 0 | +1.8 |
| Segmental F1@10, hands | +25.5 (+189%) ▲ | +26.3 (+50%) ▲ | +22.4 (+36%) ▲ | +1.1 (+7%) | +7.0 (+15%) ▲ | 4 / 0 | +2.1 |
| Segmental F1@25, hands | +26.1 (+189%) ▲ | +25.8 (+46%) ▲ | +25.9 (+41%) ▲ | +1.5 (+10%) | +8.4 (+17%) ▲ | 4 / 0 | +2.5 |
| Segmental F1@50, hands | +27.8 (+167%) ▲ | +21.9 (+34%) ▲ | +21.3 (+30%) ▲ | +0.6 (+3%) | +10.0 (+19%) ▲ | 4 / 0 | +3.0 |
| Segmental F1@50, object motion | +26.9 (+403%) ▲ | +21.9 (+48%) ▲ | +57.0 (+215%) ▲ | +2.7 (+19%) | +27.9 (+63%) ▲ | 4 / 0 | +5.8 |
| Edit score, hands | +21.7 (+214%) ▲ | +27.5 (+55%) ▲ | +23.3 (+52%) ▲ | -1.1 (-9%) | +2.7 (+5%) | 3 / 0 | +2.7 |
| Edit score, object motion | +29.1 (+574%) ▲ | +30.8 (+126%) ▲ | +27.4 (+560%) ▲ | +2.8 (+18%) | +13.4 (+55%) ▲ | 4 / 0 | +2.9 |
| Boundary-band accuracy ±15 f, hands | +8.4 (+77%) ▲ | +6.7 (+20%) ▲ | +8.5 (+20%) ▲ | +2.0 (+14%) | +6.7 (+25%) ▲ | 4 / 0 | +5.7 |
| Boundary-band accuracy ±15 f, object motion | +7.3 (+111%) ▲ | +9.1 (+43%) ▲ | +9.7 (+24%) | +2.6 (+20%) ▲ | +11.0 (+62%) ▲ | 4 / 0 | +6.6 |
| False contact before onset (15 f) | -2.5 (-15%) ▼ | -0.5 (-1%) | -16.8 (-27%) ▼ | +2.7 (+13%) | -0.8 (-2%) | 0 / 2 | -0.3 |
| Missed contact after onset (15 f) | +12.7 (+203%) ▲ | +7.9 (+27%) ▲ | +30.2 (+115%) ▲ | -0.9 (-6%) | +6.2 (+43%) ▲ | 4 / 0 | +3.4 |
| Missed contact before release (15 f) | +0.7 (+17%) | +2.1 (+14%) | +24.2 ▲ | +1.3 (+16%) | -0.5 (-9%) | 1 / 0 | +0.8 |
| Lingering contact after release (15 f) | +20.7 (+106%) ▲ | +17.4 (+33%) ▲ | -13.2 (-15%) | +4.8 (+31%) ▲ | +24.1 (+44%) ▲ | 4 / 0 | +5.4 |
| Hard-negative FP (object moving, hand free) | -8.3 (-23%) ▼ | -3.1 (-6%) | -12.9 (-60%) ▼ | -0.4 (-2%) | +0.2 (+0%) | 0 / 2 | -0.8 |
| Event F1 ±10 f, hands, all transitions | +28.9 (+150%) ▲ | +18.3 (+26%) ▲ | +14.5 (+18%) ▲ | +1.3 (+6%) | +12.3 (+19%) ▲ | 4 / 0 | +4.6 |
| Event F1 ±10 f, object motion, all transitions | +29.3 (+325%) ▲ | +22.4 (+47%) ▲ | +29.0 (+41%) | +3.7 (+19%) | +22.9 (+46%) ▲ | 3 / 0 | +5.3 |
| Event F1 ±10 f, hands, A1 region | +23.9 (+55%) ▲ | +18.0 (+26%) ▲ | +8.6 (+10%) | +4.2 (+9%) | +12.2 (+19%) ▲ | 3 / 0 | +4.5 |
| Spurious contact switches / hand-min | +15.54 (+269%) ▲ | +39.17 (+226%) ▲ | +25.81 (+280%) ▲ | +0.12 (+2%) | +3.61 (+36%) ▲ | 4 / 0 | +2.7 |
| Over-segmentation, hands (A1 region) | +4.38 ▲ | +5.47 ▲ | +9.32 ▲ | +0.45 | +0.55 ▲ | 4 / 0 | +2.2 |
| Object error (cm) | +0.64 (+5%) ▲ | +2.96 (+13%) ▲ | +1.58 (+5%) | -0.01 (-0%) | +1.55 (+6%) | 2 / 0 | +1.8 |
| HOI error (cm) | +0.18 (+2%) | +1.75 (+10%) ▲ | +2.89 (+17%) | -0.18 (-2%) | -0.25 (-1%) | 1 / 0 | +1.3 |

## Sources

- per-frame probabilities: `outputs/IMUHOI++/RNN_cano/vc_ablation_{omomo_20261030,behave_20261031,{imhd,pahoi,hodome}_20261101}/<variant>/probs/`
- script: `scripts/vc_probe/contact_metric_panel.py`
