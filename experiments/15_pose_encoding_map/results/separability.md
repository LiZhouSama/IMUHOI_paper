# Separability of GT interaction labels (cross-subject k-NN balanced accuracy)

Sliding-window test frames, at most 1500 frames per class (>= 5 frames apart within a sequence), standardized PCA-32, k = 15, neighbours from other subjects only. A class needs 200 sampled frames (100 for the contact phases) from 3 sequences. Untrained encoder: mean over five initialisations.

## Contact configuration (the state the VC predicts)

| dataset | classes (frames per class) | chance | pose encoding | encoder input | untrained encoder (range) | posture only | encoding - input [95 % CI] | encoding - untrained [95 % CI] | linear probe: encoding / input / untrained |
|---|---|---|---|---|---|---|---|---|---|
| OMOMO | no contact / left hand / right hand / both hands (1500, 1500, 1500, 1500) | 0.250 | 0.860 | 0.653 | 0.581 (0.562-0.597) | 0.700 | +0.206 [+0.190, +0.223] | +0.279 [+0.266, +0.292] | 0.860 / 0.678 / 0.597 |
| IMHD | left hand / right hand / both hands (1176, 733, 1500; dropped: no contact (155)) | 0.333 | 0.755 | 0.566 | 0.527 (0.521-0.534) | 0.585 | +0.188 [+0.128, +0.239] | +0.227 [+0.141, +0.290] | 0.742 / 0.582 / 0.550 |
| BEHAVE | no contact / left hand / right hand / both hands (1500, 1500, 1500, 1500) | 0.250 | 0.639 | 0.513 | 0.418 (0.408-0.435) | 0.584 | +0.126 [+0.102, +0.151] | +0.220 [+0.190, +0.252] | 0.638 / 0.540 / 0.448 |
| HODOME | no contact / left hand / right hand / both hands (1500, 764, 1500, 1500) | 0.250 | 0.578 | 0.448 | 0.423 (0.396-0.437) | 0.519 | +0.131 [+0.099, +0.160] | +0.155 [+0.122, +0.183] | 0.587 / 0.452 / 0.428 |
| PAHOI | no contact / left hand / right hand / both hands (788, 524, 383, 961) | 0.250 | 0.856 | 0.654 | 0.605 (0.566-0.631) | 0.637 | +0.202 [+0.161, +0.238] | +0.252 [+0.218, +0.281] | 0.844 / 0.682 / 0.592 |

## Contact phase

| dataset | classes (frames per class) | chance | pose encoding | encoder input | untrained encoder (range) | posture only | encoding - input [95 % CI] | encoding - untrained [95 % CI] | linear probe: encoding / input / untrained |
|---|---|---|---|---|---|---|---|---|---|
| OMOMO | idle / approach / onset / hold / release / post-release (1500, 230, 334, 1500, 1500, 1500) | 0.167 | 0.640 | 0.484 | 0.457 (0.445-0.482) | 0.405 | +0.155 [+0.135, +0.173] | +0.183 [+0.167, +0.199] | 0.643 / 0.503 / 0.478 |
| IMHD | idle / hold (113, 1500; dropped: approach (27), onset (25), release (28), post-release (27)) | 0.500 | 0.420 | 0.475 | 0.477 (0.441-0.524) | 0.467 | -0.055 [-0.275, +0.009] | -0.057 [-0.183, +0.000] | 0.471 / 0.479 / 0.482 |
| BEHAVE | idle / approach / onset / hold / release / post-release (1500, 426, 445, 1500, 462, 435) | 0.167 | 0.356 | 0.312 | 0.284 (0.269-0.294) | 0.292 | +0.045 [+0.024, +0.068] | +0.073 [+0.053, +0.093] | 0.371 / 0.327 / 0.321 |
| HODOME | idle / approach / onset / hold / release / post-release (1500, 188, 189, 1500, 134, 120) | 0.167 | 0.430 | 0.393 | 0.350 (0.334-0.375) | 0.324 | +0.037 [-0.006, +0.075] | +0.081 [+0.054, +0.106] | 0.422 / 0.428 / 0.388 |
| PAHOI | idle / onset / hold / release / post-release (503, 155, 1435, 295, 291; dropped: approach (41)) | 0.200 | 0.715 | 0.683 | 0.677 (0.666-0.689) | 0.556 | +0.033 [+0.005, +0.060] | +0.038 [+0.014, +0.060] | 0.647 / 0.574 / 0.583 |

## Motion mode of the hand-contact frames (control: not a training target)

| dataset | classes (frames per class) | chance | pose encoding | encoder input | untrained encoder (range) | posture only | encoding - input [95 % CI] | encoding - untrained [95 % CI] | linear probe: encoding / input / untrained |
|---|---|---|---|---|---|---|---|---|---|
| OMOMO | lift_carry / push_drag / tilted_drag (1500, 1500, 1500; dropped: swing (36)) | 0.333 | 0.627 | 0.627 | 0.604 (0.596-0.618) | 0.584 | -0.000 [-0.018, +0.018] | +0.023 [+0.007, +0.038] | 0.633 / 0.597 / 0.590 |
| IMHD | lift_carry / swing (1500, 1500; dropped: sit_ride (134)) | 0.500 | 0.475 | 0.465 | 0.402 (0.386-0.416) | 0.419 | +0.010 [-0.077, +0.085] | +0.072 [-0.031, +0.160] | 0.357 / 0.422 / 0.365 |
| BEHAVE | lift_carry / push_drag / tilted_drag / sit_ride (1500, 1073, 517, 211) | 0.250 | 0.608 | 0.618 | 0.489 (0.460-0.540) | 0.558 | -0.010 [-0.058, +0.048] | +0.119 [+0.034, +0.164] | 0.555 / 0.542 / 0.476 |
| HODOME | lift_carry / tilted_drag (1500, 669; dropped: swing (264)) | 0.500 | 0.742 | 0.705 | 0.658 (0.638-0.688) | 0.709 | +0.038 [-0.061, +0.107] | +0.085 [+0.033, +0.127] | 0.723 / 0.612 / 0.674 |
| PAHOI | fewer than two usable classes (dropped: push_drag, tilted_drag) | | | | | | | | |
