# Peak slope of the mean response curve: BEHAVE test (unified 7/3 protocol)

Steepest 5-point least-squares slope (probability per frame) within [-10, +15] frames of the GT event.
95 % CI: sequence bootstrap; ratio = IMUHOI++ / other, paired (> 1 = IMUHOI++ steeper; bold = CI excludes 1).
_italic_ = events from fewer than 10 sequences: the sequence bootstrap has too few clusters, no significance claimed.

| event | GT events (seqs) | IMUHOI++ | IMUHOI++ w/ IMUHOI VC | IMUHOI | ratio vs IMUHOI++ w/ IMUHOI VC | ratio vs IMUHOI |
|---|---|---|---|---|---|---|
| hand contact onset | 327 (54) | +0.029 [+0.025, +0.037] @ -3 f | +0.029 [+0.025, +0.038] @ +0 f | +0.032 [+0.029, +0.043] @ -1 f | 1.00 [0.83, 1.23] | 0.89 [0.74, 1.06] |
| hand contact offset | 326 (54) | -0.049 [-0.061, -0.041] @ +3 f | -0.030 [-0.040, -0.023] @ +6 f | -0.025 [-0.034, -0.022] @ +5 f | **1.65 [1.30, 2.02]** | **1.97 [1.56, 2.18]** |
| object motion onset | 318 (46) | +0.053 [+0.041, +0.067] @ +0 f | +0.043 [+0.033, +0.057] @ +2 f | +0.056 [+0.042, +0.070] @ +2 f | 1.23 [0.94, 1.56] | 0.95 [0.77, 1.17] |
| object motion offset | 318 (46) | -0.046 [-0.058, -0.037] @ +1 f | -0.034 [-0.049, -0.022] @ +1 f | -0.044 [-0.054, -0.033] @ +1 f | 1.37 [0.98, 1.94] | 1.06 [0.85, 1.33] |

Runs: `IMUHOI` = `outputs/IMUHOI++/RNN_cano/vc_ablation_imuhoi3b_20261104/behave/probs`; `IMUHOI++ w/ IMUHOI VC` = `outputs/IMUHOI++/RNN_cano/vc_ablation_behave_20261031/imuhoivc/probs`; `IMUHOI++` = `outputs/IMUHOI++/RNN_cano/vc_ablation_behave_20261031/full/probs`
