# Peak slope of the mean response curve: BEHAVE test (unified 7/3 protocol)

Steepest 5-point least-squares slope (probability per frame) within [-10, +15] frames of the GT event.
95 % CI: sequence bootstrap; ratio = IMUHOI++ / other, paired (> 1 = IMUHOI++ steeper; bold = CI excludes 1).
_italic_ = events from fewer than 10 sequences: the sequence bootstrap has too few clusters, no significance claimed.

| event | GT events (seqs) | IMUHOI++ | IMUHOI++ w/ IMUHOI VC | IMUHOI | ratio vs IMUHOI++ w/ IMUHOI VC | ratio vs IMUHOI |
|---|---|---|---|---|---|---|
| hand contact onset | 327 (54) | +0.031 [+0.028, +0.040] @ +0 f | +0.034 [+0.027, +0.043] @ +1 f | +0.035 [+0.030, +0.045] @ +0 f | 0.92 [0.75, 1.24] | 0.91 [0.78, 1.10] |
| hand contact offset | 326 (54) | -0.050 [-0.061, -0.040] @ +3 f | -0.032 [-0.040, -0.025] @ +4 f | -0.025 [-0.036, -0.022] @ +9 f | **1.58 [1.29, 1.87]** | **1.95 [1.54, 2.16]** |
| object motion onset | 318 (46) | +0.055 [+0.043, +0.068] @ +0 f | +0.054 [+0.044, +0.066] @ +3 f | +0.056 [+0.043, +0.071] @ +2 f | 1.02 [0.78, 1.25] | 0.97 [0.78, 1.19] |
| object motion offset | 318 (46) | -0.046 [-0.057, -0.036] @ +1 f | -0.041 [-0.050, -0.032] @ +1 f | -0.044 [-0.055, -0.033] @ +1 f | 1.13 [0.89, 1.48] | 1.05 [0.86, 1.33] |

Runs: `IMUHOI` = `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/probs/imuhoi/behave/probs`; `IMUHOI++ w/ IMUHOI VC` = `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/vc/behave/imuhoivc/probs`; `IMUHOI++` = `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/vc/behave/full/probs`
