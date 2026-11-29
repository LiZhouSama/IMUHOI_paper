# Peak slope of the mean response curve: HODOME test (unified 7/3 protocol)

Steepest 5-point least-squares slope (probability per frame) within [-10, +15] frames of the GT event.
95 % CI: sequence bootstrap; ratio = IMUHOI++ / other, paired (> 1 = IMUHOI++ steeper; bold = CI excludes 1).
_italic_ = events from fewer than 10 sequences: the sequence bootstrap has too few clusters, no significance claimed.

| event | GT events (seqs) | IMUHOI++ | IMUHOI++ w/ IMUHOI VC | IMUHOI | ratio vs IMUHOI++ w/ IMUHOI VC | ratio vs IMUHOI |
|---|---|---|---|---|---|---|
| hand contact onset | 193 (35) | +0.046 [+0.039, +0.059] @ +1 f | +0.033 [+0.029, +0.043] @ +2 f | +0.033 [+0.028, +0.042] @ +1 f | **1.38 [1.11, 1.65]** | **1.38 [1.15, 1.64]** |
| hand contact offset | 155 (34) | -0.056 [-0.070, -0.044] @ +1 f | -0.030 [-0.042, -0.026] @ +1 f | -0.025 [-0.035, -0.021] @ +2 f | **1.84 [1.28, 2.22]** | **2.24 [1.55, 2.71]** |
| object motion onset | 148 (33) | +0.050 [+0.038, +0.067] @ -1 f | +0.040 [+0.028, +0.057] @ +3 f | +0.039 [+0.029, +0.055] @ +3 f | **1.24 [1.04, 1.61]** | **1.28 [1.09, 1.60]** |
| object motion offset | 127 (27) | -0.037 [-0.049, -0.027] @ +0 f | -0.016 [-0.025, -0.010] @ +4 f | -0.013 [-0.022, -0.009] @ +8 f | **2.28 [1.50, 3.28]** | **2.83 [1.45, 4.17]** |

Runs: `IMUHOI` = `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/probs/imuhoi/hodome/probs`; `IMUHOI++ w/ IMUHOI VC` = `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/vc/hodome/imuhoivc/probs`; `IMUHOI++` = `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/vc/hodome/full/probs`
