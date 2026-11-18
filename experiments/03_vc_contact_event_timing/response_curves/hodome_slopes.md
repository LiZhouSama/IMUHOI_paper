# Peak slope of the mean response curve: HODOME test (unified 7/3 protocol)

Steepest 5-point least-squares slope (probability per frame) within [-10, +15] frames of the GT event.
95 % CI: sequence bootstrap; ratio = IMUHOI++ / other, paired (> 1 = IMUHOI++ steeper; bold = CI excludes 1).
_italic_ = events from fewer than 10 sequences: the sequence bootstrap has too few clusters, no significance claimed.

| event | GT events (seqs) | IMUHOI++ | IMUHOI++ w/ IMUHOI VC | IMUHOI | ratio vs IMUHOI++ w/ IMUHOI VC | ratio vs IMUHOI |
|---|---|---|---|---|---|---|
| hand contact onset | 193 (35) | +0.050 [+0.042, +0.063] @ +1 f | +0.032 [+0.028, +0.042] @ +1 f | +0.033 [+0.029, +0.042] @ +1 f | **1.54 [1.25, 1.76]** | **1.50 [1.22, 1.74]** |
| hand contact offset | 155 (34) | -0.054 [-0.066, -0.045] @ +2 f | -0.026 [-0.036, -0.021] @ +1 f | -0.026 [-0.038, -0.022] @ +2 f | **2.11 [1.50, 2.72]** | **2.05 [1.38, 2.52]** |
| object motion onset | 148 (33) | +0.053 [+0.042, +0.068] @ +0 f | +0.039 [+0.029, +0.055] @ +3 f | +0.037 [+0.027, +0.053] @ +3 f | **1.35 [1.13, 1.67]** | **1.41 [1.17, 1.79]** |
| object motion offset | 127 (27) | -0.036 [-0.049, -0.026] @ +1 f | -0.013 [-0.019, -0.010] @ +5 f | -0.014 [-0.023, -0.009] @ +8 f | **2.85 [1.79, 3.72]** | **2.50 [1.53, 3.92]** |

Runs: `IMUHOI` = `outputs/IMUHOI++/RNN_cano/vc_ablation_imuhoi3b_20261104/hodome/probs`; `IMUHOI++ w/ IMUHOI VC` = `outputs/IMUHOI++/RNN_cano/vc_ablation_hodome_20261101/imuhoivc/probs`; `IMUHOI++` = `outputs/IMUHOI++/RNN_cano/vc_ablation_hodome_20261101/full/probs`
