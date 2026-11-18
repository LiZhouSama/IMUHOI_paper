# Peak slope of the mean response curve: OMOMO test (unified 7/3 protocol)

Steepest 5-point least-squares slope (probability per frame) within [-10, +15] frames of the GT event.
95 % CI: sequence bootstrap; ratio = IMUHOI++ / other, paired (> 1 = IMUHOI++ steeper; bold = CI excludes 1).
_italic_ = events from fewer than 10 sequences: the sequence bootstrap has too few clusters, no significance claimed.

| event | GT events (seqs) | IMUHOI++ | IMUHOI++ w/ IMUHOI VC | IMUHOI | ratio vs IMUHOI++ w/ IMUHOI VC | ratio vs IMUHOI |
|---|---|---|---|---|---|---|
| hand contact onset | 112 (85) | +0.075 [+0.060, +0.094] @ -1 f | +0.075 [+0.059, +0.095] @ +0 f | +0.079 [+0.061, +0.100] @ +0 f | 1.00 [0.85, 1.23] | 0.96 [0.78, 1.20] |
| hand contact offset | 573 (376) | -0.121 [-0.130, -0.113] @ +1 f | -0.098 [-0.108, -0.088] @ +1 f | -0.096 [-0.106, -0.088] @ +1 f | **1.23 [1.13, 1.37]** | **1.25 [1.14, 1.37]** |
| object motion onset | 201 (126) | +0.161 [+0.146, +0.178] @ -1 f | +0.158 [+0.139, +0.176] @ +1 f | +0.125 [+0.106, +0.144] @ +1 f | 1.02 [0.94, 1.11] | **1.29 [1.15, 1.49]** |
| object motion offset | 427 (346) | -0.160 [-0.170, -0.150] @ +1 f | -0.124 [-0.136, -0.111] @ +1 f | -0.114 [-0.126, -0.102] @ +1 f | **1.29 [1.20, 1.41]** | **1.40 [1.31, 1.53]** |

Runs: `IMUHOI` = `outputs/IMUHOI++/RNN_cano/vc_ablation_imuhoi3b_20261104/omomo/probs`; `IMUHOI++ w/ IMUHOI VC` = `outputs/IMUHOI++/RNN_cano/vc_ablation_omomo_20261030/imuhoivc/probs`; `IMUHOI++` = `outputs/IMUHOI++/RNN_cano/vc_ablation_omomo_20261030/full/probs`
