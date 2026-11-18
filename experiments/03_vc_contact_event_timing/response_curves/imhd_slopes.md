# Peak slope of the mean response curve: IMHD test (unified 7/3 protocol)

Steepest 5-point least-squares slope (probability per frame) within [-10, +15] frames of the GT event.
95 % CI: sequence bootstrap; ratio = IMUHOI++ / other, paired (> 1 = IMUHOI++ steeper; bold = CI excludes 1).
_italic_ = events from fewer than 10 sequences: the sequence bootstrap has too few clusters, no significance claimed.

| event | GT events (seqs) | IMUHOI++ | IMUHOI++ w/ IMUHOI VC | IMUHOI | ratio vs IMUHOI++ w/ IMUHOI VC | ratio vs IMUHOI |
|---|---|---|---|---|---|---|
| hand contact onset | 37 (9) | +0.019 [+0.004, +0.046] @ -2 f | +0.012 [+0.004, +0.043] @ +10 f | +0.017 [+0.006, +0.036] @ +15 f | _1.66 [0.18, 4.45]_ | _1.10 [0.36, 1.82]_ |
| hand contact offset | 36 (9) | -0.028 [-0.048, -0.009] @ +5 f | -0.026 [-0.053, -0.013] @ +11 f | -0.016 [-0.030, -0.006] @ +5 f | _1.06 [0.31, 1.95]_ | _1.76 [0.57, 3.13]_ |
| object motion onset | 11 (2), 884/1000 draws | +0.046 [+0.014, +0.067] @ -3 f | +0.009 [+0.001, +0.014] @ -10 f | +0.006 [+0.001, +0.010] @ +1 f | _5.11 [4.79, 19.01]_ | _7.21 [6.61, 22.04]_ |
| object motion offset | 11 (2), 884/1000 draws | -0.019 [-0.027, -0.007] @ -3 f | -0.006 [-0.010, -0.001] @ +11 f | -0.011 [-0.016, -0.000] @ -3 f | _3.04 [2.68, 11.52]_ | _1.82 [1.64, 15.39]_ |

Runs: `IMUHOI` = `outputs/IMUHOI++/RNN_cano/vc_ablation_imuhoi3b_20261104/imhd/probs`; `IMUHOI++ w/ IMUHOI VC` = `outputs/IMUHOI++/RNN_cano/vc_ablation_imhd_20261101/imuhoivc/probs`; `IMUHOI++` = `outputs/IMUHOI++/RNN_cano/vc_ablation_imhd_20261101/full/probs`
