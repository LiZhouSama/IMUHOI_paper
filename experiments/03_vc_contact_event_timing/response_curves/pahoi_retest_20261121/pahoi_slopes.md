# Peak slope of the mean response curve: PAHOI test (unified 7/3 protocol)

Steepest 5-point least-squares slope (probability per frame) within [-10, +15] frames of the GT event.
95 % CI: sequence bootstrap; ratio = IMUHOI++ / other, paired (> 1 = IMUHOI++ steeper; bold = CI excludes 1).
_italic_ = events from fewer than 10 sequences: the sequence bootstrap has too few clusters, no significance claimed.

| event | GT events (seqs) | IMUHOI++ | IMUHOI++ w/ IMUHOI VC | IMUHOI | ratio vs IMUHOI++ w/ IMUHOI VC | ratio vs IMUHOI |
|---|---|---|---|---|---|---|
| hand contact onset | 14 (12) | +0.058 [+0.054, +0.141] @ +3 f | +0.049 [+0.025, +0.106] @ -4 f | +0.049 [+0.034, +0.102] @ +1 f | 1.19 [0.89, 3.70] | 1.19 [0.84, 2.84] |
| hand contact offset | 117 (72) | -0.115 [-0.142, -0.098] @ +1 f | -0.097 [-0.118, -0.083] @ +1 f | -0.102 [-0.117, -0.088] @ +1 f | 1.18 [0.96, 1.46] | 1.13 [0.95, 1.41] |
| object motion onset | 2 (2), 869/1000 draws | +0.128 [+0.112, +0.257] @ -9 f | +0.001 [-0.000, +0.001] @ -10 f | -0.000 [-0.000, +0.000] @ -10 f | _199.44 [-1648.32, 465.83]_ | _-5368.88 [-5366.20, 2202.61]_ |
| object motion offset | 65 (65) | -0.158 [-0.185, -0.132] @ +1 f | -0.131 [-0.152, -0.111] @ +1 f | -0.132 [-0.149, -0.116] @ +1 f | 1.21 [0.98, 1.48] | 1.19 [0.99, 1.42] |

Runs: `IMUHOI` = `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/probs/imuhoi/pahoi/probs`; `IMUHOI++ w/ IMUHOI VC` = `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/vc/pahoi/imuhoivc/probs`; `IMUHOI++` = `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/vc/pahoi/full/probs`
