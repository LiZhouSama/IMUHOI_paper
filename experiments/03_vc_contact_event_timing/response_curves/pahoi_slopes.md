# Peak slope of the mean response curve: PAHOI test (unified 7/3 protocol)

Steepest 5-point least-squares slope (probability per frame) within [-10, +15] frames of the GT event.
95 % CI: sequence bootstrap; ratio = IMUHOI++ / other, paired (> 1 = IMUHOI++ steeper; bold = CI excludes 1).
_italic_ = events from fewer than 10 sequences: the sequence bootstrap has too few clusters, no significance claimed.

| event | GT events (seqs) | IMUHOI++ | IMUHOI++ w/ IMUHOI VC | IMUHOI | ratio vs IMUHOI++ w/ IMUHOI VC | ratio vs IMUHOI |
|---|---|---|---|---|---|---|
| hand contact onset | 11 (10) | +0.112 [+0.065, +0.188] @ +1 f | +0.059 [+0.033, +0.117] @ +1 f | +0.058 [+0.044, +0.114] @ +1 f | 1.90 [0.99, 3.10] | 1.92 [0.96, 2.72] |
| hand contact offset | 116 (73) | -0.109 [-0.130, -0.094] @ +1 f | -0.112 [-0.132, -0.093] @ +1 f | -0.105 [-0.122, -0.092] @ +2 f | 0.98 [0.82, 1.22] | 1.04 [0.89, 1.21] |
| object motion onset | 7 (6), 997/1000 draws | +0.069 [+0.036, +0.147] @ +2 f | +0.051 [+0.011, +0.181] @ +2 f | +0.048 [+0.002, +0.153] @ +1 f | _1.36 [0.31, 7.54]_ | _1.42 [0.15, 8.60]_ |
| object motion offset | 66 (66) | -0.140 [-0.163, -0.117] @ +1 f | -0.143 [-0.165, -0.119] @ +1 f | -0.130 [-0.149, -0.111] @ +1 f | 0.98 [0.82, 1.17] | 1.07 [0.89, 1.31] |

Runs: `IMUHOI` = `outputs/IMUHOI++/RNN_cano/vc_ablation_imuhoi3b_20261104/pahoi/probs`; `IMUHOI++ w/ IMUHOI VC` = `outputs/IMUHOI++/RNN_cano/vc_ablation_pahoi_20261101/imuhoivc/probs`; `IMUHOI++` = `outputs/IMUHOI++/RNN_cano/vc_ablation_pahoi_20261101/full/probs`
