# Peak slope of the mean response curve: OMOMO test (unified 7/3 protocol)

Steepest 5-point least-squares slope (probability per frame) within [-10, +15] frames of the GT event.
95 % CI: sequence bootstrap; ratio = IMUHOI++ / other, paired (> 1 = IMUHOI++ steeper; bold = CI excludes 1).
_italic_ = events from fewer than 10 sequences: the sequence bootstrap has too few clusters, no significance claimed.

| event | GT events (seqs) | IMUHOI++ | IMUHOI++ w/ IMUHOI VC | IMUHOI | ratio vs IMUHOI++ w/ IMUHOI VC | ratio vs IMUHOI |
|---|---|---|---|---|---|---|
| hand contact onset | 112 (85) | +0.077 [+0.063, +0.095] @ -1 f | +0.082 [+0.068, +0.102] @ +0 f | +0.079 [+0.062, +0.099] @ +0 f | 0.93 [0.79, 1.12] | 0.97 [0.83, 1.22] |
| hand contact offset | 573 (376) | -0.128 [-0.136, -0.119] @ +1 f | -0.105 [-0.115, -0.096] @ +1 f | -0.103 [-0.112, -0.094] @ +2 f | **1.21 [1.11, 1.33]** | **1.24 [1.14, 1.35]** |
| object motion onset | 201 (126) | +0.164 [+0.148, +0.182] @ -1 f | +0.162 [+0.143, +0.180] @ +1 f | +0.126 [+0.107, +0.144] @ +1 f | 1.02 [0.94, 1.11] | **1.31 [1.16, 1.49]** |
| object motion offset | 427 (346) | -0.165 [-0.175, -0.154] @ +1 f | -0.135 [-0.147, -0.124] @ +1 f | -0.123 [-0.133, -0.111] @ +1 f | **1.22 [1.14, 1.30]** | **1.34 [1.26, 1.44]** |

Runs: `IMUHOI` = `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/probs/imuhoi/omomo/probs`; `IMUHOI++ w/ IMUHOI VC` = `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/vc/omomo/imuhoivc/probs`; `IMUHOI++` = `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/vc/omomo/full/probs`
