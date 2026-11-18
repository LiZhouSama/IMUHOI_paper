# Peak slope of the mean response curve: OMOMO test (native protocol)

Steepest 5-point least-squares slope (probability per frame) within [-10, +15] frames of the GT event.
95 % CI: sequence bootstrap; ratio = IMUHOI++ / other, paired (> 1 = IMUHOI++ steeper).

| event | GT events | IMUHOI++ | IMUHOI++ w/ IMUHOI VC | IMUHOI | ratio vs IMUHOI++ w/ IMUHOI VC | ratio vs IMUHOI |
|---|---|---|---|---|---|---|
| hand contact onset | 112 | +0.075 [+0.060, +0.094] @ -1 f | +0.076 [+0.059, +0.096] @ +0 f | +0.079 [+0.061, +0.100] @ +0 f | 1.00 [0.83, 1.23] | 0.96 [0.78, 1.20] |
| hand contact offset | 573 | -0.121 [-0.130, -0.113] @ +1 f | -0.105 [-0.114, -0.096] @ +1 f | -0.096 [-0.106, -0.088] @ +1 f | 1.15 [1.07, 1.25] | 1.25 [1.14, 1.37] |
| object motion onset | 201 | +0.161 [+0.146, +0.178] @ -1 f | +0.152 [+0.131, +0.171] @ +1 f | +0.125 [+0.106, +0.144] @ +1 f | 1.06 [0.97, 1.18] | 1.29 [1.15, 1.49] |
| object motion offset | 427 | -0.160 [-0.170, -0.150] @ +1 f | -0.136 [-0.149, -0.124] @ +1 f | -0.114 [-0.126, -0.102] @ +1 f | 1.17 [1.11, 1.25] | 1.40 [1.31, 1.53] |

Runs: `IMUHOI` = `outputs/IMUHOI++/RNN_cano/vc_probe_pilot_20261027/omomo_imuhoi/features`; `IMUHOI++ w/ IMUHOI VC` = `outputs/IMUHOI++/RNN_cano/vc_event_timing_20261028/omomo_imuhoivc_p00/probs`; `IMUHOI++` = `outputs/IMUHOI++/RNN_cano/vc_event_timing_20261028/omomo_v5ar/probs`
