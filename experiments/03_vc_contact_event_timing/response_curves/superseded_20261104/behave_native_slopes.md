# Peak slope of the mean response curve: BEHAVE test (native protocol)

Steepest 5-point least-squares slope (probability per frame) within [-10, +15] frames of the GT event.
95 % CI: sequence bootstrap; ratio = IMUHOI++ / other, paired (> 1 = IMUHOI++ steeper).

| event | GT events | IMUHOI++ | IMUHOI++ w/ IMUHOI VC | IMUHOI | ratio vs IMUHOI++ w/ IMUHOI VC | ratio vs IMUHOI |
|---|---|---|---|---|---|---|
| hand contact onset | 327 | +0.029 [+0.025, +0.037] @ -3 f | +0.032 [+0.027, +0.041] @ +0 f | +0.032 [+0.029, +0.043] @ -1 f | 0.91 [0.75, 1.18] | 0.89 [0.74, 1.06] |
| hand contact offset | 326 | -0.049 [-0.061, -0.041] @ +3 f | -0.028 [-0.038, -0.022] @ +5 f | -0.025 [-0.034, -0.022] @ +5 f | 1.73 [1.38, 2.08] | 1.97 [1.56, 2.18] |
| object motion onset | 318 | +0.053 [+0.041, +0.067] @ +0 f | +0.047 [+0.035, +0.061] @ +2 f | +0.056 [+0.042, +0.070] @ +2 f | 1.13 [0.87, 1.49] | 0.95 [0.77, 1.17] |
| object motion offset | 318 | -0.046 [-0.058, -0.037] @ +1 f | -0.036 [-0.048, -0.024] @ +1 f | -0.044 [-0.054, -0.033] @ +1 f | 1.30 [0.97, 1.83] | 1.06 [0.85, 1.33] |

Runs: `IMUHOI` = `outputs/IMUHOI++/RNN_cano/vc_probe_pilot_20261027/behave_imuhoi/features`; `IMUHOI++ w/ IMUHOI VC` = `outputs/IMUHOI++/RNN_cano/vc_event_timing_20261028/behave_imuhoivc/probs`; `IMUHOI++` = `outputs/IMUHOI++/RNN_cano/vc_event_timing_20261028/behave_v5ar/probs`
