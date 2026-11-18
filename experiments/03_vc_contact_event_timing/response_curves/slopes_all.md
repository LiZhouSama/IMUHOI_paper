# Peak slope of the mean response curve, all datasets

Probability per frame; steepest 5-point slope within [-10, +15] frames of the GT event; published best
checkpoints under the unified 7/3 protocol; events in the sliding-window region [90, T_pub - 30).
Ratio = IMUHOI++ / other with a paired sequence-bootstrap 95 % CI; **bold** = CI excludes 1.
_italic_ = events from fewer than 10 sequences: the sequence bootstrap has too few clusters, no significance claimed.

| event | dataset | GT events (seqs) | IMUHOI++ | w/ IMUHOI VC | IMUHOI | ratio vs w/ IMUHOI VC | ratio vs IMUHOI |
|---|---|---|---|---|---|---|---|
| hand contact onset | OMOMO | 112 (85) | +0.075 | +0.075 | +0.079 | 1.00 [0.85, 1.23] | 0.96 [0.78, 1.20] |
| hand contact onset | BEHAVE | 327 (54) | +0.029 | +0.029 | +0.032 | 1.00 [0.83, 1.23] | 0.89 [0.74, 1.06] |
| hand contact onset | HODOME | 193 (35) | +0.050 | +0.032 | +0.033 | **1.54 [1.25, 1.76]** | **1.50 [1.22, 1.74]** |
| hand contact onset | PAHOI | 11 (10) | +0.112 | +0.059 | +0.058 | 1.90 [0.99, 3.10] | 1.92 [0.96, 2.72] |
| hand contact onset | IMHD | 37 (9) | +0.019 | +0.012 | +0.017 | _1.66 [0.18, 4.45]_ | _1.10 [0.36, 1.82]_ |
| hand contact offset | OMOMO | 573 (376) | -0.121 | -0.098 | -0.096 | **1.23 [1.13, 1.37]** | **1.25 [1.14, 1.37]** |
| hand contact offset | BEHAVE | 326 (54) | -0.049 | -0.030 | -0.025 | **1.65 [1.30, 2.02]** | **1.97 [1.56, 2.18]** |
| hand contact offset | HODOME | 155 (34) | -0.054 | -0.026 | -0.026 | **2.11 [1.50, 2.72]** | **2.05 [1.38, 2.52]** |
| hand contact offset | PAHOI | 116 (73) | -0.109 | -0.112 | -0.105 | 0.98 [0.82, 1.22] | 1.04 [0.89, 1.21] |
| hand contact offset | IMHD | 36 (9) | -0.028 | -0.026 | -0.016 | _1.06 [0.31, 1.95]_ | _1.76 [0.57, 3.13]_ |
| object motion onset | OMOMO | 201 (126) | +0.161 | +0.158 | +0.125 | 1.02 [0.94, 1.11] | **1.29 [1.15, 1.49]** |
| object motion onset | BEHAVE | 318 (46) | +0.053 | +0.043 | +0.056 | 1.23 [0.94, 1.56] | 0.95 [0.77, 1.17] |
| object motion onset | HODOME | 148 (33) | +0.053 | +0.039 | +0.037 | **1.35 [1.13, 1.67]** | **1.41 [1.17, 1.79]** |
| object motion onset | PAHOI | 7 (6), 997/1000 draws | +0.069 | +0.051 | +0.048 | _1.36 [0.31, 7.54]_ | _1.42 [0.15, 8.60]_ |
| object motion onset | IMHD | 11 (2), 884/1000 draws | +0.046 | +0.009 | +0.006 | _5.11 [4.79, 19.01]_ | _7.21 [6.61, 22.04]_ |
| object motion offset | OMOMO | 427 (346) | -0.160 | -0.124 | -0.114 | **1.29 [1.20, 1.41]** | **1.40 [1.31, 1.53]** |
| object motion offset | BEHAVE | 318 (46) | -0.046 | -0.034 | -0.044 | 1.37 [0.98, 1.94] | 1.06 [0.85, 1.33] |
| object motion offset | HODOME | 127 (27) | -0.036 | -0.013 | -0.014 | **2.85 [1.79, 3.72]** | **2.50 [1.53, 3.92]** |
| object motion offset | PAHOI | 66 (66) | -0.140 | -0.143 | -0.130 | 0.98 [0.82, 1.17] | 1.07 [0.89, 1.31] |
| object motion offset | IMHD | 11 (2), 884/1000 draws | -0.019 | -0.006 | -0.011 | _3.04 [2.68, 11.52]_ | _1.82 [1.64, 15.39]_ |
