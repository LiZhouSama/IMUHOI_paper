# Contact probability on GT hand-contact segments

GT segments of one hand >= 30 frames, all published frames. inside: mean published probability on the segment; margin: mean probability within 1 s before the onset and after the release (frames of a neighbouring segment of the same hand excluded); dropouts: runs below 0.15 strictly inside a segment per minute of contact. Brackets: 95 % CI, paired bootstrap over sequences.

| dataset | segments (sequences) | metric | IMUHOI++ w/ IMUHOI VC | IMUHOI++ | difference |
|---|---|---|---|---|---|
| OMOMO | 1833 (1084) | inside (higher is better) | 0.888 [0.879, 0.896] | 0.938 [0.934, 0.943] | +0.051 [+0.043, +0.059] |
| OMOMO | 1833 (1084) | margin (lower is better) | 0.137 [0.128, 0.147] | 0.074 [0.067, 0.082] | -0.063 [-0.071, -0.055] |
| OMOMO | 1833 (1084) | dropouts per contact-minute (lower is better) | 7.097 [6.319, 7.850] | 2.645 [2.270, 3.087] | -4.452 [-5.223, -3.656] |
| IMHD | 61 (15) | inside (higher is better) | 0.841 [0.741, 0.914] | 0.967 [0.939, 0.986] | +0.126 [+0.070, +0.202] |
| IMHD | 61 (15) | margin (lower is better) | 0.519 [0.289, 0.861] | 0.556 [0.318, 0.920] | +0.038 [-0.113, +0.187] |
| IMHD | 61 (15) | dropouts per contact-minute (lower is better) | 12.959 [5.815, 23.001] | 2.998 [1.240, 5.504] | -9.961 [-17.917, -3.890] |
| BEHAVE | 389 (54) | inside (higher is better) | 0.779 [0.743, 0.812] | 0.861 [0.828, 0.890] | +0.082 [+0.065, +0.099] |
| BEHAVE | 389 (54) | margin (lower is better) | 0.301 [0.264, 0.338] | 0.237 [0.196, 0.274] | -0.064 [-0.101, -0.025] |
| BEHAVE | 389 (54) | dropouts per contact-minute (lower is better) | 20.241 [15.909, 25.077] | 8.658 [6.414, 11.075] | -11.583 [-15.429, -8.032] |
| HODOME | 198 (35) | inside (higher is better) | 0.882 [0.855, 0.905] | 0.942 [0.924, 0.956] | +0.060 [+0.042, +0.078] |
| HODOME | 198 (35) | margin (lower is better) | 0.324 [0.266, 0.391] | 0.258 [0.196, 0.323] | -0.066 [-0.132, -0.009] |
| HODOME | 198 (35) | dropouts per contact-minute (lower is better) | 6.507 [4.629, 8.621] | 5.082 [3.760, 6.678] | -1.425 [-2.844, +0.083] |
| PAHOI | 176 (109) | inside (higher is better) | 0.942 [0.921, 0.959] | 0.934 [0.904, 0.956] | -0.008 [-0.030, +0.013] |
| PAHOI | 176 (109) | margin (lower is better) | 0.085 [0.062, 0.108] | 0.066 [0.050, 0.084] | -0.019 [-0.037, -0.002] |
| PAHOI | 176 (109) | dropouts per contact-minute (lower is better) | 3.685 [2.014, 6.092] | 4.382 [2.851, 6.161] | +0.697 [-1.906, +2.785] |
