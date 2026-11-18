# A3 contact-error sensitivity: BEHAVE test

59 sequences, 7/3 protocol, IMUHOI++ vs IMUHOI, original 3-branch. Rows: GT contact (hands + object motion) shifted by K frames (sK; on/rel = onsets/releases only, shrink = onsets +K and releases -K, extend = onsets -K and releases +K) or with flicker (fNN); delta = error minus the error with exact GT contact (s0), sequence-bootstrap 95% CI.

| pipeline | contact | published F1 L / R / obj | Object (cm) | delta Object | HOI (cm) | delta HOI |
|---|---|---|---|---|---|---|
| IMUHOI++ (VC-v5ar + OT-v2) | real VC | 0.838 / 0.845 / 0.922 | 22.93 | +1.58 | 17.19 | +1.70 |
| IMUHOI++ (VC-v5ar + OT-v2) | s0 | 1.000 / 1.000 / 1.000 | 21.36 | - | 15.48 | - |
| IMUHOI++ (VC-v5ar + OT-v2) | s-15 | 0.912 / 0.912 / 0.886 | 22.11 | +0.76 [+0.08, +1.49] | 16.39 | +0.91 [+0.48, +1.31] |
| IMUHOI++ (VC-v5ar + OT-v2) | s-10 | 0.941 / 0.941 / 0.920 | 21.54 | +0.18 [-0.40, +0.77] | 15.98 | +0.50 [+0.15, +0.86] |
| IMUHOI++ (VC-v5ar + OT-v2) | s-5 | 0.971 / 0.971 / 0.957 | 21.42 | +0.06 [-0.29, +0.45] | 15.61 | +0.13 [-0.09, +0.36] |
| IMUHOI++ (VC-v5ar + OT-v2) | s5 | 0.970 / 0.970 / 0.957 | 21.23 | -0.12 [-0.33, +0.08] | 15.52 | +0.04 [-0.18, +0.25] |
| IMUHOI++ (VC-v5ar + OT-v2) | s10 | 0.940 / 0.940 / 0.920 | 21.92 | +0.57 [+0.18, +0.99] | 16.00 | +0.52 [+0.06, +1.02] |
| IMUHOI++ (VC-v5ar + OT-v2) | s15 | 0.909 / 0.910 / 0.886 | 23.15 | +1.79 [+0.97, +2.74] | 16.55 | +1.07 [+0.38, +1.75] |
| IMUHOI++ (VC-v5ar + OT-v2) | f05 | 0.928 / 0.936 / 0.951 | 24.45 | +3.10 [+1.79, +4.49] | 17.26 | +1.78 [+1.00, +2.58] |
| IMUHOI++ (VC-v5ar + OT-v2) | f10 | 0.871 / 0.881 / 0.909 | 26.21 | +4.85 [+3.28, +6.50] | 18.21 | +2.73 [+1.85, +3.70] |
| IMUHOI++ (VC-v5ar + OT-v2) | f20 | 0.779 / 0.785 / 0.833 | 27.99 | +6.64 [+5.03, +8.30] | 20.60 | +5.12 [+3.56, +6.92] |
| IMUHOI, original 3-branch | real VC | 0.799 / 0.799 / 0.889 | 95.45 | +23.32 | 79.90 | +53.51 |
| IMUHOI, original 3-branch | s0 | 1.000 / 1.000 / 1.000 | 72.14 | - | 26.39 | - |
| IMUHOI, original 3-branch | s-15 | 0.912 / 0.912 / 0.886 | 71.64 | -0.50 [-3.48, +2.03] | 27.10 | +0.71 [+0.16, +1.19] |
| IMUHOI, original 3-branch | s-10 | 0.941 / 0.941 / 0.920 | 70.93 | -1.21 [-3.62, +0.71] | 26.64 | +0.24 [-0.23, +0.58] |
| IMUHOI, original 3-branch | s-5 | 0.971 / 0.971 / 0.957 | 71.55 | -0.59 [-2.09, +0.78] | 26.41 | +0.01 [-0.24, +0.23] |
| IMUHOI, original 3-branch | s5 | 0.970 / 0.970 / 0.957 | 71.68 | -0.46 [-2.43, +0.95] | 28.01 | +1.62 [+0.68, +2.85] |
| IMUHOI, original 3-branch | s10 | 0.940 / 0.940 / 0.920 | 72.09 | -0.05 [-1.79, +1.52] | 30.22 | +3.83 [+1.84, +6.50] |
| IMUHOI, original 3-branch | s15 | 0.909 / 0.910 / 0.886 | 73.05 | +0.91 [-1.93, +3.32] | 32.83 | +6.43 [+3.38, +10.54] |
| IMUHOI, original 3-branch | f05 | 0.928 / 0.936 / 0.951 | 49.99 | -22.15 [-34.69, -11.83] | 26.62 | +0.23 [-0.73, +1.08] |
| IMUHOI, original 3-branch | f10 | 0.871 / 0.881 / 0.909 | 47.56 | -24.57 [-38.20, -12.99] | 27.03 | +0.64 [-0.40, +1.54] |
| IMUHOI, original 3-branch | f20 | 0.779 / 0.785 / 0.833 | 46.43 | -25.71 [-40.55, -13.55] | 28.34 | +1.94 [+1.03, +2.86] |

Real VC expressed as an equivalent flicker level (linear interpolation of the flicker curve; rough):

| pipeline | Object | HOI |
|---|---|---|
| IMUHOI++ (VC-v5ar + OT-v2) | about 0.025 | about 0.048 |
| IMUHOI, original 3-branch | outside the curve | outside the curve |

## Degradation of IMUHOI++ minus degradation of IMUHOI, original 3-branch (paired, cm)

| contact | Object | HOI |
|---|---|---|
| s-15 | +1.26 [-1.16, +4.10] | +0.20 [-0.39, +0.84] |
| s-10 | +1.39 [-0.37, +3.46] | +0.26 [-0.16, +0.76] |
| s-5 | +0.66 [-0.50, +2.04] | +0.12 [-0.14, +0.38] |
| s5 | +0.34 [-1.12, +2.40] | -1.58 [-2.88, -0.59] |
| s10 | +0.61 [-0.82, +2.31] | -3.31 [-6.06, -1.18] |
| s15 | +0.88 [-1.33, +3.44] | -5.36 [-9.70, -2.15] |
| f05 | +25.25 [+15.06, +37.47] | +1.55 [+0.71, +2.55] |
| f10 | +29.43 [+18.13, +43.70] | +2.09 [+1.05, +3.23] |
| f20 | +32.35 [+20.32, +47.09] | +3.18 [+1.47, +5.13] |
