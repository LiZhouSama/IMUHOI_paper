# A3 contact-error sensitivity: OMOMO test

1173 sequences, 7/3 protocol, IMUHOI++ vs IMUHOI, original 3-branch. Rows: GT contact (hands + object motion) shifted by K frames (sK; on/rel = onsets/releases only, shrink = onsets +K and releases -K, extend = onsets -K and releases +K) or with flicker (fNN); delta = error minus the error with exact GT contact (s0), sequence-bootstrap 95% CI.

| pipeline | contact | published F1 L / R / obj | Object (cm) | delta Object | HOI (cm) | delta HOI |
|---|---|---|---|---|---|---|
| IMUHOI++ (VC-v5ar + OT-v2) | real VC | 0.955 / 0.958 / 0.981 | 13.34 | +0.43 | 10.48 | +0.32 |
| IMUHOI++ (VC-v5ar + OT-v2) | s0 | 1.000 / 1.000 / 1.000 | 12.91 | - | 10.16 | - |
| IMUHOI++ (VC-v5ar + OT-v2) | s-15 | 0.872 / 0.877 / 0.857 | 15.77 | +2.86 [+2.48, +3.28] | 11.61 | +1.45 [+1.28, +1.62] |
| IMUHOI++ (VC-v5ar + OT-v2) | s-10 | 0.914 / 0.917 / 0.901 | 13.96 | +1.05 [+0.87, +1.24] | 10.84 | +0.68 [+0.58, +0.80] |
| IMUHOI++ (VC-v5ar + OT-v2) | s-5 | 0.956 / 0.957 / 0.948 | 13.09 | +0.18 [+0.11, +0.26] | 10.44 | +0.28 [+0.22, +0.33] |
| IMUHOI++ (VC-v5ar + OT-v2) | s5 | 0.952 / 0.953 / 0.948 | 12.74 | -0.17 [-0.24, -0.09] | 10.13 | -0.03 [-0.09, +0.03] |
| IMUHOI++ (VC-v5ar + OT-v2) | s10 | 0.905 / 0.906 / 0.901 | 13.41 | +0.50 [+0.33, +0.68] | 10.34 | +0.18 [+0.07, +0.30] |
| IMUHOI++ (VC-v5ar + OT-v2) | s15 | 0.858 / 0.861 / 0.858 | 14.98 | +2.07 [+1.71, +2.47] | 11.02 | +0.86 [+0.68, +1.05] |
| IMUHOI++ (VC-v5ar + OT-v2) | f05 | 0.962 / 0.961 / 0.965 | 16.16 | +3.26 [+2.73, +3.84] | 11.17 | +1.01 [+0.83, +1.21] |
| IMUHOI++ (VC-v5ar + OT-v2) | f10 | 0.923 / 0.927 / 0.932 | 17.64 | +4.73 [+4.10, +5.43] | 12.05 | +1.89 [+1.65, +2.14] |
| IMUHOI++ (VC-v5ar + OT-v2) | f20 | 0.848 / 0.856 / 0.866 | 19.91 | +7.00 [+6.26, +7.82] | 13.89 | +3.73 [+3.37, +4.11] |
| IMUHOI, original 3-branch | real VC | 0.916 / 0.920 / 0.951 | 17.84 | -0.28 | 15.04 | +0.21 |
| IMUHOI, original 3-branch | s0 | 1.000 / 1.000 / 1.000 | 18.12 | - | 14.83 | - |
| IMUHOI, original 3-branch | s-15 | 0.872 / 0.877 / 0.857 | 22.65 | +4.54 [+4.17, +4.88] | 20.02 | +5.20 [+4.82, +5.59] |
| IMUHOI, original 3-branch | s-10 | 0.914 / 0.917 / 0.901 | 20.78 | +2.66 [+2.44, +2.87] | 17.85 | +3.02 [+2.79, +3.26] |
| IMUHOI, original 3-branch | s-5 | 0.956 / 0.957 / 0.948 | 19.21 | +1.09 [+0.99, +1.20] | 15.97 | +1.14 [+1.04, +1.25] |
| IMUHOI, original 3-branch | s5 | 0.952 / 0.953 / 0.948 | 17.52 | -0.59 [-0.69, -0.49] | 14.23 | -0.59 [-0.69, -0.50] |
| IMUHOI, original 3-branch | s10 | 0.905 / 0.906 / 0.901 | 17.79 | -0.33 [-0.49, -0.15] | 14.20 | -0.62 [-0.79, -0.45] |
| IMUHOI, original 3-branch | s15 | 0.858 / 0.861 / 0.858 | 18.48 | +0.36 [+0.10, +0.61] | 14.53 | -0.30 [-0.54, -0.06] |
| IMUHOI, original 3-branch | f05 | 0.962 / 0.961 / 0.965 | 20.97 | +2.85 [+2.37, +3.37] | 15.78 | +0.95 [+0.82, +1.10] |
| IMUHOI, original 3-branch | f10 | 0.923 / 0.927 / 0.932 | 22.45 | +4.33 [+3.72, +4.93] | 16.60 | +1.78 [+1.59, +1.97] |
| IMUHOI, original 3-branch | f20 | 0.848 / 0.856 / 0.866 | 25.07 | +6.95 [+6.28, +7.59] | 18.47 | +3.64 [+3.35, +3.91] |

Real VC expressed as an equivalent flicker level (linear interpolation of the flicker curve; rough):

| pipeline | Object | HOI |
|---|---|---|
| IMUHOI++ (VC-v5ar + OT-v2) | about 0.007 | about 0.016 |
| IMUHOI, original 3-branch | none (real VC at or below exact GT contact) | about 0.011 |

## Degradation of IMUHOI++ minus degradation of IMUHOI, original 3-branch (paired, cm)

| contact | Object | HOI |
|---|---|---|
| s-15 | -1.68 [-2.22, -1.14] | -3.75 [-4.16, -3.36] |
| s-10 | -1.61 [-1.88, -1.32] | -2.34 [-2.58, -2.09] |
| s-5 | -0.91 [-1.02, -0.79] | -0.87 [-0.98, -0.75] |
| s5 | +0.43 [+0.32, +0.53] | +0.56 [+0.45, +0.67] |
| s10 | +0.83 [+0.61, +1.03] | +0.81 [+0.61, +0.99] |
| s15 | +1.71 [+1.28, +2.14] | +1.16 [+0.88, +1.43] |
| f05 | +0.41 [-0.05, +0.88] | +0.05 [-0.15, +0.28] |
| f10 | +0.40 [-0.21, +1.03] | +0.11 [-0.17, +0.37] |
| f20 | +0.05 [-0.59, +0.71] | +0.09 [-0.28, +0.46] |
