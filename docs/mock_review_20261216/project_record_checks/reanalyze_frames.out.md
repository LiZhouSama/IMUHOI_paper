# Re-analysis of existing per-frame dumps (project record, not manuscript content)

Pipelines: ours = IMU-HOI++ (B2-Gate 135D); 3b_best = manuscript row `IMU-HOI (frozen HP)`; 3b_final = same model, last checkpoint; 4b_best = four-branch variant (not in the manuscript).


## omomo: 1173 sequences, 196385 frames, median length 5.3 s

| pipeline | Obj seq-mean | median | P75 | P90 | max | share > 50 cm | first 60 frames | frames >= 60 | before 1st contact | from 1st contact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours | 10.61 | 9.41 | 12.56 | 16.98 | 96.3 | 0.2% | 5.92 | 13.28 | 1.42 | 11.79 |
| 3b_best | 17.53 | 15.77 | 20.79 | 27.20 | 134.3 | 1.1% | 9.73 | 22.00 | 6.57 | 18.20 |
| 3b_final | 17.53 | 15.65 | 20.74 | 27.30 | 143.7 | 1.0% | 9.89 | 21.91 | 7.02 | 18.09 |
| 4b_best | 29.38 | 26.50 | 35.38 | 46.60 | 130.5 | 8.1% | 17.62 | 36.44 | 6.07 | 32.69 |

Frame shares: first 60 frames 35.8%, before first GT contact 18.1%.
Sequences shorter than 70 frames: 2; shorter than or equal to 60: 1.

| comparison | mean diff Obj (cm) | 95% paired bootstrap | relative | ours better in |
|---|---:|---|---:|---:|
| 3b_best - ours | +6.92 | [+6.37, +7.46] | 39.5% | 86% of sequences |
| 3b_final - ours | +6.92 | [+6.39, +7.49] | 39.5% | 86% of sequences |
| 4b_best - ours | +18.77 | [+17.90, +19.68] | 63.9% | 96% of sequences |
| 3b_best - ours, first 60 frames | +3.81 | [+3.52, +4.09] | 39.1% | 83% of 1173 |
| 3b_final - ours, first 60 frames | +3.97 | [+3.68, +4.25] | 40.1% | 83% of 1173 |
| 4b_best - ours, first 60 frames | +11.70 | [+11.14, +12.29] | 66.4% | 94% of 1173 |
| 3b_best - ours, frames >= 60 | +8.72 | [+8.02, +9.47] | 39.6% | 85% of 1172 |
| 3b_final - ours, frames >= 60 | +8.63 | [+7.93, +9.37] | 39.4% | 85% of 1172 |
| 4b_best - ours, frames >= 60 | +23.16 | [+21.92, +24.38] | 63.6% | 95% of 1172 |
| 3b_best - ours, from 1st contact | +6.41 | [+5.87, +7.01] | 35.2% | 85% of 1084 |
| 3b_final - ours, from 1st contact | +6.30 | [+5.78, +6.89] | 34.8% | 84% of 1084 |
| 4b_best - ours, from 1st contact | +20.90 | [+19.88, +21.91] | 63.9% | 96% of 1084 |

Obj (cm) against elapsed time; each cell = mean over sequences of the within-bin mean; n = contributing sequences.

| pipeline | 0-2 s | 2-5 s | 5-10 s | 10-20 s | 20-30 s | 30-45 s | 45-60 s | 60-90 s | 90-end s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours | 5.9 (n=1173) | 12.5 (n=1172) | 16.2 (n=667) | 23.3 (n=25) | -- | -- | -- | -- | -- |
| 3b_best | 9.7 (n=1173) | 20.3 (n=1172) | 30.0 (n=667) | 40.7 (n=25) | -- | -- | -- | -- | -- |
| 3b_final | 9.9 (n=1173) | 20.1 (n=1172) | 29.9 (n=667) | 40.0 (n=25) | -- | -- | -- | -- | -- |
| 4b_best | 17.6 (n=1173) | 35.7 (n=1172) | 39.3 (n=667) | 44.6 (n=25) | -- | -- | -- | -- | -- |
| ours, Root | 2.9 | 6.0 | 8.5 | 11.1 | -- | -- | -- | -- | -- |

## imhd: 15 sequences, 25243 frames, median length 60.4 s

| pipeline | Obj seq-mean | median | P75 | P90 | max | share > 50 cm | first 60 frames | frames >= 60 | before 1st contact | from 1st contact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours | 31.71 | 24.06 | 38.70 | 56.97 | 98.4 | 20.0% | 16.43 | 32.32 | 5.14 | 31.86 |
| 3b_best | 46.44 | 41.63 | 68.27 | 75.01 | 103.5 | 46.7% | 26.82 | 47.23 | 2.94 | 46.61 |
| 3b_final | 54.97 | 50.29 | 81.57 | 88.77 | 111.5 | 53.3% | 30.06 | 55.94 | 2.95 | 55.11 |

Frame shares: first 60 frames 3.6%, before first GT contact 0.2%.
Sequences shorter than 70 frames: 0; shorter than or equal to 60: 0.

| comparison | mean diff Obj (cm) | 95% paired bootstrap | relative | ours better in |
|---|---:|---|---:|---:|
| 3b_best - ours | +14.73 | [+4.83, +24.71] | 31.7% | 93% of sequences |
| 3b_final - ours | +23.26 | [+8.59, +36.41] | 42.3% | 93% of sequences |
| 3b_best - ours, first 60 frames | +10.39 | [-1.49, +20.71] | 38.7% | 93% of 15 |
| 3b_final - ours, first 60 frames | +13.63 | [+0.35, +24.96] | 45.3% | 93% of 15 |
| 3b_best - ours, frames >= 60 | +14.91 | [+4.79, +24.91] | 31.6% | 93% of 15 |
| 3b_final - ours, frames >= 60 | +23.62 | [+8.77, +37.07] | 42.2% | 93% of 15 |
| 3b_best - ours, from 1st contact | +14.75 | [+4.79, +24.68] | 31.6% | 93% of 15 |
| 3b_final - ours, from 1st contact | +23.25 | [+8.69, +36.18] | 42.2% | 93% of 15 |

Obj (cm) against elapsed time; each cell = mean over sequences of the within-bin mean; n = contributing sequences.

| pipeline | 0-2 s | 2-5 s | 5-10 s | 10-20 s | 20-30 s | 30-45 s | 45-60 s | 60-90 s | 90-end s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours | 16.4 (n=15) | 24.0 (n=15) | 22.8 (n=15) | 24.4 (n=15) | 29.9 (n=15) | 36.3 (n=15) | 39.8 (n=13) | 31.0 (n=8) | -- |
| 3b_best | 26.8 (n=15) | 43.8 (n=15) | 55.7 (n=15) | 45.7 (n=15) | 44.0 (n=15) | 46.3 (n=15) | 52.7 (n=13) | 69.0 (n=8) | -- |
| 3b_final | 30.1 (n=15) | 52.3 (n=15) | 65.6 (n=15) | 63.2 (n=15) | 52.6 (n=15) | 49.3 (n=15) | 59.9 (n=13) | 72.3 (n=8) | -- |
| ours, Root | 5.3 | 8.8 | 12.1 | 13.8 | 17.3 | 25.6 | 35.1 | 29.1 | -- |

## behave: 59 sequences, 86094 frames, median length 47.1 s

| pipeline | Obj seq-mean | median | P75 | P90 | max | share > 50 cm | first 60 frames | frames >= 60 | before 1st contact | from 1st contact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours | 21.37 | 21.15 | 28.47 | 31.50 | 41.9 | 0.0% | 4.83 | 22.10 | 1.99 | 25.65 |
| 3b_best | 86.75 | 72.08 | 120.91 | 158.79 | 243.6 | 61.0% | 8.20 | 90.14 | 30.85 | 90.54 |
| 3b_final | 104.30 | 93.06 | 142.90 | 186.25 | 300.8 | 74.6% | 8.20 | 108.42 | 31.00 | 113.22 |
| 4b_best | 32.87 | 32.04 | 37.98 | 41.64 | 53.9 | 1.7% | 12.78 | 33.76 | 13.09 | 34.00 |

Frame shares: first 60 frames 4.1%, before first GT contact 18.1%.
Sequences shorter than 70 frames: 0; shorter than or equal to 60: 0.

| comparison | mean diff Obj (cm) | 95% paired bootstrap | relative | ours better in |
|---|---:|---|---:|---:|
| 3b_best - ours | +65.38 | [+51.41, +80.86] | 75.4% | 100% of sequences |
| 3b_final - ours | +82.93 | [+66.31, +100.95] | 79.5% | 100% of sequences |
| 4b_best - ours | +11.50 | [+9.17, +13.96] | 35.0% | 97% of sequences |
| 3b_best - ours, first 60 frames | +3.38 | [+2.13, +4.70] | 41.2% | 76% of 59 |
| 3b_final - ours, first 60 frames | +3.37 | [+2.09, +4.64] | 41.1% | 76% of 59 |
| 4b_best - ours, first 60 frames | +7.96 | [+6.11, +9.98] | 62.2% | 90% of 59 |
| 3b_best - ours, frames >= 60 | +68.04 | [+52.98, +84.13] | 75.5% | 100% of 59 |
| 3b_final - ours, frames >= 60 | +86.32 | [+69.06, +104.04] | 79.6% | 100% of 59 |
| 4b_best - ours, frames >= 60 | +11.66 | [+9.22, +14.22] | 34.5% | 97% of 59 |
| 3b_best - ours, from 1st contact | +64.90 | [+46.96, +85.53] | 71.7% | 100% of 54 |
| 3b_final - ours, from 1st contact | +87.57 | [+66.01, +111.90] | 77.3% | 100% of 54 |
| 4b_best - ours, from 1st contact | +8.35 | [+6.35, +10.37] | 24.6% | 94% of 54 |

Obj (cm) against elapsed time; each cell = mean over sequences of the within-bin mean; n = contributing sequences.

| pipeline | 0-2 s | 2-5 s | 5-10 s | 10-20 s | 20-30 s | 30-45 s | 45-60 s | 60-90 s | 90-end s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours | 4.8 (n=59) | 11.4 (n=59) | 15.6 (n=59) | 18.0 (n=59) | 22.2 (n=59) | 27.3 (n=58) | 32.0 (n=50) | 39.3 (n=6) | 20.7 (n=1) |
| 3b_best | 8.2 (n=59) | 27.4 (n=59) | 45.2 (n=59) | 73.7 (n=59) | 91.9 (n=59) | 122.6 (n=58) | 147.1 (n=50) | 152.3 (n=6) | 58.5 (n=1) |
| 3b_final | 8.2 (n=59) | 28.6 (n=59) | 51.4 (n=59) | 88.4 (n=59) | 112.7 (n=59) | 148.7 (n=58) | 180.2 (n=50) | 202.0 (n=6) | 71.9 (n=1) |
| 4b_best | 12.8 (n=59) | 24.0 (n=59) | 28.0 (n=59) | 31.2 (n=59) | 34.5 (n=59) | 38.1 (n=58) | 43.4 (n=50) | 40.2 (n=6) | 29.4 (n=1) |
| ours, Root | 4.8 | 8.6 | 11.6 | 13.5 | 16.8 | 21.0 | 22.7 | 26.1 | 11.5 |

## hodome: 36 sequences, 64410 frames, median length 59.4 s

| pipeline | Obj seq-mean | median | P75 | P90 | max | share > 50 cm | first 60 frames | frames >= 60 | before 1st contact | from 1st contact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours | 24.31 | 23.83 | 29.34 | 37.00 | 40.3 | 0.0% | 0.05 | 25.15 | 1.03 | 27.88 |
| 3b_best | 66.64 | 42.20 | 75.61 | 130.39 | 286.3 | 38.9% | 4.61 | 68.80 | 27.00 | 71.46 |
| 3b_final | 102.06 | 59.47 | 110.04 | 218.97 | 474.8 | 69.4% | 4.60 | 105.46 | 29.84 | 114.61 |
| 4b_best | 35.61 | 33.51 | 41.28 | 48.95 | 68.7 | 11.1% | 20.64 | 36.13 | 33.64 | 36.21 |

Frame shares: first 60 frames 3.4%, before first GT contact 14.3%.
Sequences shorter than 70 frames: 0; shorter than or equal to 60: 0.

| comparison | mean diff Obj (cm) | 95% paired bootstrap | relative | ours better in |
|---|---:|---|---:|---:|
| 3b_best - ours | +42.34 | [+25.46, +62.87] | 63.5% | 97% of sequences |
| 3b_final - ours | +77.76 | [+49.42, +111.76] | 76.2% | 100% of sequences |
| 4b_best - ours | +11.30 | [+8.74, +14.05] | 31.7% | 94% of sequences |
| 3b_best - ours, first 60 frames | +4.56 | [+3.93, +5.20] | 98.9% | 100% of 36 |
| 3b_final - ours, first 60 frames | +4.55 | [+3.94, +5.16] | 98.9% | 100% of 36 |
| 4b_best - ours, first 60 frames | +20.59 | [+16.27, +25.39] | 99.8% | 100% of 36 |
| 3b_best - ours, frames >= 60 | +43.65 | [+26.20, +65.29] | 63.4% | 97% of 36 |
| 3b_final - ours, frames >= 60 | +80.31 | [+50.74, +116.50] | 76.2% | 100% of 36 |
| 4b_best - ours, frames >= 60 | +10.98 | [+8.29, +13.95] | 30.4% | 94% of 36 |
| 3b_best - ours, from 1st contact | +43.59 | [+24.50, +67.29] | 61.0% | 97% of 35 |
| 3b_final - ours, from 1st contact | +86.73 | [+51.71, +128.33] | 75.7% | 100% of 35 |
| 4b_best - ours, from 1st contact | +8.33 | [+5.69, +11.25] | 23.0% | 89% of 35 |

Obj (cm) against elapsed time; each cell = mean over sequences of the within-bin mean; n = contributing sequences.

| pipeline | 0-2 s | 2-5 s | 5-10 s | 10-20 s | 20-30 s | 30-45 s | 45-60 s | 60-90 s | 90-end s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours | 0.1 (n=36) | 3.4 (n=36) | 15.0 (n=36) | 19.6 (n=36) | 25.6 (n=36) | 29.4 (n=36) | 32.3 (n=36) | 30.0 (n=10) | -- |
| 3b_best | 4.6 (n=36) | 24.1 (n=36) | 45.8 (n=36) | 64.3 (n=36) | 72.4 (n=36) | 72.6 (n=36) | 82.6 (n=36) | 77.1 (n=10) | -- |
| 3b_final | 4.6 (n=36) | 25.2 (n=36) | 59.0 (n=36) | 96.0 (n=36) | 118.4 (n=36) | 106.9 (n=36) | 134.7 (n=36) | 109.5 (n=10) | -- |
| 4b_best | 20.6 (n=36) | 41.0 (n=36) | 32.3 (n=36) | 29.9 (n=36) | 31.7 (n=36) | 37.3 (n=36) | 42.6 (n=36) | 41.0 (n=10) | -- |
| ours, Root | 1.9 | 8.2 | 13.6 | 14.1 | 19.1 | 24.2 | 27.6 | 30.7 | -- |

## pahoi: 113 sequences, 22599 frames, median length 6.3 s

| pipeline | Obj seq-mean | median | P75 | P90 | max | share > 50 cm | first 60 frames | frames >= 60 | before 1st contact | from 1st contact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours | 8.42 | 7.07 | 9.76 | 12.57 | 39.3 | 0.0% | 1.98 | 11.40 | 0.80 | 10.69 |
| 3b_best | 19.70 | 15.00 | 22.68 | 36.98 | 117.7 | 4.4% | 6.75 | 25.11 | 6.77 | 23.17 |
| 3b_final | 22.04 | 18.16 | 28.34 | 40.58 | 118.0 | 4.4% | 5.31 | 28.93 | 5.22 | 26.65 |

Frame shares: first 60 frames 30.0%, before first GT contact 24.7%.
Sequences shorter than 70 frames: 1; shorter than or equal to 60: 1.

| comparison | mean diff Obj (cm) | 95% paired bootstrap | relative | ours better in |
|---|---:|---|---:|---:|
| 3b_best - ours | +11.28 | [+8.71, +14.05] | 57.3% | 88% of sequences |
| 3b_final - ours | +13.62 | [+10.89, +16.53] | 61.8% | 86% of sequences |
| 3b_best - ours, first 60 frames | +4.77 | [+4.27, +5.28] | 70.7% | 96% of 113 |
| 3b_final - ours, first 60 frames | +3.33 | [+2.90, +3.76] | 62.8% | 93% of 113 |
| 3b_best - ours, frames >= 60 | +13.71 | [+10.33, +17.41] | 54.6% | 81% of 112 |
| 3b_final - ours, frames >= 60 | +17.53 | [+14.08, +21.35] | 60.6% | 82% of 112 |
| 3b_best - ours, from 1st contact | +12.48 | [+9.39, +15.82] | 53.9% | 84% of 109 |
| 3b_final - ours, from 1st contact | +15.96 | [+12.63, +19.47] | 59.9% | 85% of 109 |

Obj (cm) against elapsed time; each cell = mean over sequences of the within-bin mean; n = contributing sequences.

| pipeline | 0-2 s | 2-5 s | 5-10 s | 10-20 s | 20-30 s | 30-45 s | 45-60 s | 60-90 s | 90-end s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours | 2.0 (n=113) | 10.6 (n=112) | 13.6 (n=92) | 13.9 (n=11) | -- | -- | -- | -- | -- |
| 3b_best | 6.7 (n=113) | 18.5 (n=112) | 36.3 (n=92) | 84.7 (n=11) | -- | -- | -- | -- | -- |
| 3b_final | 5.3 (n=113) | 20.1 (n=112) | 43.8 (n=92) | 90.2 (n=11) | -- | -- | -- | -- | -- |
| ours, Root | 2.4 | 6.2 | 8.2 | 9.4 | -- | -- | -- | -- | -- |
