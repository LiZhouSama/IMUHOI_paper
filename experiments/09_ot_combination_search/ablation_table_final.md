# OT ablation of the new full (final checkpoints)

> 2026-11-21：PAHOI 各行来自物体对齐修复前的语料，已作废，不要引用（见 `../14_pahoi_object_alignment_fix/README.md`）。

cm (jitter mm/frame²); mean ± std over replicate units (machine / training seed) in which all trained rows exist; Δ = per-sequence paired difference to the new full, averaged over units. imuhoi3b: server OT-ablation report, single run.

| Dataset | Row | Obj | HOI | Bi-Obj | Bi-HOI | Jitter | ΔObj | ΔHOI | Units |
|---|---|---|---|---|---|---|---|---|---|
| OMOMO | full (new) | 12.50 ± 0.07 | 9.27 ± 0.04 | 12.96 ± 0.12 | 9.79 ± 0.05 | 4.33 ± 0.13 | — | — | 3 |
| OMOMO | w/o adaptive expert fusion | 13.42 ± 0.08 | 10.60 ± 0.11 | 14.27 ± 0.16 | 11.17 ± 0.07 | 4.83 ± 0.03 | +0.92 | +1.33 | 3 |
| OMOMO | w/o object-state modelling | 13.53 ± 0.18 | 10.59 ± 0.12 | 14.40 ± 0.11 | 11.25 ± 0.09 | 6.96 ± 0.34 | +1.03 | +1.32 | 3 |
| OMOMO | imuhoi3b | 18.16 | 15.17 | 17.45 | 15.48 | 5.73 | | | 1 |
| BEHAVE | full (new) | 21.78 ± 0.20 | 16.66 ± 0.17 | 23.60 ± 0.04 | 15.14 ± 0.37 | 4.25 ± 0.09 | — | — | 3 |
| BEHAVE | w/o adaptive expert fusion | 23.48 ± 0.63 | 17.59 ± 0.39 | 24.56 ± 0.23 | 15.34 ± 0.30 | 5.71 ± 0.04 | +1.70 | +0.93 | 3 |
| BEHAVE | w/o object-state modelling | 26.90 ± 0.40 | 20.76 ± 0.69 | 26.73 ± 0.68 | 19.76 ± 0.75 | 6.96 ± 0.37 | +5.12 | +4.10 | 3 |
| BEHAVE | imuhoi3b | 106.70 | 93.55 | 97.94 | 89.74 | 3.10 | | | 1 |
| IMHD | full (new) | 31.53 ± 0.51 | 15.50 ± 0.95 | 31.29 ± 0.35 | 15.79 ± 0.56 | 15.79 ± 3.88 | — | — | 3 |
| IMHD | w/o adaptive expert fusion | 31.71 ± 0.09 | 16.48 ± 0.06 | 31.28 ± 0.33 | 16.29 ± 0.30 | 12.88 ± 0.06 | +0.18 | +0.98 | 3 |
| IMHD | w/o object-state modelling | 30.22 ± 0.72 | 14.42 ± 1.19 | 30.55 ± 1.20 | 15.91 ± 1.14 | 26.69 ± 1.91 | -1.31 | -1.08 | 3 |
| IMHD | imuhoi3b | 128.41 | 106.93 | 81.78 | 47.41 | 8.87 | | | 1 |
| PAHOI | full (new) | 9.27 ± 0.26 | 6.97 ± 0.11 | 9.85 ± 0.23 | 7.97 ± 0.03 | 2.86 ± 0.08 | — | — | 3 |
| PAHOI | w/o adaptive expert fusion | 9.51 ± 0.11 | 7.94 ± 0.34 | 10.44 ± 0.20 | 8.69 ± 0.38 | 3.20 ± 0.03 | +0.24 | +0.97 | 3 |
| PAHOI | w/o object-state modelling | 9.50 ± 0.18 | 7.39 ± 0.15 | 9.75 ± 0.23 | 8.22 ± 0.28 | 4.56 ± 0.27 | +0.23 | +0.41 | 3 |
| PAHOI | imuhoi3b | 20.56 | 23.59 | 25.10 | 27.38 | 1.00 | | | 1 |
| HODome | full (new) | 24.62 ± 0.61 | 16.57 ± 0.15 | 26.36 ± 0.69 | 15.88 ± 0.13 | 4.28 ± 0.09 | — | — | 3 |
| HODome | w/o adaptive expert fusion | 25.99 ± 0.09 | 18.02 ± 0.45 | 26.74 ± 0.31 | 16.80 ± 0.10 | 5.23 ± 0.13 | +1.37 | +1.44 | 3 |
| HODome | w/o object-state modelling | 28.14 ± 0.62 | 20.90 ± 0.91 | 28.60 ± 0.68 | 19.75 ± 0.76 | 14.87 ± 1.76 | +3.52 | +4.32 | 3 |
| HODome | imuhoi3b | 79.15 | 58.52 | 78.09 | 59.75 | 3.92 | | | 1 |

Units: OMOMO: local/s42, server/s42, server/s43; BEHAVE: local/s42, local/s43, server/s42; IMHD: local/s42, server/s42, server/s43; PAHOI: local/s42, server/s42, server/s43; HODome: local/s42, local/s43, server/s42
