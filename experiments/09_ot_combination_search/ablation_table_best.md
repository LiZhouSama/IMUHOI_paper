# OT ablation of the new full (best checkpoints)

> 2026-11-21：PAHOI 各行来自物体对齐修复前的语料，已作废，不要引用（见 `../14_pahoi_object_alignment_fix/README.md`）。

cm (jitter mm/frame²); mean ± std over replicate units (machine / training seed) in which all trained rows exist; Δ = per-sequence paired difference to the new full, averaged over units. imuhoi3b: server OT-ablation report, single run.

| Dataset | Row | Obj | HOI | Bi-Obj | Bi-HOI | Jitter | ΔObj | ΔHOI | Units |
|---|---|---|---|---|---|---|---|---|---|
| OMOMO | full (new) | 12.51 ± 0.08 | 9.27 ± 0.04 | 12.96 ± 0.11 | 9.79 ± 0.05 | 4.33 ± 0.12 | — | — | 3 |
| OMOMO | w/o adaptive expert fusion | 13.42 ± 0.07 | 10.60 ± 0.10 | 14.27 ± 0.16 | 11.17 ± 0.07 | 4.83 ± 0.03 | +0.92 | +1.33 | 3 |
| OMOMO | w/o object-state modelling | 13.53 ± 0.18 | 10.59 ± 0.12 | 14.39 ± 0.11 | 11.25 ± 0.09 | 6.96 ± 0.35 | +1.02 | +1.32 | 3 |
| OMOMO | imuhoi3b | 18.16 | 15.17 | 17.45 | 15.48 | 5.73 | | | 1 |
| BEHAVE | full (new) | 22.65 ± 0.26 | 18.59 ± 0.78 | 24.31 ± 0.59 | 16.21 ± 0.93 | 3.85 ± 0.07 | — | — | 3 |
| BEHAVE | w/o adaptive expert fusion | 23.47 ± 0.56 | 17.57 ± 0.35 | 24.52 ± 0.20 | 15.33 ± 0.41 | 5.73 ± 0.10 | +0.83 | -1.01 | 3 |
| BEHAVE | w/o object-state modelling | 29.78 ± 1.62 | 25.10 ± 1.51 | 29.60 ± 1.25 | 23.15 ± 1.32 | 6.06 ± 0.11 | +7.13 | +6.52 | 3 |
| BEHAVE | imuhoi3b | 106.70 | 93.55 | 97.94 | 89.74 | 3.10 | | | 1 |
| IMHD | full (new) | 32.57 ± 0.91 | 16.30 ± 1.33 | 32.44 ± 0.92 | 16.49 ± 0.91 | 15.48 ± 3.54 | — | — | 3 |
| IMHD | w/o adaptive expert fusion | 32.27 ± 0.41 | 16.92 ± 0.35 | 31.86 ± 0.31 | 16.57 ± 0.34 | 12.88 ± 0.08 | -0.30 | +0.62 | 3 |
| IMHD | w/o object-state modelling | 32.20 ± 1.73 | 15.53 ± 1.40 | 33.26 ± 0.97 | 17.52 ± 0.56 | 24.90 ± 4.53 | -0.37 | -0.77 | 3 |
| IMHD | imuhoi3b | 128.41 | 106.93 | 81.78 | 47.41 | 8.87 | | | 1 |
| PAHOI | full (new) | 9.99 ± 0.37 | 6.95 ± 0.14 | 10.38 ± 0.52 | 7.86 ± 0.05 | 2.79 ± 0.04 | — | — | 3 |
| PAHOI | w/o adaptive expert fusion | 9.99 ± 0.27 | 7.91 ± 0.28 | 10.69 ± 0.38 | 8.69 ± 0.36 | 3.21 ± 0.03 | +0.00 | +0.96 | 3 |
| PAHOI | w/o object-state modelling | 10.24 ± 0.39 | 7.37 ± 0.13 | 10.33 ± 0.46 | 8.23 ± 0.25 | 4.55 ± 0.18 | +0.25 | +0.41 | 3 |
| PAHOI | imuhoi3b | 20.56 | 23.59 | 25.10 | 27.38 | 1.00 | | | 1 |
| HODome | full (new) | 24.69 ± 0.59 | 16.51 ± 0.37 | 26.46 ± 0.38 | 15.80 ± 0.62 | 4.12 ± 0.10 | — | — | 3 |
| HODome | w/o adaptive expert fusion | 26.61 ± 0.17 | 18.05 ± 0.57 | 27.57 ± 0.13 | 16.84 ± 0.18 | 5.05 ± 0.06 | +1.91 | +1.53 | 3 |
| HODome | w/o object-state modelling | 29.60 ± 2.04 | 21.13 ± 0.36 | 29.30 ± 0.32 | 20.00 ± 0.47 | 13.27 ± 1.30 | +4.91 | +4.62 | 3 |
| HODome | imuhoi3b | 79.15 | 58.52 | 78.09 | 59.75 | 3.92 | | | 1 |

Units: OMOMO: local/s42, server/s42, server/s43; BEHAVE: local/s42, local/s43, server/s42; IMHD: local/s42, server/s42, server/s43; PAHOI: local/s42, server/s42, server/s43; HODome: local/s42, local/s43, server/s42
