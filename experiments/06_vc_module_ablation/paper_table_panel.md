# VC comparison with the new OT

Both rows: seed 42, joint final checkpoints; online 7/3. Event F1 uses all internal transitions, not just the event-alignment figure region. Confidence intervals cover test-sequence sampling only.

| Metric | OMOMO — IMUHOI | OMOMO — Ours | IMHD — IMUHOI | IMHD — Ours | BEHAVE — IMUHOI | BEHAVE — Ours | HODome — IMUHOI | HODome — Ours | PAHOI — IMUHOI | PAHOI — Ours |
|---|---|---|---|---|---|---|---|---|---|---|
| Left-hand F1 (%) | 91.4† | **95.8** | 81.4† | **91.3** | 80.4† | **84.6** | 87.3† | **91.7** | 91.7 | **92.1** |
| Right-hand F1 (%) | 92.1† | **96.0** | 94.6† | **96.1** | 80.2† | **84.9** | 89.7† | **92.5** | **93.5** | 92.6 |
| Obj-motion F1 (%) | 96.0† | **98.1** | 69.8 | **70.7** | 89.6† | **92.1** | 89.2† | **93.9** | 96.5† | **97.3** |
| Joint Acc (%) | 83.4† | **91.2** | 73.0† | **85.4** | 72.5† | **80.5** | 83.0† | **88.8** | 89.2 | **90.5** |
| Seg-F1@50 (%) | 63.7† | **87.6** | 10.0† | **47.8** | 16.6† | **37.3** | 33.6† | **45.4** | 82.6 | **84.5** |
| Event F1 (%) | 58.7† | **84.7** | 4.1† | **28.1** | 13.3† | **30.8** | 24.0† | **35.1** | 76.6 | **80.9** |
| Obj Err (cm) | 11.53 | **11.46** | 34.95† | **32.11** | 23.83† | **21.41** | 25.27 | **24.89** | **8.40** | 8.41 |
| HOI Err (cm) | **8.28**† | 8.58 | 20.64† | **16.46** | 18.24† | **16.60** | **16.60** | 16.68 | 6.91 | **6.89** |
