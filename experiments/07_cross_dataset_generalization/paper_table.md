# 跨数据集泛化：IMUHOI++ 只在 OMOMO 上训练，在 OMOMO 测试集和其他四个数据集上测试

论文版 `tab:cross_dataset`（2026-11-18）：新 full `v2c_lg_static_biclose`（seed 42，final 检查点），在线 HP 初值 bug 修复后重评。
完整序列测试集，统一在线协议（窗口 60 / 前瞻 10，HP 平滑 7，速度 3 帧差分初始化，初始接触 0，Noitom 噪声 seed 42，batch 48），不做微调。
OMOMO 行就是主表 IMUHOI++ 的 OMOMO 结果。

| Dataset | Obj Err (cm) | HOI Err (cm) | MPJPE (cm) | MPJRE (deg) | Root Err (cm) | Jitter (mm/f²) | Obj Jitter (mm/f²) |
|---|---|---|---|---|---|---|---|
| OMOMO | 11.46 | 8.58 | 2.70 | 4.07 | 5.94 | 2.48 | 3.40 |
| IMHD | 51.07 | 32.50 | 9.79 | 12.65 | 28.48 | 3.29 | 21.74 |
| BEHAVE | 32.83 | 25.21 | 6.99 | 9.03 | 27.90 | 4.52 | 7.23 |
| HODome | 36.60 | 27.29 | 8.09 | 11.05 | 27.37 | 2.89 | 5.41 |
| PAHOI | 16.82 | 13.87 | 5.08 | 6.43 | 10.39 | 2.37 | 2.89 |
