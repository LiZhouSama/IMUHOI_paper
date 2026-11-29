# 跨数据集泛化：IMUHOI 与 IMUHOI++ 都只在 OMOMO 上训练

两种方法都只用 OMOMO 训练，直接在 OMOMO 测试集和其他四个数据集的完整序列测试集上评测，不做微调。
统一在线协议（窗口 60 / 前瞻 10，HP 平滑 7，速度 3 帧差分初始化，初始接触 0，Noitom 噪声 seed 42，batch 48），都用 2026-11-18 修复在线 HP 初值后的代码。OMOMO 两行就是主表的 IMUHOI 和 IMUHOI++ 行。IMUHOI 是主表里的三分支 IMUHOI（同一组 OMOMO checkpoint）。每个数据集内较好的值加粗。

| Dataset | Method | Obj Err (cm) | HOI Err (cm) | MPJPE (cm) | MPJRE (deg) | Root Err (cm) | Jitter (mm/f²) | Obj Jitter (mm/f²) |
|---|---|---|---|---|---|---|---|---|
| OMOMO | IMUHOI | 17.17 | 14.64 | 2.71 | 4.22 | 7.17 | **2.32** | 4.37 |
|  | IMUHOI++ | **11.46** | **8.58** | **2.70** | **4.07** | **5.94** | 2.48 | **3.40** |
| IMHD | IMUHOI | 67.40 | 34.69 | **9.31** | 12.81 | 51.77 | **2.64** | 44.14 |
|  | IMUHOI++ | **51.07** | **32.50** | 9.79 | **12.65** | **28.48** | 3.29 | **21.74** |
| BEHAVE | IMUHOI | 52.96 | 30.11 | **6.69** | 9.15 | 39.74 | **4.08** | 21.99 |
|  | IMUHOI++ | **32.83** | **25.21** | 6.99 | **9.03** | **27.90** | 4.52 | **7.23** |
| HODome | IMUHOI | 58.60 | 37.92 | **7.69** | 11.25 | 37.82 | **2.53** | 29.48 |
|  | IMUHOI++ | **36.60** | **27.29** | 8.09 | **11.05** | **27.37** | 2.89 | **5.41** |
| PAHOI | IMUHOI | 20.56 | 18.82 | **4.93** | **6.36** | **9.37** | **2.18** | 4.78 |
|  | IMUHOI++ | **16.82** | **13.87** | 5.08 | 6.43 | 10.39 | 2.37 | **2.89** |

## IMUHOI++ − IMUHOI（目标数据集，逐序列配对 bootstrap，95% 区间）

| Dataset | 序列数 | ΔObj (cm) | ΔHOI (cm) | Obj 相对变化 | HOI 相对变化 |
|---|---|---|---|---|---|
| IMHD | 15 | -16.34 [-27.99, -6.11] | -2.19 [-8.36, +3.73] | -24.2% | -6.3% |
| BEHAVE | 59 | -20.13 [-26.67, -14.45] | -4.90 [-6.88, -2.99] | -38.0% | -16.3% |
| HODome | 36 | -22.00 [-28.28, -15.71] | -10.63 [-14.26, -6.93] | -37.5% | -28.0% |
| PAHOI | 113 | -3.75 [-5.12, -2.40] | -4.94 [-6.18, -3.73] | -18.2% | -26.3% |

四个目标数据集的平均：Obj Err IMUHOI 49.88 / IMUHOI++ 34.33；HOI Err IMUHOI 30.38 / IMUHOI++ 24.72；MPJPE IMUHOI 7.16 / IMUHOI++ 7.49；MPJRE IMUHOI 9.89 / IMUHOI++ 9.79；Root Err IMUHOI 34.68 / IMUHOI++ 23.53；Jitter IMUHOI 2.86 / IMUHOI++ 3.26；Obj Jitter IMUHOI 25.10 / IMUHOI++ 9.32。

## IMUHOI：HP 修复前（2026-11-09）与修复后

| Dataset | Obj Err | HOI Err | MPJPE | MPJRE | Root Err | Jitter | Obj Jitter |
|---|---|---|---|---|---|---|---|
| IMHD | 67.40 (66.92) | 34.69 (34.28) | 9.31 (9.29) | 12.81 (12.71) | 51.77 (51.77) | 2.64 (3.07) | 44.14 (44.91) |
| BEHAVE | 52.96 (52.86) | 30.11 (29.89) | 6.69 (6.80) | 9.15 (9.23) | 39.74 (39.74) | 4.08 (4.52) | 21.99 (23.63) |
| HODome | 58.60 (58.29) | 37.92 (37.73) | 7.69 (7.65) | 11.25 (11.23) | 37.82 (37.82) | 2.53 (2.90) | 29.48 (30.81) |
| PAHOI | 20.56 | 18.82 | 4.93 | 6.36 | 9.37 | 2.18 | 4.78 |

括号内为修复前。PAHOI 的修复前运行用的是物体对齐修复前的语料，已移出仓库，所以这一行没有括号。

来源：

- IMUHOI OMOMO：`outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/main/imuhoi/omomo/eval.json`
- IMUHOI IMHD：`outputs/IMUHOI++/RNN_cano/cross_dataset_omomo_20261109/imuhoi3b_hpfix/eval_imhd.json`
- IMUHOI BEHAVE：`outputs/IMUHOI++/RNN_cano/cross_dataset_omomo_20261109/imuhoi3b_hpfix/eval_behave.json`
- IMUHOI HODome：`outputs/IMUHOI++/RNN_cano/cross_dataset_omomo_20261109/imuhoi3b_hpfix/eval_hodome.json`
- IMUHOI PAHOI：`outputs/IMUHOI++/RNN_cano/cross_dataset_omomo_20261109/imuhoi3b_hpfix/eval_pahoi.json`
- IMUHOI++ OMOMO：`outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/main/full/omomo/eval.json`
- IMUHOI++ IMHD：`outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/cross/imhd/eval.json`
- IMUHOI++ BEHAVE：`outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/cross/behave/eval.json`
- IMUHOI++ HODome：`outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/cross/hodome/eval.json`
- IMUHOI++ PAHOI：`outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/cross/pahoi/eval.json`
