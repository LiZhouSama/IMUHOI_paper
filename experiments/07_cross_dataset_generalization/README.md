# 07 跨数据集泛化：只在 OMOMO 上训练，在其他四个数据集上测试

日期：2026-11-09；模块互换分析 2026-11-10。

## 论文版（2026-11-18：新 full + 在线 HP 初值修复）

`tab:cross_dataset` 现在用的是新 full `v2c_lg_static_biclose`（OMOMO 训练，seed 42，final 检查点；论文 11-14 换成新 full，见 `experiments/09_ot_combination_search/paper_refresh_20261113.md`），并在 11-18 用修复后的 HP 重评。
重评批次：`outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/cross/<ds>/`。命令与 11-14 的服务器评测完全相同，只把路径换成本机，协议和序列集合由 `scripts/paper_hpfix/run_job.py` 逐项核对。
OMOMO 行就是主表 IMUHOI++ 的 OMOMO 结果。表格见 `paper_table.md` / `paper_table.tex`。

| Dataset | Obj Err | HOI Err | MPJPE | MPJRE | Root Err | Jitter | Obj Jitter |
|---|---|---|---|---|---|---|---|
| OMOMO | 11.46 (12.58) | 8.58 (9.31) | 2.70 (2.99) | 4.07 (4.39) | 5.94 (5.95) | 2.48 (2.93) | 3.40 (4.44) |
| IMHD | 51.07 (50.76) | 32.50 (31.84) | 9.79 (9.68) | 12.65 (12.59) | 28.48 (28.28) | 3.29 (3.68) | 21.74 (22.45) |
| BEHAVE | 32.83 (32.49) | 25.21 (26.38) | 6.99 (7.06) | 9.03 (9.13) | 27.90 (27.88) | 4.52 (5.02) | 7.23 (8.39) |
| HODome | 36.60 (35.71) | 27.29 (26.84) | 8.09 (7.98) | 11.05 (11.02) | 27.37 (27.42) | 2.89 (3.35) | 5.41 (6.29) |
| PAHOI | 16.82 | 13.87 | 5.08 | 6.43 | 10.39 | 2.37 | 2.89 |

括号内是在线 HP 初值修复前（11-14 论文版）的值。单位同下表。PAHOI 一行是 2026-11-21 物体对齐修复后的测试集上的结果（OMOMO 训练的模型不变，只换了测试集，见 [`14`](../14_pahoi_object_alignment_fix/README.md)）；修复前的 PAHOI 数字来自有 bug 的语料，已删除。

- 修复对 OMOMO 自身（−1.12 / −0.73 cm）明显有利；BEHAVE 的 HOI 降 1.17 cm，物体升 0.34 cm。
- IMHD 和 HODome 两个目标数据集略变差：物体 +0.31 / +0.89 cm，HOI +0.66 / +0.45 cm，MPJPE 都升 0.11 cm。原因可能是修复后上肢 SubPoser 拿到真实的腕部速度，OMOMO 训练的模型在这两个分布外数据集上更依赖它。这一点没有单独验证。
- 两套数值上，人体和物体抖动都全面下降。
- 跨域差距：四个目标数据集的平均物体误差为 34.33 cm，in-domain（主表）为 21.71 cm（PAHOI 用物体对齐修复后的值）。

## 与 IMUHOI 对比（2026-11-18，两者都只在 OMOMO 上训练）

IMUHOI 是主表里的三分支 IMUHOI，用同一组 OMOMO checkpoint，也用修复后的代码重评（`run_cross_imuhoi3b.sh`），命令与 paper_hpfix 的主表 IMUHOI 任务相同，只换 `--dataset`。两个 OMOMO 行就是主表的 IMUHOI 和 IMUHOI++ 行。表格见 `paper_table_vs_imuhoi.md` / `.tex`，汇总脚本 `scripts/summarize_cross_dataset_vs_imuhoi.py`；它会核对 IMUHOI++ 各格与 `docs/latex.tex` 的 `tab:cross_dataset` 一致。

| Dataset | Method | Obj Err | HOI Err | MPJPE | MPJRE | Root Err | Jitter | Obj Jitter |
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

IMUHOI++ − IMUHOI（逐序列配对 bootstrap，95% 区间，cm）：

| Dataset | ΔObj | ΔHOI |
|---|---|---|
| IMHD（15 条） | −16.34 [−27.99, −6.11] | −2.19 [−8.36, +3.73] |
| BEHAVE（59 条） | −20.13 [−26.67, −14.45] | −4.90 [−6.88, −2.99] |
| HODome（36 条） | −22.00 [−28.28, −15.71] | −10.63 [−14.26, −6.93] |
| PAHOI（113 条） | −3.75 [−5.12, −2.40] | −4.94 [−6.18, −3.73] |

- **物体**：四个目标数据集上 IMUHOI++ 的 Obj Err 都显著更低（平均 49.88 → 34.33 cm）。HOI Err 也都更低（平均 30.38 → 24.72 cm），BEHAVE、HODome、PAHOI 显著，IMHD 只有 15 条序列，区间跨过 0。物体抖动平均 25.10 → 9.32 mm/f²。PAHOI 两行是 2026-11-21 物体对齐修复后的测试集上的结果（两种方法都只在 OMOMO 上训练，模型不变）。
- **人体**：MPJPE 和人体 Jitter 在四个目标数据集上都是 IMUHOI 略好（MPJPE 低 0.16–0.48 cm），MPJRE 三个数据集是 IMUHOI++ 略好，Root Err 除 PAHOI 外都是 IMUHOI++ 明显更好。两者的 HP 是各自训练的不同 checkpoint。物体上的优势不是靠更准的人体姿态得到的，这和模块互换的结论一致：物体差距主要在 VC/OT。
- **IMUHOI 的跨域结果比它自己的 in-domain 结果还好**：IMHD / BEHAVE / HODome 上 67.40 / 52.96 / 58.60，主表 in-domain 为 103.31 / 95.30 / 81.43。原因是三分支 IMUHOI 在这些数据集上自己训练时会在长序列上崩掉（见 `01_all5_imuhoipp_vs_imuhoi3b`），所以 in-domain 行主要反映的是这种崩溃。把这张表和主表放在一起时读者会看到这个反差。
- 修复 HP 对 IMUHOI 跨域结果影响很小（Obj −0.27 到 +0.48 cm），修复前后对照见 `paper_table_vs_imuhoi.md`。

这张表还没有写进 `docs/latex.tex`：paper_hpfix 会话的 `make_tables.py` / `sync_latex.py` 按“每个数据集一行”解析 `tab:cross_dataset`，现在换成两行一组会让它们的同步报错。等那个会话结束后再用 `paper_table_vs_imuhoi.tex` 替换。

**下面各节（结果表、模块互换）是 11-09 / 11-10 用旧 full `v2_armrot_biclose` 在修复前做的分析，没有重跑，结论只作为机制参考。**

## 问题

只在 OMOMO 上训练的 IMUHOI++（HP + VC-v5ar + OT-v2_armrot_biclose），不做任何调整，在 IMHD、BEHAVE、HODome、PAHOI 上的结果。

## 设置

| 项目 | 内容 |
|---|---|
| 模型 | HP `omomo_cano_20260907`，VC/OT 为 `vc_v5_20260930_ot_omomo_v5ar_unified/v2_armrot_biclose` 的 best 检查点 |
| 测试集 | 各数据集的完整序列测试集：IMHD 15、BEHAVE 59、HODome 36、PAHOI 113 条 |
| 评测协议 | batch-online，窗口 60 / 前瞻 10，HP 平滑半宽 7，速度 3 帧差分初始化，初始接触 0，Noitom 噪声 seed 42，batch 48 |
| 人体模型 | 模型 FK 使用目标数据集的 canonical body model（IMHD/BEHAVE/HODome 为 SMPL-H，PAHOI 为 SMPL-X） |
| 选模 | checkpoint 只按 OMOMO 选，没有用到目标数据集 |

## 结果（旧 full，修复前，2026-11-09）

| Dataset | Obj Err (cm) | HOI Err (cm) | MPJPE (cm) | MPJRE (deg) | Root Err (cm) | Jitter (mm/f²) | Obj Jitter (mm/f²) |
|---|---|---|---|---|---|---|---|
| OMOMO | 13.34 | 10.48 | 2.99 | 4.39 | 6.00 | 2.96 | 4.80 |
| IMHD | 50.63 | 31.77 | 9.57 | 12.56 | 28.70 | 3.89 | 21.39 |
| BEHAVE | 34.32 | 26.45 | 7.05 | 9.13 | 28.07 | 5.17 | 9.03 |
| HODome | 35.57 | 26.57 | 7.91 | 11.02 | 27.29 | 3.37 | 6.91 |
| PAHOI | 21.13 | 17.21 | 5.16 | 6.51 | 10.42 | 2.70 | 4.13 |

OMOMO 行是源数据集自身的结果，直接取论文 Table 1 / Table 2 的 IMUHOI++ 行，本实验没有重跑。

> 2026-11-21：上表（旧 full，11-09）的 PAHOI 行来自物体对齐修复前的测试集，已作废，不要引用；`metrics.csv` 的 PAHOI 行同理。
其余四行的 Geodesic 和三个 F1 不进表，数值保留在 `metrics.csv`。

## 模块互换分析：差距来自哪个模块

在四个目标数据集上，把 HP、VC、OT 分别换成 OMOMO 训练或目标数据集训练（own，即论文 in-domain 结果）的 checkpoint，只评测、不重训，协议同上。共 6 种组合，其中 4 种是新跑的。模块之间只传显式输出（VC 读 HP 的姿态、关节、root 和手掌位置；OT 读 VC 的接触概率、物体运动概率和物体速度），所以可以直接互换。

差距 = 全 OMOMO − 全 own。HP 部分和 VC/OT 部分按 2×2 设计做 Shapley 拆分（各自取两种情况下互换效应的平均），两者之和恰好等于差距。下表为四个数据集的均值：

| 指标 | own | 差距 | HP 部分 | VC/OT 部分 | HP 占比 |
|---|---|---|---|---|---|
| Obj Err (cm) | 23.06 | +12.35 | +6.04 | +6.32 | 49% |
| HOI Err (cm) | 15.12 | +10.39 | +1.48 | +8.91 | 14% |
| MPJPE (cm) | 3.40 | +4.02 | +3.82 | +0.20 | 95% |
| Root Err (cm) | 15.99 | +7.64 | +7.27 | +0.37 | 95% |

HP 固定为 own，只换 VC 或只换 OT，相对全 own 的增量（cm）：

| Dataset | 只换 VC：Obj | 只换 VC：HOI | 只换 OT：Obj | 只换 OT：HOI |
|---|---|---|---|---|
| IMHD | +0.13 | +0.16 | +12.20 | +15.27 |
| BEHAVE | +4.01 | +4.12 | +3.07 | +5.69 |
| HODome | +1.17 | +0.82 | +3.89 | +7.28 |
| PAHOI | +0.34 | +0.50 | +7.16 | +9.25 |

发现：

1. **人体误差几乎全来自 HP。** MPJPE 和 Root 差距的 95% 由 HP 决定，四个数据集结论一致；VC/OT 换成 OMOMO 只让 MPJPE 增加 0.1–0.25 cm。
2. **物体误差一半来自 HP，一半来自 VC/OT。** Obj 差距中 HP 占 45–51%；HOI 差距 86% 来自 VC/OT，HP 只占 11–17%。
3. **VC/OT 这部分主要是 OT。** 只换 OT 在四个数据集上都显著变差；只换 VC 只有 BEHAVE 明显（Obj +4.0 cm），IMHD 和 PAHOI 几乎没有影响，尽管手部接触 F1 降了 0.5–8.9 个点。
4. **OT 的损失集中在手拿着物体的时候。** 换 OT 后接触帧物体误差增加 IMHD +12.7、BEHAVE +3.6、HODome +4.7、PAHOI +9.5 cm，非接触帧为 −0.9、+2.2、+0.8、+4.5 cm。融合权重由 VC 决定，换 OT 前后基本不变；refine head 只贡献 0.2–1.0 cm。OT 在物体坐标系里预测“手掌 → 物体原点”的抓握向量，再用物体 IMU 的朝向转到世界坐标系，接在手上，第 0 帧用 GT 物体位置初始化这个向量。IMHD 的大多数序列从第 1 帧起就单手握着物体直到结束：前 5 帧两个 OT 一样（7.3 vs 7.7 cm），之后 OMOMO 的 OT 在约 2 秒（60 帧）内偏离初始抓握，偏差升到约 +15 cm 并保持到序列结束，不再增长。偏差集中在单手挥棒和单手提箱的序列。PAHOI 起点相同，但漂移斜率从 8.4 升到 14.6 cm/100 帧。详见 `module_swap/imhd_grasp_onset.md`。
5. **双手接触的序列受影响小。** 在数据集内部，双手同时接触的帧比例越高，换 OT 的 HOI 损失越小（ρ=−0.33，p<1e-6，n=213）；物体速度越快，Obj 损失越大（ρ=+0.20）；手掌到物体的距离和物体尺寸都不相关（|ρ|≤0.08）。一个可能的解释是：双手抓握时，物体位置受两只手的几何约束，在各数据集之间是通用的；单手抓握则要依赖从训练数据学到的手-物关系。这个解释还没有单独验证。

逐数据集结果、置信区间（逐序列配对 bootstrap）和交互项见 `module_swap/summary.md`，OT 诊断见 `module_swap/ot_swap_diagnostics.md`。

> 2026-11-21：模块互换（旧 full，11-10）在 PAHOI 上用的是修复前的语料和模型，PAHOI 的各项数字（上面两张表的 PAHOI 行、第 3–4 条里的 PAHOI、四个数据集的均值和占比）都受影响，已作废；`module_swap/` 里的表和 CSV 同理。PAHOI 的原始输出已移出仓库，没有在修复后的语料上重做。


## 局限

单个源数据集（OMOMO）、单个 seed。模块互换只评测、不重训：换上来的模块面对的是另一组上游模块的输出，这部分影响已计入交互项。IMHD 只有 15 条测试序列，区间很宽。own 的 checkpoint 按各自数据集的测试窗口损失选择，对 own 略有利。

## 文件

- `paper_table.md` / `paper_table.tex`：论文版结果表（新 full，HP 初值修复后，2026-11-18）。旧 full 的结果见上面“结果”一节和 `metrics.csv`。
- `metrics.csv`：全精度指标。
- `run_cross_dataset.sh`：评测脚本。
- `run_module_swap.sh`：模块互换评测（16 次）。
- `run_cross_imuhoi3b.sh`：OMOMO 训练的三分支 IMUHOI 在四个目标数据集上的评测（修复后代码）。
- `paper_table_vs_imuhoi.md` / `paper_table_vs_imuhoi.tex`、`metrics_vs_imuhoi.csv`：与 IMUHOI 的对比表。
- `module_swap/summary.md`、`module_swap/metrics.csv`：模块互换结果和差距拆分。
- `module_swap/ot_swap_diagnostics.md`：只换 OT 时的诊断。
- `module_swap/imhd_grasp_onset.md`：IMHD 上接触开始后的误差曲线、逐序列结果和 GT 抓握向量。
- 原始输出：`outputs/IMUHOI++/RNN_cano/cross_dataset_omomo_20261109/`（`imuhoi++/`、`indomain/imuhoi++/`、`module_swap/`）。

重新生成：

```bash
bash experiments/07_cross_dataset_generalization/run_cross_dataset.sh
python scripts/summarize_cross_dataset_omomo.py
bash experiments/07_cross_dataset_generalization/run_module_swap.sh
python scripts/summarize_cross_dataset_module_swap.py
python scripts/analyze_cross_dataset_ot_swap.py
python scripts/analyze_cross_dataset_imhd_grasp_onset.py
bash experiments/07_cross_dataset_generalization/run_cross_imuhoi3b.sh
python scripts/summarize_cross_dataset_vs_imuhoi.py
```

`indomain/imuhoi++/` 是论文 in-domain 设置的重新评测，与论文数值逐位一致，作为模块互换里的“全 own”组合。
