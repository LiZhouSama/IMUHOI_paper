# 07 跨数据集泛化：只在 OMOMO 上训练，在其他四个数据集上测试

日期：2026-11-09；模块互换分析 2026-11-10。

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

## 结果

| Dataset | Obj Err (cm) | HOI Err (cm) | MPJPE (cm) | MPJRE (deg) | Root Err (cm) | Jitter (mm/f²) | Obj Jitter (mm/f²) |
|---|---|---|---|---|---|---|---|
| OMOMO | 13.34 | 10.48 | 2.99 | 4.39 | 6.00 | 2.96 | 4.80 |
| IMHD | 50.63 | 31.77 | 9.57 | 12.56 | 28.70 | 3.89 | 21.39 |
| BEHAVE | 34.32 | 26.45 | 7.05 | 9.13 | 28.07 | 5.17 | 9.03 |
| HODome | 35.57 | 26.57 | 7.91 | 11.02 | 27.29 | 3.37 | 6.91 |
| PAHOI | 21.13 | 17.21 | 5.16 | 6.51 | 10.42 | 2.70 | 4.13 |

OMOMO 行是源数据集自身的结果，直接取论文 Table 1 / Table 2 的 IMUHOI++ 行，本实验没有重跑。其余四行的 Geodesic 和三个 F1 不进表，数值保留在 `metrics.csv`。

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

## 局限

单个源数据集（OMOMO）、单个 seed。模块互换只评测、不重训：换上来的模块面对的是另一组上游模块的输出，这部分影响已计入交互项。IMHD 只有 15 条测试序列，区间很宽。own 的 checkpoint 按各自数据集的测试窗口损失选择，对 own 略有利。

## 文件

- `paper_table.md` / `paper_table.tex`：结果表。
- `metrics.csv`：全精度指标。
- `run_cross_dataset.sh`：评测脚本。
- `run_module_swap.sh`：模块互换评测（16 次）。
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
```

`indomain/imuhoi++/` 是论文 in-domain 设置的重新评测，与论文数值逐位一致，作为模块互换里的“全 own”组合。
