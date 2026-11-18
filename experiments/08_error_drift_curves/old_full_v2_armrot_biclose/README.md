# 08 误差随时间的漂移曲线（B1）

日期：2026-11-10。

> **已过时（2026-11-16 标注）**：本实验用的是旧 full `v2_armrot_biclose`（best 检查点）和服务器旧 OT 消融行（no_closedloop / learned_gate）。论文已换成新 full `v2c_lg_static_biclose`（seed 42、final 检查点），OT 消融也改成方案 A（w/o adaptive expert fusion / w/o object-state modelling），见 `experiments/09_ot_combination_search/`。下面的“ours”行和第 3 节的消融结论不代表论文当前的模型；IMU-HOI 和 our VC + IMU-HOI OT 两行不受影响。

## 问题

在线推理时，物体误差和 HOI 误差会不会随时间累积？IMUHOI++ 和 IMU-HOI 谁漂得更慢？漂移由哪个模块决定，OT 的闭环和固定融合有没有起作用？

## 设置

| 项目 | 内容 |
|---|---|
| 数据集 | 五个数据集的完整测试序列：OMOMO 1173、BEHAVE 59、IMHD 15、PAHOI 113、HODome 36 条。序列长度中位数：OMOMO 160 帧、PAHOI 188 帧；BEHAVE / IMHD / HODome 为 47–60 s |
| 协议 | 统一在线协议 7/3，窗口 60 / 前瞻 10，online batch 48，seed 42，Noitom 噪声 seed 42 |
| 复现校验 | 每一行都按其原评测的 `*_records.json` 重建命令，在导出逐帧误差的同时重跑一遍，聚合值与原评测 JSON 比对。35 个任务全部对上：本地行误差为 0，服务器行最大 0.011 cm（跨 GPU 的非确定性） |

参与对比的行（每个数据集都是各自数据集上训练的 checkpoint）：

| 行 | 内容 | 来源 |
|---|---|---|
| IMUHOI++ (ours) | 论文版 HP + VC-v5ar + OT v2_armrot_biclose | 本地，论文结果 |
| IMU-HOI | 三分支 IMU-HOI（vc_imuhoi_ot_3branch），7/3 协议下重训 | 本地，论文结果 |
| IMUHOI++ (server retrain) | 服务器上重训的完整 OT，作为两个 OT 消融的参照（跨 GPU 训练结果不逐位一致，所以消融不和论文行比） | 服务器 `ot_ablation_20261102` |
| w/o closed loop | OT 去掉闭环：每只手各自用独立的 FK 头，不回灌状态，不做前臂旋转和 FK 滤波，保留 biclose | 服务器 |
| learned gate, no static | 三个预测头 + 64×1 的学习门控，去掉静止候选和静止门控，也去掉 biclose | 服务器 |
| IMU-HOI VC + our OT | 只把 VC 换成 IMU-HOI 的 | 本地，06 VC 消融 |
| our VC + IMU-HOI OT | 只把 OT 换成 IMU-HOI 的 | 本地，06 VC 消融 |

注意：IMU-HOI 的 OT 阶段是 `--joint_train`，会和 HP 一起微调，评测时用的是微调后的 `best_human_pose.pt`。所以凡是用 IMU-HOI OT 的行（IMU-HOI、our VC + IMU-HOI OT），人体根节点轨迹也和我们的不同。我们的各行共用同一个冻结的 HP，再加 OT 的 refine 头。

## 指标定义

- **逐帧误差**：物体误差为 `||p_obj − p̂_obj||`。HOI 误差只在 GT 接触帧上计算，即接触手的 `||(p̂_obj − p̂_palm) − (p_obj − p_palm)||`，双手都接触时取平均。根节点误差只用于诊断。逐帧误差按序列重新平均后，与表中的物体 / HOI 误差完全一致。
- **曲线**：按 1 s（30 帧）分箱，先算每个序列在该秒内的均值，再取跨序列中位数和 IQR。物体误差要求该秒内至少有 10 帧，HOI 至少 5 个接触观测。剩余序列不足 max(10, 20%) 时截断曲线。
- **漂移斜率**：对每个序列去掉前 2 s，用 OLS 拟合误差对帧号的斜率，单位 cm/100 帧，报告跨序列的中位数 [Q1, Q3]。物体斜率要求剩余至少 60 帧；HOI 斜率要求至少 60 个接触帧，且跨度不少于 3 s。斜率是每个序列自身的量，不受曲线后段序列组成变化的影响。
- **固定时刻误差**：每个序列在 [t−1, t) s 这一秒内的平均误差，取跨序列中位数。原计划的 60 s 只有 6–10 条序列支撑，所以改用 5/10/30/45 s。45 s 时仍有数据的序列数：BEHAVE 52/59，IMHD 13/15，HODome 36/36。OMOMO 和 PAHOI 只有 5 s 这一个点。
- **配对比较**：同一组序列上两行的中位数之差，95% 区间由 2000 次序列 bootstrap 得到；`*` 表示区间不含 0。

## 结果

### 1. IMUHOI++ vs IMU-HOI：长序列上漂移慢得多，HOI 误差不随时间增长

`drift_main_long.pdf`（BEHAVE / IMHD / HODome，物体 + HOI）：

![main](drift_main_long.png)

论文主文表 `drift_horizon_table.tex`（跨序列中位数）：

| 数据集 | 方法 | 物体斜率 | 物体 10 s | 30 s | 45 s | HOI 斜率 | HOI 10 s | 30 s | 45 s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BEHAVE | IMUHOI++ | **1.13** | **18.5** | **27.1** | **30.0** | **0.12** | **13.4** | **17.1** | **18.4** |
| BEHAVE | IMU-HOI | 4.70 | 50.5 | 96.8 | 96.5 | 1.39 | 36.7 | 45.0 | 41.2 |
| IMHD | IMUHOI++ | 0.69 | **23.3** | **26.9** | **27.7** | **0.03** | **15.2** | **14.3** | **13.7** |
| IMHD | IMU-HOI | **0.34** | 54.8 | 51.6 | 82.3 | 0.04 | 47.2 | 42.4 | 60.0 |
| HODome | IMUHOI++ | **1.11** | **19.7** | **27.8** | **31.4** | 0.13 | **13.5** | **12.9** | **12.2** |
| HODome | IMU-HOI | 3.03 | 41.9 | 62.1 | 68.7 | **−0.10** | 29.5 | 30.0 | 26.3 |

配对差（IMU-HOI − ours）：

- **物体斜率**：BEHAVE +3.57*，HODome +1.91*，OMOMO +4.26*，PAHOI +3.35*；IMHD 为 −0.36，不显著。
- **物体 30 s**：BEHAVE +69.7*，IMHD +24.7*，HODome +34.4*。
- **物体 45 s**：BEHAVE +66.6*，HODome +37.4*；IMHD +54.6，区间 [−3.6, +85.9]，只剩 13 条序列。

解读：

- **物体误差**：IMUHOI++ 的物体误差也在增长，约 1.1 cm/100 帧，即每 10 s 约 3.4 cm；45 s 时为 28–31 cm。IMU-HOI 在 BEHAVE 和 HODome 上的斜率是我们的 3–4 倍，45 s 时到 69–97 cm。
- **IMHD 的斜率不能单独看**：IMU-HOI 在前 5 s 就跳到 42 cm，之后在 40–90 cm 之间饱和、波动，拟合出的斜率反而比我们小。所以主文表把斜率和固定时刻误差放在一起。
- **HOI 误差不漂移**：IMUHOI++ 的 HOI 误差在三个长数据集上都是平的，斜率 0.03–0.13 cm/100 帧，10 s 到 45 s 之间稳定在 12–18 cm。IMU-HOI 的 HOI 误差在前几秒就升到 30–47 cm，之后一直停在高位。

短序列（`drift_main_short.pdf`，附录）：OMOMO 和 PAHOI 的序列只有 5–6 s，曲线只能画到约 7 s，这里的斜率主要反映从 GT 初始化开始的上升。

- **OMOMO**：5 s 物体误差 15.5 vs 21.5；物体斜率 3.35 vs 7.61；HOI 斜率 −0.25 vs 2.33（配对 +2.58*）。
- **PAHOI**：5 s 物体误差 12.2 vs 16.0；物体斜率 3.25 vs 6.60；HOI 斜率 −0.17 vs 2.80（配对 +2.96*）。
- **起步差异**：PAHOI 第一秒的物体误差，IMU-HOI 约 7 cm，我们约 0.5 cm。

### 2. 漂移由哪个模块决定（交叉行，`drift_cross_rows.pdf`）

| 配对 | 数据集 | 物体斜率差 | 物体 45 s 差 |
|---|---|---:|---:|
| IMU-HOI VC + our OT − ours | BEHAVE / IMHD / HODome | +0.11 / −0.02 / −0.04 | +1.7 / +2.1 / +0.2（均不显著） |
| our VC + IMU-HOI OT − IMU-HOI | BEHAVE | −0.35 | −22.8* |
| | IMHD | +4.71* | +4.3 |
| | HODome | −1.79* | −35.8* |

- **保留我们的 OT，长时漂移就和完整的 IMUHOI++ 一样**：只换 VC 时，三个长数据集的斜率和 45 s 误差都没有显著变化。换 VC 的代价只体现在前几秒（5 s：IMHD +2.2*，HODome +5.7*）。
- **BEHAVE 和 IMHD 上，漂移主要由 OT 决定**：换上我们的 VC 后，IMU-HOI OT 在 BEHAVE 上 45 s 仍有 73.8 cm，是我们的 2.5 倍；在 IMHD 上 86.5 cm，斜率甚至变大。
- **HODome 上，我们的 VC 或 OT 任意一个就足以压住漂移**：our VC + IMU-HOI OT 在 45 s 时为 32.9 cm，和我们的 31.4 cm 相当。
- **IMU-HOI OT 的漂移有一部分来自根节点**：IMU-HOI 的 OT 会和 HP 一起微调，用它的行根节点漂移也更大。45 s 根节点误差：BEHAVE 38.4 vs 23.1，IMHD 66.1 vs 24.4，HODome 25.3 vs 25.2。因此“IMU-HOI OT”实际上是 OT 结构加 HP 联合微调的整体；在 IMHD 上，这部分漂移的大头来自根节点。现有的行无法把两者分开。

### 3. OT 消融：闭环和固定融合不改变漂移速度（`drift_ot_ablation.pdf`）

两个消融相对服务器重训的完整 OT：

- **物体斜率**：五个数据集上的配对差全都不显著，区间都含 0。
- **HOI 斜率**：只有 OMOMO 上的 w/o closed loop 显著，为 −0.70*，而且是漂移更慢的方向。
- **固定时刻误差**：只有零星几格显著，方向也不一致。w/o closed loop 在 PAHOI 5 s 为 +1.23*，在 IMHD 30 s 为 −8.46*；learned gate 在 OMOMO 5 s 为 −0.95*。
- **唯一有趋势的是 learned gate 在 BEHAVE 后段变差**：30 s +3.0 [−0.0, +8.1]，45 s +10.8 [−0.1, +18.9]，都在显著边缘。BEHAVE 上物体长时间静止，去掉静止候选可能在这里体现出来。另外，HODome 序列开头物体静止，完整 OT 在前 3–4 s 的物体误差接近 0，而 learned gate 从第一帧就开始上升（5 s +5.4，不显著）。

结论：在我们的 OT 里，长时漂移的上限不靠闭环回灌或固定融合；这两个模块的作用体现在误差水平上（见服务器 `experiments/07_ot_module_ablation/paper_table.md`），而不是漂移速度上。和 IMU-HOI 的差距来自 OT 整体（第 2 节）。**这个实验不支持“闭环 OT 抑制了长时漂移”这种说法，论文里不要这样写。**

### 4. 机制：我们的物体漂移主要是继承了人体根节点的漂移（`drift_root_diagnostic.pdf`）

物体误差中位数减去根节点误差中位数（10 / 30 / 45 s）：

| 数据集 | IMUHOI++ | IMU-HOI |
|---|---|---|
| BEHAVE | 7.2 / 9.1 / 7.0 | 34.6 / 71.7 / 61.2 |
| HODome | 7.1 / 6.1 / 6.2 | 24.3 / 24.9 / 21.6 |
| IMHD | 16.0 / 12.5 / 3.0 | 43.1 / 34.5 / 63.0 |

- **IMUHOI++**：在 BEHAVE 和 HODome 上，物体误差和根节点误差同步增长，差值稳定在 6–9 cm；加上 HOI 误差是平的，说明物体一直贴着手走，绝对误差的增长来自人体本身的漂移（根节点 45 s：23–25 cm）。
- **IMU-HOI**：物体误差远超根节点误差，物体是脱离手单独漂走的。
- **注意**：这里是两个中位数之差，不是对误差做分解。要严格分解，需要导出物体在根节点坐标系下的相对误差，即 `||(p̂_obj − p̂_root) − (p_obj − p_root)||`。

这也说明，长序列物体误差的下一个瓶颈在 HP 的根节点漂移，与此前 BEHAVE 上“物体误差继承根节点漂移”的诊断一致。

## 论文可用表述（主文）

> 在 BEHAVE、IMHD、HODome 的长序列（47–60 s）上，IMUHOI++ 的 HOI 误差不随时间增长（中位斜率 0.03–0.13 cm/100 帧），物体误差 45 s 时为 28–31 cm；IMU-HOI 同一时刻为 69–97 cm，BEHAVE 和 HODome 上的漂移斜率是 IMUHOI++ 的 3–4 倍。只替换 VC 不改变 IMUHOI++ 的长时漂移，长时稳定性来自 OT。

配图：`drift_main_long.pdf`；配表：`drift_horizon_table.tex`。五个数据集的斜率表 `drift_slope_table.tex` 和其余图放附录。

## 局限

- **单 seed，选模用测试窗口**：所有行都只有一个 seed，checkpoint 按测试窗口损失选择（所有实验共同的局限）。
- **用 45 s 代替 60 s**：60 s 的支撑不够，只有 6–10 条序列。
- **IMHD 样本少**：只有 15 条序列，配对区间很宽，45 s 只剩 13 条。
- **斜率是线性拟合**：遇到饱和（IMHD 上的 IMU-HOI）会给出误导性的小值，所以要和固定时刻误差一起读。
- **OMOMO / PAHOI 的序列太短**：这两个数据集的斜率反映的是起步阶段的上升，不是长时漂移。
- **曲线后段的序列组成会变**：截断规则限制了这一点。斜率是逐序列量，配对比较用的是同一组序列，两者都不受组成变化影响。
- **HOI 的序列更少**：固定时刻 HOI 只统计当时处于接触中的序列，n 小于物体。
- **单格显著不可单独解读**：配对表有很多格，消融里零星的单格显著不应单独解读。
- **IMU-HOI OT 的根节点被一起改动**：IMU-HOI OT 的行同时改变了 HP（联合微调），第 2 节的“OT 决定漂移”是对“OT + 联合微调 HP”整体的结论。

## 文件

- `drift_main_long.pdf/png`：主图，BEHAVE / IMHD / HODome，ours vs IMU-HOI。
- `drift_main_short.pdf/png`：附录，OMOMO / PAHOI。
- `drift_ot_ablation.pdf/png`：OT 消融，五个数据集。
- `drift_cross_rows.pdf/png`：交叉行，五个数据集。
- `drift_root_diagnostic.pdf/png`：根节点误差诊断。
- `drift_tables.md`：物体 / HOI / 根节点的完整表（中位数 [IQR]），以及全部配对比较。
- `drift_horizon_table.tex`：主文表。
- `drift_slope_table.tex`：五个数据集 × 七行的斜率表。
- `drift_metrics.json`：全部数值，包括曲线。
- 原始输出：`outputs/IMUHOI++/RNN_cano/drift_b1_20261110/<dataset>/<row>/`。每个目录里有 `frames.npz`（逐帧物体 / 根节点 / 手误差、左右手相对误差、GT 接触）、`eval.json`、`verify.json`（与参照评测的比对结果）和 `job.json`（完整命令）。
- 服务器 OT 消融的 checkpoint：`outputs/IMUHOI++/RNN_cano/ot_ablation_20261102/`，目录结构与服务器相同，已做 sha256 校验。

重新生成：

```bash
# Re-run every eval with per-frame export (one GPU job at a time, ~75 min total; skips verified jobs)
python scripts/drift_b1/run_drift_evals.py            # --list / --datasets / --rows / --rerun
# Curves, tables, figures
python scripts/drift_b1/analyze_drift.py
```

`eval_batch_online.py --frame_errors_npz <path>` 是本实验新增的开关，默认关闭，开启后导出逐帧误差。
