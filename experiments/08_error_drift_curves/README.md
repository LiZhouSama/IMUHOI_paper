# 08 误差随时间的漂移曲线（B1）

日期：2026-11-10 首次完成，2026-11-16 换成新 full 后重跑，2026-11-17 整理出论文版。

## 论文版（直接使用这一节的文件）

| 文件 | 用途 |
|---|---|
| `paper_section.tex` | 可直接粘贴进 `docs/latex.tex`，分两部分。第 1 部分是正文，替换 `\subsubsection{Long-Horizon Drift and Tracking Stability}` 下的 "doing" 那一行；第 2 部分是图环境和表环境，和其他浮动体放在一起 |
| `drift_long_horizon.pdf` | 论文图 `fig:drift`，需要上传到 Overleaf 的 `Figures/` |
| `paper_table.tex` / `.md` | 论文表 `tab:drift`，由脚本生成；`paper_section.tex` 里的表与它完全相同 |

**论文图的设计**：三张有效图合并成一张通栏图（7.0 × 4.35 in）。

- **布局**：3 行依次为 Obj Err、HOI Err、Root Err；3 列为 IMHD、BEHAVE、HODOME，按论文的数据集顺序。
- **四条线**：与主表 `tab:sota_object_metrics` 的四行一一对应。
  - 中位线 + IQR 带：IMUHOI++、IMUHOI。
  - 只画中位线，用两种不同的虚线区分：IMUHOI VC + Our OT、Our VC + IMUHOI OT。
- **配色**：与论文已有的 `fig:vc_response` 一致，同一方法在两张图里颜色相同：IMUHOI++ 蓝、IMUHOI 黄、IMUHOI VC + Our OT 青绿；Our VC + IMUHOI OT 用洋红。
  - 这组四色在白底上已通过 dataviz 的两两校验。
  - 青绿和洋红在色盲视角下只有 6.1，处于合法区间的下限，所以两条线另用不同的虚线样式区分。
- **字号和数据集名**：沿用论文其他图（DejaVu Sans 7 pt，pdf.fonttype 42），数据集名按论文写法（HODOME）。
- **为什么不画 OMOMO 和 PAHOI**：它们的序列中位长度只有 5.3 / 6.3 s，曲线只能画到约 7 s，看到的是起步阶段的上升，不是长时漂移。正文里交代了这一点。

**论文表的设计**：每个数据集给 5 列，依次是 Obj Err 10 s / 45 s / 斜率、HOI Err 45 s / 斜率，全部为跨序列中位数。只加粗误差列。斜率不排名，因为误差饱和的方法斜率反而小（IMUHOI 在 IMHD 上就是这样），表注里已说明。

**正文**（英文，4 段）的每个数字都已和 `drift_metrics.json` 核对过：

1. 设置和定义。
2. HOI 不漂移；物体漂移比 IMUHOI 慢 2.8–3.4 倍；IMHD 上 IMUHOI 是饱和。
3. 两条模块互换线把长时稳定性归因到我们的 OT。
4. 我们剩下的物体漂移来自人体根节点。

已用 IEEEtran（`10pt,journal,compsoc`）配合论文的 L/C 列类型实际编译过，图、表、正文都没有错误或 overfull。

**放进论文前要知道的（不写进正文）**：

- **配对 bootstrap（ours vs IMUHOI，2000 次）**
  - 物体斜率：BEHAVE +3.33 [1.97, 6.30]、HODOME +1.96 [1.34, 3.02] 显著；IMHD −0.44，不显著（饱和）。
  - 45 s 物体误差：BEHAVE +67.2、HODOME +41.3 显著；IMHD +52.9 [−4.1, +85.8] 不显著，只剩 13 条序列。
  - 45 s HOI 误差：三个数据集都显著（IMHD +47.3 [10.3, 80.0]）。
- **IMUHOI VC + Our OT vs ours**：三个数据集上斜率和 45 s 误差的配对区间都含 0。
- **第 4 段是描述性的**：比较的是两个中位数之差，不是逐帧的误差分解。

## 原始三张图（新 full，命名为实验内部写法）

论文版已覆盖这三张图的内容；保留它们作为 5 个数据集的完整版本，可放附录。注意它们的方法名（IMU-HOI）、数据集写法（HODome）和配色与论文不一致，要用的话需要按论文版的写法重画。

| 图 | 内容 |
|---|---|
| `drift_main_long.pdf` | BEHAVE / IMHD / HODome 三个长序列数据集，IMUHOI++ 与 IMU-HOI 的物体误差和 HOI 误差随时间变化 |
| `drift_cross_rows.pdf` | 模块互换：5 个数据集，IMUHOI++、IMU-HOI、IMU-HOI VC + our OT、our VC + IMU-HOI OT 四行 |
| `drift_root_diagnostic.pdf` | 根节点误差随时间变化，IMUHOI++ 与 IMU-HOI，5 个数据集 |

旧 full（`v2_armrot_biclose`）的全部结果，包括旧 OT 消融的曲线，都移到了 `old_full_v2_armrot_biclose/`，不再使用。`x-drift_main_short.pdf` 和 `x-drift_ot_ablation.pdf` 是用户标记为不用的旧图。

## 问题

在线推理时，物体误差和 HOI 误差会不会随时间累积？IMUHOI++ 和 IMU-HOI 谁漂得更慢？漂移由 VC 还是 OT 决定？

## 设置

| 项目 | 内容 |
|---|---|
| 数据集 | 5 个数据集的完整测试序列：OMOMO 1173、BEHAVE 59、IMHD 15、PAHOI 113、HODome 36 条。OMOMO 和 PAHOI 的序列长度中位数为 160 / 188 帧；BEHAVE / IMHD / HODome 为 47–60 s |
| 协议 | 统一在线协议 7/3，窗口 60 / 前瞻 10，online batch 48，seed 42，Noitom 噪声 seed 42 |
| 复现校验 | 每一行都用原评测 `*_records.json` 里的检查点和协议重跑，同时导出逐帧误差；跑完后与论文所用的评测 JSON 比对。20 个任务全部吻合，误差为 0 |

| 行 | 内容 | 来源 |
|---|---|---|
| IMUHOI++ (ours) | 新 full：HP + VC-v5ar + OT `v2c_lg_static_biclose`，seed 42，final 检查点 | `paper_newfull_20261113/results/paper/sources.json` 中的 `full/<ds>`（主表这一行） |
| IMU-HOI | 三分支 IMU-HOI，7/3 协议下重训 | 主表基线 |
| IMU-HOI VC + our OT | IMU-HOI 的 VC 配新 full 的 OT，seed 42，final 检查点 | `sources.json` 中的 `imuhoivc/<ds>`（主表交叉行） |
| our VC + IMU-HOI OT | 我们的 VC 配 IMU-HOI 的 OT | 主表交叉行，不含我们的 OT，所以不受换 full 影响 |

IMU-HOI 的 OT 阶段用 `--joint_train` 训练，会和 HP 一起微调，评测时加载的是微调后的 `best_human_pose.pt`。所以凡是用 IMU-HOI OT 的两行（IMU-HOI、our VC + IMU-HOI OT），人体根节点轨迹也和我们不同。我们的两行共用同一个冻结的 HP，外加 OT 的 refine 头。

## 指标定义

- **逐帧误差**
  - 物体误差：`||p_obj − p̂_obj||`。
  - HOI 误差：只在 GT 接触帧上计算，即接触手的 `||(p̂_obj − p̂_palm) − (p_obj − p_palm)||`，双手都接触时取两手平均。
  - 根节点误差：只用于诊断。
  - 逐帧误差按序列重新平均后，与表中的物体 / HOI 误差完全一致。
- **曲线**
  - 按 1 s（30 帧）分箱，每个序列先在箱内求均值，再取跨序列的中位数和 IQR。
  - 物体误差要求箱内至少 10 帧，HOI 要求至少 5 个接触观测。
  - 剩余序列不足 max(10, 20%) 时截断曲线。
- **漂移斜率**
  - 每个序列去掉前 2 s，用 OLS 拟合误差对帧号的斜率，单位 cm/100 帧。
  - 报告跨序列中位数 [Q1, Q3]。这是逐序列的量，不受曲线后段序列组成变化的影响。
- **固定时刻误差**：序列在 [t−1, t) s 这一秒内的平均误差。45 s 时仍有数据的序列数：BEHAVE 52/59，IMHD 13/15，HODome 36/36。
- **配对比较**：同一组序列上两行的中位数之差，95% 区间由 2000 次序列 bootstrap 得到，`*` 表示区间不含 0。

## 结果

### 1. 长序列：IMUHOI++ 漂移慢得多，HOI 误差不随时间增长（`drift_main_long.pdf`）

![main](drift_main_long.png)

`drift_horizon_table.tex`，跨序列中位数：

| 数据集 | 方法 | 物体斜率 | 物体 10 s | 30 s | 45 s | HOI 斜率 | HOI 10 s | 30 s | 45 s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BEHAVE | IMUHOI++ | **1.37** | **15.3** | **24.7** | **29.4** | **0.21** | **12.3** | **13.5** | **18.9** |
| BEHAVE | IMU-HOI | 4.70 | 50.5 | 96.8 | 96.5 | 1.39 | 36.7 | 45.0 | 41.2 |
| IMHD | IMUHOI++ | 0.78 | **19.7** | **26.8** | **29.4** | **0.02** | **15.0** | **12.1** | **12.7** |
| IMHD | IMU-HOI | **0.34** | 54.8 | 51.6 | 82.3 | 0.04 | 47.2 | 42.4 | 60.0 |
| HODome | IMUHOI++ | **1.07** | **16.8** | **27.8** | **27.4** | **0.05** | **12.6** | **13.2** | **12.8** |
| HODome | IMU-HOI | 3.03 | 41.9 | 62.1 | 68.7 | −0.10 | 29.5 | 30.0 | 26.3 |

配对差（IMU-HOI − ours）：

| 指标 | BEHAVE | HODome | IMHD |
|---|---:|---:|---:|
| 物体斜率 | +3.33* | +1.96* | −0.44，不显著 |
| 物体 30 s | +72.1* | +34.4* | +24.8* |
| 物体 45 s | +67.2* | +41.3* | +52.9，区间 [−4.1, +85.8] |

IMHD 45 s 时只剩 13 条序列。

- **物体误差**：IMUHOI++ 的物体误差仍在增长，约 0.8–1.4 cm/100 帧，45 s 时为 27–29 cm。IMU-HOI 在 BEHAVE / HODome 上的斜率是我们的 2–3.4 倍，45 s 时为 69–97 cm。
- **IMHD 的斜率不能单独看**：IMU-HOI 在前 5 s 内就升到约 42 cm，之后在 40–90 cm 之间饱和、波动，拟合出的斜率反而比我们小。所以主文表把斜率和固定时刻误差并列。
- **HOI 误差不漂移**：IMUHOI++ 在三个长数据集上的 HOI 斜率为 0.02–0.21 cm/100 帧，从 10 s 到 45 s 保持在 12–19 cm。IMU-HOI 的 HOI 误差前几秒就升到 30–47 cm，之后一直停在高位。

短序列（OMOMO / PAHOI 的曲线只到约 7 s，斜率主要反映从 GT 初始化开始的上升阶段）：

| 指标 | OMOMO | PAHOI |
|---|---:|---:|
| 5 s 物体误差（ours vs IMU-HOI） | 15.4 vs 21.5（配对 +6.09*） | 11.1 vs 16.0（+4.93*） |
| 物体斜率 | 3.21 vs 7.61（+4.40*） | 3.35 vs 6.60（+3.25*） |
| HOI 斜率 | −0.19 vs 2.33（+2.52*） | 0.06 vs 2.80（+2.73*） |

### 2. 模块互换：长时稳定性来自我们的 OT（`drift_cross_rows.pdf`）

| 配对 | 数据集 | 物体斜率差 | 物体 45 s 差 |
|---|---|---:|---:|
| IMU-HOI VC + our OT − ours | BEHAVE / IMHD / HODome | −0.11 / −0.04 / +0.01 | +1.4 / +4.5 / +2.5（均不显著） |
| our VC + IMU-HOI OT − IMU-HOI | BEHAVE | −0.35 | −22.8* |
| | IMHD | +4.71* | +4.3 |
| | HODome | −1.79* | −35.8* |

- **只要 OT 是我们的，长时漂移就和完整 IMUHOI++ 一样**：换成 IMU-HOI 的 VC 后，三个长数据集上的斜率和 45 s 误差都没有显著变化。VC 的作用只体现在误差水平上：BEHAVE 10 s +3.7，区间 [−0.2, +8.0]；OMOMO 斜率 +1.05*。
- **BEHAVE / IMHD 上，漂移由 OT 决定**：IMU-HOI 的 OT 即使配上我们的 VC，BEHAVE 45 s 仍有 73.8 cm（是我们的 2.5 倍），IMHD 为 86.5 cm，斜率甚至更大。
- **HODome 上，我们的 VC 或 OT 任一个就足以压住漂移**：our VC + IMU-HOI OT 在 45 s 时为 32.9 cm。
- **IMU-HOI OT 的影响有一部分经由根节点**：IMU-HOI 的 OT 会和 HP 联合微调。our VC + IMU-HOI OT 的 45 s 根节点误差为 BEHAVE 38.4、IMHD 66.1、HODome 25.3；IMU-HOI VC + our OT 为 23.0、23.7、23.8。所以“IMU-HOI OT”指的是 OT 结构加联合微调后的 HP 这一整体。IMHD 上它的漂移大部分来自根节点，现有的行无法把两者分开。

### 3. 机制：我们的物体漂移主要来自人体根节点（`drift_root_diagnostic.pdf`）

物体误差中位数减去根节点误差中位数（10 / 30 / 45 s）：

| 数据集 | IMUHOI++ | IMU-HOI |
|---|---|---|
| BEHAVE | 3.9 / 6.9 / 6.0 | 34.7 / 71.6 / 61.3 |
| HODome | 5.4 / 6.5 / 2.3 | 24.3 / 24.9 / 21.7 |
| IMHD | 11.5 / 13.2 / 6.5 | 43.1 / 34.5 / 63.0 |

- **IMUHOI++**：物体误差与根节点误差同步增长，差值在 2–13 cm 之间、没有增大的趋势。结合 HOI 误差不随时间增长，说明物体一直贴着手，绝对误差的增长来自人体本身的漂移。45 s 时根节点误差为 23–25 cm。
- **IMU-HOI**：物体误差远大于根节点误差，物体是脱离手单独漂走的。HODome 上它的根节点也漂得更快：45 s 时 47.1 vs 25.2。
- **这只是两个中位数之差，不是严格的分解**：严格分解需要导出物体在根节点坐标系下的误差 `||(p̂_obj − p̂_root) − (p_obj − p_root)||`。

## 局限

- **单次训练、单 seed**：IMU-HOI 行选的是 best 检查点（主表规则），我们的行用 final 检查点（论文规则）。
- **60 s 支撑不够**：只有 6–10 条序列能到 60 s，所以最长只报到 45 s。
- **IMHD 只有 15 条序列**：配对区间很宽。
- **线性斜率在误差饱和时会给出偏小的值**：IMU-HOI 在 IMHD 上就是这种情况，必须和固定时刻误差一起读。
- **OMOMO / PAHOI 的序列太短**：斜率反映的是起步阶段的上升，不是长时漂移。
- **IMU-HOI OT 两行同时改变了 HP**：因为它们做了联合微调，见第 2 节。

## 文件

- 三张论文图各有 `.pdf` 和 `.png`。
- `drift_horizon_table.tex`：长序列上 ours vs IMU-HOI 的斜率和 10 / 30 / 45 s 误差，可作为配图表。
- `drift_slope_table.tex`：5 个数据集 × 4 行的斜率。
- `drift_tables.md`：物体 / HOI / 根节点的完整表（中位数 [IQR]）和全部配对比较。
- `drift_metrics.json`：全部数值，包括曲线本身。
- 原始输出在 `outputs/IMUHOI++/RNN_cano/drift_b1_20261110/<ds>/<run>/`。run 名对应关系：ours → `ours_newfull`，IMU-HOI VC + our OT → `imuhoivc_newfull`，IMU-HOI → `imuhoi3b`，our VC + IMU-HOI OT → `ourvc_imuhoiot`。每个目录包含：
  - `frames.npz`：逐帧误差和 GT 接触。
  - `eval.json`
  - `verify.json`：与论文评测的比对结果。
  - `job.json`：完整的评测命令。

重新生成：

```bash
# Per-frame export, one GPU job at a time; verified jobs are skipped (~25 min for the two new-full rows)
python scripts/drift_b1/run_drift_evals.py --rows ours_newfull imuhoivc_newfull imuhoi3b ourvc_imuhoiot
# Figures + tables (paper rows only; fails if any row lacks a reproduced run)
python scripts/drift_b1/analyze_drift.py
# Paper figure drift_long_horizon.{pdf,png} + paper_table.{tex,md} (reads drift_metrics.json)
python scripts/drift_b1/make_paper_drift.py
```

`paper_section.tex` 的正文是手写的。重新生成后，如果数字有变，要手动更新正文，并把 `paper_table.tex` 重新拼到 `paper_section.tex` 末尾。

`eval_batch_online.py --frame_errors_npz <path>` 是本实验新增的开关，默认关闭，开启后导出逐帧误差。
