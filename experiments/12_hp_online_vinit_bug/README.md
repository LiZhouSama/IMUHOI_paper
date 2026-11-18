# 在线 HP 初值索引 bug 与 VC 训练时的 HP 平滑（2026-11-17）

本文核对两件事：
1. 主表在 OMOMO / BEHAVE 上用的 VC，训练时 HP 平滑是否关闭；
2. 在线 HP 初值的索引 bug 是否真实存在，以及它对结果有多大影响。

## 1. VC 训练时的 HP 平滑

**结论：OMOMO 和 BEHAVE 的 VC 训练时没有开 HP 平滑；IMHD、PAHOI、HODome 的 VC 训练时开了。**

主表 IMUHOI++ 行的来源：`scripts/paper_newfull/make_paper_tables.py` → `paper_newfull_20261113/assets/full/<ds>/reference.json` → `ot_combo_20261110/local/<ds>/v2c_lg_static_biclose_s42`。这些运行没有重训 HP 和 VC，而是复用已有 checkpoint，见各运行的 `experiment_manifest.json` 中 `stages`。

| 数据集 | VC 阶段的 checkpoint | VC 训练配置中的平滑半宽 | OT 阶段 / 联合阶段 / 测试 |
|---|---|---|---|
| OMOMO | `vc_v5_20260930/omomo_v5ar/...09301324.../best.pt` | 键不存在，取默认 0，**关** | 7 / 7 / 7 |
| BEHAVE | `vc_v5_20260930/behave_v5ar/...09301147.../best.pt` | 键不存在，取默认 0，**关** | 7 / 7 / 7 |
| IMHD / PAHOI / HODome | `remaining3_v5ar_vs_imuhoi3b_20261010/<ds>/proposed/vc_v5/.../best.pt` | 7，开 | 7 / 7 / 7 |

代码路径如下：
- VC 训练时，冻结的 HP 用 VC 自己的配置构建（`train/rnn/train_velocity_contact.py:962`），然后离线推理得到 VC 的输入（`:566`）。
- 平滑半宽读取 `human_pose_smoothing_half_width`，默认为 0（`model/rnn/human_pose.py:74`），只有大于 0 时才平滑（`:635`）。
- 平滑 7 在 10-02 才写进基础配置（统一协议），晚于 09-30 训练的这两个 VC。

结果是：OMOMO 和 BEHAVE 的 VC 在速度阶段和接触阶段看到的都是未平滑的 HP 输出。之后在 VC+OT 联合阶段（约 60 个 epoch，lr 2e-4 递减），它们才在平滑后的 HP 上微调。测试时 HP 是平滑的。

影响是否显著见第 5 节：在 OMOMO 上重训检验，变化处在训练噪声以内，不改。

## 2. 在线 HP 初值的索引 bug

### 2.1 bug 是否存在：存在

- `_SENSOR_VEL_NAMES = [Root, LeftFoot, RightFoot, Head, LeftHand, RightHand]`（`configs/__init__.py:22`）。三个 SubPoser 按名字取 `v_init`（`model/rnn/human_pose.py:207-215, 623`），上肢 SubPoser 取的是位置 [4, 5]。
- 训练时 `v_init` 是 GT 的 6 个向量，布局与上面一致（`utils/utils.py:505`），没有问题。
- 在线时 `v_init` 由已发布的 `v_pred` 重建（`model/rnn/online.py:437-441`）。`v_pred` 是三个 SubPoser 输出的拼接，共 8 个向量：[Root, LFoot, RFoot, Head | Root, Head | LHand, RHand]（`human_pose.py:617-633`）。
- 因此上肢 SubPoser 在线拿到的是躯干 SubPoser 预测的骨盆和头部速度，而不是双腕速度。下肢和躯干拿到的语义正确。
- 运行时核实：在线每次调用 `v_init` 的形状都是 (8, 3)。错误初值与正确的双腕速度平均相差 0.37 m/s（OMOMO）、0.29 m/s（BEHAVE）、0.56 m/s（IMHD）、0.24 m/s（PAHOI）、0.32 m/s（HODome）。

### 2.2 测试方法

- 用论文 final 评测的原命令（各运行 `orchestrator.log` 中的 RUN 行），包括 final checkpoint、7/3 协议、噪声 seed 42。
- 包装脚本 `scripts/run_eval_hpinit.py` 只在运行时替换 `imuhoi_model` 调用的 `update_data_inits_from_history`，把 8 向量映射为训练布局（取位置 [0, 1, 2, 3, 6, 7]），因此只有上肢 SubPoser 的初值改变。仓库代码没有改动。
- OMOMO 和 BEHAVE 用同一脚本、不打补丁重跑了基线，与论文 JSON 逐位一致。IMHD / PAHOI / HODome 的基线直接用论文 JSON。
- 配对差为逐序列差的平均，括号内是 2000 次序列 bootstrap 的 95% 区间。

### 2.3 结果（修复 − 现状；cm，抖动单位为 mm/frame²）

| 数据集 | Obj Err | HOI Err | MPJPE | 手部位置误差 | 物体抖动 | 人体抖动 |
|---|---|---|---|---|---|---|
| OMOMO | 12.58 → 11.46，−1.12 [−1.25, −0.99] | 9.31 → 8.58，−0.73 [−0.82, −0.63] | 2.99 → 2.70，−0.29 | −1.07 | 4.44 → 3.40 | 2.93 → 2.48 |
| BEHAVE | 21.60 → 21.41，−0.19 [−0.48, +0.06] | 16.63 → 16.60，−0.03 [−0.38, +0.29] | 3.68 → 3.56，−0.12 | −0.20 | 4.17 → 3.79 | 3.99 → 3.60 |
| IMHD | 32.11 → 32.11，+0.00 [−0.14, +0.18] | 16.53 → 16.46，−0.06 [−0.24, +0.13] | 4.24 → 4.23，−0.00 | −0.02 | 12.25 → 12.03 | 2.31 → 2.23 |
| PAHOI | 9.18 → 8.80，−0.37 [−0.55, −0.22] | 7.08 → 6.92，−0.16 [−0.25, −0.09] | 2.06 → 1.96，−0.10 | −0.35 | 2.92 → 2.59 | 1.91 → 1.76 |
| HODome | 24.79 → 24.89，+0.10 [−0.66, +0.89] | 16.67 → 16.68，+0.01 [−0.64, +0.88] | 3.61 → 3.55，−0.06 | −0.20 | 4.37 → 3.83 | 2.57 → 2.24 |

上肢逐关节测地误差（度，现状 → 修复）：
- OMOMO：左锁骨 7.43 → 5.85，左肩 8.98 → 7.33，左肘 12.69 → 9.68，右侧相近。
- PAHOI、HODome、BEHAVE：降 0.5–1.1 度。
- IMHD：基本不变。

根节点误差在所有数据集上几乎不变（stage-1 根节点逐位相同）。左右手接触 F1 在 OMOMO 和 BEHAVE 上各升约 0.002–0.004。

### 2.4 结论与影响范围

- bug 真实存在。修复后上半身姿态和手部位置在五个数据集中的四个上显著变好（IMHD 不变），人体抖动和物体抖动在五个数据集上全部下降。
- 物体和 HOI 误差在 OMOMO（−1.12 / −0.73）和 PAHOI（−0.37 / −0.16）上显著下降；BEHAVE、IMHD、HODome 上的变化在区间内。
- **只影响在线推理，训练不受影响。** VC、OT 和联合阶段训练时，HP 用的都是 GT 的 6 向量初值。所以修复只需重跑评测，不需要重训。
- 受影响的评测：所有用 `HumanPoseModule` 做在线推理的结果。包括：
  - IMUHOI++ 主结果；
  - IMU-HOI 复现基线与 imuhoivc 行；
  - OT / VC 消融；
  - 漂移曲线、跨数据集、状态扰动、接触敏感性、接触响应曲线、HOI@15 等。
- 不受影响的是 plug-in 表中外部 HP 的行。`ExternalHumanPoseModule` 不读 `v_init`。

## 3. 文件

- `scripts/run_eval_hpinit.py`：包装脚本，`HPINIT_FIX=0|1`。
- `scripts/run_all.sh`：OMOMO / BEHAVE 的四次评测，路径指向当时的 scratchpad，重跑时需改路径。
- `scripts/compare.py`：汇总、逐关节和配对 bootstrap。
- `scripts/argv_<ds>.json`：论文 final 评测的原始 argv。
- `results/<ds>_{base,fix}.json`：评测汇总。
- `results/*_records.json.gz`：逐序列记录。
- `results/*.hpinit_stats.json`：补丁统计。
- `results/compare_<ds>.txt`：对比输出。

重跑命令（在仓库根目录，SAGE 环境）：

```bash
HPINIT_FIX=1 python experiments/12_hp_online_vinit_bug/scripts/run_eval_hpinit.py \
  experiments/12_hp_online_vinit_bug/scripts/argv_omomo.json out_fix.json out_fix_records.json
```

## 4. 论文图表中受影响的范围（按 docs/latex.tex，2026-11-17）

问题 A 指 OMOMO / BEHAVE 的 VC（09-30 训练的 v5ar）训练时没有开 HP 平滑；问题 B 指在线 HP 初值索引 bug。
来源依据：
- `scripts/paper_newfull/make_paper_tables.py`；
- `experiments/09_ot_combination_search/paper_refresh_20261113.md`；
- 实验 08（漂移，11-16 换新 full）和实验 10（状态扰动，新 full）。

判断规则：
- 问题 A 只涉及含"我们的 VC"且数据集为 OMOMO / BEHAVE 的结果。跨数据集表例外：五行都用 OMOMO 训练的模型，所以全部受影响。
  - IMUHOI 的 VC 不读 HP，不受影响。
  - 插件行的 VC 在外部 HP 上训练和测试，外部 HP 始终不平滑，前后一致，不受影响。
- 问题 B 涉及所有用 `HumanPoseModule` 做在线推理的结果。
  - 外部方法 X* 用各自框架评测，不受影响。
  - 插件行用 `ExternalHumanPoseModule`，它不读 `v_init`，不受影响。

| 图表 | 行 / 曲线 | 问题 A | 问题 B |
|---|---|---|---|
| `tab:sota_object_metrics`（8 行 × 15 格） | IMUHOI++、Our VC + IMUHOI OT | OMOMO、BEHAVE 两列，共 12 格 | 是 |
| | IMUHOI、IMUHOI VC + Our OT | 否 | 是 |
| | DIP\* / TIP\* / TransPose\* / GlobalPose\* | 否 | 否 |
| `tab:sota_human_metrics`（6 行 × 20 格） | IMUHOI++ | OMOMO、BEHAVE，共 8 格（经 refine 头间接） | 是 |
| | IMUHOI | 否 | 是 |
| | X\* 四行 | 否 | 否 |
| `tab:plug_backbone`（9 行 × 20 格） | IMUHOI++ 参照行 | OMOMO、BEHAVE，共 8 格 | 是 |
| | X\*、X\* + Plug-in 八行 | 否 | 否 |
| `tab:vc_ablation`（8 行 × 5 数据集 × 2 列） | Ours 列 | OMOMO、BEHAVE，共 16 格 | 是 |
| | IMUHOI VC 列 | 否 | 是；接触各行只通过物体速度初值间接受影响 |
| `tab:cross_dataset`（5 行 × 7 格） | 全部（OMOMO 训练的模型） | 全部 35 格 | 是 |
| `tab:ablation_heads`（4 行 × 20 格） | IMUHOI++、w/o adaptive expert fusion、w/o object-state modelling | OMOMO、BEHAVE，共 24 格 | 是 |
| | IMUHOI | 否 | 是 |
| `tab:drift`（4 行 × 15 格，IMHD / BEHAVE / HODome） | IMUHOI++、Our VC + IMUHOI OT | BEHAVE，共 10 格 | 是 |
| | IMUHOI、IMUHOI VC + Our OT | 否 | 是 |
| `fig:vc_response`（OMOMO / BEHAVE / HODome） | IMUHOI++ 曲线 | OMOMO、BEHAVE | 是 |
| | IMUHOI++ w/ IMUHOI VC、IMUHOI 曲线 | 否 | 间接（物体速度初值） |
| `fig:contact_sensitivity`（5 数据集） | IMUHOI++ | OMOMO、BEHAVE 两个面板 | 是 |
| `fig:drift`（IMHD / BEHAVE / HODome） | 同 `tab:drift` | BEHAVE 列的两条我们的 VC 曲线 | 是 |
| `fig:perturbation`（5 数据集） | IMUHOI++、w/o object-state modelling | OMOMO、BEHAVE 面板 | 是 |
| | IMUHOI | 否 | 是 |
| 引言里的 67.7% / 74.8% | 由主表 IMUHOI++ 与 IMUHOI 计算 | 是 | 是 |

**合计：**
- 问题 A：7 张表中的 113 格，加上 4 张图里 OMOMO / BEHAVE 的部分。
- 问题 B：7 张表中的 375 格（全部非外部方法的行），加上全部 4 张数据图。

第 5 节的重训检验表明，问题 A 在 OMOMO 上的影响处在训练噪声以内，这些格子保持现状。

问题 B 的幅度只在 IMUHOI++ 行上实测过（第 2.3 节）。其余行（IMUHOI 复现基线等）同样走有 bug 的 HP 初值，幅度未测。

## 5. HP 平滑的影响是否显著：OMOMO 重训检验（2026-11-17）

**结论：不显著，不改。** 把 OMOMO 的 VC 改成在平滑后的 HP 输出上训练，物体误差和 HOI 误差的变化都不超过 0.05 cm，处在训练噪声以内。按事先约定，OMOMO / BEHAVE 的 VC 以及第 4 节中问题 A 涉及的 113 格都保持现状。

设计：
- 处理组只改一个变量：VC 训练配置加上 `human_pose_smoothing_half_width: 7` 和 `human_pose_smoothing_polyorder: 2`。其余设置与 09-30 的 v5ar VC 相同：同一个 HP、seed 42、300 epoch、Noitom 噪声。用 `diff` 核对过，两个 VC 的 `config.yaml` 只差这两个键和路径。
- OT 阶段和联合阶段沿用主表 OMOMO 运行（`ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42`）的命令，只换 VC checkpoint。两次运行的 OT 配置只差 `save_dir`。
- 评测用 final checkpoint、7/3 协议、噪声 seed 42。现状（bug 未修）和修复 HP 初值（第 2 节的包装脚本）两种协议各评一次，与已发表模型在同一协议下逐序列配对比较。
- 噪声尺度：OMOMO full 在 3 个重复单元（机器 + 训练种子）上的标准差为物体 0.07、HOI 0.04、物体抖动 0.13（`experiments/09_ot_combination_search/ablation_table_final.md`）。这 3 个单元共用同一个 VC，所以 VC 也重训时的噪声会比这更大。

结果（平滑重训 − 已发表；误差单位 cm，抖动单位 mm/frame²；括号内是逐序列配对 bootstrap 的 95% 区间）：

| 协议 | Obj Err | HOI Err | 物体抖动 | MPJPE | 根节点误差 | 左 / 右手接触 F1 |
|---|---|---|---|---|---|---|
| 现状（bug 未修） | 12.58 → 12.53，−0.05 [−0.24, +0.12] | 9.31 → 9.27，−0.04 [−0.20, +0.12] | 4.44 → 4.32，−0.12 [−0.18, −0.07] | 2.992 → 2.991 | 5.95 → 6.01 | −0.004 / −0.001 |
| 修复 HP 初值 | 11.46 → 11.42，−0.04 [−0.22, +0.13] | 8.58 → 8.55，−0.03 [−0.20, +0.14] | 3.40 → 3.33，−0.06 [−0.11, −0.02] | 2.698 → 2.696 | 5.94 → 6.01 | −0.003 / −0.001 |

解读：
- 物体和 HOI：两种协议下的变化都小于一个训练噪声标准差，配对区间都跨过 0。
- 物体抖动：两种协议下都略有下降（−0.12 / −0.06，即 2.7% / 1.9%），逐序列区间不含 0。但幅度不超过训练噪声标准差 0.13，一次重训无法把它和训练噪声区分开。方向与机制一致：VC 的输入更平滑了。
- 根节点误差在两种协议下都略升（+0.05 / +0.07）。HP 是冻结的，根节点只通过已发布状态的反馈间接变化，幅度很小。
- 两个问题互不影响：在平滑重训的模型上，修复 HP 初值的收益是物体 −1.11、HOI −0.72，与已发表模型上的 −1.12 / −0.73 一致。这也在一次独立训练上复现了第 2 节的结论。
- BEHAVE 没有重训。以往 BEHAVE 的单种子比较不可靠（09-30 的 VC-v5 实验），要下结论至少需要两个种子。按"不显著就不改"的约定，暂不做。

文件（`smoothing_retrain/`）：
- `vc_config_omomo_v5ar_sm7.yaml`：处理组的 VC 配置。
- `run_omomo_sm7.sh`：VC 重训、OT 阶段与联合阶段，以及 best / final 评测。运行根目录是 `outputs/IMUHOI++/RNN_cano/hp_smoothing_vc_20261117`。
- `argv_omomo_sm7.json`、`run_fix_eval.sh`：修复协议下的评测。
- `compare_runs.py`：汇总指标和逐序列配对 bootstrap。用法 `python compare_runs.py omomo A.json B.json`，需要同名的 `_records.json`。
- `results/omomo_sm7_{base,fix}.json`、`results/*_records.json.gz`、`results/compare_omomo_{bugon,fix}.txt`。
