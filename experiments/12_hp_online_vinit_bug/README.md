# 在线 HP 初值索引 bug 与 VC 训练时的 HP 平滑（2026-11-17）

> 2026-11-21：PAHOI 的物体平移有预处理 bug（见 [`14`](../14_pahoi_object_alignment_fix/README.md)）。本文件里 PAHOI 的数字（修复在线 HP 初值前后的对比、表格的 PAHOI 行）来自修复前的语料，已作废，不要引用；`results/` 和 `scripts/` 里的 PAHOI 文件已移出仓库。在线 HP 初值修复本身对 PAHOI 的处理不变：修复后语料上的论文评测同样用修复后的代码。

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

## 6. 修复与论文重评（2026-11-18）

**结论**：在线 HP 初值 bug 已在代码中修复，论文中所有依赖 `HumanPoseModule` 在线推理的表和图都用修复后的代码按原命令重评，并已写回 `docs/latex.tex`。论文的结论和排名都不变：
- 主表 IMUHOI++ 在 OMOMO 上物体 / HOI 误差降 1.12 / 0.73 cm，PAHOI 降 0.37 / 0.16 cm，其余三个数据集基本不变。
- 人体抖动和物体抖动在全部数据集上都下降。
- 引言里的百分比从 67.7% / 74.8% 变为 68.1% / 75.1%。

### 6.1 代码修复

- `model/rnn/human_pose.py` 新增 `HumanPoseModule._v_init_to_name_table`，在 `forward()` 开头调用。
  - 输入是发布格式的 8 向量 `v_init` 时，按名字映射回 6 名称表，即取位置 [0, 1, 2, 3, 6, 7]；名字重复时取第一次出现，也就是下肢 SubPoser 的那一个。
  - 训练和离线推理传入的是 6 向量，不受影响，所以不需要重训。
- 测试：`test/test_rnn_human_pose_online_state.py`、`test_rnn_hp_smoothing_and_vc_init.py`、`test_rnn_vc_ot_compat.py`、`test_contact_segment_endpoints.py` 共 79 项全部通过。
- 修复后的 OMOMO 评测（`codefix/omomo_codefix.json`）与第 2 节运行时替换的实测（`results/omomo_fix.json`）逐位一致。

### 6.2 重评批次与校验

- 批次根目录：`outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/`。
  - `specs/<job>.json`：任务定义；
  - `runs/<group>/...`：输出、`run.log` 和 `verification.json`；
  - `queue/`：worker 的状态和日志；
  - `results/`：表、图和分析结果。
- 脚本都在 `scripts/paper_hpfix/`：
  - `build_jobs.py`、`merge_inventory.py`：生成任务队列。
  - `run_job.py`：运行并校验一个任务。`--verify-only` 只校验已有输出，不重跑。
  - `status.py`：查看进度，`--wait` 等待指定组完成。
  - `legacy_vinit.py`：关闭修复，复现修复前的结果。
  - `make_views.py`：把输出整理成分析脚本要读的目录结构。
  - `make_tables.py`：生成论文表格。
  - `sync_latex.py`：把表格和引言百分比写进 `docs/latex.tex`。
  - `analyze_{contacts,drift,b3,sensitivity}_hpfix.py`：各图表的分析。
  - `b3_readme_tables.py`：生成 B3 README 的表格。
- 队列共 217 个任务，单 GPU、单 lane 依次运行：

  | 组 | 任务数 | 内容 |
  |---|---|---|
  | main | 20 | 主表 4 行 × 5 个数据集，同时导出逐帧误差 |
  | drift | 1 | OMOMO IMUHOI++ 的逐帧误差 |
  | abl | 10 | 两个 OT 消融 × 5 |
  | cross | 4 | OMOMO 训练、4 个目标数据集 |
  | probs | 13 | 逐帧概率：full、imuhoivc × 5，IMUHOI × 3 |
  | b3 / b3mech | 15 / 6 | 状态扰动；机制对照 |
  | sens | 140 | 接触误差敏感性：p00 + 27 个条件，× 5 |
  | legacy | 8 | 修复前代码的复现检查 |

- 每个任务都按原命令重跑（路径换成本机）。`run_job.py` 逐项核对以下几点，全部通过才写 `job.done`：
  - 评测协议与原评测相同，指向同一文件内容的路径视为相同；
  - 序列集合相同；
  - 指标有限；
  - 有参照的任务与参照的差在容差内（0.01 cm，F1 1e-4）：
    - 主表 IMUHOI++ 的参照是第 2 节的实测；
    - 概率导出和敏感性 p00 的参照是主表重评。
- **修复前代码的复现**：8 个 legacy 任务用 `legacy_vinit.py` 关闭修复后重跑：
  - 6 个评测逐位复现原值，只有跨数据集 PAHOI 与服务器原值差 0.0016 cm；
  - 2 个 B3 任务的全部结果数组相同。
  - 所以下面的数值变化全部来自修复，与换机器、换代码版本无关。
- 217 个任务在 2026-11-19 凌晨全部完成，全部通过校验。
- **两次校验误报**，都用 `--verify-only` 重新核对，没有重跑：
  - full 行在 BEHAVE / IMHD / HODome 上的概率导出：
    - 误报原因：原评测用 `ot_combo` 下的原始 checkpoint，新任务用 `paper_newfull/assets` 下的拷贝（逐字节相同）；body model 路径一个相对、一个绝对。
    - 修正：协议核对改为比较文件内容。
  - 两个 legacy B3 任务：
    - 误报原因：比较了 `meta/elapsed_s`（运行耗时）和 `meta/argv`（命令行）。
    - 修正：这两项是运行元数据，已排除。

### 6.3 论文表格

主表 IMUHOI++（修复前 → 修复后）：

| 数据集 | Obj Err | HOI Err | MPJPE | MPJRE | Root Err | Jitter | Obj Jitter |
|---|---|---|---|---|---|---|---|
| OMOMO | 12.58 → 11.46 | 9.31 → 8.58 | 2.99 → 2.70 | 4.39 → 4.07 | 5.95 → 5.94 | 2.93 → 2.48 | 4.44 → 3.40 |
| IMHD | 32.11 → 32.11 | 16.53 → 16.46 | 4.24 → 4.23 | 6.46 → 6.46 | 21.37 → 21.37 | 2.31 → 2.23 | 12.24 → 12.03 |
| BEHAVE | 21.60 → 21.41 | 16.63 → 16.60 | 3.68 → 3.56 | 6.32 → 6.19 | 16.19 → 16.19 | 3.99 → 3.60 | 4.17 → 3.79 |
| HODome | 24.79 → 24.89 | 16.67 → 16.68 | 3.61 → 3.55 | 5.84 → 5.76 | 20.18 → 20.19 | 2.57 → 2.24 | 4.37 → 3.83 |
| PAHOI | 9.18 → 8.80 | 7.08 → 6.92 | 2.06 → 1.96 | 2.82 → 2.72 | 5.05 → 5.07 | 1.91 → 1.76 | 2.92 → 2.59 |

改动范围（每一格的前后值见 `hpfix_20261118/changes.md`，来源见 `hpfix_20261118/sources.json`）：
- **`tab:sota_object_metrics`**：IMUHOI、IMUHOI VC + Our OT、Our VC + IMUHOI OT、IMUHOI++ 四行。DIP\* / TIP\* / TransPose\* / GlobalPose\* 用各自的框架评测，不受影响，保持原样。
- **`tab:sota_human_metrics`**：IMUHOI 和 IMUHOI++ 两行。
- **`tab:plug_backbone`**：只有 IMUHOI++ 参照行。插件行用的 `ExternalHumanPoseModule` 不读 `v_init`，不受影响。
- **`tab:vc_ablation`**：两列都变（见 `experiments/06_vc_module_ablation`）。
- **`tab:cross_dataset`**：五行都变（见 `experiments/07_cross_dataset_generalization`）。
- **`tab:ablation_heads`**：四行都变（见 `experiments/09_ot_combination_search` 第 7.1 节）。
- **`tab:drift`**：四行都变（见 `experiments/08_error_drift_curves`）。

**正文里的数字和说法：**
- **引言贡献点的百分比**：按 1 − Σ_ds IMUHOI++ / Σ_ds IMUHOI 在五个数据集上计算（11-14 的 67.7% / 74.8% 也用这个公式），物体 68.14%、HOI 75.08%，写为 68.1% / 75.1%。
- **"lowest hand–object and root-translation errors on all five benchmarks"**：仍然成立。对照方法是 DIP\*、TIP\*、TransPose\*、GlobalPose\*、IMUHOI，IMHD 的根节点误差 21.37 对 21.56 是最小的差距。
  - 插件行和 IMUHOI VC + Our OT 交叉行都用了我们的模块，修复前就不计入这一说法。
- **"best contact F1 on all five benchmarks"**：
  - PAHOI 右手 F1 两列都显示 92.9，表中两者加粗；未取整时是 92.85 对 IMUHOI VC 的 92.91。
  - 修复前是 92.8 对 92.9，那时这句话在这一格上本来就不成立。
  - 其余 14 格都是我们更高。

**加粗位置的变化**（差距都不显著）：
- 主表 HODome HOI：现在是 IMUHOI VC + Our OT 最低（16.60 对 16.68）。
- VC 表 HODome HOI：同上。
- `tab:drift` HODome 的 10 s / 45 s 物体误差和 45 s HOI 误差：现在是 IMUHOI VC + Our OT 最低（−0.7 / −0.9 / −1.8 cm，配对区间都含 0）。
- 消融表 IMHD HOI：w/o 自适应专家融合与新 full 的先后翻转（16.48 对 16.46），加粗仍在 w/o 物体状态建模（15.84）。

`docs/latex.tex` 的修改：
- 只替换了表格数据行和引言里的两个百分比，用户在 11-18 上午对贡献点的修改都保留了。
- 修改前的备份为 `docs/backup/latex.before_hpfix_20261118T142406.tex`（六张表 + 百分比）和 `latex.before_hpfix_20261118T145120.tex`（VC 表）。
- 本地用 IEEEtran 编译检查：12 页，没有错误、未定义引用或溢出。

### 6.4 论文图

图片需要手动上传到 Overleaf 的 `Figures/`：

| 图 | 文件 | 变化 |
|---|---|---|
| `fig:vc_response` | `experiments/03_vc_contact_event_timing/response_curves/vc_response_curves.pdf` | 结论不变：松手的峰值斜率在三个数据集上都是我们陡 1.2–2.2 倍 |
| `fig:drift` | `experiments/08_error_drift_curves/drift_long_horizon.pdf` | 结论不变；HODome 上 IMUHOI VC + Our OT 的曲线与 IMUHOI++ 交叠 |
| `fig:contact_sensitivity` | `experiments/05_contact_error_sensitivity/contact_sensitivity_obj.pdf` | 结论不变。精确 GT 接触下 OMOMO 的物体误差 12.19 → 11.06；270 个增量的变化中位数 0.03 cm，最大 0.41 cm。几条文字说法的适用范围变了，见 05 的"论文版"一节 |
| `fig:perturbation` | `experiments/10_state_recovery_b3/perturbation_recovery.pdf`（附录图 `perturbation_filter.pdf` 也已更新） | 结论不变。w/o 状态建模在 HODome 上的回声 0.47 → 0.41；`paper_section.tex` 的数字已更新 |

### 6.5 没有重跑的实验

以下实验都不在论文里，或者已被论文版取代。各自 README 顶部已注明“修复前”：
- 01：旧 full 的五数据集对比。
- 02：交互方式探针。
- 04：身体部位剔除和积分梯度。
- 11：定性候选。注意 `outputs/qualitative_20261117/overlay/` 的合图是修复前渲染的，正式用图需要用修复后的代码重新渲染。
- 03 的事件分析和 11-05 的五数据集响应曲线（旧 full）。
- 05 的第 1–5 节和附录 A / B（旧 full，含整段平移和缩短 / 延长）。
- 06 的消融行：需要重训，只存在于旧 full 上。
- 07 的模块互换（旧 full）。
- 09 的 3 单元均值：另外两个单元的检查点大多在服务器上。修复对三行的影响相近，相对比较应当不变。

第 5 节的平滑重训检验不受影响：它本来就同时报告了修复前后两种协议。
