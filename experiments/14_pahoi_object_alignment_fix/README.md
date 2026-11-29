# 14 PAHOI 物体对齐修复：重建语料、重训全部 PAHOI 物体模型、替换进主目录

日期：2026-11-20 发现并修复、重建、重训（服务器 + 本机），2026-11-21 用户审阅后替换进主目录。

## 1. 问题

`process/preprocess_PAHOI.py` 从 2026-05-29 的第一版（commit 85e8e08）起，给物体平移逐帧加了 SMPL 骨盆与 BVH 髋部之差：

    obj_trans = obj_trans_bvh_world + (smpl_root_world - bvh_hips_worldpos)

但 SMPL-X 配准、BVH 骨架和物体 FBX 本来就在同一个动捕世界坐标系里（不做任何平移时，SMPL-X 与 BVH 的手掌只差 2.3 / 5.1 cm；官方读取代码也直接放置物体）。这个偏移是两种骨盆关节定义之差（平均 (2.9, 6.1, −0.3) cm，约 8 cm，随骨盆转动），加上去之后：
- 没人碰的物体会随人的姿态移动：GT 里中位 5.1 cm、最多 15 cm，原始动捕里只有 0.1–0.2 cm；
- 手里的物体整体偏离手约 8 cm，接触时手掌到物体表面的中位距离 8.5 cm（修复后 7.0 cm）；
- 由物体运动导出的 obj_move 标签在 11.3% 的测试打分帧上不同，手接触标签 1.2–1.4%。

这是在 B4 分层（[`13`](../13_interaction_mode_strata/README.md)）里发现的：PAHOI 的"无手移动"帧有七成是这种 GT 伪影。

## 2. 修复与语料重建

- 代码：只保留地面平移，`obj_trans = obj_trans_bvh_world`；每个序列文件记录 `object_alignment = "mocap_world"`（`process/preprocess_PAHOI.py`）。
- 重建：`scripts/rebuild_objmove_corpus.py --datasets PAHOI`，结果在 `process/IMUHOI++cano/processed_split_data_PAHOI_full`（2026-11-21 起就是主目录的 PAHOI 语料），报告 `process/IMUHOI++cano/rebuild_report_PAHOI.json`。
  - 意外变化的键只有物体平移 / 速度 / IMU（562 个文件全变，符合预期）和新加的 `object_alignment`；由物体运动导出的接触标签随之变化（例如 `obj_contact` 486 个文件、`lhand_contact` 281 个、`rhand_contact` 307 个）。
  - 人体数据逐字节不变；train / test 划分不变（447 / 113）。
  - obj_move 帧比例 0.712 → 0.601，手接触帧比例 0.571 → 0.556。

## 3. 重训和重评的范围

PAHOI 上所有用到物体数据的模型都按原配方（同一配置、seed 42、同样的训练日程）在修复后的语料上重训；人体姿态模型（HP）只读人体数据，不受影响，沿用原来的。

| 论文行 | 重训的运行（`outputs/pahoifix_20261120/train/`） | 原位置（现在是指向新运行的链接） |
|---|---|---|
| IMUHOI++ | `ot_full/object_trans_v2_11201947_pahoi_ot_full_pahoifix` | `ot_combo_20261110/local/pahoi/v2c_lg_static_biclose_s42/.../object_trans_v2_11111824_...`，以及 `paper_newfull_20261113/assets/full/pahoi/final_*.pt` |
| w/o 自适应专家融合 | `ot_wo_fusion/...11202211...` | `remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/v2_armrot_biclose/object_trans_v2_10101149_...` |
| w/o 物体状态建模 | `ot_wo_state/...11210003...` | `ot_combo_20261110/local/pahoi/v2n_wo_state_s42/.../object_trans_v2_11121840_...` |
| IMUHOI VC + Our OT | `ot_imuhoivc/...11210123...` | `paper_newfull_20261113/train/imuhoivc_pahoi_s42/.../object_trans_v2_vc_IMUHOI_11140005_...` |
| IMUHOI（三分支） | `vc_imuhoi/...11201457...`、`ot_imuhoi3b/...11201543...` | `remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b/{vc_imuhoi,vc_imuhoi_ot_3branch}/...` |
| Our VC + IMUHOI OT | `vc_ours/...11201457...`、`ot_ourvc_imuhoiot/...11201741...` | `remaining3_.../pahoi/proposed/vc_v5/...`、`vc_ablation_pahoi_20261101/ourvc_imuhoiot/pipeline/vc_imuhoi_ot_3branch/...` |
| X* + Plug-in（4 个） | `plug_vc_<m>/...`、`plug_ot_<m>/...`；HP 缓存 `outputs/pahoifix_20261120/cache/pahoi/<m>` | `paper_newfull_20261113/server_results/train/plugin_pahoi_<m>_s42/`（评测结果链接 + 运行目录链接） |
| DIP* / TIP* / TransPose* / GlobalPose* | `outputs/pahoifix_20261120/comparisons/pahoi/<m>` | `outputs/Comparisons/all4_cano_20261023/pahoi`（整个目录是链接） |
| 跨数据集（OMOMO 训练） | 不重训，只在修复后的测试集上重评 | — |

- 另外为两行三分支 OT 各补训了 seed 43、44（第 5 节）。
- 训练地点：VC 和三分支 OT 在服务器（GPU 0 / 1，docker 容器）；v2 / v2c OT（含 plug-in OT）和基线在本机。服务器的工作区和 /disk3 归档已在 2026-11-21 删除，所有检查点先逐个核对 sha256（90 个 .pt 全部一致）。
- 原位置的目录名保留原来的时间戳，内容是新运行；每个运行目录里的配方配置（`*config*.yaml`）原样保留。

## 4. 论文改动（`docs/latex.tex`，2026-11-21 已写入）

- 六张表的 PAHOI 列共 108 格，82 格数值变化；引言的合并降幅 68.1 / 75.1% → 69.0 / 76.1%。逐格对照：`outputs/pahoifix_20261120/paper/changes.pahoifix.md`。
- 加粗变化 7 处：`tab:sota_object_metrics` 的 HOI Err（换模块行 → IMUHOI++）和 Jitter（TIP* → TransPose*）；`tab:plug_backbone` TransPose 一对的 Obj Err（TransPose* → + Plug-in）；`tab:vc_ablation` 的右手 F1（打平 → IMUHOI 列）、Obj Err（Ours → IMUHOI 列）、HOI Err（IMUHOI 列 → Ours）；`tab:ablation_heads` 的 Bi-HOI（w/o 物体状态建模 → IMUHOI++）。后三处 VC 表的翻转差距只有 0.01–0.02 cm 或不显著。
- 主要数字（Obj / HOI，cm，修复前 → 修复后）：IMUHOI++ 8.80 / 6.92 → 8.41 / 6.89；GlobalPose* 8.71 / 12.05 → 8.29 / 11.72；IMUHOI VC + Our OT 8.95 / 6.82 → 8.40 / 6.91；跨数据集 18.78 / 14.33 → 16.82 / 13.87；w/o 融合 9.29 / 8.04 → 8.56 / 7.54；w/o 状态 8.95 / 7.14 → 8.87 / 7.70。
- 引言的结论（IMUHOI++ 在五个数据集上 HOI 与根节点误差最低）仍成立。
- 两张图的 PAHOI 子图变了，需要上传到 Overleaf：`contact_sensitivity_obj.pdf`（[`05`](../05_contact_error_sensitivity/README.md)）和 `perturbation_recovery.pdf`（[`10`](../10_state_recovery_b3/README.md)）。正文和图注里没有 PAHOI 的数字。
- 审阅说明（含每张表的变化和 seed 讨论）：`outputs/pahoifix_20261120/REVIEW.md`。

## 5. 三分支 OT 的门控塌缩和 seed

修复后，IMU-HOI 的三分支 OT 在论文协议 seed 42 下，接触时的门控几乎只用 IMU 积分（接触帧 IMU 权重 0.97；修复前的模型 0.39），物体不再跟手，误差持续增长。窗口损失看不到这一点（窗口从 GT 状态起步，三个 seed 的窗口测试损失几乎相同）。

| 行（Obj / HOI） | 修复前 | seed 42（论文） | seed 43 | seed 44 |
|---|---|---|---|---|
| IMUHOI | 12.50 / 10.91 | 19.71 / 21.56 | 13.35 / 11.65 | 15.73 / 14.84 |
| Our VC + IMUHOI OT | 11.51 / 10.71 | 16.99 / 20.44 | 11.22 / 10.95 | 16.99 / 20.20 |
| 接触帧 IMU 权重（IMUHOI / Our VC 行） | 0.39 / — | 0.97 / 1.00 | 0.56 / 0.56 | 0.89 / 1.00 |

- 论文其他数据集的 IMUHOI 行（都是 seed 42）在 BEHAVE、IMHD、HODome 上也是塌缩的（接触帧 IMU 权重 0.94 / 0.97 / 0.90，OMOMO 0.46），照常报告。所以论文保留协议 seed 42（选项 A），和所有其他单元格一致。
- 另外两个选项（三个 seed 的中位数 = seed 44；seed 43）的表、latex 和 B3 图都已生成：`outputs/pahoifix_20261120/paper/latex.pahoifix_imuhoi-s4{3,4}_ourvc_imuhoiot-s4{3,4}.tex`、`paper/b3_imuhoi-s4{3,4}/`。切换命令：`python scripts/pahoifix/make_tables_pahoi.py --apply --imuhoi-run s44 --ourvc-run s44`（需要先恢复它读取的修复前评测，现已移出仓库，见第 8 节）。
- 门控诊断：`scripts/pahoifix/gate_diag.py`，额外 seed 的评测在 `outputs/pahoifix_20261120/evals/diag/`。

## 6. 两张图的 PAHOI 重测（是否加进论文图）

| 图 | 修复前 | 修复后 | 结论 |
|---|---|---|---|
| `fig:drift`（[`08`](../08_error_drift_curves/README.md)） | PAHOI 不在图里是因为序列短（中位 6.3 s），不是不显著；短时差异已显著（5 s 物体误差 +5.49*，物体斜率 +3.07*，HOI 斜率 +3.13*） | +10.63* / +14.33* / +17.01*，变大主要因为 seed 42 的 IMU-HOI 门控塌缩；IMUHOI++ 自己基本不变 | 不加：曲线只到 7.5 s，看到的是起步阶段，不是长时漂移 |
| `fig:vc_response`（[`03`](../03_vc_contact_event_timing/README.md)） | 两个终点持平（0.98–1.07），起点事件太少 | 终点方向变成和其他数据集一致（1.13–1.21×），但置信区间含 1；起点只有 14 个手事件、2 个物体事件 | 不加：不显著，起点子图无法使用 |

两张候选图（各加一行 / 一列 PAHOI）在 `outputs/pahoifix_20261120/figure_retest/` 和对应实验文件夹的 `pahoi_retest_20261121/`。

## 7. 替换进主目录（2026-11-21）

用户审阅后的要求：主目录不保留任何与有问题的 PAHOI 有关的内容，防止以后被错误引用。做法（`scripts/pahoifix/swap_in_place.py`）：
1. **移出**：847 项，另加 6 张含 PAHOI 面板的定性合成图，以及重训记录里 10 项含修复前内容的文件（复现修复前发表值的自检输出、一次误用旧语料的跨数据集评测、用旧事件表的 IMU-HOI B3 运行）移到仓库外的 `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_pahoi_prefix_archive_20261120/`，保持相对路径，清单在其中的 `plan.txt` 和 `manifest.json`（副本：`outputs/pahoifix_20261120/swap_manifest.json`）。包括旧语料、全部在旧语料上训练的 PAHOI 物体模型和基线、全部 PAHOI 评测 / 视图 / 队列记录 / 图、HP 初值修复批次里的旧 PAHOI 运行、旧的 B3 事件和运行、早期实验（RNN / RNN2、组合搜索变体、VC 消融变体、接触 oracle、跨数据集模块互换等）的 PAHOI 部分、含旧 PAHOI 数字的 latex 备份。
2. **保留**：代码；评测 spec 引用的配方配置；PAHOI 的 HP（`remaining3_.../pahoi/proposed/hp/`、`assets/full/pahoi/hp_stage.pt`，与修复无关）；TIP 的静止身体点缓存（只读人体数据，逐字节相同）。
3. **装入**：修复后的语料；重训时的完整记录复制到 `outputs/pahoifix_20261120/`；第 3 节表里的 30 个链接。
4. **重评**：HP 初值修复批次 `paper_hpfix_20261118` 的 40 个 PAHOI 任务（主表、消融、概率导出、跨数据集、B3、28 个敏感性条件）在主目录原命令重跑，另加新任务 `probs__imuhoi__pahoi`（第 6 节响应曲线用）。每个任务通过 `run_job.py` 的协议 / 序列集合 / 参照校验，并与重训时的评测逐值相同（B3 逐数组相同）；日志 `outputs/pahoifix_20261120/inplace_rerun_20261121.log`。这些 spec 的 "original" 改指向重训时的评测（`scripts/pahoifix/repoint_hpfix_specs.py`），`jobs.json` 去掉了 8 个旧 PAHOI 的 legacy 任务。
5. **再生成**：在主目录用原来的分析脚本重算 VC 面板、B3、敏感性、漂移和论文表格：VC 面板、B3 的 8 个文本输出、敏感性的表格和 PNG 与重训时的版本逐字节相同（敏感性 JSON 只差来源路径，PDF 只差创建时间）；`make_tables.py` 核对 235 个单元格，`sync_latex.py --dry-run` 对 7 张表和引言百分比都无改动；基线和 plug-in 的 16 行 PAHOI 单元格与原路径上（链接到新评测）的结果一致。各实验文件夹的论文版文件已更新。
6. **B4**：PAHOI 的划分和分层误差在修复后补齐（[`13`](../13_interaction_mode_strata/README.md)）：GT 伪影帧从 2358 变为 0。

## 8. 文件

- `outputs/pahoifix_20261120/`：`REVIEW.md`（审阅说明）、`train/`（全部重训运行，含额外 seed）、`evals/`（重训时的评测，现为各 spec 的 "original"）、`comparisons/`（基线）、`cache/`（plug-in 的 HP 缓存）、`configs/`、`specs_b3/`、`paper/`（逐格对照、三种 seed 选项的 latex、核对记录、敏感性和 B3 输出）、`figure_retest/`、`lanes_server/`（服务器车道日志）、`swap_manifest.json`、`inplace_rerun_20261121.log`。
- `scripts/pahoifix/`：重训编排（`make_jobs.py`、`lane_runner.py`、`local_runner.py`、`make_local_jobs.py`）、表格与图（`make_tables_pahoi.py`、`analyze_*_pahoifix.py`、`contact_panel_pahoi.py`）、核对（`verify_evals.py`、`gate_diag.py`）、替换（`swap_in_place.py`、`repoint_hpfix_specs.py`、`run_hpfix_pahoi_jobs.py`）。重训阶段的脚本读取的修复前评测已移出仓库，需要时从归档目录恢复。
- 归档：`/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_pahoi_prefix_archive_20261120/`（仓库外，7.2 GB，可以整体删除）。

## 9. 没有在修复后重做的旧分析

这些实验里 PAHOI 的数字来自修复前的语料，各 README 顶部或相应小节已注明作废，对应的 PAHOI 原始输出已移出仓库：
- 01（旧 full 的五数据集对比）、05 的旧 full 各节、06 的 VC 消融各行与指标面板、07 的旧 full 跨数据集结果和模块互换、09 的组合搜索与 3 单元均值、11 的定性候选、12 的 HP 初值修复前后对比；`docs/` 下三篇旧分析文档。
- 这些表里跨数据集的计数（如 ▲ / ▼、中位 z）是当时五个数据集一起算的，没有改动；如果要用，需要去掉 PAHOI 重算，或在修复后的语料上重训相应的 PAHOI 行。
- 服务器主目录 `/disk2/mmzhou/IMUHOI`（容器内 `/workspace/IMUHOI`）里仍是修复前的 PAHOI 语料和旧输出，没有改动。
