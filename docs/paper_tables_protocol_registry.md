# 论文全表格评估脚本、检查点路径与早停协议台账

> **最后核查时间**：`2026-12-30`（新增 Table 3 全量 25 组等参纯人体对照 `tab3_human_only_refine_20261229`、Table 3 全量 25 组去硬门控 + 模态 Dropout 候选 `tab3_r2a_full135_ug_20261229` 以及其余全部表格 16 组 `sync_remaining_tables_r2a_ug_20261230` 完整归档；主文 `.tex` 表格尚未切入替换；保留 2026-12-21 / 2026-12-18 记录）  
> **覆盖范围**：主文 `latex/sec/experiments.tex`（Table 1 – Table 8，其中 Table 2 `tab:prelim_protocol` 为 `2026-12-18` 新增的前作协议对照表，原 Table 2–7 顺延为 3–8）的**每一张表、每一行模型、每一个训练阶段**，以及 Table 2 的数据来源 `outputs/IMUHOI++/cvpr_bridge_se2_20261213`（注：补充材料 `docs/supp.tex` 与 `latex/Figures_supp/` 已于 `2026-12-18` 按投稿决定删除，不提交补充材料）。  
> **维护强制规范（见 `AGENTS.md`）**：任何后续新增、重跑或修改论文表格数据的操作，**必须同步更新本文件**，完整记录评估脚本、各阶段检查点路径（明确区分 `best.pt` 与真满轮 `final.pt` / 早停截断 `final_*.pt`，并标注实存 `epoch/总轮数` 与 `stopped_early_at`）及各阶段早停配置。

---

## 一、 核心结论与四类训练/选模协议定义

经直接解包核验磁盘上所有 `.pt` 检查点的内部元数据（`epoch`、`stopped_early_at`）及对应训练目录快照 `config.yaml`，当前稿件并非简单的“旧实验用 `best` vs. 新实验全用 `final`”二元划分，而是并存**四类选模与早停协议（P1 – P4）**。

> [!IMPORTANT]
> **极易混淆的代码机制（`final_object_trans.pt` 文件名陷阱）**：  
> 在 `2026-12-14` 之前的所有 `IMU-HOI++` 系列实验中（Table 1、3、4 全表、5 第 4/5 行、6、8），虽然最终评估加载的 Stage IV 文件名叫做 `final_velocity_contact.pt` 和 `final_object_trans.pt`，**但它们并不是“无早停跑满全程的 `final`”**！原因有三：
> 1. **上游交接全用 `best.pt`**：Stage I 交接 `HP best.pt`；Stage II `VelocityContactTrainer`（`train/rnn/train_velocity_contact.py:767-781`）在子阶段切换时恢复测试集最优 `velocity_stage_best_state` / `joint_best`，并向 Stage III 交接 **`VC best.pt`**；Stage III 结束自动进入 Stage IV 时，`_run_auto_joint_train`（`train/rnn/train_object_trans.py:1335-1336`）**强制重新加载 Stage III `best.pt`** 作为联合微调起点。
> 2. **Stage IV 开启了测试集早停**：配置了 `joint_train_early_stopping_patience_epochs = 30 × scale`。触发早停时，`train/rnn/train_object_trans.py:1164-1173` 会把**早停截断当轮（`stopped_early_at = best_epoch + patience`，远小于总预算 `joint_train_epochs`）**保存为 `final_object_trans.pt` 与 `final_velocity_contact.pt`。
> 3. **真正全阶段零早停、零 `best.pt` 交接、跑满 100% 轮数的纯 `final.pt` 协议（P1）**，完整用于 **Table 7 全表** 与 **`cvpr_bridge_se2_20261213`（`W=120 + Route B2-Gate`）**；此外，主文 **Table 1 与 Table 5** 中的 `IMU-HOI`（统一指代固定共享 Stage I HP、`joint_train=0` 版本）与 `Our interaction + IMU-HOI object` 在恢复 CVPR 原版损失权重并修复手腕锚点后，其重训的 `IMU-HOI` 下游模块（Stage II VC / Stage III OT）亦全部采用零早停满轮 **P1 `final.pt`**（`stopped_early_at = None`），彻底消除了旧版 Table 1 与 Table 7 之间的跨表倒挂。

### 1. 四类协议精确定义

| 协议代号 | 协议名称 | Stage I (HP) | Stage II (VC) | Stage III (OT) | Stage IV (Joint) | Post-hoc Refine (`B2-Gate 135D`) |
|---|---|---|---|---|---|---|
| **P1** | **纯零泄漏满轮 `final` 协议**<br>(`2026-12-14` Colab 规范) | `es_pat=0`（无早停）<br>跑满交接 **`hp/final.pt`** | `ZeroLeakVCTrainer`（禁子阶段恢复）+ `es_pat=0`<br>跑满交接 **`vc/final.pt`** | 独立作业加载 `vc/final.pt`，`es_pat=0`<br>跑满交接 **`ot/final.pt`** | 独立作业加载 `ot/final.pt`，`jt_pat=0`<br>跑满评估 **`final_object_trans.pt`** (`ep = N-1`) | 仅采样训练集窗口，余弦退火固定 `3000` 步，无验证早停，取末步权重 |
| **P2** | **混合早停协议**<br>(上游 `best.pt` + Stage IV 早停截断 `final_*.pt` + 无早停 `B2-Gate`) | 开启测试监控/早停（OMOMO/Unified 跑满 300 轮但选 `best`）<br>交接 **`HP best.pt`** | `VelocityContactTrainer`（开启子阶段最优恢复 + `es_pat=40×s`）<br>交接 **`VC best.pt`** | 开启早停（`es_pat=40×s, min=140×s`）<br>Stage IV 自动起点重载 **`OT best.pt`** | 开启早停（`jt_pat=30×s, min=30×s`）<br>评估早停截断时的 **`final_object_trans.pt`** (`stopped_early_at < N`) | 仅采样训练集窗口，固定 `3000` 步（Unified `4500` 步），无验证早停，取末步权重 |
| **P3** | **纯 `best.pt` 早停选模协议**<br>(前期 3-branch `IMU-HOI` 基线) | 开启早停，选 **`HP best.pt`** | 开启早停（`es_pat=40×s`），选 **`VC best.pt`**（极早收敛，未饱和） | 开启早停（`es_pat=40×s`）<br>`frozen HP` 直接评估 **`OT best.pt`** | `IMU-HOI` 联合微调 HP+OT（`jt_pat=30×s`），评估 **`best_human_pose.pt` + `best_object_trans.pt`** | 无（`IMU-HOI` 无 `B2-Gate`） |
| **P4** | **外部基线原论文忠实协议**<br>(`Comparisons` 5% 训练集留出验证) | 从**训练集内切出 5% 序列**作独立验证集（零测试集接触），按各方法原论文策略生成 `selected.pt`：<br>• `DIP*`: `patience=10×s`, 选 **`best.pt`**<br>• `TIP*`: 无早停 (`patience=0`), 选满轮 **`final` (`last.pt`)**<br>• `TransPose*`: 无早停 (`patience=0`), 选各子网独立最优 **`best_per_network.pt`**<br>• `GlobalPose*`: 无早停 (`100×s` teacher + `200×s` joint), 选满轮 **`final` (`last.pt`)** + 物理优化 | 无（速度头已包含在各外部模型 `obj_head` 内，随主模型同步选模） | — | — | — |

### 2. 数据集轮数与早停步数缩放基准（`scale`）
基准预算为 OMOMO（每轮 `23` 步，`epochs = 300`，`joint_train_epochs = 100`）；其余数据集按等梯度更新步数（`6,900` 步 Stage I–III / `2,300` 步 Stage IV）线性缩放轮数与早停阈值：

| 数据集 | 缩放系数 `scale` | Stage I–III 总预算 `epochs` | Stage IV 总预算 `joint_train_epochs` | P2/P3 早停 `es_pat / es_min` (HP & OT) | P2/P3 早停 `es_pat / es_min` (VC) | P2/P3 早停 `jt_pat / jt_min` (Joint) |
|---|---:|---:|---:|---:|---:|---:|
| **OMOMO** (标准 80/20) | `1.0000` | `300` | `100` | `40 / 140` *(HP 无早停跑满 300 选 best)* | `40 / 220` | `30 / 30` |
| **OMOMO Isolated** (Tab 7) | `1.0952` (`23/21`) | `329` | `110` | `0 / 0` (P1 禁早停) | `0 / 0` | `0 / 0` |
| **BEHAVE** (标准 & Tab 7) | `3.2867` (`986/300`) | `986` | `329` | `131 / 460` *(Tab 7 为 `0 / 0`)* | `131 / 722` *(Tab 7 为 `0 / 0`)* | `99 / 99` *(Tab 7 为 `0 / 0`)* |
| **HODome** | `4.6000` (`1380/300`) | `1380` | `460` | `184 / 644` | `184 / 1012` | `138 / 138` |
| **PAHOI** | `11.5000` (`3450/300`) | `3450` | `1150` | `460 / 1610` | `460 / 2530` | `345 / 345` |
| **IMHD²** | `23.0000` (`6900/300`) | `6900` | `2300` | `920 / 3220` | `920 / 5060` | `690 / 690` |
| **Unified 5-DS Joint** (Tab 8) | `1.0000` | `300` | `100` | `40 / 140` *(HP 无早停跑满 300 选 best)* | `40 / 220` | `30 / 30` |

---

## 二、 全文表格早停 vs. `final` 协议速查总表

| 表格 | LaTeX 标签 | 行 / 实验组 | 实际协议 | 是否含测试集早停或 `best.pt` 选模？ | 跨表/表内协议一致性风险等级 |
|---|---|---|---|---|---|
| **Table 1** | `tab:sota_object_metrics` | `DIP*`, `TIP*`, `TransPose*`, `GlobalPose*` | **P4** | 仅用 5% 训练集验证留出（`DIP*` 早停 `best`；`TransPose*` 分网 `best`；`TIP*`/`GlobalPose*` 满轮 `final`），**零测试集接触** | 低（忠实原论文） |
| **Table 1** | `tab:sota_object_metrics` | `IMU-HOI`（统一为冻结 Stage I HP，`joint_train=0`） | **Stage I 共享 `HP best` + Stage II–III P1 `final.pt`** | Stage I 与 `IMU-HOI++` 共享冻结 `HP best.pt`；Stage II VC 与 Stage III OT 为 **零早停满轮 `final.pt`**（`es_pat=0, stopped_early_at=None`） | **低（已修复手腕锚点与原版损失权重，消除原 Table 1 vs. Table 7 倒挂）** |
| **Table 1** | `tab:sota_object_metrics` | `IMU-HOI++` | **P2** | **是（上游与 Stage IV）**：`HP best` → `VC best` → `OT best` → Stage IV 早停截断 `final_*.pt`；`B2-Gate` 为无早停满步 | 低（与同表 `IMU-HOI` 共享同一冻结 Stage I `HP best.pt`） |
| **Table 2** | `tab:prelim_protocol` | `IMU-HOI (released)` | **前作发布权重（原版评测器）** | 不重训：`../EgoIMU/outputs/IMUHOI/{omomo,imhd,behave}/stage_best_joint_training.pt`（前作自带的 `best` 选模），由 `scripts/cvpr_bridge_se2_20261213/eval_egoimu_both_hoi.py` 以原版评测逻辑离线整段评测，前作 Table 2 的 Obj / HOI / Pos / Trans / Jitter 五列在三个数据集上均复现到两位小数 | 低（前作自身协议与选模，仅用于前作协议下的对照） |
| **Table 2** | `tab:prelim_protocol` | `IMU-HOI++`（即 `IMU-HOI++ (W=120, Route B2-Gate 135D, final)`） | **P1（100% 纯 `final`）** | **否（零早停、零测试集选模）**：`W=120, batch=400, K=2`，`ZeroLeakVCTrainer`，`es_pat=0, jt_pat=0, stopped_early_at=None` | **极低（训练窗口 `W=120`、划分与噪声严格对齐 CVPR 原作）** |
| **Table 3** | `tab:plug_backbone` | `X*` / `X*-IMUHOI++ w/o Ref.` / `X*-IMUHOI++` | **P4 + P2** | 宿主 `X*` 为 **P4**；挂载的 VC/OT 为 **P2**（`VC best` → `OT best` → Stage IV 早停 `final_*.pt` + 满步 `B2-Gate`） | 低（表内 5 类宿主完全统一） |
| **Table 3** | `tab:plug_backbone` | `IMU-HOI++ w/o Ref.` / `IMU-HOI++` | **P2** | **是（P2）**：同 Table 1 `IMU-HOI++`（`w/o Ref.` 直接读 Stage I `HP best` + Stage IV 早停 `final_object_trans.pt`） | 低 |
| **Table 4** | `tab:vc_ablation` | 全表两行：`IMU-HOI`、`IMU-HOI++`（仅 6 列纯接触指标） | **`IMU-HOI` 为共享 `HP best` + P1 `vc/final.pt`；`IMU-HOI++` 为 P2** | 两行共享同一冻结 Stage I `HP best.pt`；`IMU-HOI` 直接评估零早停满轮 `vc/final.pt`（与 Table 1 完全同源），`IMU-HOI++` 评估 Stage IV `final_velocity_contact.pt` | **低（与主表 `IMU-HOI` 和 `IMU-HOI++` 100% 同源对齐）** |
| **Table 5** | `tab:ablation_swap` | `IMU-HOI`, `Our interaction + IMU-HOI object` | **共享上游 `best` + 下游 `IMU-HOI` 模块 P1 `final.pt`** | Stage I 共享冻结 `HP best.pt`（第 2 行共享 `Our VC-v5 best.pt`）；重训的 `IMU-HOI` VC/OT 全用零早停满轮 **`final.pt`**（`es_pat=0, stopped_early_at=None`，无 Stage IV） | 低（4 行严格共享同一冻结 Stage I HP） |
| **Table 5** | `tab:ablation_swap` | `IMU-HOI interaction + Our object`, `IMU-HOI++` | **P2** | **是（P2）**：同 Table 4 两行对应管线（挂载满步 `B2-Gate` 输出下游 `Obj / HOI`） | 低 |
| **Table 6** | `tab:ablation_ot` | `IMU-only`, `Prior-Fused FK-Latch` | **无学习规则 (输入源 P2)** | 规则本身零参数；输入的冻结姿态与速度/接触来自 `IMU-HOI++`（**P2** 的 `HP best` + Stage IV 早停 `final_velocity_contact.pt`）；`Prior-Fused FK-Latch` 纯用 Eq. (8) 四路先验 $\boldsymbol{\pi}_t$ 直接融合（移除 5 帧 IMU 硬静止覆写） | 低（表内输入完全对齐） |
| **Table 6** | `tab:ablation_ot` | `w/o state feedback & constraints`, `w/o adaptive fusion`, `IMU-HOI++` | **P2** | **是（P2）**：三行完全统一为 `HP best` → `VC best` → `OT best` → Stage IV 早停 `final_*.pt` + 满步 `B2-Gate` | 低（表内完全统一） |
| **Table 7** | `tab:unseen_gen` | **全表所有行**（OMOMO 4 分层 + BEHAVE `Unseen-S`，含 `IMU-HOI` 与 `IMU-HOI++`） | **P1（100% 纯 `final`）** | **否（零早停、零测试集选模）**：所有阶段 `es_pat=0, jt_pat=0, stopped_early_at=None`，100% 跑满预算并严格传递 `final.pt` | **极低（表内与跨表协议、损失权重、手腕锚点完全一致）** |
| **Table 8** | `tab:cross_dataset` | `Single`、`Joint`（五数据集联合训练） | **P2** | **是（P2）**：`Unified HP best (ep 285/300)` → `Unified VC best (ep 135/300)` → `Unified OT best (ep 45/140)` → Stage IV 早停 `final_object_trans.pt (ep 98/100)` + `4500` 步无早停 `B2-Gate` | 低（`Single` 与 `Joint` 协议完全对齐） |

---

## 三、 逐表、逐行详细路径与早停配置台账

> **路径约定**：除特别注明 `../IMUHOI_imhdfix/`（IMHD² 合成训练与真实物体 IMU 迁移专用工作区）及 `B2_SCRATCH`（`/mnt/c/Users/Lizhou/.gemini/antigravity/brain/b2e797e5-4012-464a-bf88-8c899b443f6e/scratch`，已被 `scripts/tpami_20261214/run_b2gate_suite.py` 固化引用并同步至 `outputs/IMUHOI++/tpami_rebuttal_20261214/`）外，其余路径均相对于仓库根目录 `d:/a_WORK/Projects/PhD/tasks/IMUHOI/`。

---

### Table 1：`tab:sota_object_metrics`（五数据集主实验对比，`latex/sec/experiments.tex:9-43`）

#### 1.1 `DIP*` / `TIP*` / `TransPose*` / `GlobalPose*`（协议 P4）
- **训练脚本**：`Comparisons/train_comparison.py`（`--protocol paper --validation_fraction 0.05 --schedule_scale auto`）
- **评估与汇总脚本**：
  - OMOMO / BEHAVE / HODome / PAHOI：`Comparisons/eval_comparison.py` → 汇总于 `outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204/summary/maintable_comparison.json`（`"published_noitom"` 键；注：`DIP*` 传 `--gt_root_trans`）
  - IMHD²（合成训练 → 真实物体 IMU 在线评测）：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/s2r/evals/comparisons/{method}/eval.json`
- **检查点路径模板**：
  - OMOMO：`outputs/Comparisons/omomo_cano_20261023/{dip18|tip|transpose|globalpose}/selected.pt`
  - BEHAVE / HODome：`outputs/Comparisons/all4_cano_20261023/{behave|hodome}/{method}/selected.pt`
  - PAHOI：`outputs/pahoifix_20261120/comparisons/pahoi/{method}/selected.pt`
  - IMHD²：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/comparisons/imhd/{method}/selected.pt`
- **各方法选模与早停实况（`selected.pt` 实存 `epoch / 总预算`）**：
  - `DIP*`（`checkpoint="best"`, 5% 训练验证集 `early_stopping_patience = 10 × scale`）：OMOMO `ep=28/80`，IMHD² `ep=435/1142`，BEHAVE `ep=48/245`，HODome `ep=96/333`，PAHOI `ep=63/841`。
  - `TIP*`（`checkpoint="final"`, `early_stopping_patience = 0` 无早停跑满）：OMOMO `ep=1100/1100`，IMHD² `ep=15709/15709`，BEHAVE `ep=3370/3370`，HODome `ep=4578/4578`，PAHOI `ep=11569/11569`。
  - `TransPose*`（`checkpoint="best_per_network"`, `early_stopping_patience = 0` 跑满全程后按 5% 验证集分网拼接 `pose_s1/s2/s3`、`tran_b1/b2`、`obj_head` 最优权重）：OMOMO `ep=270/300`，IMHD² `ep=3976/4284`，BEHAVE `ep=480/919`，HODome `ep=756/1249`，PAHOI `ep=954/3155`。
  - `GlobalPose*`（`checkpoint="final"`, `early_stopping_patience = 0`，`100×s` teacher + `200×s` joint 跑满 + 物理推理层）：OMOMO `ep=300/300`，IMHD² `ep=4284/4284`，BEHAVE `ep=919/919`，HODome `ep=1249/1249`，PAHOI `ep=3155/3155`。

#### 1.2 `IMU-HOI`（统一为冻结共享 Stage I HP、`joint_train=0`，Stage II–III 采用零早停满轮 P1 `final.pt`）
- **叙事与配方说明**：主文统一以固定共享 Stage I 人体骨干（`joint_train=0`，不开启跨阶段人体微调）作为 `IMU-HOI` 标准结果，修复了 `train/rnn/train_object_trans.py:782` 手腕锚点输入（`pred_hand_glb_pos`，SMPL 20/21）并恢复 CVPR 原论文损失权重（`obj_vel=10.0, hand_vel=10.0, obj_trans=1.0, obj_vel_cons=1.0, gate_weak=0.0`），训练窗口 `W=60, batch_size=800, K=4`。
- **训练与评估脚本**：
  - 训练编排：`scripts/plan1_20261217/build_plan1_jobs.py` → `scripts/plan1_20261217/run_plan1_job.py`（调用 `eval_batch_online.py`）
  - 评估结果 JSON：
    - OMOMO / BEHAVE / HODome / PAHOI：`outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_{omomo|behave|hodome|pahoi}/eval_frozen/eval.json`
    - IMHD²（标准 `process/IMUHOI++cano/processed_split_data_IMHD/test` 真实物体 IMU 路径对齐评测，确保冻结 `Root=22.42 cm` 与 Table 3 逐位一致）：`outputs/IMUHOI++/plan1_20261217/local_parity_imhd/real_imuhoi_frozen/eval.json`（合成物体 IMU 对照见同目录 `synth_true_imuhoi_frozen/eval.json`；Colab `_real/test` 路径备份见 `outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_imhd/eval_frozen/eval.json`）
- **早停与阶段交接配置**：
  - Stage II VC 与 Stage III OT 均设置 `early_stopping_patience_epochs = 0`、`early_stopping_min_epochs = 0`（零早停），Stage II → III 严格交接 `vc/final.pt`，最终直接评估 Stage III `ot/final.pt`（不进入 Stage IV；另归档备查的 Stage IV HP+OT 联合微调权重亦以 `jt_pat=0` 满轮保存于同目录 `joint/final_{human_pose,object_trans}.pt`，未入主文表）。
- **逐阶段检查点路径与 `.pt` 内部实存轮数核验（见 `outputs/IMUHOI++/plan1_20261217/checkpoint_audit.json`）**：
  - **Stage I HP（与 `IMU-HOI++` 共享的冻结 `HP best.pt`）**：
    - OMOMO：`outputs/IMUHOI++/RNN_cano/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt`（`ep=295/300`）
    - IMHD²：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/inputs/hp_imhd/best.pt`（`ep=1035/6900`）
    - BEHAVE：`outputs/IMUHOI++/RNN_cano/behave_full_trust_20260911/hp/human_pose_09111505_behave_hp_20260911/best.pt`（`ep=416/986`）
    - HODome：`outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/hp/human_pose_10101550_hodome_hp_remaining3_20261010/best.pt`（`ep=483/1380`）
    - PAHOI：`outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/hp/human_pose_10100950_pahoi_hp_remaining3_20261010/best.pt`（`ep=1450/3450`）
  - **Stage II VC（真满轮 `final.pt`，`stopped_early_at = None`）**：
    - OMOMO：`outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_omomo/vc/final.pt`（`epoch=299`，即 `300/300`，`stopped_early_at=None`）
    - IMHD²：`outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_imhd/vc/final.pt`（`epoch=6899`，即 `6900/6900`，`stopped_early_at=None`）
    - BEHAVE：`outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_behave/vc/final.pt`（`epoch=985`，即 `986/986`，`stopped_early_at=None`）
    - HODome：`outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_hodome/vc/final.pt`（`epoch=1379`，即 `1380/1380`，`stopped_early_at=None`）
    - PAHOI：`outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_pahoi/vc/final.pt`（`epoch=3449`，即 `3450/3450`，`stopped_early_at=None`）
  - **Stage III OT（真满轮 `final.pt`，`stopped_early_at = None`，直接作为最终评测权重）**：
    - OMOMO：`outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_omomo/ot/final.pt`（`epoch=299`，即 `300/300`，`stopped_early_at=None`）
    - IMHD²：`outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_imhd/ot/final.pt`（`epoch=6899`，即 `6900/6900`，`stopped_early_at=None`）
    - BEHAVE：`outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_behave/ot/final.pt`（`epoch=985`，即 `986/986`，`stopped_early_at=None`）
    - HODome：`outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_hodome/ot/final.pt`（`epoch=1379`，即 `1380/1380`，`stopped_early_at=None`）
    - PAHOI：`outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_pahoi/ot/final.pt`（`epoch=3449`，即 `3450/3450`，`stopped_early_at=None`）
  - **Stage IV Joint / Post-hoc Refine**：无（`joint_train=0`，无 `B2-Gate`）。

#### 1.3 `IMU-HOI++`（主方法，协议 P2：上游 `best.pt` + Stage IV 早停 `final_*.pt` + 满步零泄漏 `B2-Gate 135D`）
- **评估脚本**：
  - 主表定稿评测：`B2_SCRATCH/run_b2_gate_all25.py`（IMHD² 真实物体 IMU 评测见 `B2_SCRATCH/b2_gate_imhd_s2r_results.json`；仓库内复现入口为 `scripts/tpami_20261214/run_b2gate_suite.py --mode local_t5`，输出至 `outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals/b2gate_full/{ds}/eval.json`，两者因 `online_batch_size` 差异在末位有 `0.00–0.07 cm` 浮点微差）
- **各阶段检查点路径与早停实况**：
  - **Stage I HP**：同 `1.3` 的 5 个共享 `HP best.pt`。
  - **Stage II VC（作为 Stage III 初值传入的 `VC-v5 best.pt`，含子阶段测试最优恢复 + 早停）**：
    - OMOMO：`outputs/IMUHOI++/RNN_cano/vc_v5_20260930/omomo_v5ar/velocity_contact_v5_09301324_omomo_vc_v5ar_20260930/best.pt`（`ep=135/300`）
    - IMHD²：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/train/vc_ours/*/best.pt`（`ep=2875/6900`）
    - BEHAVE：`outputs/IMUHOI++/RNN_cano/vc_v5_20260930/behave_v5ar/velocity_contact_v5_09301147_behave_vc_v5ar_20260930/best.pt`（`ep=416/986`）
    - HODome：`outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/vc_v5/velocity_contact_v5_10101621_hodome_vc_v5_remaining3_20261010/best.pt`（`ep=598/1380`）
    - PAHOI：`outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/vc_v5/velocity_contact_v5_10101041_pahoi_vc_v5_remaining3_20261010/best.pt`（`ep=1508/3450`）
  - **Stage III → Stage IV（`_run_auto_joint_train` 从 Stage III `best.pt` 启动联合微调，并在 `stopped_early_at` 早停保存 `final_velocity_contact.pt` & `final_object_trans.pt`）**：
    - OMOMO：`outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/object_trans_v2_11110906_omomo_ot_v2c_lg_static_biclose_combo_omomo_v2c_lg_static_biclose_s42/final_{velocity_contact,object_trans}.pt`（**早停于 `ep=59/100`**，`jt_pat=30`）
    - IMHD²：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/train/ot_full/*/final_{velocity_contact,object_trans}.pt`（Stage III `best @ ep=460/6900`，Stage IV **早停于 `ep=690/2300`**，`jt_pat=690`）
    - BEHAVE：`outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/behave/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/object_trans_v2_11112220_behave_ot_v2c_lg_static_biclose_combo_behave_v2c_lg_static_biclose_s42/final_{velocity_contact,object_trans}.pt`（**早停于 `ep=99/329`**，`jt_pat=99`）
    - HODome：`outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/hodome/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/object_trans_v2_11110533_hodome_ot_v2c_lg_static_biclose_combo_hodome_v2c_lg_static_biclose_s42/final_{velocity_contact,object_trans}.pt`（**早停于 `ep=178/460`**，`jt_pat=138`）
    - PAHOI：`outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/pahoi/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/object_trans_v2_11111824_pahoi_ot_v2c_lg_static_biclose_combo_pahoi_v2c_lg_static_biclose_s42/final_{velocity_contact,object_trans}.pt`（**早停于 `ep=813/1150`**，`jt_pat=345`）
  - **Post-hoc Human Motion Refinement（`Route B2-Gate 135D`）**：`B2_SCRATCH/b2_gate_all25_ckpts/main_{omomo|imhd|behave|hodome|pahoi}_b2_leaky.pt`（100% 训练集窗口采样，OMOMO 固定 `3000` 步 / `48k` 窗，BEHAVE & HODome 固定 `2000` 步 / `32k` 窗，IMHD² & PAHOI 固定 `2000` 步 / `24k` 窗，`CosineAnnealingLR`，**零早停、零测试集接触**；见 `B2_SCRATCH/run_b2_gate_all25.py:1144-1145`）。

---

### Table 2：`tab:prelim_protocol`（前作协议下与发布权重的系统级对照，`latex/sec/experiments.tex:60-86`）

> `2026-12-18` 新增。正文位于 `latex/sec/experiments.tex:186-187`（4.2.1 第二段 "Comparison under the protocol of the preliminary study."），4.1.3 的指向句位于 `latex/sec/experiments.tex:161`。表内为三个数据集（OMOMO 1177 段、IMHD² 114 段、BEHAVE 340 段）加三集宏平均，列为 `Obj / HOI / Root`（与 Table 1 相同的三列；`HOI` 采用前作口径 `hoi_metric_protocol = egoimu`）。

- **数值来源**：`outputs/IMUHOI++/cvpr_bridge_se2_20261213/summary/report.csv` 的 `mode = offline` 六行（生成时间 `2026-12-18T13:17:02`），列 `obj_cm / hoi_old_cm / root_cm`；`Mean` 行为三个数据集未舍入值的宏平均（`25.39 / 28.86 / 13.53` 对 `17.65 / 13.68 / 11.34`）。正文中的百分比（HOI `-42.0% / -63.9% / -40.6%`，Root `-31.7% / -10.7% / -9.9%`，Obj `+3.4% / -43.5% / -21.3%`，均值 `-30.5% / -52.6%`）由同一文件重算；`11.52 cm` 取自前作 Table 3 的 `IMU Only` 行（OMOMO）。
- **逐行评测脚本与结果 JSON**：
  1. **`IMU-HOI (released)`**：`scripts/cvpr_bridge_se2_20261213/eval_egoimu_both_hoi.py` → `outputs/IMUHOI++/cvpr_bridge_se2_20261213/egoimu_baseline/{omomo,imhd,behave}_offline.json`（键 `results.obj_trans_err_fusion / hoi_err_fusion_egoimu / root_trans_err`，`paper_table2_verification` 五项 `matches_2dp = true`）。权重为前作发布的 `../EgoIMU/outputs/IMUHOI/{omomo,imhd,behave}/stage_best_joint_training.pt`（JSON 内记录的 `sha256` 前缀：OMOMO `944a7d1e274e6c92`，IMHD² `dc8d40e1686dad1a`，BEHAVE `8850e61af99f8324`），测试数据为 `../EgoIMU/process/{processed_split_data_OMOMO, processed_seg_data_IMHD, processed_seg_data_BEHAVE}/test`，评测不加噪。
  2. **`IMU-HOI++`**：`scripts/plan1_20261217/build_plan1_jobs.py` → `scripts/plan1_20261217/run_plan1_job.py` → `outputs/IMUHOI++/cvpr_bridge_se2_20261213/evals/{omomo,imhd,behave}/eval_offline_final.json`（键 `results.<ds>.obj_trans_err_fusion / hoi_err_fusion_egoimu / root_trans_err`，`inference_mode = offline`）。
- **`IMU-HOI++` 检查点与早停（协议 P1，逐阶段路径见第四节 4.1）**：`2026-12-18` 重新解包核验 `outputs/IMUHOI++/cvpr_bridge_se2_20261213/runs/{ds}/` 下 15 个文件的 `epoch`：OMOMO `hp / vc / ot` 均为 `344`（`345/345`），`joint/final_{velocity_contact,object_trans}.pt` 为 `114`（`115/115`）；IMHD² 为 `6899`（`6900/6900`）与 `2299`（`2300/2300`）；BEHAVE 为 `985`（`986/986`）与 `328`（`329/329`）。`hp / ot / joint` 的 `stopped_early_at = None`；`vc/final.pt` 的载荷中没有 `stopped_early_at` 键（`ZeroLeakVCTrainer`，`epoch` 为满轮）。各阶段 `early_stopping_patience_epochs = 0`、`joint_train_early_stopping_patience_epochs = 0`，无子阶段或阶段间 `best` 恢复。
- **协议分类**：`IMU-HOI++` 行为 **P1**；`IMU-HOI (released)` 行为前作发布权重，不属于 P1–P4。两行处于同一评测协议（前作划分与裁段、离线整段推理、前作指标口径），但选模方式不同（发布权重为前作自选 `best`，本方法为满轮 `final`）。

---

### Table 3：`tab:plug_backbone`（外部稀疏 IMU 姿态骨干即插即用评测，`latex/sec/experiments.tex:88-142`）

- **评估脚本**：`B2_SCRATCH/run_b2_gate_all25.py`（一次性输出每个宿主的 `stage1` [= `w/o Ref.`] 与 `b2_full135` [= 完整 `X*-IMUHOI++`]；结果汇总于 `B2_SCRATCH/b2_gate_all25_paper_parity_results.json` 与 `B2_SCRATCH/b2_gate_imhd_s2r_results.json`）
- **逐行检查点与早停配置**：
  1. **`DIP*` / `TIP*` / `TransPose*` / `GlobalPose*`**：与 Table 1 `1.1` 完全相同（**协议 P4**）。
  2. **`X*-IMUHOI++ w/o Ref.` 与 `X*-IMUHOI++`（4 类宿主 × 5 数据集 = 20 条流水线，协议 P4 + P2）**：
     - **Stage I 宿主姿态缓存**：由各宿主 `selected.pt`（P4）离线导出在线推理姿态缓存（`outputs/IMUHOI++/RNN_cano/hp_plugin_20261105/cache/{ds}/{method}`、`outputs/pahoifix_20261120/cache/pahoi/{method}`、`../IMUHOI_imhdfix/outputs/imhdfix_20261202/cache/imhd/{method}`）。
     - **Stage II VC → Stage III OT → Stage IV Joint（协议 P2）**：在冻结宿主在线输出之上训练 `VC-v5`（早停取 `best.pt`），再运行 `train_object_trans.py --joint_train`（Stage III 早停并以 `OT best.pt` 初始化 Stage IV，Stage IV 在 `jt_pat = 30×scale` 下**早停截断**保存 `final_velocity_contact.pt` 与 `final_object_trans.pt`）：
       - OMOMO / BEHAVE / HODome：`outputs/IMUHOI++/RNN_cano/paper_newfull_20261113/train/plugin_{ds}_{dip18|tip|transpose|globalpose}_s42/v2c_lg_static_biclose/object_trans_v2_*/final_{velocity_contact,object_trans}.pt`（实存早停轮数：OMOMO `69~99 / 100`；BEHAVE `99~132 / 329`；HODome `138~143 / 460`）
       - PAHOI：`outputs/pahoifix_20261120/train/plug_ot_{method}/object_trans_v2_*/final_{velocity_contact,object_trans}.pt`（实存早停轮数：`345~369 / 1150`）
       - IMHD²：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/train/plug_ot_{method}/object_trans_v2_*/final_{velocity_contact,object_trans}.pt`（上游 `plug_vc_{method}/*/best.pt @ ep=2875/6900`；Stage IV 实存早停轮数：`736~920 / 2300`）
     - **Refinement 头**：
       - `w/o Ref.`：禁用人体修正（直接读取宿主原始 `MPJPE / Root` 与 `stage1` 未修正手掌锚点下的物体轨迹）。
       - `X*-IMUHOI++`：挂载 `B2_SCRATCH/b2_gate_all25_ckpts/plugin_{ds}_{method}_b2_leaky.pt`（OMOMO 固定 `3000` 步 / `48k` 窗，BEHAVE & HODome 固定 `2000` 步 / `32k` 窗，IMHD² & PAHOI 固定 `2000` 步 / `24k` 窗，零早停，取末步 `final`）。
  3. **`IMU-HOI++ w/o Ref.` 与 `IMU-HOI++`**：与 Table 1 `1.4` 完全同源（**协议 P2**；`w/o Ref.` 为同一模型关闭 `B2-Gate` 的 `stage1` 输出）。
  4. **（`2026-12-29` 新增审稿对照归档，尚未入主文表）等容量纯人体 Refine 对照组（Plan B：`ho_ungated` & `ho_gated`，全 25 条流水线）**：
     - **脚本与汇总**：`scripts/tab3_human_only_refine_20261229/{run_human_only_worker.py, supervisor.py}` → `outputs/IMUHOI++/tab3_human_only_refine_20261229/{summary_all25.json, summary_all25.md}`（逐条结果位于同目录 `results/{tag}.json`）。
     - **检查点与核验**：`outputs/IMUHOI++/tab3_human_only_refine_20261229/ckpts/{tag}_ho_b2_leaky.pt`（25 个文件合计 `81.06 MB`；已解包核验全部 `params_per_variant = 566,079` [同维度零掩码，与 `B2-Gate 135D` 参数量 1.000× 严格相等]，`train_steps / target_wins` 严格对齐 `run_b2_gate_all25.py` [OMOMO `48k/3000`，BEHAVE & HODome `32k/2000`，IMHD² & PAHOI `24k/2000`]，零早停，取末步权重；IMHD² 采用合成训练 → 真实物体 IMU 零样本迁移评测，25 条内置 `B2-135` 复现最大误差 `<= 0.065 cm`，最大 SE(2) 等变误差 `0.002 cm`）。
     - **双变体定义**：共享零掩码 `pos_head`（94D 中 19D 物体/交互通道置零）+ 两个独立零掩码 `vel_head`（135D 中 29D 物体/交互通道置零）：`ho_ungated`（`g ≡ 1`，100% 零物体与零接触门控）与 `ho_gated`（`g = ν_t`，保留同款接触门控、仅屏蔽物体几何与 IMU 特征）。
  5. **（`2026-12-30` 新增候选升级归档，尚未替换主文表）全量 25 组去硬门控 + 物体模态 Dropout Refine 候选（`r2a_full135_ug`，Route 2A）**：
     - **脚本与汇总**：`scripts/tab3_r2a_full135_ug_20261229/{run_r2a_ug_worker.py, supervisor_r2a_all25.py}`（其中 5 条探针先导结果自 `outputs/IMUHOI++/route2a_probe_20261229` 无损导入，其余 20 条全量新训）→ `outputs/IMUHOI++/tab3_r2a_full135_ug_20261229/{summary_all25.json, summary_all25.md}`（逐条结果位于 `results/{tag}.json`）。
     - **检查点与实存载荷核验**：`outputs/IMUHOI++/tab3_r2a_full135_ug_20261229/ckpts/{tag}_r2a_ug.pt`（25 个文件合计 `54.12 MB`，全部解包核验 `bad=0`、`NaN/Inf=0`、`params_per_variant = 566,079` [与 `B2-135` / `ho_ungated` / `ho_gated` 严格 1.000× 等参]、`obj_modality_dropout = 0.25`、`tau_sec = 5.0`；训练排程与 `run_b2_gate_all25.py` 完全一致：OMOMO `48k/3000` 步，BEHAVE & HODome `32k/2000` 步，IMHD² & PAHOI `24k/2000` 步，零早停取末步权重；上游 Stage I–IV 检查点与 `Table 3` 第 2/3 条完全同源；最大 SE(2) 等变误差 `0.001806 cm`）。
     - **核心改动与全量 25 组结论**：保持 94D `pos_head` + 135D `vel_head` 与 `tau_ref = 5 s` 不变，仅移除 `vel_head` 乘法硬接触门控（`ν_t → g ≡ 1`，接触与融合权重保留为软条件输入）并在训练期对物体通道施加 `p = 0.25` 模态 Dropout。25 组总均值 `Obj 22.02 / HOI 13.32 / Pos 3.56 / Root(noDIP) 18.76 cm / Obj Jit. 6.59`：相对 `w/o Ref.`（`stage1`）`Obj 25/25` 胜、`Root 20/20` 胜；相对原 `B2-135` `Obj 23/25` 胜（`-0.45 cm`, `p=2.09e-6`）、`Root 18/20` 胜（`-0.94 cm`, `p=4.77e-6`）、`Pos 20/25` 胜；相对等参强对照 `ho_ungated` `Obj 21/25` 胜（`-0.17 cm`, `p=2.79e-3`；主方法 5/5 全胜 `18.99 vs 19.16 cm`；非 IMHD² 20 组 18/20 胜 `-0.23 cm`, `p=1.05e-4`）、`Pos 18/25` 胜（`p=0.010`）、`Obj Jit. 21/25` 胜（`p=9.39e-5`）、`Root` 统计持平（主方法 `13.00 vs 12.99 cm`，全部 20 非 DIP 组中位差 `+0.02 cm`）；相对等参 `ho_gated` 五项指标全线显著胜出。

---

### Table 4：`tab:vc_ablation`（交互状态推断直接对比，仅 6 项纯接触指标，`latex/sec/experiments.tex:218-250`）

> [!NOTE]
> **与主表 `IMU-HOI` / `IMU-HOI++` 100% 同源对齐**：`2026-12-18` 更新后，`tab:vc_ablation` 直接对比共享同一冻结 Stage I `HP best.pt` 的 **`IMU-HOI`**（即 Table 1 `1.2` 的 `main_imuhoi_{ds}/vc/final.pt` 自身交互状态预测）与 **`IMU-HOI++`**（即 Table 1 `1.3` 的 `final_velocity_contact.pt`），仅评估 6 项接触质量与时序连贯性指标（`L-F1 / R-F1 / M-F1 / J-Acc / Seg / Evt`）。

1. **第 1 行 `IMU-HOI`（共享冻结 Stage I `HP best.pt` + Stage II P1 零早停满轮 `vc/final.pt`）**：
   - **评估脚本与结果 JSON**：由 `scripts/vc_probe/summarize_vc_ablation.py` & `contact_metric_panel.py` 在标准测试集路径（含 `process/IMUHOI++cano/processed_split_data_IMHD/test`）导出的在线接触概率序列上统计，结果保存于 `outputs/IMUHOI++/plan1_20261217/local_vc_panel/tab3_imuhoi_vc_metrics.json`。
   - **检查点与早停**：与 Table 1 `1.2` 完全同源（Stage I 共享 `HP best.pt`；Stage II 为 `outputs/IMUHOI++/plan1_20261217/colab/runs/main_imuhoi_{omomo|imhd|behave|hodome|pahoi}/vc/final.pt`，`early_stopping_patience_epochs=0`，实存满轮 `300/300`、`6900/6900`、`986/986`、`1380/1380`、`3450/3450`，`stopped_early_at=None`；`IMU-HOI` 无 Stage IV VC 微调）。

2. **第 2 行 `IMU-HOI++`（协议 P2）**：
   - 检查点同 Table 1 `1.3`；接触面板统计自 `outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals/se2_full/{ds}/probs`（与 `final_velocity_contact.pt` 接触输出逐位一致，`refine_head` 为输出侧解耦，不影响 VC 接触概率）。

3. **（仅用于 Fig. 4 曲线 & `tab:ablation_swap` 第 3 行，已移出 `tab:vc_ablation`）`w/ IMU-HOI contact`（协议 P2）**：
   - 保留于 `outputs/IMUHOI++/RNN_cano/paper_newfull_20261113/train/imuhoivc_{ds}_s42/.../final_{velocity_contact,object_trans}.pt` 及 `../IMUHOI_imhdfix/outputs/imhdfix_20261202/train/ot_imuhoivc/*/final_*.pt`，供 Fig. 4 `IMU-HOI++ w/ IMU-HOI contact` 绿线及 `tab:ablation_swap` 第 3 行 `IMU-HOI interaction + Our object` 引用。

3. **（归档备查，未入主文表）VC 内部子模块运行记录 `vc_npnc` / `vc_direct`（Stage I 共享 `HP best.pt` + Stage II–IV P1 满轮 `final.pt`）**：
   - 保留于 `outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/vc_{npnc|direct}_{ds}/`（`vc/final.pt`, `ot/final.pt`, `joint/final_*.pt`, `b2gate_eval/eval.json`）及汇总文件 `outputs/IMUHOI++/tpami_rebuttal_20261214/ALL_EXPERIMENTS_SUMMARY.md` 第三节。

---

### Table 5：`tab:ablation_swap`（分钟级长序列跨模块互换消融，`IMHD² / BEHAVE / HODome`，`latex/sec/experiments.tex:325-366`）

1. **`IMU-HOI`（共享冻结 Stage I `HP best.pt` + Stage II–III P1 零早停满轮 `final.pt`）**：与 Table 1 `1.2` 完全同源（取 `IMHD² / BEHAVE / HODome` 三列：`33.68/22.64`、`33.73/28.84`、`35.51/29.58 cm`）。
2. **`Our interaction + IMU-HOI object`（固定共享 HP + 固定我们 Stage II VC + 三分支 `IMU-HOI` Stage III OT P1 零早停满轮 `final.pt`）**：
   - **训练与评估脚本**：`scripts/plan1_20261217/build_plan1_jobs.py` → `scripts/plan1_20261217/run_plan1_job.py`（调用 `eval_batch_online.py`）
   - **评估结果 JSON**：
     - IMHD²（标准 `process/IMUHOI++cano/processed_split_data_IMHD/test` 路径对齐评测）：`outputs/IMUHOI++/plan1_20261217/local_parity_imhd/real_swap_ourvc_imuhoiot/eval.json`（Colab 备份见 `outputs/IMUHOI++/plan1_20261217/colab/runs/swap_ourvc_imuhoiot_imhd/eval/eval.json`）
     - BEHAVE / HODome：`outputs/IMUHOI++/plan1_20261217/colab/runs/swap_ourvc_imuhoiot_{behave|hodome}/eval/eval.json`
   - **检查点与早停实况**：
     - Stage I HP：共享冻结 `HP best.pt`（同 Table 1 `1.2`）。
     - Stage II VC：我们的 `VC-v5 best.pt`（同 Table 1 `1.3`：IMHD² `ep=2875/6900`，BEHAVE `ep=416/986`，HODome `ep=598/1380`，训练 Stage III 时保持冻结）。
     - Stage III OT（三分支 `IMUHOIObjectTransModule`，修复手腕锚点 + 原论文损失权重 `obj_trans=1.0, obj_vel_cons=1.0, gate_weak=0.0`，**零早停 `early_stopping_patience_epochs=0, early_stopping_min_epochs=0`**，**不跑 Stage IV HP 微调**以保持冻结 HP，取真满轮 **`ot/final.pt`**）：
       - IMHD²：`outputs/IMUHOI++/plan1_20261217/colab/runs/swap_ourvc_imuhoiot_imhd/ot/final.pt`（`epoch=6899`，即 `6900/6900`，`stopped_early_at=None`）
       - BEHAVE：`outputs/IMUHOI++/plan1_20261217/colab/runs/swap_ourvc_imuhoiot_behave/ot/final.pt`（`epoch=985`，即 `986/986`，`stopped_early_at=None`）
       - HODome：`outputs/IMUHOI++/plan1_20261217/colab/runs/swap_ourvc_imuhoiot_hodome/ot/final.pt`（`epoch=1379`，即 `1380/1380`，`stopped_early_at=None`）
3. **`IMU-HOI interaction + Our object`（协议 P2）**：与 Table 4 第 1 行 `w/ IMU-HOI contact` 同一管线（`IMHD² / BEHAVE / HODome` 三集），下游挂载无早停满 `3000` 步 `Route B2-Gate`（权重 `B2_SCRATCH/b2_gate_t1_ckpts/imuhoivc_{imhd|behave|hodome}_b2_leaky.pt`，评测脚本 `B2_SCRATCH/run_t1_remaining_b2.py`，结果保存于 `B2_SCRATCH/b2_gate_t1_remaining_results.json`）。
4. **`IMU-HOI++`（协议 P2）**：与 Table 1 `1.3` 完全同一模型与评测结果。

---

### Table 6：`tab:ablation_ot`（物体状态估计与非学习物理规则对比，`latex/sec/experiments.tex:368-427`）

#### 5.1 上半表非学习参考行：`IMU-only`、`Prior-Fused FK-Latch`
- **评估脚本**：`scripts/c6_branch_latch_20261214/run_c6_eval.py`（`--variants prior_fused_fk_latch`，`online_batch_size=48, online_chunk=16`，在线协议 `W=60, D=10, noise seed=42`，IMHD² 评测真实物体 IMU）
- **结果文件**：`outputs/IMUHOI++/c6_branch_latch_20261214/c6_results.json` 与 `summary.md`（表中两行分别对应 `imu_only_diff3` [3 帧位置差分速度初值] 与 `prior_fused_fk_latch` [`RuleObjectTransModule(mode="latch_prior_4way")`：接触滞回锁存刚性 FK `on=0.7/off=0.3` + 3 帧差分速度初值 IMU 分支 + 上帧静态候选，纯由 Eq. (8) 四路先验 $\boldsymbol{\pi}_t$ 加权融合，**不含**独立 5 帧物体 IMU 硬静止覆写]；`2026-12-21` 起从主表移除旧的 `FK-Latch Only` 与带硬 IMU 静止覆写的 `Offset-Latch + Rest-Hold + IMU`，历史数值仍留存于同一 JSON 备查）
- **上游输入检查点（协议 P2）**：规则模块本身无任何可学习参数；其消费的冻结人体姿态与交互状态速度/接触预测直接取自 `IMU-HOI++`（即 `1.2` 的 5 个共享 `HP best.pt` + `1.3` 的 Stage IV 早停截断 `final_velocity_contact.pt`：OMOMO `ep=59/100`、IMHD² `ep=690/2300`、BEHAVE `ep=99/329`、HODome `ep=178/460`、PAHOI `ep=813/1150`，各阶段早停配置同 `1.3`）。

#### 5.2 下半表学习消融行：`w/o state feedback & constraints`、`w/o adaptive fusion`、`IMU-HOI++`（全部统一为协议 P2）
- **行名**：`w/o state feedback & constraints` 在 2026-12-18 之前名为 `w/o object-state mod.`（与 Sec. 3.4.2 标题对齐；规格、检查点和数值不变，规格与输出目录仍沿用 `wo_state` 命名）。
- **评估脚本**：
  - OMOMO / BEHAVE / HODome：`B2_SCRATCH/run_t1_remaining_b2.py`（Group B，`B2_SCRATCH/b2_gate_t1_remaining_results.json`）
  - IMHD² / PAHOI（及五集统一状态分层重评）：`scripts/tpami_20261214/run_b2gate_suite.py --mode local_t5`（输出至 `outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals/b2gate_t5/{wo_state|wo_fusion}/{ds}/eval.json`）
- **各行检查点与早停实况（均共享 `1.3` 的 `HP best.pt` 与 `1.4` 的 `VC-v5 best.pt` 初值，经 Stage III `best.pt` 进入 Stage IV 早停保存 `final_*.pt`，再挂载满 `3000` 步无早停 `B2-Gate`）**：
  - **`w/o state feedback & constraints`（规格 `abl__wo_state__{ds}.json`）**：
    - OMOMO：`outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/omomo/v2n_wo_state_s42/v2n_wo_state/object_trans_v2_11122303_omomo_ot_v2n_wo_state_combo_omomo_v2n_wo_state_s42/final_{velocity_contact,object_trans}.pt`（**早停于 `ep=64/100`**）
    - IMHD²：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/train/ot_wo_state/*/final_{velocity_contact,object_trans}.pt`（Stage III `best @ ep=230/6900`，Stage IV **早停于 `ep=874/2300`**）
    - BEHAVE：`outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/behave/v2n_wo_state_s42/v2n_wo_state/object_trans_v2_11122017_behave_ot_v2n_wo_state_combo_behave_v2n_wo_state_s42/final_{velocity_contact,object_trans}.pt`（**早停于 `ep=99/329`**）
    - HODome：`outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/hodome/v2n_wo_state_s42/v2n_wo_state/object_trans_v2_11122139_hodome_ot_v2n_wo_state_combo_hodome_v2n_wo_state_s42/final_{velocity_contact,object_trans}.pt`（**早停于 `ep=158/460`**）
    - PAHOI：`outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/pahoi/v2n_wo_state_s42/v2n_wo_state/object_trans_v2_*/final_{velocity_contact,object_trans}.pt`（**早停于 `ep=345/1150`**）
    - B2-Gate 权重：`B2_SCRATCH/b2_gate_t1_ckpts/wo_state_{omomo|behave|hodome}_b2_leaky.pt` 与 `outputs/IMUHOI++/tpami_rebuttal_20261214/b2gate_ckpts/wo_state_{imhd|pahoi}_b2_leaky.pt`。
  - **`w/o adaptive fusion`（规格 `abl__wo_fusion__{ds}.json`）**：
    - OMOMO：`outputs/IMUHOI++/RNN_cano/vc_v5_20260930_ot_omomo_v5ar_unified/v2_armrot_biclose/object_trans_v2_10020305_omomo_ot_v2_armrot_biclose_20261002u/final_{velocity_contact,object_trans}.pt`（**早停于 `ep=68/100`**）
    - IMHD²：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/train/ot_wo_fusion/*/final_{velocity_contact,object_trans}.pt`（Stage III `best @ ep=575/6900`，Stage IV **早停于 `ep=805/2300`**）
    - BEHAVE：`outputs/IMUHOI++/RNN_cano/vc_v5_20260930_ot_behave_v5ar/v2_armrot_biclose/object_trans_v2_09301506_behave_ot_v2_armrot_biclose_20260930/final_{velocity_contact,object_trans}.pt`（**早停于 `ep=153/329`**）
    - HODome：`outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/v2_armrot_biclose/object_trans_v2_10101710_hodome_ot_v2_armrot_biclose_remaining3_20261010/final_{velocity_contact,object_trans}.pt`（**早停于 `ep=143/460`**）
    - PAHOI：`outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/v2_armrot_biclose/object_trans_v2_10101149_pahoi_ot_v2_armrot_biclose_remaining3_20261010/final_{velocity_contact,object_trans}.pt`（**早停于 `ep=405/1150`**）
    - B2-Gate 权重：`B2_SCRATCH/b2_gate_t1_ckpts/wo_fusion_{omomo|behave|hodome}_b2_leaky.pt` 与 `outputs/IMUHOI++/tpami_rebuttal_20261214/b2gate_ckpts/wo_fusion_{imhd|pahoi}_b2_leaky.pt`。
  - **`IMU-HOI++`**：同 Table 1 `1.4`。

---

### Table 7：`tab:unseen_gen`（未见主试与未见物体严格隔离泛化，`latex/sec/experiments.tex:473-503`）

- **全表统一协议**：**协议 P1（100% 纯零泄漏满轮 `final.pt`，全阶段 `early_stopping_patience_epochs = 0`、`joint_train_early_stopping_patience_epochs = 0`、`stopped_early_at = None`、`ZeroLeakVCTrainer` 禁用子阶段恢复）**
- **划分、训练与评估脚本**：
  1. 严格隔离划分生成：`scripts/tpami_20261214/prepare_splits.py`（与 `scripts/plan1_20261217/prepare_splits.py` 共享同一 manifest）
  2. `IMU-HOI` 修复重训（恢复 CVPR 原版损失权重 + 手腕锚点修复）：`scripts/plan1_20261217/build_plan1_jobs.py` → `scripts/plan1_20261217/run_plan1_job.py`，汇总见 `outputs/IMUHOI++/plan1_20261217/ALL_EXPERIMENTS_SUMMARY.md` 第三节
  3. `IMU-HOI++` 分阶段训练与 `Route B2-Gate (135D)` 4 分层评测：`scripts/tpami_20261214/run_colab_job.py` → `scripts/tpami_20261214/run_b2gate_suite.py --mode colab_attach`
- **各行检查点路径与实存满轮验证**：
  - **OMOMO 隔离划分（留出 `sub16/17` 与 `{largebox, smalltable, floorlamp}`，预算 `329 + 110` 轮）**：
    - 共享 Stage I HP：`outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/omomo_iso_shared/hp/final.pt`（`epoch=328`，即 `329/329`，`stopped_early_at=None`）
    - `IMU-HOI`（冻结共享 HP，`joint_train=0`）：
      - Stage II VC：`outputs/IMUHOI++/plan1_20261217/colab/runs/tab6_iso_imuhoi_omomo/vc/final.pt`（`epoch=328`，即 `329/329`，`stopped_early_at=None`）
      - Stage III OT：`outputs/IMUHOI++/plan1_20261217/colab/runs/tab6_iso_imuhoi_omomo/ot/final.pt`（`epoch=328`，即 `329/329`，`stopped_early_at=None`，无 Stage IV）
      - 4 分层结果：`outputs/IMUHOI++/plan1_20261217/colab/runs/tab6_iso_imuhoi_omomo/eval_frozen_{unseen_sub|unseen_obj|unseen_both|all}/eval.json`
    - `IMU-HOI++`：
      - Stage II VC：`outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/omomo_iso_imuhoipp_se2/vc/final.pt`（`epoch=328`，即 `329/329`）
      - Stage III OT：`.../omomo_iso_imuhoipp_se2/ot/final.pt`（`epoch=328`，即 `329/329`）
      - Stage IV Joint：`.../omomo_iso_imuhoipp_se2/joint/final_{velocity_contact,object_trans}.pt`（`epoch=109`，即 `110/110`）
      - Post-hoc Refine：`.../omomo_iso_imuhoipp_se2/b2gate_eval_all/b2_gate_135d.pt`（固定 `3000` 步，无早停）
      - 4 分层结果：`.../omomo_iso_imuhoipp_se2/b2gate_eval_{unseen_sub|unseen_obj|unseen_both|all}/eval.json`
  - **BEHAVE 跨主试划分（`Sub01–06` 训练，`Sub07–08` 测试 56 段，预算 `986 + 329` 轮）**：
    - 共享 Stage I HP：`outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/behave_xsub_shared/hp/final.pt`（`epoch=985`，即 `986/986`，`stopped_early_at=None`）
    - `IMU-HOI`（冻结共享 HP，`joint_train=0`）：
      - Stage II VC：`outputs/IMUHOI++/plan1_20261217/colab/runs/tab6_xsub_imuhoi_behave/vc/final.pt`（`epoch=985`，即 `986/986`，`stopped_early_at=None`）
      - Stage III OT：`outputs/IMUHOI++/plan1_20261217/colab/runs/tab6_xsub_imuhoi_behave/ot/final.pt`（`epoch=985`，即 `986/986`，`stopped_early_at=None`，无 Stage IV）
      - 结果 JSON：`outputs/IMUHOI++/plan1_20261217/colab/runs/tab6_xsub_imuhoi_behave/eval_frozen/eval.json`
    - `IMU-HOI++`：
      - Stage II VC：`outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/behave_xsub_imuhoipp_se2/vc/final.pt`（`epoch=985`，即 `986/986`）
      - Stage III OT：`.../behave_xsub_imuhoipp_se2/ot/final.pt`（`epoch=985`，即 `986/986`）
      - Stage IV Joint：`.../behave_xsub_imuhoipp_se2/joint/final_{velocity_contact,object_trans}.pt`（`epoch=328`，即 `329/329`）
      - Post-hoc Refine & 结果：`.../behave_xsub_imuhoipp_se2/b2gate_eval/{b2_gate_135d.pt, eval.json}`（固定 `3000` 步，无早停）

---

### Table 8：`tab:cross_dataset`（单域训练 vs. 五数据集统一联合训练，`latex/sec/experiments.tex:512-544`）

1. **`Single` 行（协议 P2）**：直接引用 Table 1 `1.4` 的 5 个单域 `IMU-HOI++` 结果。
2. **`Joint` 行（五数据集温度均衡采样统一模型，协议 P2）**：
   - **评估脚本**：`B2_SCRATCH/run_t1_remaining_b2.py`（Group C `unified_joint`，保存于 `B2_SCRATCH/b2_gate_t1_remaining_results.json` 的 `"unified_joint"` 键；配置文件 `outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/configs/colab/u_noitom_ot_full.yaml`）
   - **各阶段检查点路径与早停实况（预算 `300 + 100` 轮）**：
     - Stage I HP：`outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/unified/noitom/hp/human_pose_12041850_unified_noitom_hp/best.pt`（跑满 300 轮无早停，取 **`best.pt @ ep=285/300`**）
     - Stage II VC：`outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/unified/noitom/vc_ours/*/best.pt`（`es_pat=40, es_min=220`，取 **`best.pt @ ep=135/300`**）
     - Stage III → Stage IV：`outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/unified/noitom/ot_full/object_trans_v2_12042032_unified_noitom_ot_full/final_{velocity_contact,object_trans}.pt`（Stage III `es_pat=40, es_min=140`，早停于 `ep=140` 并以 **`OT best.pt @ ep=45`** 启动 Stage IV；Stage IV `jt_pat=30, jt_min=30`，`best_object_trans.pt @ ep=68`，**早停截断于 `stopped_early_at = 98/100`** 保存为 `final_*.pt`）
     - Post-hoc Refine：单一跨五集共享的 `B2_SCRATCH/b2_gate_t1_ckpts/unified_joint_5ds_b2_leaky.pt`（从五数据集训练集各抽 5000 窗，按 $p_d \propto \sqrt{N_d}$ 采样训练固定 **`4500` 步**，零早停，零测试集接触；IMHD² 直接在真实物体 IMU 测试集上评测）。

---

## 四、 独立 CVPR 原作 Setting 对照台账（`outputs/IMUHOI++/cvpr_bridge_se2_20261213`）与补充材料退役记录

> [!NOTE]
> **补充材料退役说明（`2026-12-18`）**：按投稿方案，论文不提交补充材料，`docs/supp.tex`、`docs/overleaf_upload/supp.tex` 及 `latex/Figures_supp/` 已从仓库移除，主文内亦无任何补充材料引用。

### 4.1 CVPR Bridge：`IMU-HOI++ (W=120, Route B2-Gate 135D, final.pt)` vs. `IMU-HOI (CVPR)`
- **进入主文（`2026-12-18`）**：本节 Offline 行的 `Obj / HOI（旧口径）/ Root` 三列即主文 Table 2 `tab:prelim_protocol`（见第三节 Table 2 条目）；Online 行与其余列未进入主文。
- **实验定位与协议**：在 CVPR EgoIMU 原生数据划分与 Gaussian $\sigma=0.1$ 训练噪声（`simulate_imu_noise=False`、干净测试评测、`IMHD²` 100% 合成 IMU）下，将 `IMU-HOI++` 训练窗口公平对齐至 **`W=120`**（`batch_size=400, windows_per_sequence=2`，等 48,000 帧/步、`6900/2300` 步），原生训练 **Route B2-Gate 135D**（`_ot_ablation_code=210, refine_coord_frame="b2_gate", _refine_coord_frame_code=3, refine_leaky_tau_sec=5.0`），并严格执行 **协议 P1**（全阶段 `early_stopping_patience_epochs=0, joint_train_early_stopping_patience_epochs=0`、`ZeroLeakVCTrainer`，100% 满轮 `final.pt` 串联）。
- **历史版本归档**：原 `W=60 + SE(2)` 版本已完整归档至 `outputs/IMUHOI++/cvpr_bridge_se2_20261213/archive_w60_se2_20261213/`。
- **训练、评估与汇总文件**：
  - 训练与评估脚本：`scripts/plan1_20261217/build_plan1_jobs.py` → `scripts/plan1_20261217/run_plan1_job.py`
  - 汇总报告与协议快照：`outputs/IMUHOI++/cvpr_bridge_se2_20261213/summary/{report.md, report.json, report.csv}` 与 `outputs/IMUHOI++/cvpr_bridge_se2_20261213/protocol.json`
  - 评测输出 JSON：`outputs/IMUHOI++/cvpr_bridge_se2_20261213/evals/{omomo|imhd|behave}/{eval_offline_final.json, eval_online_w60_final.json, eval_online_w120_final.json}`（同时含 `egoimu` 与 `contact_palm` 两套 HOI 协议）
- **逐阶段检查点路径与 `.pt` 内部实存轮数核验（全部 `stopped_early_at = None`）**：
  - **OMOMO**（预算 `345 + 115` 轮，每轮 20 步 = `6900 + 2300` 步）：
    - `outputs/IMUHOI++/cvpr_bridge_se2_20261213/runs/omomo/{hp,vc,ot}/final.pt`（`epoch=344`，即 `345/345`，`stopped_early_at=None`）
    - `outputs/IMUHOI++/cvpr_bridge_se2_20261213/runs/omomo/joint/final_{velocity_contact,object_trans,joint}.pt`（`epoch=114`，即 `115/115`，`stopped_early_at=None`，`ot_code=210, refine_frame_code=3`）
  - **IMHD²**（预算 `6900 + 2300` 轮，每轮 1 步 = `6900 + 2300` 步）：
    - `outputs/IMUHOI++/cvpr_bridge_se2_20261213/runs/imhd/{hp,vc,ot}/final.pt`（`epoch=6899`，即 `6900/6900`，`stopped_early_at=None`）
    - `outputs/IMUHOI++/cvpr_bridge_se2_20261213/runs/imhd/joint/final_{velocity_contact,object_trans,joint}.pt`（`epoch=2299`，即 `2300/2300`，`stopped_early_at=None`，`ot_code=210, refine_frame_code=3`）
  - **BEHAVE**（预算 `986 + 329` 轮，每轮 7 步 = `6902 + 2303` 步）：
    - `outputs/IMUHOI++/cvpr_bridge_se2_20261213/runs/behave/{hp,vc,ot}/final.pt`（`epoch=985`，即 `986/986`，`stopped_early_at=None`）
    - `outputs/IMUHOI++/cvpr_bridge_se2_20261213/runs/behave/joint/final_{velocity_contact,object_trans,joint}.pt`（`epoch=328`，即 `329/329`，`stopped_early_at=None`，`ot_code=210, refine_frame_code=3`）

### 4.2 全论文剩余表格 `r2a_full135_ug` 同步归档（`2026-12-30`，16 组全通过核验，尚未替换 `.tex`）
- **背景与范围**：在完成 Table 3 全量 25 组 `r2a_full135_ug`（已覆盖 Table 1 `IMU-HOI++` 5 组、Table 3 全部 25 组及新版三大模块消融 Table 5 的第 5 行 `IMU-HOI++`——新 Table 5 前 4 行均关闭 Refine，旧 Table 5 已废弃不跑）后，保持全部 Stage I–IV 上游权重冻结不变，对其余全部受 Refine 影响的 **16 组**实验统一补训/评测 `r2a_full135_ug`（exact `566,079` 参数，`g ≡ 1`，`obj_modality_dropout = 0.25`，`tau_ref = 5.0 s`，零早停取末步权重）。
- **脚本与汇总**：`scripts/sync_remaining_tables_r2a_ug_20261230/{run_remaining_worker.py, supervisor_remaining16.py}` → `outputs/IMUHOI++/sync_remaining_tables_r2a_ug_20261230/{summary_remaining16.json, summary_remaining16.md}`（逐组结果位于 `results/{tag}.json`，Table 6 逐帧误差存档于 `frames/t6_*.npz`）。
- **检查点与载荷核验**：`outputs/IMUHOI++/sync_remaining_tables_r2a_ug_20261230/ckpts/{tag}_r2a_ug.pt`（16 个文件合计 `34.63 MB`，解包核验 `bad = 0`、`NaN/Inf = 0`、`params_per_variant = 566,079`、`obj_modality_dropout = 0.25`、`tau_sec = 5.0`；全 16 组最大 SE(2) 等变误差 `0.001248 cm`）。
- **逐表排程、上游检查点复用与内置原 `B2-Gate` Parity 校验**：
  1. **Table 2（CVPR Bridge `W=120` 离线，3 组：`t2_cvpr_{omomo,behave,imhd}`）**：复用 `4.1` 的 P1 满轮 `hp/final.pt` + `joint/final_{velocity_contact,object_trans}.pt`（已确认 `model/rnn/object_trans.py:745-752` 上游特征严格 `.detach()`）；以 `W=120` + Gaussian $\sigma=0.1$ 噪声采样（OMOMO `24k/3000` 步，BEHAVE `16k/2000` 步，IMHD² `12k/2000` 步，等总帧数），干净测试集整段离线评测。原 `orig_b2_native` 复现偏差 `dObj <= 0.032 cm, dRoot <= 0.002 cm`；`r2a_full135_ug` 三集均值 `Obj 17.53 / HOI_ego 13.69 / Root 11.26 cm`（3/3 集 `Obj` 优于原版 `17.65`）。
  2. **Table 6（`tab:ablation_ot`，10 组：`t6_{wo_state,wo_fusion}_{omomo,imhd,behave,hodome,pahoi}`）**：复用 Table 6 `5.2` 同源上游 P2 权重，Refine 排程与 Table 1/3 `IMU-HOI++` 严格统一（OMOMO `48k/3000`，BEHAVE & HODome `32k/2000`，IMHD² & PAHOI `24k/2000`）。原 `b2_full135` 复现偏差 `dObj <= 0.039 cm`；`r2a_full135_ug` 下五集均值：`wo_state 21.05 / 15.31 / JitPub 11.29`、`wo_fusion 19.43 / 13.65 / JitPub 6.13`、`IMU-HOI++ 18.99 / 13.00 / JitPub 5.28`。注：消除了原 `B2-135` 在 `wo_fusion` IMHD² 上引发的 S2R Root 失稳（`22.54 → 25.61 cm` 恢复至 `20.86 cm`，`Obj 36.65 → 30.78 cm`），使 `wo_fusion` 在 IMHD² 单集 `Obj` 略低于 `IMU-HOI++ (31.39)`（与 `stage1` `32.03 vs 32.85` 趋势一致），但 `IMU-HOI++` 仍在 4/5 集 `Obj`、5/5 集 `HOI`、5/5 集 `Jit.` 及全部三项均值稳居第一。
  3. **Table 7（`tab:unseen_gen`，2 组：`t7_omomo_iso` [4 分层] & `t7_behave_xsub`）**：复用 Table 7 同源 P1 满轮上游权重，排程 OMOMO `48k/3000`、BEHAVE `32k/2000`。原 `b2_full135` 复现偏差 `dObj <= 0.001 cm, dRoot = 0.000 cm`；`r2a_full135_ug` 在 OMOMO 全部 4 分层大幅降低 `Root`（`-0.44 ~ -0.69 cm`，`All Isolated 13.44/12.29/3.07/5.78`），BEHAVE `Unseen-S` `Root` 亦由 `17.73 → 17.38 cm`（`Obj 25.21 / HOI 20.58`）。
  4. **Table 8（`tab:cross_dataset` 统一联合训练，1 组：`t8_unified_joint_5ds`）**：复用 Table 8 同源上游 `unified/noitom` P2 权重，五数据集各采 `10,000` 窗（共 `50,000` 窗），按 $p_d \propto \sqrt{N_d}$ 训练固定 `4500` 步并在五集评测（IMHD² 真实物体 IMU）。原 `b2_full135` 复现偏差 `dObj <= 0.004 cm, dRoot <= 0.002 cm`；`r2a_full135_ug` 五集均值由 `17.52 / 12.82 / 3.10 / 5.01 / 12.46` 全面提升至 **`17.30 / 12.80 / 3.08 / 4.98 / 11.75`**，并在 **5/5 基准**的 `Obj` 上全面反超单域训练。

---

## 五、 后续修改表格时的登记模板（AI Agent 必填项）

每次更新任何表格中的某一行或新增实验表时，必须在本文件对应章节更新以下 5 项信息，严禁只写“使用了 `final.pt`”而不核对实存 `epoch` 与 `stopped_early_at`：

1. **目标表格与行名**：例如 `Table X (tab:xxx) — Row Y`。
2. **评估/汇总脚本与结果 JSON 路径**：精确到仓库相对路径与 JSON 键名。
3. **逐阶段检查点路径及实存轮数**：分别列出 `Stage I (HP)`、`Stage II (VC)`、`Stage III (OT)`、`Stage IV (Joint)`、`Refine Head` 的具体 `.pt` 路径、文件名（`best` vs. `final`）以及 `torch.load(..., map_location="cpu")["epoch"] / cfg.epochs` 和 `stopped_early_at`。
4. **早停与阶段交接配置**：明确记录 `early_stopping_patience_epochs`、`early_stopping_min_epochs`、`joint_train_early_stopping_patience_epochs`、`VelocityContactTrainer` 子阶段是否恢复 `best`、Stage III→IV 是否重载 `best.pt`。
5. **协议分类标签**：归入 `P1 / P2 / P3 / P4`（若引入新协议须在第一节新增定义），并检查同表及跨表对比基线是否处于同一协议。
