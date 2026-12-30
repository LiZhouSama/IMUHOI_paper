# 论文全表格评估脚本、检查点路径与早停协议台账

> **最后核查时间**：`2026-12-18`  
> **覆盖范围**：主文 `latex/sec/experiments.tex`（Table 1 – Table 7）与补充材料 `docs/supp.tex`（Table S1 – Table S3）的**每一张表、每一行模型、每一个训练阶段**。  
> **维护强制规范（见 `AGENTS.md`）**：任何后续新增、重跑或修改论文（含补充材料）表格数据的操作，**必须同步更新本文件**，完整记录评估脚本、各阶段检查点路径（明确区分 `best.pt` 与真满轮 `final.pt` / 早停截断 `final_*.pt`，并标注实存 `epoch/总轮数`）及各阶段早停配置。

---

## 一、 核心结论与四类训练/选模协议定义

经直接解包核验磁盘上所有 `.pt` 检查点的内部元数据（`epoch`、`stopped_early_at`）及对应训练目录快照 `config.yaml`，当前稿件并非简单的“旧实验用 `best` vs. 新实验全用 `final`”二元划分，而是并存**四类选模与早停协议（P1 – P4）**。

> [!IMPORTANT]
> **极易混淆的代码机制（`final_object_trans.pt` 文件名陷阱）**：  
> 在 `2026-12-14` 之前的所有 `IMU-HOI++` 系列实验中（Table 1、2、3 全表、4 第 4/5 行、5、7），虽然最终评估加载的 Stage IV 文件名叫做 `final_velocity_contact.pt` 和 `final_object_trans.pt`，**但它们并不是“无早停跑满全程的 `final`”**！原因有三：
> 1. **上游交接全用 `best.pt`**：Stage I 交接 `HP best.pt`；Stage II `VelocityContactTrainer`（`train/rnn/train_velocity_contact.py:767-781`）在子阶段切换时恢复测试集最优 `velocity_stage_best_state` / `joint_best`，并向 Stage III 交接 **`VC best.pt`**；Stage III 结束自动进入 Stage IV 时，`_run_auto_joint_train`（`train/rnn/train_object_trans.py:1335-1336`）**强制重新加载 Stage III `best.pt`** 作为联合微调起点。
> 2. **Stage IV 开启了测试集早停**：配置了 `joint_train_early_stopping_patience_epochs = 30 × scale`。触发早停时，`train/rnn/train_object_trans.py:1164-1173` 会把**早停截断当轮（`stopped_early_at = best_epoch + patience`，远小于总预算 `joint_train_epochs`）**保存为 `final_object_trans.pt` 与 `final_velocity_contact.pt`。
> 3. **真正全阶段零早停、零 `best.pt` 交接、跑满 100% 轮数的纯 `final.pt` 协议（P1）**，目前完整用于 **Table 6 全表**（另：已从主文 Table 3 移除并归档备查的 `vc_npnc` / `vc_direct` 子模块消融亦在 Stage II–IV 采用 P1）。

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
| **OMOMO Isolated** (Tab 6) | `1.0952` (`23/21`) | `329` | `110` | `0 / 0` (P1 禁早停) | `0 / 0` | `0 / 0` |
| **BEHAVE** (标准 & Tab 6) | `3.2867` (`986/300`) | `986` | `329` | `131 / 460` *(Tab 6 为 `0 / 0`)* | `131 / 722` *(Tab 6 为 `0 / 0`)* | `99 / 99` *(Tab 6 为 `0 / 0`)* |
| **HODome** | `4.6000` (`1380/300`) | `1380` | `460` | `184 / 644` | `184 / 1012` | `138 / 138` |
| **PAHOI** | `11.5000` (`3450/300`) | `3450` | `1150` | `460 / 1610` | `460 / 2530` | `345 / 345` |
| **IMHD²** | `23.0000` (`6900/300`) | `6900` | `2300` | `920 / 3220` | `920 / 5060` | `690 / 690` |
| **Unified 5-DS Joint** (Tab 7) | `1.0000` | `300` | `100` | `40 / 140` *(HP 无早停跑满 300 选 best)* | `40 / 220` | `30 / 30` |

---

## 二、 全文表格早停 vs. `final` 协议速查总表

| 表格 | LaTeX 标签 | 行 / 实验组 | 实际协议 | 是否含测试集早停或 `best.pt` 选模？ | 跨表/表内协议一致性风险等级 |
|---|---|---|---|---|---|
| **Table 1** | `tab:sota_object_metrics` | `DIP*`, `TIP*`, `TransPose*`, `GlobalPose*` | **P4** | 仅用 5% 训练集验证留出（`DIP*` 早停 `best`；`TransPose*` 分网 `best`；`TIP*`/`GlobalPose*` 满轮 `final`），**零测试集接触** | 低（忠实原论文） |
| **Table 1** | `tab:sota_object_metrics` | `IMU-HOI`, `IMU-HOI (frozen HP)` | **P3** | **是**：全阶段早停 + 全阶段取 `best.pt` / `best_object_trans.pt` | **高**：与 Table 6 的 `IMU-HOI (frozen HP)`（**P1** 全 `final.pt`）直接冲突，导致 BEHAVE `86.75 vs. 38.21 cm` 严重倒挂 |
| **Table 1** | `tab:sota_object_metrics` | `IMU-HOI++` | **P2** | **是（上游与 Stage IV）**：`HP best` → `VC best` → `OT best` → Stage IV 早停截断 `final_*.pt`；仅 `B2-Gate` 为无早停满步 | 中（`IMU-HOI++` 自身对 `best/final` 稳健，差异 `<0.5 cm`） |
| **Table 2** | `tab:plug_backbone` | `X*` / `X*-IMUHOI++ w/o Ref.` / `X*-IMUHOI++` | **P4 + P2** | 宿主 `X*` 为 **P4**；挂载的 VC/OT 为 **P2**（`VC best` → `OT best` → Stage IV 早停 `final_*.pt` + 满步 `B2-Gate`） | 低（表内 5 类宿主完全统一） |
| **Table 2** | `tab:plug_backbone` | `IMU-HOI++ w/o Ref.` / `IMU-HOI++` | **P2** | **是（P2）**：同 Table 1 `IMU-HOI++`（`w/o Ref.` 直接读 Stage I `HP best` + Stage IV 早停 `final_object_trans.pt`） | 低 |
| **Table 3** | `tab:vc_ablation` | 全表两行：`w/ IMU-HOI contact`、`IMU-HOI++`（仅 6 列纯接触指标） | **P2** | **是（P2）**：共享 `HP best` + `VC best` + `OT best` + Stage IV 早停 `final_velocity_contact.pt`（仅评接触面板，不含下游 `Obj/HOI`） | **低（表内完全统一为 P2，已消除原 P1/P2 混用）** |
| **Table 4** | `tab:ablation_swap` | `IMU-HOI`, `IMU-HOI (frozen HP)`, `Our interaction + IMU-HOI object` | **P3** | **是（P3）**：全阶段早停 + 评估 `best.pt` / `best_object_trans.pt` | 中（`Our VC + IMU-HOI OT` 在 BEHAVE 上 `best` `62.68` vs. `final` `62.14 cm` 几乎无差，但 `IMU-HOI (frozen HP)` `best` `86.75` vs. `final` `104.30` 敏感） |
| **Table 4** | `tab:ablation_swap` | `IMU-HOI interaction + Our object`, `IMU-HOI++` | **P2** | **是（P2）**：同 Table 3 两行对应管线（挂载满步 `B2-Gate` 输出下游 `Obj / HOI`） | 低 |
| **Table 5** | `tab:ablation_ot` | `IMU-only`, `FK-Latch Only`, `Offset-Latch + Rest-Hold + IMU` | **无学习规则 (输入源 P2)** | 规则本身零参数；输入的冻结姿态与速度/接触来自 `IMU-HOI++`（**P2** 的 `HP best` + Stage IV 早停 `final_velocity_contact.pt`） | 低（表内输入完全对齐） |
| **Table 5** | `tab:ablation_ot` | `w/o object-state mod.`, `w/o adaptive fusion`, `IMU-HOI++` | **P2** | **是（P2）**：三行完全统一为 `HP best` → `VC best` → `OT best` → Stage IV 早停 `final_*.pt` + 满步 `B2-Gate` | 低（表内完全统一） |
| **Table 6** | `tab:unseen_gen` | **全表所有行**（OMOMO 4 分层 + BEHAVE `Unseen-S`，含 `IMU-HOI (frozen HP)` 与 `IMU-HOI++`） | **P1（100% 纯 `final`）** | **否（零早停、零测试集选模）**：所有阶段 `es_pat=0, jt_pat=0`，100% 跑满预算并严格传递 `final.pt` | **表内极佳，跨表与 Table 1 的 P3 冲突** |
| **Table 7** | `tab:cross_dataset` | `Single`、`Joint`（五数据集联合训练） | **P2** | **是（P2）**：`Unified HP best (ep 285/300)` → `Unified VC best (ep 135/300)` → `Unified OT best (ep 45/140)` → Stage IV 早停 `final_object_trans.pt (ep 98/100)` + `4500` 步无早停 `B2-Gate` | 低（`Single` 与 `Joint` 协议完全对齐） |
| **Table S1** | `tab:supp_human_metrics` | `DIP*`..`GlobalPose*` (P4), `IMU-HOI` (P3), `IMU-HOI++` (旧 P2 world-refine) | **P4 / P3 / 旧 P2** | 同 Table 1，**但 `IMU-HOI++` 行仍为旧版 `orig_world` refine 数值，未同步主文 `B2-Gate`** | **高（数值未同步主文 Table 1/2）** |
| **Table S2** | `tab:supp_drift` | `IMU-HOI`, 模块互换两行, `IMU-HOI++` | **P3 / 旧 P2** | 检查点同 Table 4，但需核对是否已同步 `B2-Gate` 输出读出 | 中 |
| **Table S3** | `tab:supp_mamba` | `LSTM` vs. `Mamba-2` ($W \in \{60, 120, 240\}$) | **P2（评估 `final`）** | 开启早停（`es_pat=40×s, jt_pat=30×s`）+ 上游 `best.pt` 交接，最终统一取 `summary_*_final.md`（Stage IV `final_object_trans.pt`，无 `B2-Gate`） | 低（LSTM 与 Mamba-2 双端严格同协议配对） |

---

## 三、 逐表、逐行详细路径与早停配置台账

> **路径约定**：除特别注明 `../IMUHOI_imhdfix/`（IMHD² 合成训练与真实物体 IMU 迁移专用工作区）及 `B2_SCRATCH`（`/mnt/c/Users/Lizhou/.gemini/antigravity/brain/b2e797e5-4012-464a-bf88-8c899b443f6e/scratch`，已被 `scripts/tpami_20261214/run_b2gate_suite.py` 固化引用并同步至 `outputs/IMUHOI++/tpami_rebuttal_20261214/`）外，其余路径均相对于仓库根目录 `d:/a_WORK/Projects/PhD/tasks/IMUHOI/`。

---

### Table 1：`tab:sota_object_metrics`（五数据集主实验对比，`latex/sec/experiments.tex:9-45`）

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

#### 1.2 `IMU-HOI`（含 Stage IV HP+OT 联合微调，协议 P3：全 `best.pt` + 早停）
- **评估脚本与规格文件**：
  - `eval_batch_online.py`（规格定义见 `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs/main__imuhoi__{omomo|behave|hodome|pahoi}.json`；汇总见 `outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs/main/imuhoi/{ds}/eval.json`）
  - IMHD² 真实物体 IMU 评测：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/s2r/evals/main/imuhoi/imhd/eval.json`
- **各数据集检查点与早停实况（全部取 `best`）**：
  - **OMOMO**（预算 `300 + 100`，`es_pat=40/min=140, jt_pat=30/min=30`）：
    - Stage II VC：`outputs/IMUHOI++/RNN_cano/imuhoi3b_20261008_omomo/vc_imuhoi/velocity_contact_IMUHOI_10081945_omomo_vc_imuhoi_20261008/best.pt`（`ep=40/300`）
    - Stage IV HP+OT：`outputs/IMUHOI++/RNN_cano/imuhoi3b_20261012_omomo_unified/vc_imuhoi_ot_3branch/object_trans_IMUHOI_vc_IMUHOI_10121941_omomo_ot_vc_imuhoi_ot_3branch_20261012u/{best_human_pose.pt, best_object_trans.pt}`（`ep=41/100`，起点为共享 Stage I `HP best.pt` + Stage III `OT best.pt @ ep=185/300`）
  - **IMHD²**（预算 `6900 + 2300`，`es_pat=920, jt_pat=690`）：
    - Stage II VC：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/train/vc_imuhoi/*/best.pt`（`ep=230/6900`）
    - Stage IV HP+OT：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/train/ot_imuhoi3b/*/{best_human_pose.pt, best_object_trans.pt}`（`ep=92/2300`；注：合成测试参考为 `remaining3_v5ar_vs_imuhoi3b_20261010/imhd/imuhoi3b/...` `ep=0/2300`）
  - **BEHAVE**（预算 `986 + 329`，`es_pat=131/min=460, jt_pat=99/min=99`）：
    - Stage II VC：`outputs/IMUHOI++/RNN_cano/imuhoi3b_20261008_behave/vc_imuhoi/velocity_contact_IMUHOI_10082052_behave_vc_imuhoi_20261008/best.pt`（`ep=48/986`）
    - Stage IV HP+OT：`outputs/IMUHOI++/RNN_cano/imuhoi3b_20261008_behave/vc_imuhoi_ot_3branch/object_trans_IMUHOI_vc_IMUHOI_10082127_behave_ot_vc_imuhoi_ot_3branch_20261008/{best_human_pose.pt, best_object_trans.pt}`（`ep=9/329`，起点为 Stage III `OT best.pt @ ep=256`）
  - **HODome**（预算 `1380 + 460`，`es_pat=184/min=644, jt_pat=138/min=138`）：
    - Stage II VC：`outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/imuhoi3b/vc_imuhoi/velocity_contact_IMUHOI_10101856_hodome_vc_imuhoi_remaining3_20261010/best.pt`（`ep=46/1380`）
    - Stage IV HP+OT：`outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/imuhoi3b/vc_imuhoi_ot_3branch/object_trans_IMUHOI_vc_IMUHOI_10101940_hodome_ot_vc_imuhoi_ot_3branch_remaining3_20261010/{best_human_pose.pt, best_object_trans.pt}`（`ep=20/460`）
  - **PAHOI**（预算 `3450 + 1150`，`es_pat=460/min=1610, jt_pat=345/min=345`）：
    - Stage II VC：`outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b/vc_imuhoi/velocity_contact_IMUHOI_10101407_pahoi_vc_imuhoi_remaining3_20261010/best.pt`（`ep=174/3450`）
    - Stage IV HP+OT：`outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b/vc_imuhoi_ot_3branch/object_trans_IMUHOI_vc_IMUHOI_10101501_pahoi_ot_vc_imuhoi_ot_3branch_remaining3_20261010/{best_human_pose.pt, best_object_trans.pt}`（`ep=432/1150`）

#### 1.3 `IMU-HOI (frozen HP)`（固定共享 Stage I HP，仅到 Stage III OT，协议 P3：全 `best.pt` + 早停）
- **评估脚本**：`scripts/tpami_20261214/run_local_evals.py`（Job 组 1 `frozen_hp/imuhoi_best/{ds}`，调用 `eval_batch_online.py`）
- **评估结果 JSON**：`outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals/frozen_hp/imuhoi_best/{omomo|imhd|behave|hodome|pahoi}/eval.json`（注：同目录下亦有 `imuhoi_final/{ds}/eval.json` 对照，主文 Table 1 与 Table 4 填入的是 **`imuhoi_best`**）
- **各阶段检查点路径与实存轮数**：
  - **Stage I HP（与 `IMU-HOI++` 共享的冻结 `HP best.pt`）**：
    - OMOMO：`outputs/IMUHOI++/RNN_cano/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt`（`ep=295/300`）
    - IMHD²：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/inputs/hp_imhd/best.pt`（`ep=1035/6900`）
    - BEHAVE：`outputs/IMUHOI++/RNN_cano/behave_full_trust_20260911/hp/human_pose_09111505_behave_hp_20260911/best.pt`（`ep=416/986`）
    - HODome：`outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/hp/human_pose_10101550_hodome_hp_remaining3_20261010/best.pt`（`ep=483/1380`）
    - PAHOI：`outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/hp/human_pose_10100950_pahoi_hp_remaining3_20261010/best.pt`（`ep=1450/3450`）
  - **Stage II VC**：与上节 `1.2 IMU-HOI` 完全相同的 5 个 `vc_imuhoi/*/best.pt`（`ep = 40, 230, 48, 46, 174`）。
  - **Stage III OT（取 Stage III `best.pt`，未进入 Stage IV）**：取上节 `1.2` 各 `vc_imuhoi_ot_3branch/*/` 目录下的 **`best.pt`**（实存轮数：OMOMO `ep=185/300` [早停 `final` 为 `225`]；IMHD² `ep=345/6900` [早停 `final` 为 `3220`]；BEHAVE `ep=256/986` [早停 `final` 为 `460`]；HODome `ep=161/1380` [早停 `final` 为 `644`]；PAHOI `ep=1450/3450` [早停 `final` 为 `1910`]）。

#### 1.4 `IMU-HOI++`（主方法，协议 P2：上游 `best.pt` + Stage IV 早停 `final_*.pt` + 满步零泄漏 `B2-Gate 135D`）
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
  - **Post-hoc Human Motion Refinement（`Route B2-Gate 135D`）**：`B2_SCRATCH/b2_gate_all25_ckpts/main_{omomo|imhd|behave|hodome|pahoi}_b2_leaky.pt`（100% 训练集窗口采样，固定 `3000` 步 `CosineAnnealingLR`，**零早停、零测试集接触**）。

---

### Table 2：`tab:plug_backbone`（外部稀疏 IMU 姿态骨干即插即用评测，`latex/sec/experiments.tex:62-116`）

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
       - `X*-IMUHOI++`：挂载 `B2_SCRATCH/b2_gate_all25_ckpts/plugin_{ds}_{method}_b2_leaky.pt`（固定 `3000` 步，零早停，取末步 `final`）。
  3. **`IMU-HOI++ w/o Ref.` 与 `IMU-HOI++`**：与 Table 1 `1.4` 完全同源（**协议 P2**；`w/o Ref.` 为同一模型关闭 `B2-Gate` 的 `stage1` 输出）。

---

### Table 3：`tab:vc_ablation`（交互状态推断受控对比，仅 6 项纯接触指标，`latex/sec/experiments.tex:189-221`）

> [!NOTE]
> **表内协议完全统一（P2）且与 Table 4 正交**：`2026-12-18` 更新后，Table 3 聚焦评估 Stage II 交互状态推断模块的 6 项接触质量与时序连贯性指标（`L-F1 / R-F1 / M-F1 / J-Acc / Seg / Evt`），移除了与 Table 4 重复的 `Obj / HOI` 列以及子模块拆解行（`w/o pose & coupling`、`w/o factorization`），使全表两行严格统一为 **协议 P2**。

1. **第 1 行 `w/ IMU-HOI contact`（协议 P2）**：
   - **评估脚本**：接触指标面板（`L-F1 / R-F1 / M-F1 / J-Acc / Seg / Evt`）由 `scripts/vc_probe/summarize_vc_ablation.py` & `contact_metric_panel.py` 在导出的在线概率序列上统计（汇总见 `experiments/06_vc_module_ablation/paper_20261118/metrics.json` 及 `scripts/tpami_20261214/build_master_summary.py`）。
   - **检查点与早停**：
     - Stage I HP：共享 `HP best.pt`（同 `1.3`）。
     - Stage II VC：使用 `IMU-HOI` 的 `vc_imuhoi/*/best.pt`（早停 `best`，同 `1.2`）作为初值。
     - Stage III → IV（开启早停 `es_pat=40×s, jt_pat=30×s`，Stage III `best.pt` 交接至 Stage IV，Stage IV 早停保存 `final_{velocity_contact,object_trans}.pt`）：
       - OMOMO / BEHAVE / HODome / PAHOI：`outputs/IMUHOI++/RNN_cano/paper_newfull_20261113/train/imuhoivc_{ds}_s42/v2c_lg_static_biclose/object_trans_v2_vc_IMUHOI_*/final_{velocity_contact,object_trans}.pt`（实存早停轮数：OMOMO `75/100`，BEHAVE `102/329`，HODome `138/460`，PAHOI `381/1150`）
       - IMHD²：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/train/ot_imuhoivc/*/final_{velocity_contact,object_trans}.pt`（早停于 `ep=828/2300`）

2. **第 2 行 `IMU-HOI++`（协议 P2）**：
   - 检查点同 Table 1 `1.4`；接触面板统计自 `outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals/se2_full/{ds}/probs`（与 `final_velocity_contact.pt` 接触输出逐位一致，`refine_head` 为输出侧解耦，不影响 VC 接触概率）。

3. **（归档备查，未入主文表）VC 内部子模块运行记录 `vc_npnc` / `vc_direct`（Stage I 共享 `HP best.pt` + Stage II–IV P1 满轮 `final.pt`）**：
   - 保留于 `outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/vc_{npnc|direct}_{ds}/`（`vc/final.pt`, `ot/final.pt`, `joint/final_*.pt`, `b2gate_eval/eval.json`）及汇总文件 `outputs/IMUHOI++/tpami_rebuttal_20261214/ALL_EXPERIMENTS_SUMMARY.md` 第三节。

---

### Table 4：`tab:ablation_swap`（分钟级长序列跨模块互换消融，`IMHD² / BEHAVE / HODome`，`latex/sec/experiments.tex:296-343`）

1. **`IMU-HOI`（协议 P3）**：同 Table 1 `1.2`（`IMHD² / BEHAVE / HODome` 三列）。
2. **`IMU-HOI (frozen HP)`（协议 P3）**：同 Table 1 `1.3`（`local_evals/frozen_hp/imuhoi_best/{imhd|behave|hodome}/eval.json`，取 Stage III **`OT best.pt`**）。
3. **`Our interaction + IMU-HOI object`（固定共享 HP + 我们 Stage II VC + 三分支 IMU-HOI Stage III OT，协议 P3：全 `best.pt` + 早停）**：
   - **评估脚本**：`scripts/tpami_20261214/run_local_evals.py`（Job 组 2 `frozen_hp/ourvc_imuhoiot_best/{ds}`）
   - **评估结果 JSON**：`outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals/frozen_hp/ourvc_imuhoiot_best/{imhd|behave|hodome}/eval.json`（注：同目录亦有 `ourvc_imuhoiot_final`，主文采用 **`best`**）
   - **检查点与早停实况**：
     - Stage I HP：共享 `HP best.pt`（同 `1.3`）。
     - Stage II VC：我们的 `VC-v5 best.pt`（同 `1.4`：IMHD² `ep=2875/6900`，BEHAVE `ep=416/986`，HODome `ep=598/1380`）。
     - Stage III OT（三分支 `IMUHOIObjectTransModule`，开启早停 `es_pat=40×s`，**不跑 Stage IV HP 微调**以保持冻结 HP，取 Stage III **`best.pt`**）：
       - IMHD²：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/train/ot_ourvc_imuhoiot/*/best.pt`（`ep=690/6900`，早停 `final` 为 `3220`）
       - BEHAVE：`outputs/IMUHOI++/RNN_cano/vc_ablation_behave_20261031/ourvc_imuhoiot/pipeline/vc_imuhoi_ot_3branch/object_trans_IMUHOI_11081658_behave_ot_vc_imuhoi_ot_3branch_abl_ourvc_imuhoiot/best.pt`（`ep=160/986`，早停 `final` 为 `460`）
       - HODome：`outputs/IMUHOI++/RNN_cano/vc_ablation_hodome_20261101/ourvc_imuhoiot/pipeline/vc_imuhoi_ot_3branch/object_trans_IMUHOI_11081736_hodome_ot_vc_imuhoi_ot_3branch_abl_ourvc_imuhoiot/best.pt`（`ep=322/1380`，早停 `final` 为 `644`）
4. **`IMU-HOI interaction + Our object`（协议 P2）**：与 Table 3 第 1 行 `w/ IMU-HOI contact` 同一管线（`IMHD² / BEHAVE / HODome` 三集），下游挂载无早停满 `3000` 步 `Route B2-Gate`（权重 `B2_SCRATCH/b2_gate_t1_ckpts/imuhoivc_{imhd|behave|hodome}_b2_leaky.pt`，评测脚本 `B2_SCRATCH/run_t1_remaining_b2.py`，结果保存于 `B2_SCRATCH/b2_gate_t1_remaining_results.json`）。
5. **`IMU-HOI++`（协议 P2）**：与 Table 1 `1.4` 完全同一模型与评测结果。

---

### Table 5：`tab:ablation_ot`（物体状态估计与非学习物理规则对比，`latex/sec/experiments.tex:359-425`）

#### 5.1 上半表非学习参考行：`IMU-only`、`FK-Latch Only`、`Offset-Latch + Rest-Hold + IMU`
- **评估脚本**：`scripts/c6_branch_latch_20261214/run_c6_eval.py`
- **结果文件**：`outputs/IMUHOI++/c6_branch_latch_20261214/c6_results.json` 与 `summary.md`（表中三行分别对应 `imu_only` [3帧位置差分速度初值]、`fk_latch`、`offset_rest_imu` [4路先验加权]）
- **上游输入检查点（协议 P2）**：规则模块本身无任何可学习参数；其消费的冻结人体姿态与交互状态速度/接触预测直接取自 `IMU-HOI++`（即 `1.3` 的共享 `HP best.pt` + `1.4` 的 Stage IV 早停 `final_velocity_contact.pt`）。

#### 5.2 下半表学习消融行：`w/o object-state mod.`、`w/o adaptive fusion`、`IMU-HOI++`（全部统一为协议 P2）
- **评估脚本**：
  - OMOMO / BEHAVE / HODome：`B2_SCRATCH/run_t1_remaining_b2.py`（Group B，`B2_SCRATCH/b2_gate_t1_remaining_results.json`）
  - IMHD² / PAHOI（及五集统一状态分层重评）：`scripts/tpami_20261214/run_b2gate_suite.py --mode local_t5`（输出至 `outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals/b2gate_t5/{wo_state|wo_fusion}/{ds}/eval.json`）
- **各行检查点与早停实况（均共享 `1.3` 的 `HP best.pt` 与 `1.4` 的 `VC-v5 best.pt` 初值，经 Stage III `best.pt` 进入 Stage IV 早停保存 `final_*.pt`，再挂载满 `3000` 步无早停 `B2-Gate`）**：
  - **`w/o object-state mod.`（规格 `abl__wo_state__{ds}.json`）**：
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

### Table 6：`tab:unseen_gen`（未见主试与未见物体严格隔离泛化，`latex/sec/experiments.tex:464-494`）

- **全表统一协议**：**协议 P1（100% 纯零泄漏满轮 `final.pt`，全阶段 `early_stopping_patience_epochs = 0`、`joint_train_early_stopping_patience_epochs = 0`、`ZeroLeakVCTrainer` 禁用子阶段恢复）**
- **划分、训练与评估脚本**：
  1. 严格隔离划分生成：`scripts/tpami_20261214/prepare_splits.py`
  2. DAG 计划与无早停分阶段训练：`scripts/tpami_20261214/build_colab_plan.py` → `scripts/tpami_20261214/run_colab_job.py`
  3. `IMU-HOI++` 的 `Route B2-Gate (135D)` 训练与 4 分层评测：`scripts/tpami_20261214/run_b2gate_suite.py --mode colab_attach`
  4. 汇总脚本：`scripts/tpami_20261214/build_master_summary.py`（见 `outputs/IMUHOI++/tpami_rebuttal_20261214/ALL_EXPERIMENTS_SUMMARY.md` 第二节）
- **各行检查点路径与实存满轮验证**：
  - **OMOMO 隔离划分（留出 `sub16/17` 与 `{largebox, smalltable, floorlamp}`，预算 `329 + 110` 轮）**：
    - 共享 Stage I HP：`outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/omomo_iso_shared/hp/final.pt`（`ep=328/329`）
    - `IMU-HOI (frozen HP)`：
      - Stage II VC：`outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/omomo_iso_imuhoi_frozen/vc/final.pt`（`ep=328/329`）
      - Stage III OT：`outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/omomo_iso_imuhoi_frozen/ot/final.pt`（`ep=328/329`，无 Stage IV）
      - 4 分层结果：`.../omomo_iso_imuhoi_frozen/eval_{unseen_sub|unseen_obj|unseen_both|all}/eval.json`
    - `IMU-HOI++`：
      - Stage II VC：`outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/omomo_iso_imuhoipp_se2/vc/final.pt`（`ep=328/329`）
      - Stage III OT：`.../omomo_iso_imuhoipp_se2/ot/final.pt`（`ep=328/329`）
      - Stage IV Joint：`.../omomo_iso_imuhoipp_se2/joint/final_{velocity_contact,object_trans}.pt`（`ep=109/110`）
      - Post-hoc Refine：`.../omomo_iso_imuhoipp_se2/b2gate_eval_all/b2_gate_135d.pt`（固定 `3000` 步，无早停）
      - 4 分层结果：`.../omomo_iso_imuhoipp_se2/b2gate_eval_{unseen_sub|unseen_obj|unseen_both|all}/eval.json`
  - **BEHAVE 跨主试划分（`Sub01–06` 训练，`Sub07–08` 测试 56 段，预算 `986 + 329` 轮）**：
    - 共享 Stage I HP：`outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/behave_xsub_shared/hp/final.pt`（`ep=985/986`）
    - `IMU-HOI (frozen HP)`：
      - Stage II VC：`outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/behave_xsub_imuhoi_frozen/vc/final.pt`（`ep=985/986`）
      - Stage III OT：`.../behave_xsub_imuhoi_frozen/ot/final.pt`（`ep=985/986`，无 Stage IV）
      - 结果 JSON：`.../behave_xsub_imuhoi_frozen/eval/eval.json`
    - `IMU-HOI++`：
      - Stage II VC：`outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/behave_xsub_imuhoipp_se2/vc/final.pt`（`ep=985/986`）
      - Stage III OT：`.../behave_xsub_imuhoipp_se2/ot/final.pt`（`ep=985/986`）
      - Stage IV Joint：`.../behave_xsub_imuhoipp_se2/joint/final_{velocity_contact,object_trans}.pt`（`ep=328/329`）
      - Post-hoc Refine & 结果：`.../behave_xsub_imuhoipp_se2/b2gate_eval/{b2_gate_135d.pt, eval.json}`（固定 `3000` 步，无早停）

---

### Table 7：`tab:cross_dataset`（单域训练 vs. 五数据集统一联合训练，`latex/sec/experiments.tex:503-535`）

1. **`Single` 行（协议 P2）**：直接引用 Table 1 `1.4` 的 5 个单域 `IMU-HOI++` 结果。
2. **`Joint` 行（五数据集温度均衡采样统一模型，协议 P2）**：
   - **评估脚本**：`B2_SCRATCH/run_t1_remaining_b2.py`（Group C `unified_joint`，保存于 `B2_SCRATCH/b2_gate_t1_remaining_results.json` 的 `"unified_joint"` 键；配置文件 `outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/configs/colab/u_noitom_ot_full.yaml`）
   - **各阶段检查点路径与早停实况（预算 `300 + 100` 轮）**：
     - Stage I HP：`outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/unified/noitom/hp/human_pose_12041850_unified_noitom_hp/best.pt`（跑满 300 轮无早停，取 **`best.pt @ ep=285/300`**）
     - Stage II VC：`outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/unified/noitom/vc_ours/*/best.pt`（`es_pat=40, es_min=220`，取 **`best.pt @ ep=135/300`**）
     - Stage III → Stage IV：`outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/unified/noitom/ot_full/object_trans_v2_12042032_unified_noitom_ot_full/final_{velocity_contact,object_trans}.pt`（Stage III `es_pat=40, es_min=140`，早停于 `ep=140` 并以 **`OT best.pt @ ep=45`** 启动 Stage IV；Stage IV `jt_pat=30, jt_min=30`，`best_object_trans.pt @ ep=68`，**早停截断于 `stopped_early_at = 98/100`** 保存为 `final_*.pt`）
     - Post-hoc Refine：单一跨五集共享的 `B2_SCRATCH/b2_gate_t1_ckpts/unified_joint_5ds_b2_leaky.pt`（从五数据集训练集各抽 5000 窗，按 $p_d \propto \sqrt{N_d}$ 采样训练固定 **`4500` 步**，零早停，零测试集接触；IMHD² 直接在真实物体 IMU 测试集上评测）。

---

## 四、 补充材料表格（`docs/supp.tex` Table S1 – Table S3）核查与同步告警

> [!CAUTION]
> **补充材料数值失步告警**：核查发现 `docs/supp.tex` 中的 **Table S1（第 79 行）** 仍保留着 `Route B2-Gate` 升级之前的旧版世界系 `orig_world` refine 数值（例如 `IMU-HOI++` 的 `Root` 为 `5.94 / 21.57 / 16.19 / 20.19 / 5.20 cm`），与主文 `latex/sec/experiments.tex` Table 1 & Table 2（`5.16 / 21.09 / 16.30 / 20.03 / 5.42 cm`）不一致！提交前必须用 `B2_SCRATCH/b2_gate_all25_paper_parity_results.json` 与 `b2_gate_imhd_s2r_results.json` 的 `b2_full135` 指标同步更新 `docs/supp.tex`。

1. **Table S1（`tab:supp_human_metrics`，`docs/supp.tex:49-83`）**：
   - `DIP*` / `TIP*` / `TransPose*` / `GlobalPose*`（**P4**）与 `IMU-HOI`（**P3**）：来源于 `outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204/summary/maintable_comparison.json` 及 `../IMUHOI_imhdfix/outputs/imhdfix_20261202/s2r/evals/`（与主文 Table 1/2 一致）。
   - `IMU-HOI++`：当前填入的是旧版 **P2 + `orig_world` refine**（`paper_hpfix_20261118/runs/main/full/{ds}/eval.json` & `imhdfix_20261202/s2r/evals/main/full/imhd/eval.json`），待同步为 `B2-Gate 135D`。

2. **Table S2（`tab:supp_drift`，长序列 10s/45s/斜率统计，`docs/supp.tex:118-142`）**：
   - 对应方法与检查点同主文 **Table 4**（`IMU-HOI` 为 **P3**；`Our interaction + IMU-HOI object` 为 Stage IV 联合或 Stage III **P3**；`IMU-HOI interaction + Our object` 与 `IMU-HOI++` 为 **P2**）。新 `B2-Gate` 对应统计已由 `B2_SCRATCH/run_t1_remaining_b2.py` (`compute_table_s2_stats`) 导出在 `b2_gate_t1_remaining_results.json["single"][...]["table_s2"]`。

3. **Table S3（`tab:supp_mamba`，LSTM vs. Mamba-2 跨窗口长度对比，`docs/supp.tex:158-183`）**：
   - **训练与评估目录**：
     - OMOMO / BEHAVE / HODome / PAHOI：`outputs/IMUHOI++/RNN_cano/backbone_ctx_20261123/{ds}_{lstm|mamba2}_w{60|120|240}/`（汇总文件为同目录下的 `summary_*_final.md`）
     - IMHD²：`../IMUHOI_imhdfix/outputs/imhdfix_20261202/train/bb/imhd_{lstm|mamba2}_w{60|120|240}/`
   - **协议归属（协议 P2，未挂 `B2-Gate`）**：所有 `(数据集, 骨干, W)` 单元均采用相同的分阶段早停配方（Stage I 取 `HP best.pt`，Stage II 取 `VC best.pt`，Stage III 以 `OT best.pt` 进入 Stage IV 并在 `jt_pat=30×scale` 下早停保存 `final_object_trans.pt`），最终在 `t >= 480`（短片段集 `t >= 120`）稳态帧上统一读取 **`final_object_trans.pt`**（即 `summary_*_final.md`，而非 `summary_*_best.md`）做配对 Bootstrap 检验。

---

## 五、 后续修改表格时的登记模板（AI Agent 必填项）

每次更新任何表格中的某一行或新增实验表时，必须在本文件对应章节更新以下 5 项信息，严禁只写“使用了 `final.pt`”而不核对实存 `epoch` 与 `stopped_early_at`：

1. **目标表格与行名**：例如 `Table X (tab:xxx) — Row Y`。
2. **评估/汇总脚本与结果 JSON 路径**：精确到仓库相对路径与 JSON 键名。
3. **逐阶段检查点路径及实存轮数**：分别列出 `Stage I (HP)`、`Stage II (VC)`、`Stage III (OT)`、`Stage IV (Joint)`、`Refine Head` 的具体 `.pt` 路径、文件名（`best` vs. `final`）以及 `torch.load(..., map_location="cpu")["epoch"] / cfg.epochs` 和 `stopped_early_at`。
4. **早停与阶段交接配置**：明确记录 `early_stopping_patience_epochs`、`early_stopping_min_epochs`、`joint_train_early_stopping_patience_epochs`、`VelocityContactTrainer` 子阶段是否恢复 `best`、Stage III→IV 是否重载 `best.pt`。
5. **协议分类标签**：归入 `P1 / P2 / P3 / P4`（若引入新协议须在第一节新增定义），并检查同表及跨表对比基线是否处于同一协议。
