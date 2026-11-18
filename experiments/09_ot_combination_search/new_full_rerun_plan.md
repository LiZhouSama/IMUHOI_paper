# 换新 full 后的重跑清单（2026-11-13）

> 本文件是最初的全面盘点，不是当前执行范围。用户已限定只重做 `docs/latex.tex` 实际采用的内容、seed 42、无 VC 变体附录，且不使用 GPT MCP。当前执行清单、任务数及监控见 [paper_refresh_20261113.md](paper_refresh_20261113.md)；以下未采用的实验不会执行。

新 full = `v2c_lg_static_biclose`（相对旧 full `v2_armrot_biclose` 的改动见 README 第 7 节）。HP 与 VC 阶段的检查点不变；
OT 及联合阶段（联合阶段同时微调 VC，refine 头属于 OT）变了。所以凡是用到"我们的 OT"或"联合阶段微调过的 VC"的结果都会变。

已核对的变化幅度（本机 seed 42，final）：物体 / HOI 明显变化（见 README）；人体指标只在小数点后两位变（OMOMO MPJPE
2.987 → 2.992、Root 6.00 → 5.95；BEHAVE Root 16.13 → 16.19；第一阶段 Root 完全不变）；接触 F1 在第三位小数变
（BEHAVE 左手 0.838 → 0.842）。

## 一、实验盘点

| 实验 | 在哪里跑的 | 论文中的位置 | 依赖旧 OT？ |
|---|---|---|---|
| 主表：与现有方法比较（物体 / HOI / 抖动） | 本机（我们）+ 服务器 / 本机（基线，comparisons v3） | `tab:sota_object_metrics` | 我们那一行、"IMUHOI VC + Our OT" 行依赖 |
| 主表：人体指标 | 同上 | `tab:sota_human_metrics` | 我们那一行（轻微） |
| HP plug-in：外部 HP + 我们的 VC & OT | 服务器 `hp_plugin_20261105`（4 种 HP × 5 数据集，VC 与 OT 分开存） | `tab:plug_backbone` | "X* + Our VC & OT" 4 行与参考行依赖 |
| VC 模块消融（IMUHOI VC 对比，含接触指标面板） | 本机 `vc_ablation_*`、`vc_ot_cross_ablation_*`（experiments/06） | `tab:vc_ablation` | 两行都依赖（OT 与联合阶段 VC） |
| 接触响应曲线 A1 | 本机（experiments/03） | `fig:vc_response` | 我们那条曲线用联合阶段 VC（轻微）；IMUHOI VC 曲线来自旧 OT 联合阶段 |
| 接触误差敏感性 A3（238 个评测，含附录对照） | 本机 `run_a3b`（experiments/05） | `fig:contact_sensitivity` + 附录表 | 依赖（整条 IMUHOI++ 管线） |
| 跨数据集泛化 + 模块互换 | 本机 `cross_dataset_omomo_20261109`（experiments/07） | `tab:cross_dataset` | 依赖 |
| OT 消融 | 服务器 `ot_ablation_20261102`（旧）→ 本机 + 服务器 `ot_combo_20261110`（新） | `tab:ablation_heads` | 已按新 full 重做（experiments/09） |
| OT 的 GT 接触对照（gtc） | 服务器 `ot_ablation_20261102`（旧 full + GT 接触训练） | 大纲"新旧模型 w/o GT 接触"（doing） | 依赖 |
| 长序列漂移曲线 B1 | 本机 `drift_b1_20261110`（experiments/08） | 大纲"Long-Horizon Drift"（doing） | 依赖（ours 与 OT 消融行） |
| VC 交互方式探针 | 本机（experiments/02） | 大纲"Interaction Pose Encoding"（doing） | 轻微（特征来自联合阶段 VC） |
| VC 身体部位剔除 + IG（A2） | 本机（experiments/04） | 目前未进论文表格 | 依赖（物体误差部分） |
| 原版三分支 / 四分支 IMUHOI、IMUHOI 跨数据集 | 本机 + 服务器 | 基线行 | 不依赖 |
| DIP / TIP / TransPose / GlobalPose 自带物体头 | 本机 + 服务器（comparisons v3） | 基线行 | 不依赖 |
| "Our VC + IMUHOI OT" | 服务器 OT 消融 `our_vc_imuhoi3b_ot` / 本机 | 主表交叉行 | 不依赖（VC 阶段检查点 + 原版 OT） |

## 二、换新 full 后要做什么

### A. 只换数字（结果已经有了）
1. 主表"IMUHOI++"行（物体 / HOI / 抖动）：5 个数据集都已有新 full 的 3 个种子。
2. 人体指标表"IMUHOI++"行：评测 JSON 里已有，直接取。
3. plug-in 表的"IMUHOI++"参考行。
4. OT 消融表：已完成，`ablation_table_final.tex`。
5. experiments/01（IMUHOI++ 对 IMUHOI 三分支）：同主表，替换我们那一行。

### B. 只需重新评测（不训练）
6. 跨数据集泛化：OMOMO 训练的新 full 在 4 个数据集上评测 + 模块互换（4 个数据集 × 约 6 种组合，约 20 个评测，
   各数据集自己训练的新 full 检查点已有）。约 1–2 GPU 小时。
7. 接触误差敏感性 A3（IMUHOI++ 部分）：用新 full 重跑扰动评测（原队列 238 个，其中我们管线的部分约一半以上）。
   约 5–8 GPU 小时。附录里"IMUHOI VC + our OT"行等 C.10 重训后再评。
8. 长序列漂移曲线：新 full 与两个新消融的逐帧导出（`eval_extra.py dump`，5 个数据集 × 3 行，部分已有）。约 1 GPU 小时。
9. 接触响应曲线 A1 的"我们"曲线、交互方式探针（02）、A2 剔除实验（如要进论文）：用新 full 的联合阶段 VC 重导出。约 1–2 GPU 小时。
10. 大纲里还没做的分析（按交互方式的性能、物体位置扰动敏感性、计算效率与延迟、定性可视化）：直接用新 full 做。
    注意 OT 参数量从 1.36M 变为 2.40M（两个 FK 头各 0.99M，门控 0.05M），延迟要重测。

### C. 需要重新训练
11. "IMUHOI VC + Our OT"：IMUHOI 的 VC + 新 OT，5 个数据集（5 个训练）。同时用于主表交叉行、`tab:vc_ablation`、
    A3 附录、A1 对照曲线。
12. HP plug-in："X* + Our VC & OT"，4 种 HP × 5 个数据集 = 20 个 OT 联合阶段训练（VC 阶段检查点可复用）+ 评测。
13. （如保留）新 full 的 GT 接触对照：5 个训练。
14. （如要进附录）其余 VC 消融变体（HP 先验整包、直接接触、各身体部位）配新 OT：约 25 个训练。论文目前只用 IMUHOI VC 对比，可不做。

### D. 不用重跑
DIP / TIP / TransPose / GlobalPose 自带物体头、原版三分支与四分支 IMUHOI（含跨数据集）、"Our VC + IMUHOI OT"、
HP 与 VC 阶段本身、交互方式标签统计。

## 三、算力估计

- 只评测的部分（B）：约 10–13 GPU 小时，本机即可。
- 训练（C.11–C.12）：25 个训练。本机每个约 2–2.5 小时；服务器 3090 每个约 5–7 小时（与他人共享）。服务器 11-13 重启过，
  容器 `mmzhou_imuhoi` 当前是停止状态，用之前需要 `docker start`。
- C.13、C.14 视论文是否保留再定。

## 四、需要定的口径

1. 主表里"IMUHOI++"报哪个数：(a) 本机 seed 42 的 final（与基线一样是单次结果，与发表版同机同种子）；(b) 3 个种子平均
   （与消融表一致）。无论哪种，都要在文中说明我们用 final 检查点。
2. GT 接触对照是否保留（C.13）。
3. 其余 VC 消融变体是否进附录（C.14）。
