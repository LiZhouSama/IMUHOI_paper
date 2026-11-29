# 新 full 论文重评批次

> 2026-11-18：本文记录的论文数值（11-14）已被在线 HP 初值 bug 修复后的重评取代，见 `experiments/12_hp_online_vinit_bug/README.md` 第 6 节；本文件保留为 11-14 批次的记录。

日期：2026-11-13。范围以 `docs/latex.tex` 的实际表格和图片为准；不扩展到只写着 doing 的实验大纲。
本批次由本会话直接执行和监控，不使用 ask-gpt MCP。

**状态（2026-11-14 13:23，已完成）**：25 个训练（5 个 imuhoivc + 20 个插件；其中 18 个在服务器，7 个在本机）和 151 个推理全部完成并通过验证。6 张表已回填到 `docs/latex.tex`，回填前的原稿备份在 `results/paper/latex.before_20261114T132306.tex`，改动见 `results/paper/latex_update.diff`。
贡献点里的百分比改为 67.7% / 74.8%（原 66.0% / 73.0%，同一算法）。两张新图需要手动替换 Overleaf 中的 `Figures/`：`results/response/vc_response_curves.pdf`、`results/sensitivity/contact_sensitivity_obj.pdf`。
**待用户决定**：(1) OMOMO 上 IMUHOI VC + 新 OT 的 HOI 更低（8.98 对 9.31），影响 VC 表的叙述；(2) 消融表 IMHD 一列在 seed 42 下新 full 不如两个消融，目前加了抖动列。

## 固定口径

- 新 full：`v2c_lg_static_biclose`，采用本机已训练的 **seed 42 / 联合阶段 final VC+OT**。
- HP 仍使用来源记录指向的冻结阶段检查点，不机械替换成 HP final。
- 训练 seed 42；评测和 IMU 噪声 seed 42；在线 60/10，HP smoothing 7、速度初始化 diff-3、batch 48。
- 原版 IMU-HOI 和外部基线保持其原有、明确记录的 checkpoint 规则，不把它们的 best 冒充 final。
- 对两个 OT 消融使用方案 A，论文单次结果取本机 seed 42；历史三重复单元统计另存、不混入此次 seed-42 表。

## 采用的任务

| 论文内容 | 处理 |
|---|---|
| `tab:sota_object_metrics` | 复用现成新 full；重训 5 个 IMUHOI VC + 新 OT；其他行不动 |
| `tab:sota_human_metrics` | 从新 full 的完整 final 评测中取人体指标，不单独训练 |
| `tab:plug_backbone` | 服务器重训 4 种外部 HP × 5 数据集的 OT + 联合阶段，共 20 个任务；原 HP 缓存、VC-stage 权重复用 |
| `tab:vc_ablation` | 只重算 full 与 imuhoivc 两列；含联合状态准确率、分段 F1、全部过渡事件 F1 |
| `fig:vc_response` | OMOMO / BEHAVE / HODome，新 full 与新 imuhoivc 重新导出概率；不变的 IMUHOI 曲线保留真实来源 |
| `fig:contact_sensitivity` | 5 数据集 × 27 个新扰动评测 = 135；28 个逻辑条件中的 p00 为正常推理。另做 5 个跨机器正常推理复现检查 |
| `tab:cross_dataset` | OMOMO 新 full → 4 个目标数据集，不运行模块互换；OMOMO 行复用现成结果 |
| `tab:ablation_heads` | 方案 A，复用现有 seed-42 full / w/o expert fusion / w/o state modelling |

不做：GT-contact **训练对照**（实际表格中没有）、VC 变体附录、A2 剔除/IG、交互方式探针、漂移曲线、模块互换、
238 项旧敏感性队列的整体重放、仅在大纲中标 doing 的实验。敏感性图所需的 GT 接触**推理替换**仍保留。

## 推理复用与任务数

- BEHAVE / HODome / IMHD 新 full 的已有 final NPZ 已在 CPU 拆成逐序列概率：110 个序列全部通过长度、概率范围和 F1 验证。
  三个数据集、三个 F1 的差异均在浮点舍入量级（不超过 2.3e-16）。
- 还需 2 个 full 概率导出 + 5 个新 imuhoivc 概率导出（等对应训练完成）。
- 跨数据集 4 个；敏感性 135 个。
- 合计原本最少 146 个新推理。本次为安全利用服务器，又加 5 个本机检查点的跨卡复现检查，共 **151 个推理任务**。
  其中 144 个在服务器任务池，7 个本机概率导出。
- 复现检查固定容差：物体/HOI 均值差不超过 0.01 cm；三路接触 F1 差不超过 1e-4。失败则不放行该数据集的敏感性评测。

## 执行布局

批次根目录：`outputs/IMUHOI++/RNN_cano/paper_newfull_20261113/`。

- `inputs/full_sources.json`：原始 full 的准确配置、检查点、协议和校验和。
- `assets/full/<ds>/`：为服务器推理复制的本机 seed-42 模型；不是服务器独立重训出来的 seed 42。
- `train/imuhoivc_<ds>_s42/`：本机 5 个训练。
- `train/plugin_<ds>_<method>_s42/`：服务器 20 个训练。
- `vc/<ds>/<full|imuhoivc>/`：接触概率与对应评测。
- `sensitivity/runs/`：正常推理及 135 个扰动条件，保留每项日志用于核对实际翻转比例。
- `cross/`：OMOMO → 4 个目标数据集。
- `preflight/`：每个训练相对原始配方的配置与日程核对，25 个全部通过。
- `queue/`：任务、状态、独占锁、完整日志；`.done` 仅在验证通过后产生。

模型、训练与评估代码在服务器使用本批次独立运行时副本；不覆写旧实验。每次失败都保留所有检查点。
OOM/CUBLAS/暂时性进程终止可等待资源后续跑，最多 3 次；配置、序列数、复现或其他确定性错误停止该任务并报告。

### 当前分配

- 本机 1 条 GPU lane：5 个 imuhoivc 训练与对应的 7 个概率导出交错排队（总数不变），尽早检验分析输入。WSL 不并行运行 GPU 训练。
- 服务器 Docker `mmzhou_imuhoi`，环境 `/workspace/envs/IMUHOI`：两张 3090 初始每张 2 条训练 lane；A100-1 初始一条，19:40 后增至两条，以缓解外部任务挤占 3090 后的排队。
- A100-0 一条推理 lane：先完成正常推理复现检查。训练 lane 完成训练池后自动协助推理，所有服务器 lane 共用任务锁，避免重复执行。
- 原 20 份外部 HP 缓存与 VC-stage 权重均保留，不重新采样 TIP 的随机推理。

### 状态与恢复

```bash
python scripts/paper_newfull/status.py
python scripts/paper_newfull/status.py --wait
```

状态来自本机和 Docker 内的队列日志与心跳；SSH/容器不可达、心跳中断超过 10 分钟、任务失败/重试都会触发通知。
监控游标保存在 `control/reported_events.json`，避免两次监听之间漏掉完成事件。
任务尚在运行；目前只是配置预检及 CPU 导出已验证，不能把未完成任务当成已有结果。

## 已处理的执行问题

- 2026-11-13：队列把 `eval_imhd_verification.json` 的 `eval_` 前缀误认成指标文件，导致 OMOMO→IMHD 在推理退出码 0、验证通过后被误标 failed。已按文件类型区分指标与验证报告，新增 11 项 CPU 回归测试全部通过。有效结果未重跑、未改动；更正前状态留在 `queue/server/reconciled/`。运行中的评测完成后平滑切换新版 worker，训练不受影响。

- 2026-11-13 21:10（服务器时间）：`plugin_omomo_dip18_s42` 在 3090 上完成 300 轮 OT 阶段后，联合阶段第 0 轮因外部任务占满显存而 OOM（仅剩 490 MiB）。队列按预设规则自动重试：OT 阶段的 `final.pt` 保留不重训，联合阶段从该 OT final 重新开始（没有丢失联合进度）。差别仅在于联合阶段在新进程中以 seed 42 重新播种，随机数流与一次跑完不同；配方、数据和轮数不变。
- 外部任务挤占两张 3090 后，r3b 等待显存约 45 分钟，已退役，其任务由 A100-1 新开的训练线 a1c 接手。另在 A100-0 加训练线 a0t1。
- 2026-11-14 00:53（服务器时间）：`plugin_hodome_transpose_s42` 情况相同——OT 阶段早停于 644 轮并存好 final，联合阶段开始时在 3090 上 OOM（外部任务占满）。重试改在 A100-1 的新训练线 a1d 上，从 OT final 续跑。此后 3090 不再接新任务：r2a 立即退役，r2b、r3a 跑完当前任务后退役；另加 A100-0 训练线 a0t2（因外部显存增长，暂在等 12 GB 空闲）。
- 2026-11-14 03:05（服务器时间）：两张 A100 被外部大任务占满并热降频（84°C，SM 1005–1305/1410 MHz）。我们在 A100 上的训练降到 15–34 s/it，而 3090 上为 2.8 s/it。3090 #2 此时已空闲，因此重新分配：GPU2 新开 2 条训练线和 2 条评测线，r3a 恢复接任务；A100 上的 a1c、a1d、a0t2、a1e1、a1e2 在当前任务结束后退役。不中断任何运行中的任务。BEHAVE GlobalPose 插件：23.76 / 16.73（原稿 25.31 / 16.19）。
- 2026-11-14 06:17（服务器时间）：A100 上 4 个训练（OMOMO/PAHOI/IMHD TransPose、HODome GlobalPose）每步 14–19 s。PAHOI/IMHD 的轮数上限为 3450/6900 轮，每轮 34–35 s，最坏要 30 小时以上。因此用 SIGTERM 中断，状态为 interrupted，`last.pt` 均完好；由 3090 训练线从各自 run 目录续跑，g2c 已接手 OMOMO TransPose。续跑与 OOM 重试一样，在新进程中重新以 seed 42 播种。尚未开始的 OMOMO/HODome TIP 两项移到本机（`queue/plugin_local_jobs.json`，lane local1）；输入 7338 个文件与服务器 SHA-256 一致，配方预检通过。这两项结果在本机 `train/plugin_{omomo,hodome}_tip_s42`，不在服务器镜像中。
- 敏感性评测为单核 CPU 瓶颈（每个进程约 100% 单核）：原先单线约需 60 小时，现增至 5 条评测线（A100-0 三条、A100-1 两条），所有调整记录在 `control/scheduling_changes.jsonl`。

## 已完成的结果整理

- 五个数据集的跨卡正常推理复现全部通过预设容差。
- `tab:cross_dataset`：4 个目标数据集已完成，检查点 SHA-256 均对应同一套本机 OMOMO seed-42 新 full；OMOMO 自身行复用原 final 评测。汇总与 LaTeX 片段在批次目录 `results/cross/{summary.md,metrics.json,paper_table.tex}`，由 `python -I scripts/paper_newfull/summarize_cross.py` 生成。
- 首个重训交叉行 BEHAVE（本机 seed 42 / final）：IMUHOI VC + 新 OT 为物体 24.10、HOI 18.81 cm；新 full 为 21.60 / 16.63 cm。序列集合、冻结 HP 和评测协议已核对一致。

- 插件表全部 20 行完成（物体 / HOI，括号内为原稿）：
  DIP OMOMO 11.35/9.97 (12.10/10.90)、IMHD 24.42/16.05 (24.13/16.04)、BEHAVE 16.20/15.64 (16.79/15.99)、HODome 25.02/20.42 (23.87/19.34)、PAHOI 9.94/8.23 (10.00/8.97)；
  TIP 14.74/10.07 (15.20/10.89)、57.15/15.80 (57.87/16.80)、28.49/17.00 (29.64/16.86)、28.73/16.58 (31.15/18.85)、10.67/7.78 (10.90/8.56)；
  TransPose 16.13/9.65 (16.29/10.70)、37.78/15.78 (36.86/16.40)、25.82/16.76 (26.05/16.30)、32.49/16.98 (34.16/18.45)、13.00/7.81 (13.03/7.98)；
  GlobalPose 11.38/8.42 (12.41/9.90)、48.22/15.47 (48.60/16.20)、23.76/16.73 (25.31/16.19)、25.37/16.69 (26.74/18.27)、9.19/6.92 (9.76/7.83)。
  每对 X* / X*+插件的优劣关系只有一处翻转：TransPose IMHD 的 MPJPE 插件为 4.49，自身为 4.47。
- 插件重训（seed 42 / final，括号内为原稿行 = 旧 OT best）：DIP + 插件 BEHAVE 16.20 / 15.64（16.79 / 15.99），PAHOI 9.94 / 8.23（10.00 / 8.97），HODome 25.02 / 20.42（23.87 / 19.34，**变差约 1.1 cm**）。新 best 检查点 HODome 为 26.49 / 20.41，也不更好。相对 DIP* 自身（162.36 / 171.92）的结论不变。

- **与论文叙述不符（待用户决定）**：OMOMO 上 IMUHOI VC + 新 OT（seed 42 / final）为物体 12.63、HOI **8.98** cm；新 full 为 12.58 / **9.31**。物体误差持平，HOI 反而是 IMUHOI VC 行好 0.32 cm，配对 bootstrap 区间不含 0。新 full 三个重复单元的 HOI 为 9.27 ± 0.04，所以不是新 full 的 seed 波动。IMUHOI VC 行只有一个 seed，其自身波动未知。接触指标仍全面是我们好：左/右手 F1 95.5/95.8 对 90.9/91.6，事件 F1 81.5 对 53.6，抖动切换 5.5 对 19.6 次/手·分钟。GT 接触替换（s0）下新 full 的 HOI 为 8.97，说明 OMOMO 的 HOI 基本不受接触限制，差别更可能来自用 IMUHOI VC 训练出的另一个 OT。原稿同列为 13.98/10.66 对 13.34/10.48。BEHAVE 上我们仍明显更好（21.60/16.63 对 24.10/18.81）。
- `tab:vc_ablation` 五数据集完成：`results/contact_panel/paper_table_panel.{tex,md}`，配对 bootstrap 见 `pairs.md`。我们在 F1、联合状态准确率、Seg-F1@50、事件 F1 上 5/5 数据集领先（仅 PAHOI 右手 F1 92.8 对 92.9）。物体误差 5/5 更低；HOI 在 OMOMO（9.31 对 8.98）和 PAHOI（7.08 对 6.95）落后，在 IMHD 领先（16.53 对 20.65）。IMHD IMUHOI VC 行：35.13 / 20.65，新 full 32.11 / 16.53。本机队列 12 项全部完成。
- `fig:vc_response` 新图已生成：`results/response/vc_response_curves.{pdf,png}`（三数据集，新 full 与新 imuhoivc 均为 seed 42 / final；IMUHOI 曲线为原 best 不变）。HODome 上四类事件全部更陡：手接触开始 1.31×、释放 1.85×、物体开始 1.42×、物体停止 2.38×（相对 IMUHOI VC 行，区间均不含 1）。
- HODome IMUHOI VC + 新 OT：25.34 / 16.97，新 full 24.79 / 16.67。
- 响应曲线 OMOMO/BEHAVE 已算：释放（offset）斜率我们比 IMUHOI VC 行陡 1.21×/1.63×，物体停止 1.28×/1.16×（BEHAVE 区间含 1），开始阶段持平。与原结论一致。

- `tab:ablation_heads`（方案 A，本机 seed 42 / final）：OMOMO、BEHAVE、HODome、PAHOI 上新 full 的物体/HOI 均优于两个消融。**IMHD 上 seed 42 的新 full（32.11 / 16.53）不如两个消融**：w/o 融合 31.78 / 16.43，w/o 状态 30.96 / 15.79。按 3 个重复单元的均值，只落后于 w/o 状态。w/o 状态在 IMHD 上的物体抖动约为 2.2 倍（27.02 对 12.24）。表中 IMUHOI 行取自 `tab:sota_object_metrics`，与主表一致，不用 OT 消融报告里另一次运行的 18.16 / 15.17。
- `fig:contact_sensitivity` 新图：`results/sensitivity/contact_sensitivity_obj.{pdf,png}`（HOI 版本为补充材料）。135/135 个条件均已验证。真实 VC 与精确 GT 接触的物体误差差距：OMOMO +0.39、BEHAVE +1.42、IMHD +2.54、HODome +0.81、PAHOI +0.07 cm。最大的单项增量：OMOMO 释放提前 30 帧 +8.99、起始推迟 30 帧 +7.97；PAHOI 释放提前 30 帧 +7.61、GT 翻转 20% +7.89。预测翻转与 GT 翻转的代价接近。
- 论文表格草稿：`python scripts/paper_newfull/make_paper_tables.py [--allow-missing]` → `results/paper/<label>.tex`。不变的基线行从原稿解析后原样保留，只换我们的行，按原稿规则重新标粗；来源清单见 `sources.json`。原稿暂未改动。

## 结果整理

- 接触面板与响应曲线：`python scripts/paper_newfull/analyze_contacts.py`（CPU；只读本批次 `vc/<ds>/<full|imuhoivc>`，IMUHOI 曲线读原 `vc_ablation_imuhoi3b_20261104` 不变）。
- 敏感性：`python scripts/paper_newfull/analyze_sensitivity.py [--plot]`（读服务器镜像 `server_results/sensitivity/runs`，输出 `results/sensitivity`，不写 experiments/05）。
- 跨数据集：`python -I scripts/paper_newfull/summarize_cross.py`。
- 服务器结果拉取：`python -I scripts/paper_newfull/fetch_verified.py --kind all`（只取已验证产物及其日志，带 SHA-256 索引）。

等待对应输入完成后，复用既有分析程序重算两列接触面板、三数据集响应图、敏感性图与跨数据集表。
最终更新 LaTeX 时保留基线来源；所有修改都以原稿备份及本批次来源清单核对，不把多重复单元平均数混作 seed-42 单次结果。

## 补测：接触窗口 HOI（HOI@15，2026-11-14）

定义：仍是手掌相对误差，但统计帧从 GT 手接触帧扩展为“每段接触的起始前 15 帧至释放后 15 帧”（0.5 秒），覆盖接近和释放阶段；按序列等权平均。K = 0 即原 HOI Err。trans@15 只统计新增的过渡帧。实现见 `utils/hoi_metrics.py`（`dilate_mask`、`hoi_window_errors`），单元测试 `test/test_hoi_window_metric.py`。

主表 8 行 × 5 个数据集共 40 项，均用出表时的原命令重跑（`scripts/paper_newfull/hoi_window.py`）：流水线行加 `--frame_errors_npz` 后离线计算，四个基线在 `Comparisons/common/metrics.py` 中新增 `hoi_err_{win,trans}{15,30}_cm`。40 项的 Obj Err 与 HOI 均复现原表，差值 0.000。汇总见 `hoiwin/summary.md`。可直接替换的表格为 `results/paper/tab_sota_object_metrics_hoi15.tex`（每个数据集加一列 HOI@15）和 `tab_vc_ablation_hoi15.tex`（加一行），由 `make_hoiwin_tables.py` 生成，原稿未改动。

结论：各行排序与 HOI@0 相同。在对比方法中，新 full 在五个数据集上仍最低；OMOMO 与 PAHOI 上 IMUHOI VC + 新 OT 的交叉行仍更低。VC 两行的配对 bootstrap（Δ = 我们 − IMUHOI VC）：HOI@15 在 OMOMO 为 +0.27 [+0.03, +0.54]，在 BEHAVE 为 −2.11、IMHD 为 −4.06（均显著），HODome、PAHOI 不显著。只看过渡帧时，BEHAVE −1.89 显著，其余不显著。OMOMO 两行的过渡误差持平（+0.12），所以 OMOMO 上 HOI 落后并不是“过渡帧不计入”造成的。

## 消融表加入 Bi-HOI（2026-11-16）

用户决定不采用 HOI@15。`tab:ablation_heads` 每个数据集增加 Bi-HOI 列（双手同时处于 GT 接触的帧上的 HOI Err，即评测结果里的 `hoi_err_bimanual`），列顺序为 Obj Err、HOI Err、Bi-HOI、Jitter。三行方案 A 取本机 seed 42 / final。IMUHOI 行的 Bi-HOI 取自主表那次运行的重放评测（`hoiwin/imuhoi`，Obj/HOI 已逐值复现）。回填前的原稿备份为 `results/paper/latex.before_bihoi_20261116T203910.tex`。新 full 的 Bi-HOI 在 OMOMO、IMHD、HODome 上最低；BEHAVE 上 w/o 自适应专家融合低 0.17 cm，PAHOI 上 w/o 物体状态建模低 0.11 cm。
