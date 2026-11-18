# Experiments

论文补充实验的整理目录。每个子文件夹包含：
- 一份 `README.md`：问题、设置、主要发现、局限，以及重新生成的命令；
- 生成出来的汇总表格和图的副本。

原始导出和 checkpoint 仍放在 `outputs/IMUHOI++/RNN_cano/` 下，具体路径见各子文件夹的 README。

| 文件夹 | 问题 | 日期 |
|---|---|---|
| [`01_all5_imuhoipp_vs_imuhoi3b`](01_all5_imuhoipp_vs_imuhoi3b/README.md) | 统一协议下，IMUHOI++ 与原版三分支 IMUHOI 在五个数据集上的对比 | 2026-10-12 |
| [`02_vc_interaction_mode_probe`](02_vc_interaction_mode_probe/README.md) | VC 内部是否编码交互方式（搬起 vs 推/拖）；补充：姿态先验能否提前判断接触开始、是否有“正在/即将交互”的姿态原型 | 2026-10-27/28 |
| [`03_vc_contact_event_timing`](03_vc_contact_event_timing/README.md) | 姿态先验是否让接触起止时刻更准（事件对齐的接触响应曲线、事件级 F1、时刻误差，含 7/3 与 0/0 协议敏感性） | 2026-10-28 |
| [`04_vc_body_part_knockout_attribution`](04_vc_body_part_knockout_attribution/README.md) | VC 是否真的在用姿态先验、用哪个身体部位和哪段时间（身体部位剔除 + 积分梯度） | 2026-10-28 |
| [`05_contact_error_sensitivity`](05_contact_error_sensitivity/README.md) | IMUHOI++ 对接触误差的敏感性：时刻偏差（整段平移、只移起始 / 结束、段缩短 / 延长）、GT 翻转和预测翻转（1–20%）对物体/HOI 误差的影响，真实 VC 离完美接触还有多远；五个数据集，主文精简表 + 附录完整表 + 翻转剂量-反应图；附录对照 IMUHOI VC + our OT 和原版三分支（回答 CVPR 审稿人 7TmV） | 2026-10-28，11-05，11-06（五个数据集） |
| [`06_vc_module_ablation`](06_vc_module_ablation/README.md) | VC 模块消融，每行重训重测：HP 先验（整包）、条件接触概率、身体部位，另有参照行 IMUHOI VC + our OT（只换 VC）；五个数据集；补充指标面板（联合状态准确率、分段 F1、全部过渡的事件 F1 等） | 2026-10-30 至 11-05 |
| [`07_cross_dataset_generalization`](07_cross_dataset_generalization/README.md) | 跨数据集泛化：只在 OMOMO 上训练的 IMUHOI++ 直接在 IMHD/BEHAVE/HODome/PAHOI 测试集上评测，表中第一行为 OMOMO 自身结果（取自论文）；模块互换（HP / VC / OT 分别换成 OMOMO 或目标数据集训练）拆分差距来源 | 2026-11-09，11-10（模块互换） |
| [`08_error_drift_curves`](08_error_drift_curves/README.md) | 物体 / HOI 误差随时间的漂移（新 full）：长序列主图、模块互换图（只换 VC / 只换 OT）、根节点诊断图；逐序列漂移斜率（cm/100 帧）与 10/30/45 s 固定时刻误差。旧 full 与旧 OT 消融的结果归档在子目录 | 2026-11-10，11-16 换新 full |
| [`09_ot_combination_search`](09_ot_combination_search/README.md) | OT 创新点组合：诊断 learned_gate 为何赢旧 full（独立 FK 头 + 融合后 HOI 损失改善接触帧候选，丢掉静止处理而输在静止帧），组合出新 full（四路学习门控 + 静止处理 + biclose + 独立 FK 头 + 融合后 HOI 损失），并给出两组消融（w/o 自适应专家融合 = 已发表 OT；w/o 物体状态建模），每个数据集 3 个重复单元、final 检查点 | 2026-11-10 至 11-13 |
| [`10_state_recovery_b3`](10_state_recovery_b3/README.md) | 状态扰动后的恢复曲线（B3）：在随机帧给已发布物体状态注入 10/20/40 cm 位移，按接触分层看偏移残留 r(k)；新 full、IMU-HOI、w/o 状态建模三行配对比较，加只改融合位置的滤波器对照；接触中 FK 锚点约 0.15 s 恢复，状态反馈不拖慢恢复，滑窗回读回声 IMUHOI++ 最小 | 2026-11-16/17 |
| [`12_hp_online_vinit_bug`](12_hp_online_vinit_bug/README.md) | 在线 HP 初值索引 bug（上肢 SubPoser 拿到躯干骨盆/头部速度而非双腕速度）的确认与影响：只改在线 v_init，五个数据集重测，OMOMO 物体 −1.12 / HOI −0.73 cm、PAHOI −0.37 / −0.16，人体与物体抖动全部下降；训练不受影响，修复只需重跑评测。另：OMOMO/BEHAVE 的 VC 训练时 HP 平滑为关，OMOMO 开平滑重训后物体 −0.05 / HOI −0.04 cm，处在训练噪声内，不改 | 2026-11-17 |

共同约定：
- 统一在线协议：窗口 60 / 前瞻 10，HP 平滑半宽 7，物体速度用 3 帧差分初始化（简称 7/3）。03 另外报告了 0/0 协议下的结果，因为 7/3 会影响 IMUHOI 的接触估计。
- 训练 seed 42，IMU 噪声 seed 42，只用测试集。
- 单个 seed、best checkpoint 按测试窗口损失选择，这是所有实验共同的局限。
