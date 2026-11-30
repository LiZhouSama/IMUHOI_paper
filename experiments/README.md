# Experiments

论文补充实验的整理目录。每个子文件夹包含：
- 一份 `README.md`：问题、设置、主要发现、局限，以及重新生成的命令；
- 生成出来的汇总表格和图的副本。

原始导出和 checkpoint 仍放在 `outputs/IMUHOI++/RNN_cano/` 下，具体路径见各子文件夹的 README。

**2026-11-18：在线 HP 初值 bug 已在代码中修复**（`model/rnn/human_pose.py`），论文中依赖在线 HP 推理的表和图都已按原命令重评，并写回 `docs/latex.tex`。详见 [`12_hp_online_vinit_bug`](12_hp_online_vinit_bug/README.md) 第 6 节。
- 论文版文件已换成修复后的结果：03 的 `fig:vc_response`、05 的 `fig:contact_sensitivity`、06 的 `tab:vc_ablation`、07 的 `tab:cross_dataset`、08 的 `tab:drift` / `fig:drift`、09 的 `tab:ablation_heads`、10 的 `fig:perturbation`。
- 其余结果（01、02、04、11，以及各文件夹中旧 full 的分析）是修复前的，没有重跑，各 README 顶部有说明。

**2026-11-21：PAHOI 物体对齐修复**（[`14_pahoi_object_alignment_fix`](14_pahoi_object_alignment_fix/README.md)）。PAHOI 预处理把逐帧的 SMPL 骨盆与 BVH 髋部之差加到了物体上；语料已重建，所有 PAHOI 物体相关模型（含基线和 plug-in）已重训，论文六张表的 PAHOI 列和引言百分比已更新（68.1 / 75.1% → 69.0 / 76.1%）。修复前的 PAHOI 语料、模型和结果已移到仓库外的归档目录。
- 已换成修复后结果的论文版文件：03（PAHOI 重测，不进图）、05 的 `fig:contact_sensitivity`、06 的 `tab:vc_ablation`、07 的 `tab:cross_dataset`、08（PAHOI 重测，不进图）、09 的 `tab:ablation_heads`、10 的 `fig:perturbation`、13 的 PAHOI 分层。
- 其余分析里的 PAHOI 数字（01、05/06/07/09 的旧 full 部分、11、12）来自修复前的语料，各 README 已注明作废。

**2026-11-29：定性对比图重建并写入论文**（[`11_qualitative_selection`](11_qualitative_selection/REBUILD_20261129.md)）。用修复后的代码和 PAHOI 语料重新导出、校验、渲染，论文图 `fig:qualitative` 用 `11_qualitative_selection/qualitative_overlay.pdf`。同日写入 `docs/latex.tex` 第五章正文；独立核查后改正了 15、08、18 三份 `paper_section.tex` 草稿里的几处数字（各文件顶部有更正说明）。

| 文件夹 | 问题 | 日期 |
|---|---|---|
| [`01_all5_imuhoipp_vs_imuhoi3b`](01_all5_imuhoipp_vs_imuhoi3b/README.md) | 统一协议下，IMUHOI++ 与原版三分支 IMUHOI 在五个数据集上的对比 | 2026-10-12 |
| [`02_vc_interaction_mode_probe`](02_vc_interaction_mode_probe/README.md) | VC 内部是否编码交互方式（搬起 vs 推/拖）；补充：姿态先验能否提前判断接触开始、是否有“正在/即将交互”的姿态原型 | 2026-10-27/28 |
| [`03_vc_contact_event_timing`](03_vc_contact_event_timing/README.md) | 姿态先验是否让接触起止时刻更准（事件对齐的接触响应曲线、事件级 F1、时刻误差，含 7/3 与 0/0 协议敏感性） | 2026-10-28 |
| [`04_vc_body_part_knockout_attribution`](04_vc_body_part_knockout_attribution/README.md) | VC 是否真的在用姿态先验、用哪个身体部位和哪段时间（身体部位剔除 + 积分梯度） | 2026-10-28 |
| [`05_contact_error_sensitivity`](05_contact_error_sensitivity/README.md) | IMUHOI++ 对接触误差的敏感性：时刻偏差（整段平移、只移起始 / 结束、段缩短 / 延长）、GT 翻转和预测翻转（1–20%）对物体/HOI 误差的影响，真实 VC 离完美接触还有多远；五个数据集，主文精简表 + 附录完整表 + 翻转剂量-反应图；附录对照 IMUHOI VC + our OT 和原版三分支（回答 CVPR 审稿人 7TmV）；论文图已换成新 full + 修复后的重评 | 2026-10-28，11-05，11-06（五个数据集），11-18 |
| [`06_vc_module_ablation`](06_vc_module_ablation/README.md) | VC 模块消融，每行重训重测：HP 先验（整包）、条件接触概率、身体部位，另有参照行 IMUHOI VC + our OT（只换 VC）；五个数据集；补充指标面板（联合状态准确率、分段 F1、全部过渡的事件 F1 等） | 2026-10-30 至 11-05 |
| [`07_cross_dataset_generalization`](07_cross_dataset_generalization/README.md) | 跨数据集泛化：只在 OMOMO 上训练的 IMUHOI++ 直接在 IMHD/BEHAVE/HODome/PAHOI 测试集上评测，表中第一行为 OMOMO 自身结果（取自论文）；模块互换（HP / VC / OT 分别换成 OMOMO 或目标数据集训练）拆分差距来源；与同样只在 OMOMO 上训练的三分支 IMUHOI 对比 | 2026-11-09，11-10（模块互换），11-18（对比 IMUHOI） |
| [`08_error_drift_curves`](08_error_drift_curves/README.md) | 物体 / HOI 误差随时间的漂移（新 full）：长序列主图、模块互换图（只换 VC / 只换 OT）、根节点诊断图；逐序列漂移斜率（cm/100 帧）与 10/30/45 s 固定时刻误差。旧 full 与旧 OT 消融的结果归档在子目录 | 2026-11-10，11-16 换新 full |
| [`09_ot_combination_search`](09_ot_combination_search/README.md) | OT 创新点组合：诊断 learned_gate 为何赢旧 full（独立 FK 头 + 融合后 HOI 损失改善接触帧候选，丢掉静止处理而输在静止帧），组合出新 full（四路学习门控 + 静止处理 + biclose + 独立 FK 头 + 融合后 HOI 损失），并给出两组消融（w/o 自适应专家融合 = 已发表 OT；w/o 物体状态建模），每个数据集 3 个重复单元、final 检查点 | 2026-11-10 至 11-13 |
| [`10_state_recovery_b3`](10_state_recovery_b3/README.md) | 状态扰动后的恢复曲线（B3）：在随机帧给已发布物体状态注入 10/20/40 cm 位移，按接触分层看偏移残留 r(k)；新 full、IMU-HOI、w/o 状态建模三行配对比较，加只改融合位置的滤波器对照；接触中 FK 锚点约 0.15 s 恢复，状态反馈不拖慢恢复，滑窗回读回声 IMUHOI++ 最小；11-18 修复后重跑，结论不变 | 2026-11-16/17，11-18 |
| [`12_hp_online_vinit_bug`](12_hp_online_vinit_bug/README.md) | 在线 HP 初值索引 bug（上肢 SubPoser 拿到躯干骨盆/头部速度而非双腕速度）的确认与影响：只改在线 v_init，五个数据集重测，OMOMO 物体 −1.12 / HOI −0.73 cm、PAHOI −0.37 / −0.16，人体与物体抖动全部下降；训练不受影响，修复只需重跑评测。另：OMOMO/BEHAVE 的 VC 训练时 HP 平滑为关，OMOMO 开平滑重训后物体 −0.05 / HOI −0.04 cm，处在训练噪声内，不改 ；11-18 修复代码并重评论文全部相关表图（217 个任务，修复前代码逐位复现原值），引言百分比 67.7 / 74.8% → 68.1 / 75.1% | 2026-11-17，11-18 |
| [`13_interaction_mode_strata`](13_interaction_mode_strata/README.md) | B4 第一步：从 GT 给五个测试集逐帧划分帧类型（静止前/后、无手移动、左/右/双手）和运动方式（搬起/携带、推/拖、斜拖、挥动、坐着带动、脚、身体背负等），列出可单独报告的分层；发现"无手移动"在各数据集含义不同（OMOMO 主要是脚推，修复前的 PAHOI 70% 是预处理 bug 造成的 GT 伪影，见 14），静止需按是否已被搬动拆开；划分文件与修复后的逐帧误差逐帧对齐、复现主表数字。第二步（11-20，11-22 定稿）：主表四个 pipeline 在五个数据集上的分层 Obj / HOI，逐帧平均，括号里是相对该方法全部帧逐帧平均的升降；表中只列有手接触的分层（静止、无手移动留在 CSV），另有配对对比（分层之间、方法之间、只换 OT / 只换 VC）；PAHOI 用 11-21 修复后的语料和模型。IMUHOI++ 单手比双手难（BEHAVE / HODOME HOI +4.0 / +4.5 cm，单手帧 97% 以上是持续单手段），PAHOI 相反；搬起与竖直推/拖无差别，斜拖更难（OMOMO Obj +2.6 cm，HODOME HOI +11.4 cm）；PAHOI 竖直推/拖最难，集中在受试者 2 推饮水机的 3 条序列；相对 IMUHOI 在每个有手接触的分层上都显著更好（Obj 降幅 18–88%，HOI 37–93%，只有 PAHOI 推/拖不显著），BEHAVE 推/拖类多 13–15 个百分点；只换 OT 就能在每个分层上复现这一优势（差别不超过 6.5 个百分点） | 2026-11-19，11-20，11-21（PAHOI 补齐），11-22（改回逐帧平均），11-26（论文图 `interaction_modes`：2 × 4 mesh 条带 + 分层柱状图，已写进 latex.tex，不放表） |
| [`14_pahoi_object_alignment_fix`](14_pahoi_object_alignment_fix/README.md) | PAHOI 物体对齐 bug 的修复：一行预处理修复、语料重建、全部 PAHOI 物体相关模型重训（服务器 + 本机），论文 PAHOI 单元格与图更新；三分支 OT 在修复后的 PAHOI 上门控塌缩（seed 42 / 43 / 44 对照，论文保留协议 seed 42）；两张图的 PAHOI 重测（都不进图）；替换进主目录、旧内容移出仓库，PAHOI 论文评测在主目录原位重跑并逐值核对 | 2026-11-20，11-21 |
| [`15_pose_encoding_map`](15_pose_encoding_map/README.md) | 交互姿态编码的可视化（论文 5.3.2，曲线之外的散点图）：VC 的姿态编码 b_t 只读重建的人体运动，五个数据集上按“哪只手在操纵物体”分块，跨被试最近邻准确率 0.58–0.86，输入 0.45–0.65，未训练编码器 0.42–0.61（5 个初始化），差值全部显著；OMOMO 上还按接触阶段分开（0.64 vs 0.48），其余数据集的阶段增益只有 0.03–0.05（五数据集阶段图 `pose_encoding_phase_all` 仅作记录，论文用 OMOMO 单行）；运动方式（搬 / 推 / 拖）没有增益，不能写成“识别动作类别”。主图含五数据集地图、柱状图和 OMOMO 姿态原型渲染。11-23 修正阶段标注（录制截断处的 release 帧不再计入） | 2026-11-23 |
| [`16_contact_segment_raster`](16_contact_segment_raster/README.md) | **已弃用（2026-11-23，用户判断不好看，不进论文）。** 接触段栅格图：每个 GT 接触段一行，画发布的接触概率，理想预测是中间涂满、两侧留白；IMUHOI++ 对比只换 VC 的 pipeline，段内概率在四个数据集上显著更高、掉线次数在 OMOMO / IMHD / BEHAVE 上少 57–77%，PAHOI 持平 | 2026-11-22 |
| [`17_topdown_trajectories`](17_topdown_trajectories/README.md) | 俯视轨迹图（论文 5.2.3 的定性对比图，已加入 `docs/latex.tex`）：五个数据集各一条测试序列，六个方法的物体轨迹与 GT 叠画，同一行同一比例，漂出窗口的轨迹截断。序列是按“好看、对比明显”挑的（打分排序后看图选），记录了每条序列上各方法误差的分位；OMOMO 一行放大了差距，IMHD 一行缩小了差距，PAHOI 选了与主表一致的一条。30 个导出全部与论文逐序列误差核对一致。另有备选序列图和人体根节点版本 | 2026-11-23 |
| [`18_backbone_context_length`](18_backbone_context_length/README.md) | **框架已定，尚未训练。** Backbone × 上下文长度：LSTM 对 Mamba-2，窗口 60 / 120 / 240 / 480，BEHAVE（主）、HODome、OMOMO；检验“同一配置下 Mamba 短序列劣势、长序列优势”；官方 Mamba-2 扫描核已在当前环境验证可用 | 2026-11-23 |
| [`19_online_latency`](19_online_latency/README.md) | 在线推理的单流耗时与延迟（论文 5.5.3）：IMUHOI++ 逐帧单窗口 49.7 ms / 帧（20 fps），连续 2 / 3 / 8 帧的窗口合批后 33.2 / 27.8 / 19.7 ms（30 / 36 / 51 fps，多 1 / 2 / 7 帧延迟）；IMUHOI 逐帧 33.4 ms；参数量 10.8 M 对 8.6 M；RTX 4080 SUPER，BEHAVE 3 条序列 | 2026-11-29 |

共同约定：
- 统一在线协议：窗口 60 / 前瞻 10，HP 平滑半宽 7，物体速度用 3 帧差分初始化（简称 7/3）。03 另外报告了 0/0 协议下的结果，因为 7/3 会影响 IMUHOI 的接触估计。
- 训练 seed 42，IMU 噪声 seed 42，只用测试集。
- 单个 seed、best checkpoint 按测试窗口损失选择，这是所有实验共同的局限。
