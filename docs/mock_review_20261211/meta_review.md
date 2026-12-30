# IMU-HOI++ 模拟审稿：AE 汇总意见（meta-review）

- 日期：2026-12-11
- 对象：`latex/` 下的最新稿（当天从源码重编的 16 页 PDF；摘要、关键词、Related Work、Conclusion、参考文献是占位，不计入问题）
- 审稿人只看论文和 CVPR 2026 前作，不看代码、不看项目记录
- 第 1-5、7 节只依据论文；**第 6 节是论文之外的项目记录对照，单独标出**

## 0. 结论

**预测结果：Major Revision，且是偏重的一档；有一条明确的 Reject & Resubmit 路径。**

| | R1 惯性动捕 / 状态估计 | R2 实验方法学 | R3 HOI capture / 期刊扩展 |
|---|---|---|---|
| 模型 | GPT astra，max effort | GPT astra，max effort | 全新 Claude 实例（无项目记忆） |
| Novelty | 3 | 3 | 3 |
| Technical soundness | 2 | 3 | 3 |
| Experimental evidence | 3 | 2 | 2 |
| Clarity | 3 | 3 | 3 |
| Significance | 4 | 4 | 3 |
| 第一轮结论 | Major Revision | Reject & Resubmit | Major Revision |
| 互评后结论 | Major Revision | Reject & Resubmit | Major Revision（附条件，见第 4 节） |
| Confidence | 4 | 4 | 4 |

三位审稿人和我（先于他们独立阅读）在以下三点上完全重合，它们决定这篇稿子的去向：

1. **与会议版 IMU-HOI 的比较不可信。** 同一方法在两篇论文里的数字对不上且没有解释；基线带着一个更差的人体模块；一个没有定义的四分支变体只出现在一张图里；对前作的定性描述（stateless、unconstrained gate、open-loop）与 CVPR 原文不符。headline 的 66.9% / 69.5% 正是对这一行算的。
2. **评估不独立，泛化没有被测试。** 4.1.4 的写法让三位审稿人都读成"在测试序列上选模型"；80/20 按序列划分，被试和物体没有隔离；"cross-dataset generalization""zero-shot"的措辞超出实验。
3. **消融只到打包级。** 被写进贡献列表的机制（姿态先验、因子分解、过渡监督、状态反馈、旋转描述子、物体感知 refinement）没有一个被单独去掉过；现有的两个打包消融在 BEHAVE 上合计只对应 73.89 cm 差距中的 9 cm 左右。

没有人质疑的部分：问题的价值、方法设计本身、正文数字与表格的一致性（三方各自复算，全部吻合）。R2 把结论定为 Reject & Resubmit 的理由只有一条：在看到"独立划分上的确认"和"会议协议下的衔接结果"之前，他不认为 headline 成立，书面承诺不够。

**第 6 节有一条必须先看：按项目记录，第 1 点里审稿人的怀疑在 OMOMO 上是成立的。**

## 1. 流程

1. 审稿包 `packet/`：重编 PDF、去注释 tex、逐页与逐图 PNG、CVPR 前作 PDF 与文本。`latex/main.pdf` 比 `sec/experiments.tex` 旧，没有动它，重编在副本上完成（3 遍 pdflatex，0 个未定义引用）。
2. 第一轮：三位审稿人互不可见，按 TPAMI 审稿表写英文意见（`reviews/`）。我在看到任何意见之前写了独立阅读记录（`AE_independent_reading.md`）。
3. 核实：三份意见里引用的每个数字、公式号、CVPR 原文，我逐条对照了 tex 与 CVPR 文本，没有发现误读。R3 给出的三篇外部文献我核对了 arXiv 页面，均存在。
4. 第二轮：审稿人互相阅读意见，回答五个问题（认同、反对、撤回、编辑提问、最终立场），见 `discussion/`。
5. 本文件：汇总、裁决分歧、给出修改清单。

模拟审稿的局限：三位都是语言模型，比真实审稿人更细、更全、更不留情面；R1 和 R2 同属一个模型家族。真实 TPAMI 审稿不会三位都查到这个深度，但只要有一位手边放着 CVPR 论文，第 0 节的第 1 点就会被发现。

## 2. 被认可的部分

- 把更难的协议（整段、单次初始化、固定延迟的因果在线推理）用在自己的前作上，并如实报告前作在该协议下失效（三位都列为优点）。
- 同时报告世界系的 Obj 和平移不变的 HOI，两者回答不同的问题；PAHOI 上 GlobalPose* 的 Obj 略胜而 HOI 明显落后这一格也如实给出（R1、R2）。
- 运动条件因子分解 `p_s = p_m · p_{s|m}`：每个因子绑定到能观测它的信号，`p_s ≤ p_m` 有物理意义，同一组概率再用作融合先验（R3-S2）。
- 内部递推状态与发布输出分离（Eq. 14 / Eq. 16）是站得住的设计决定（R1、R3-S3）。
- 两个该领域少见的分析：对接触误差的下游敏感性（Fig. 6）、状态扰动后的表现（Fig. 10），都是全测试集统计并带离散带（R3-S4；R1、R2 都单独点了 Fig. 10，条件是把它表述为"对扰动的敏感度"而不是"恢复到真值"）。
- 接触评估不止逐帧 F1，Seg-F1 与 Event-F1 暴露了碎裂（R1、R3-S5）。
- plug-in 实验的广度：4 个外部姿态估计器 × 5 个数据集，每组带"冻结姿态、关闭 refinement"的对照（R2、R3-S6）。
- 数值自洽：三方分别复算了宏平均和百分比，全部正确（R2 数值核查、R3-S9、我的 D 节）。

R3 认为最可迁移的两个想法是因子分解及其作为融合先验的复用、内部态与发布态分离，而它们目前"埋在十几个贡献大小不明的机制里"。

## 3. 共识问题（按严重程度）

修复方式标签：[文字] 只改写；[已有输出] 对现有评测输出做统计或补表；[新训练] 需要重训或新数据。

### C1. 与会议版的比较（R1 第 2 节与 W7，R2 第 2 节与 W3，R3 第 2 节与 W1，AE-A1/A2/B5/B6）

| 问题 | 位置与证据 |
|---|---|
| 数字未对账 | OMOMO 两版都是短片段。CVPR Table 2 → 本稿 Table 1：IMU-HOI 11.31 / 17.44 → 17.17 / 14.64；GlobalPose* 39.31 / 40.35 → 18.91 / 20.51；TransPose* 32.09 / 40.43 → 26.24 / 33.15。新方法 11.46 与前作当年报告的 11.31 持平。CVPR 4.2 说未裁剪 BEHAVE 上 "remains stable for the entire sequence"，本稿同一方法是 95.30 / 79.60。全文没有一句说明什么变了 |
| 人体模块不同 | 3.2 自述 IMU-HOI 的人体模块与物体损失联合微调。Root：IMU-HOI 7.17 / 65.84 / 26.67 / 39.31 / 6.23（Table 1），冻结模块 6.56 / 22.42 / 16.71 / 21.35 / 6.75（Table 2 "w/o Ref."）。Obj 继承 root 误差，Table 4 的 "decisive leap" 包含了换人体模块的效果 |
| 四分支变体 | "four-branch static-hold IMU-HOI" 只在 Fig. 9 和 4.4.3 出现，没有定义，没有任何表格数字，图中标签仍写 "IMU-HOI" |
| 对前作的描述失实 | "stateless" 4 处（4.2.1、4.2.3、4.4.2、4.4.4），"unconstrained fusion gate"（Intro 第 5 段），"open-loop"。CVPR Eq. 7 的 IMU 分支在上一帧融合位置上递推；CVPR Eq. 8 与本稿 Eq. 8 同形；CVPR 3.2 有 object-stationarity gate；CVPR 引言自称 closed-loop。Fig. 10(a) 里 IMU-HOI 的偏移保持数秒，本身说明它有状态 |
| 在线运行方式未交代 | IMU-HOI 与 X* 是否有 10 帧前瞻、窗口如何初始化、是否按新协议调整训练；`[0, T−D)` 只对两种 IMU-HOI 方法说明 |
| "w/ IMU-HOI contact" | CVPR 接触头没有物体运动通道，Table 3 却给出该行的 M-F1 和三通道 J-Acc，四路先验需要的 `p_m` 来源未说明 |

要求：[文字] 一张对账表（会议数字、当前数字、变更清单）并重写对前作的描述，把新颖性收窄到确实新增的部分（FK 专家和 gate 接收上一帧融合状态的反馈、四路先验与静止候选、每只手独立专家、双手闭合、rest lock、内部态 / 发布态分离）；[新训练] Table 1 / Table 4 增加 IMU-HOI 的几行：按发表配方、冻结人体模块、四分支，headline 对其中最强的一行报告；[新训练] 两种方法在会议协议（5-10 s 裁剪）下的结果，证明连续性。

### C2. 评估独立性与泛化（R1-W8，R2-W1/W8，R3-W4，AE-B2/B3）

- 4.1.4："Under the two-way split … monitor fixed 60-frame held-out windows for stage handoffs and early stopping. On IMHD², monitoring uses synthesized streams so real object-IMU recordings remain strictly unseen." 第二句只有在被监控窗口来自测试序列时才有意义。全文没有 "validation" 一词，rest-lock 阈值、β、τ、滤波增益在哪份数据上调的也没写。
- 4.1.1：五个数据集都是 80/20 按序列划分，被试与物体在训练和测试中都可能出现。方法不使用 mesh，手到物体中心的偏移不可观，只能靠学到的先验回归；Fig. 10(b) 显示抓握后估计收敛到同一个值而与抓握前的位置无关，这与"记住了物体"相容，而划分排除不了这种解释（R3-W4(a)）。
- 4.5.1 以 "To evaluate the cross-dataset generalization" 开头，实际是五数据集联合训练、在同样五个测试集上评估，并得出 "learns transferable interaction priors rather than dataset-specific heuristics"。Table 6 的读法更简单：增益集中在 root 下降的 IMHD²（−3.89）和 HODome（−2.75）；HOI 宏平均 13.00 → 12.83，OMOMO、BEHAVE 上变差（+0.22、+0.83）；MPJPE、MPJRE 在 4/5 数据集上变差（R2-W8）。
- "zero-shot" 4 处：训练和测试来自同一数据集，只有物体 IMU 一个通道从合成换成真实，是单通道 sim-to-real。

要求：[新训练] 从训练集切出验证集做全部选择并明确写出；被试隔离、物体隔离的划分（至少 OMOMO、BEHAVE）；联合模型的 leave-one-dataset-out；[文字] 改掉 "generalization""zero-shot""transferable priors" 的措辞。R2 明确表示：如果计分序列影响过选择，仅仅重新选 checkpoint 再对同一批序列计分不够，需要未被触碰的数据上的确认。

### C3. 消融与归因（R1-W7，R2-W5/W7，R3-W2，AE-B4/B5/B8）

- 4.3.1 标题是 "Ablation of Pose Priors and Contact Factorization"，Table 3 每个数据集只有两行：整个新模块对整个会议接触头。两者在姿态特征、分解、四个辅助损失、耦合线索、损失加权、结构上全都不同。过渡监督（Fig. 2、半页篇幅、四个损失项）从未被去掉。
- Table 5 只有两个打包消融，一个同时去 3 项，一个同时去 4 项。状态反馈 `z_t`（Eq. 10）、旋转描述子（Eq. 11）、reach 分位数 Λ、pair gate（Eq. 12）、`v_init`（Eq. 19）、rest lock、内部态 / 发布态分离都没有单独的证据。fused-HOI 损失（Eq. 9）与 HOI 指标（Eq. 20）同形，"adaptive fusion" 的 HOI 增益可能来自在指标上训练。
- 打包消融解释不了 headline。BEHAVE：IMU-HOI 95.30，去掉整个 object-state 包后 26.75，完整模型 21.41。三个可测的包分别值 5.34、1.36、2.42 cm，差距是 73.89 cm。论文的叙事是"闭环状态反馈让长时程成立"，自己的消融却显示差距的绝大部分来自没有被隔离的因素。
- "genuine synergy"（4.4.1）与 Table 4 相反：换交互模块，在旧物体模块上降 30.80 cm（86.72 → 55.92），在新物体模块上只降 1.23 cm（27.35 → 26.12），是强次可加。HODome 上单换任一模块就拿到 91% / 99% 的增益，两次重设计在那里是同一个故障的两种替代修法。
- Refinement 没有"同容量但不输入物体状态"的对照。自家管线上 MPJPE 只变 0.00-0.07 cm；TransPose* 在 IMHD² 上 MPJPE 4.47 → 4.58 变差，与 "systematically" 矛盾。HOI 在 25 个格子里最多变 0.15 cm，而单手接触时这是 Eq. 16 的构造结果，不是实验发现。
- 全文没有 "seed" 一词。0.02-0.4 cm 的差异被当作结论（例如 37.76 对 37.74 被计入 "every host–dataset configuration"）。Fig. 6 用了真值接触作输入，但 oracle 行的 Obj / HOI 没有报告。
- HOI 是先在每个片段内平均再对片段平均，只有几帧接触的片段与有几百帧的片段等权；Fig. 5-6 用了序列 bootstrap，却没有一张表给出配对区间（R2-W7，R1、R3 在讨论中背书）。

要求：[新训练] 单因素消融加至少 3 个训练种子（OMOMO、BEHAVE、HODome）。三位审稿人在讨论后一致要的最小集合：只去掉 Eq. 10 的反馈而保留递推；去掉姿态特征；去掉过渡监督；不输入物体的 refinement 对照；对 IMU-HOI 接触概率做迟滞 / 最短时长滤波的对照。R3 另要：前瞻 D ∈ {0, 5, 10}，会议式头部消融（只用 FK、只用惯性、只用静止），oracle 误差预算（真值接触、手、root、物体速度）。

### C4. 真实传感器与理想化条件（R1-W1/W2，R2-W8，R3-W3，AE-B1/B12/B14）

- 所有 body IMU 都是合成的，唯一的真实信号是 IMHD² 的物体 IMU。稀疏惯性动捕这条线（DIP、TransPose、PIP、TIP、PNP、GlobalPose）都在真实录制上评估。
- 噪声模型对朝向乐观：1° 偏置、0.01°/√s 随机游走、0.1° 白噪。Eq. 1 称前臂-物体相对朝向 "directly observable … invariant to global scene rotation and root drift"，这要求人体与物体 IMU 共享航向参考；无磁力计会各自偏航，有磁力计会被被操纵的金属物体干扰。1° 倾斜对应约 0.17 m/s² 的重力泄漏（R1-W2）；4.1.1 把 1° 朝向偏置和 0.04 m/s² 加速度偏置分开列出，如果噪声加在去重力之后，这部分泄漏根本进不了惯性候选和 rest 规则，需要写明噪声在哪一步注入（R3 第二轮背书）。
- 加速度合成用 ±4 帧中心差分，30 fps 下是 ±0.13 s，并且用到了未来的真值位置；拿起、放下的冲击被抹掉，4.3.3 关于接触事件时序的结论未必能迁移（R1-W5，R3-W3(c)）。
- 被跟踪的点：CVPR 定义的是 "object IMU position"，本稿是没有定义的 "object center"。杠杆臂、标定、航向对齐、IMHD² 真实信号如何变成世界系自由加速度，都没有写（R1-W1）。
- `S_0` 是真值并且从未被扰动：物体位置、接触状态、首窗速度初值。4.4.3 自己承认位置偏移在下一次抓握前不可观。Fig. 10 回答不了这个问题，它在序列中途注入扰动，度量的是回到未扰动轨迹，不是对真值的误差（R1-W4，R3-W3(f)）。
- 零体型模板：物体轨迹是真实的，手是平均体型骨架的。对肢长不同于模板的被试，"真值"手-物偏移差几厘米，并且在刚性抓握中不再恒定，Eq. 5 在真值里就不成立；接触标签和 HOI 指标都依赖这双手（R3-W3(g)，讨论中 R1、R2 都追加背书）。
- "mesh-free in both training and inference"（贡献 1）与 4.1.1 的 "palm-to-surface proximity … object meshes serve solely for this offline annotation" 矛盾。准确说法：推理不用 mesh，训练标签由 mesh 生成。
- "6-DoF object trajectories"：三个旋转自由度就是 IMU 读数，全文没有任何旋转误差。

讨论结论：三位都**不把完整的真实 7-IMU 采集当作录用的硬条件**，前提是把部署类表述收窄到实际测试的条件（合成 body 流、已知初始状态、单个刚体、0.33 s 延迟、逐数据集训练）。必须补的是：[已有输出 / 新训练] IMHD² 同一批序列上合成物体流与真实物体流的配对结果；[已有输出] `S_0` 扰动后对真值的误差；朝向误差、相对航向漂移、杠杆臂、因果加速度合成的鲁棒性扫描。

### C5. 在线协议与延迟（R1-W5，R2-W2，AE-B9）

- "0.33 s 固定延迟"只在稳态成立。第 0 帧要等 2.30 s 才发布；前 60 帧约占 OMOMO、PAHOI 计分帧的 37%、32%。
- "anticipation" 的证据被前瞻混淆：Fig. 5 的灰带就是 10 帧前瞻，Δk 与 D 的关系没有给出。
- X* 基线使用多少前瞻没有说明。4.1.3 说所有方法都 "initialized from S_0"，而 `S_0` 含接触状态和速度初值，各方法实际取用了哪些没有写（R2-W2，R3 第二轮背书）。
- 4.5.2 写 "resets hidden states every W frames"，按 3.5.2 是每发布一帧都从窗口起点重新初始化。
- "comfortably real-time"：12.1 ms / 帧是桌面 RTX 4080 SUPER 加 CUDA Graph 的结果；参数多 25.6%、FLOPs 多 27.3%，墙钟却是 IMU-HOI 的两倍（12.1 对 6.2 ms），没有解释。

要求：[文字] 把启动阶段写清；[已有输出] warm-up 之内和之后分开统计。

### C6. 基线（R1 提问，R2-W3，R3-W6，AE-B7）

- X* 不是受控参照。同一个物体 IMU 输入，OMOMO 5.7 s 片段上 Obj 从 18.91（GlobalPose*）到 66.63（DIP*，还用了真值 root）；IMHD² 上四个基线 270-354 cm。差异只能来自物体头如何接到各骨干上，而论文没有描述。
- 缺少最自然的非学习参照。四方独立提出同一个：在接触起始时锁存手-物偏移、静止时保持、由预测接触切换。Table 5 里"固定闭式 gate"的变体距完整模型只有 0.6-1.4 cm，说明简单规则承担了大部分结果。
- R3 另要：ZUPT 加接触伪观测的 Kalman / 互补滤波器；物体留在初始位置、物体刚性挂在骨盆上两个平凡参照。
- 对 IMU-HOI 的接触概率做迟滞或最短时长滤波，再用 Seg-F1、Event-F1、每分钟切换次数评估（R3-W6(d)，R1、R2 在讨论中都认为是必要对照）。Table 3 目前分不清"手的归属更准"与"去掉了短暂切换"。
- 正文没有提的格子：PAHOI 上 GlobalPose* 的 Obj 胜过完整系统（8.29 对 8.41）；把新模块接到 GlobalPose 上，PAHOI 的 Obj 反而变差（9.03 对 8.29）；MPJPE 在 4/5 数据集上落后 GlobalPose* 8-12%，却写 "remains closely competitive"。

### C7. 表述超出数据（R2-W6，R3-W5，AE-B10/D）

| 原文 | 位置 | 论文自己的数据 |
|---|---|---|
| "closed-loop anchoring eliminates object-side drift down to the host root floor" | 4.2.2 | 用真值 root 的 DIP* 行，Obj 仍是 11.35 / 26.18 / 16.20 / 25.02 / 9.09 cm；自家管线每个数据集 Obj 都大于 Root（BEHAVE 21.41 对 16.19） |
| "keeps minute-long errors tightly bounded at 21.41–32.07 cm Obj" | 4.2.1 | 这是序列均值，不是界。Fig. 7(a) 的累积均值到结尾仍在上升（38 s 约 18 cm，63.7 s 为 32.8 cm）；Table 7 稳态（t ≥ 120）短数据集 Obj 14.16，全片段宏平均 9.94 |
| "reliably closes every long trajectory within 16.5–21.8 cm" | 4.4.2 | 三条挑选的序列；数字是序列平均 3D 误差，不是闭环误差；IMHD² 例子 17.3，数据集均值 32.07 |
| "demonstrating genuine synergy" | 4.4.1 | Table 4 是次可加（见 C3） |
| "the primary driver of long-horizon tracking stability" | 4.4.1 | BEHAVE 上该包值 5.34 cm，差距 73.89 cm |
| Refinement "systematically … across every host–dataset configuration" | 4.2.2 | TransPose* IMHD² MPJPE 4.47 → 4.58；两格 Obj 差 0.02、0.04 cm，无方差 |
| "accurate, temporally coherent contact segmentation" | 贡献 2 | 三个长数据集 Seg-F1 40.5 / 37.3 / 45.4，Event-F1 23.3 / 30.8 / 35.1 |
| onset "rises cleanly across the 10-frame lookahead band" | 4.3.3 | Fig. 5 上 onset 斜率比是 1.0× / 0.9× / 1.4×；正文只报了 release 的 1.2-2.2× |
| "firm palm attachment … across every regime" | 4.2.3 | 长数据集 HOI 16.27 / 16.60 / 16.68 cm；Fig. 3 只有双手持物一种情形 |
| "local hand–object fidelity becomes largely host-invariant"，"fundamental structural properties" | 4.2.2 | 另一种读法没有被讨论：HOI 触到了由不可观抓握偏移决定的地板（五种姿态来源含真值 root，都落在 15.2-17.3 / 15.6-17.0 / 16.6-20.4） |
| "rapidly re-anchors the object" | 4.4.4 | Fig. 10(b) BEHAVE：接触后 1 s 中位残差约 0.3，3 s 为 0.14 |
| "at 20% flipped frames" | 4.3.4 | Fig. 6 最后一个点约 18% |
| "comfortably real-time" | 4.5.3 | 见 C5 |
| "zero-shot"、"transferable interaction priors"、"mesh-free in both training and inference"、"6-DoF" | 多处 | 见 C2、C4 |

R3 对实验部分文风的判断值得原样转述：多数段落以评价性总结收尾（decisive leap、genuine synergy、cleanly 出现 6 次），中性或负面结果被措辞化解（OMOMO 上换新接触模块后 HOI 8.28 → 8.58 变差，被写成 "operate near saturation"）；"这种语气会让仔细的读者连本来有依据的结论也不信"。

缺失的度量：物理合理性（穿透、接触帧上的手-表面距离、地面穿透，评估时有 mesh 可用）；物体旋转误差；中位数、分位数、失败率（定性图提示重尾：Fig. 8 的 IMHD² 例子里 IMU-HOI 是 25.6 cm，数据集均值 83.42）；按 regime、物体、初始化后时间的分解。

### C8. 局限、失败案例、图的选择性（R3-W7/W8，R1 小项，AE-B13）

- 全文没有 "limitation" 一词，CVPR 版反而有局限段落。4.4.3 标题是 "Interaction Modes and Failure-Case Analysis"，Fig. 9 的六个面板全是基线的失败，其中 (f) 还是那个未定义的四分支变体新增的静止分支造成的。
- 未写明的适用边界：单个预先装好传感器的刚体、已知初始位置；只建模双手接触（坐、背、脚推都落进纯惯性分支）；rest lock 是对旋转和加速度的阈值规则，加速度计分不清静止和匀速，平稳推行的带轮物体是显然的反例；准刚性抓握（换握点、滑动、递接、铰接体、可变形体）；没有腕和手指的感知；每次重新抓握都把 root 漂移传给物体；一分钟以上没有测过。
- 定性图没有选择规则。Fig. 3 的五行全是 2-3 s 的双手窗口，各格缩放不一致；Fig. 8 每个数据集一条序列，IMU-HOI++ 在其中四行低于数据集均值；Fig. 4(b) 的那条 BEHAVE 序列四状态准确率 91.1%，数据集级 J-Acc 是 80.5%；Fig. 7(b) 中 "Our interaction + IMU-HOI object" 结尾约 76 cm，比 IMU-HOI 的约 64 cm 更差，正文略过；Fig. 5 物体运动行的真值均值不是阶跃，图注没有解释。

要求：[文字] 局限性一节；[已有输出] 取每个数据集最差十分位序列做 IMU-HOI++ 自己的失败图，定性图按声明的规则选（例如 Obj 的 25 / 50 / 75 分位），固定相机并标每格误差。

### C9. 可复现性（R1-W6，R3-W10，AE-C1）

没有取值的量：λ_mar、类别权重、λ_aux、Δk、边界高斯宽度、β 与 τ、τ_bi、τ_rot、τ_acc、Δτ_s、τ_on、τ_off、α_f、β_f、Δτ_v、Λ 的分位水平、"confident contact" 阈值、scheduled sampling 日程、Stage II 的速度扰动幅度、定义 `m_t` 和 `c_{s,t}` 的阈值、batch 与训练长度。L_vel、L_traj、L_exp、L_biman、L_ref 只有文字描述。没有数据集统计表。公式层面的缺口：窗口从持握中段开始、先释放再抓起时，L_ord 会惩罚正确的顺序；Eq. 19 在 t_0 = 1 时没有可用的步长；发布轨迹（Eq. 16）是否受任何损失监督没有写。

术语在 Method 和 Experiments 之间漂移："human motion module" 对 "host / backbone / human branch"（host 在第 4 节出现 13 次，第 3 节 0 次）；"stage" 既指模块又指训练阶段；"handoff" 既指训练阶段切换又指递接；"Joint Acc""J-Acc""four-state accuracy" 是两个度量三个名字。符号冲突：β、τ、w、B/b、d、r、波浪号。

要求：[文字] 附录里的超参表、损失定义、数据集统计表、状态变量表（谁写、谁读、谁被监督、谁被评估）。

### C10. 新颖性定位与相关工作（R3-W9，AE-A3）

- "closed-loop" 全文出现 43 次。估计理论里它指测量修正状态；这里没有位置测量，"环"是对上一帧估计的自回归条件化。需要定义一次、少用，何况 CVPR 已经把这个词用在旧设计上。
- 贡献列表：贡献 1 是贡献 2、3 在系统层面的复述，加上 CVPR 已经声称过的 plug-in 性质；贡献 4 是评估不是方法。真正的技术贡献是两个，每个都是一个打包。
- Related Work 必须覆盖的先例：足式机器人的接触切换运动学-惯性融合（Bloesch RSS 2012，Hartley IJRR 2020）；rest lock 就是 ZUPT（Foxlin 2005）；物体速度编码器是学习式惯性里程计（IONet、RoNIN、TLIO）；边界头与过分割（MS-TCN、BCN、ASRF）；从身体运动推断接触和物体运动（Interaction Replica、ECHO、IMU4D）；让"不可观量"变可观的混合方案（Ultra Inertial Poser 的 UWB、EgoLocate 的 SLAM），需要论证为什么选纯惯性。

## 4. 审稿人之间的分歧与裁决

| 分歧 | 各方 | 裁决 |
|---|---|---|
| 四分支基线是否"更强且被隐去" | R3-W1(b) 认为是；R1、R2 认为从论文只能确定它存在，Fig. 9(f) 还展示了它新引入的失败 | 按 R1、R2：要求定义并入表，与发表版基线并列；强弱由数字决定。项目记录见 6.1 |
| 测试集选模型是"成立"还是"未解决" | R3 当作假设 A2；R1、R2 认为文字只能说明"很可能" | 对作者没有区别：必须写清来源并给出独立验证。项目记录见 6.1 |
| 是否必须有真实 7-IMU 采集 | R1、R2 明确不必须；R3 第一轮列为 must-have，第二轮改为不必须，理由是没有公开基准同时提供 7 个真实 IMU 和 HOI 参考真值 | 不作为硬条件，条件是收窄部署表述并补 IMHD² 配对与 `S_0` 扰动 |
| R3-W2(c)："剩下 90% 的差距无法解释" | R1、R2 指出三项相加是 9.12 cm（12.3%），且彼此不可加，不存在可辨识的"剩余 90%"；两人的主要假设是带消融的期刊变体仍然更有效地锚定到手或保持位置 | 采纳 R1、R2 的表述。写给作者的要求是"单因素消融并说明差距的来源"，不写"无法解释" |
| R3-W2(f)：Fig. 10(a) 的快速遗忘说明反馈位置在接触中贡献小 | R1、R2 都不同意：对一次注入位移的净敏感度低，不等于反馈没有用，预测器可以正是利用上一帧位置来纠错 | 采纳 R1、R2。统一的要求是只去掉 Eq. 10 而保留递推 |
| IMHD² 的 M-F1 = 70.2 是否自相矛盾（R3-Q16） | R1、R2：如果是合并帧上的正类 F1，结合 J-Acc 82.2% 可推出运动帧占比至多 38.8%，与"几乎一直在操纵"不相容；如果是两类宏平均则可以自洽 | 要求给出混淆计数、阈值、平均方式。项目记录见 6.3 |
| Eq. 7 把两只手当作给定运动下条件独立（R1-W3） | R1 自己降级：3.4.2 已经称之为 scores | 文字问题：称为 routing scores，不称互斥 regime 的概率 |
| mesh 接触距离、测地旋转误差（R2-W4） | R2 自己降级：不再声称 "firm physical attachment" 就不要求 | 与 C7 的改写绑定 |
| 测试窗口选模型是否足以拒稿 | R2：是，要未触碰数据上的确认；R3：不足以，在 60 帧窗口上监控损失产生不了分钟级序列上四倍的降幅（BEHAVE 95.30 → 21.41），泄漏威胁的是亚厘米级的那些行；R1：先审计监控窗口的来源 | 量级上采纳 R3：headline 是否存在不取决于选点，取决于基线是否忠实（C1）。但 Table 2、3、5、6 里的小差异，在独立选择之前都不能当结论用 |
| 接触标签是否需要独立审计（R1-W3，R2-W4） | R3 认为不需要：标签是参考采集数据的确定性函数，公布规则、阈值、事件占比即可 | 采纳 R3，并入 C9 的标签定义要求；零体型模板对标签的影响单独处理（C4） |

R3 在第二轮的其余变化（`discussion/R3_discussion.md`）：

- 撤回 W4(b) 里"只有这样才说得通"的措辞。监控窗口取自测试序列仍是他认为更可能的读法，但只是读法，不是发现。
- 撤回 W2(f) 的推断，保留观察：没有反馈的专家会给出同样的曲线，Fig. 10(a) 对 `z_t` 的贡献是中性的。成立的只有一点：Table 5 只在打包里去掉过 `z_t`。
- 追加背书四点：启动阶段的 2.3 s（R1-W5、R2-W2）；各方法从 `S_0` 里取用了什么没有写清（R2-W2）；噪声在哪一步注入（R1-W2）；逐片段平均的权重问题和缺失的配对区间（R2-W7）。
- 最终立场：Major Revision 不变，并补了一句："如果确实监控了测试序列，而表格在一轮之内无法重新生成，我不反对 R2 的结论。"

三位审稿人最终清单的前三项完全相同，顺序也一致：独立的模型选择与划分；忠实的会议基线（裁剪与整段两种协议，含四分支）；带种子的单因素对照（反馈、姿态特征、过渡监督、不输入物体的 refinement）。

## 5. 经核实不成立或偏重的审稿意见

- R3 小项 14 请作者核实 Table 1 中 GlobalPose* 与 IMU-HOI 在 OMOMO 上同为 7.17 的 Root。项目记录里两者是 7.1718 和 7.1712，是巧合。
- R3 的 must-have 有 10 项，对一轮大修偏重。他在第二轮把它压成四项，依次是：独立的模型选择与划分结构；裁剪与整段两种协议下忠实的会议基线；一短一长两个数据集上带种子的单因素消融；分布与随时间的误差统计（最差的序列同时提供失败案例）。
- R3-W2(f) 的推断被 R1、R2 驳回（见第 4 节）。
- 我在第二轮提问里把 R3-W2(c) 转述成"不到 10%"，R1、R2 纠正为 12.3%；R3 原文的算法是"去掉整包后已拿到 93% 的降幅"，数字本身无误。
- R3 引用的三篇外部文献我核对了 arXiv 页面：Interaction Replica（2205.02830，3DV 2024）、ECHO（2508.21556，页面注明 ECCV 2026 接收）、IMU4D（2604.21926，2026-04 预印本，少量日常可穿戴 IMU 估计人体运动与交互物体）。三篇都存在，应进入 Related Work。R3 自己说明对 IMU4D 只读了 arXiv 摘要层面的信息，建议当作需要定位的预印本，不当作必须比较的基线。

## 6. 项目记录对照（论文之外）

以下内容审稿人看不到，来自仓库里的实验记录、配置文件和我的历史笔记。数字的日期、语料版本、噪声口径各不相同，写进论文前要按当前代码重评。这一节的作用是告诉你：审稿人的哪些怀疑按记录是成立的，哪些要求已经有现成材料。

### 6.1 审稿人的怀疑，按记录成立的

**(a) OMOMO 上的 IMU-HOI 基线不是按会议配方训练的。**

- 主表 OMOMO 的 IMU-HOI 行（17.84 / 15.04，HP 修复后重评为 17.17 / 14.64）按 `paper_hpfix_20261118/specs/main__imuhoi__omomo.json` 指向的权重是：OT 和联合微调后的 HP 来自 `imuhoi3b_20261012_omomo_unified`，VC 来自 `imuhoi3b_20261008_omomo/vc_imuhoi`。这份 VC 的配置是 `train.window: 60`、`imuhoi_loss_weights.obj_vel: 1.0`，训练于 10-08，早于下面的诊断。
- `docs/egoimu_accuracy_root_cause_20261017.md` 第 8 节（10-18，seed 10，固定当前 HP / OT 只换 VC，offline Obj / HOI）：60 帧、速度权重 1 为 16.62 / 20.68；120 帧、速度权重 10 为 9.21 / 14.91；原版配方组合 8.84 / 14.52（online 8.90 / 15.31）。同一文档记录：原版保存的权重原生评估可以复现 CVPR Table 2（11.31 / 17.44）。
- `outputs/IMUHOI++/original_recipe_k1_seed10_omomo_20261018`（10-19 完成，两种方法都按原版配方从头训练，旧划分，整段评估 1177 条，HOI 为手腕口径）：基线 online Obj 10.33 / HOI 14.80，当时的 IMU-HOI++ 是 14.57 / 13.11。
- 含义：按 10-18 的受控对照，窗口长度和速度损失权重两项合计值 7 cm 左右的 OMOMO Obj（同一评测条件下 16.62 → 9.21），主表那一行用的正是 60 帧、权重 1 的 VC。在会议配方下，OMOMO 上基线的 Obj 更好，IMU-HOI++ 的 HOI 更好。
- 这些对照的条件与主表不同（旧划分、高斯训练噪声、评测不加噪声、手腕口径的 HOI），数字不能直接搬进主表；当前论文的 IMU-HOI++（新 full 加 HP 修复，11.46 / 8.58）也没有在该配方下重测过。IMU-HOI++ 自己用的同样是 60 帧、速度权重 1，所以主表是"同一配方下的比较"，问题在于这个配方对会议方法不利，而论文没有说明。
- 后果：R1、R2、R3 都要的"会议协议衔接"一旦做出来，OMOMO 上 Obj −33% 的优势很可能消失。这条我认为是全稿最大的风险，因为它不是表述问题。

**(b) 四分支变体在长数据集上确实更强。**

`outputs/Comparisons/all5_baselines_vs_imuhoi_20261023/summary.md`（10-26，修复前的数字，"ours" 是旧 full），Obj / HOI：

| | OMOMO | IMHD | BEHAVE | HODome | PAHOI | 均值 |
|---|---|---|---|---|---|---|
| IMU-HOI 三分支 | 17.84 / 15.04 | 103.24 / 97.49 | 95.45 / 79.90 | 81.24 / 58.91 | 12.72 / 11.02 | 62.10 / 52.47 |
| IMU-HOI 四分支 | 30.12 / 30.55 | 58.99 / 25.15 | 40.60 / 25.64 | 46.45 / 25.16 | 28.96 / 37.05 | 41.03 / 28.71 |
| IMU-HOI++（旧 full） | 13.34 / 10.48 | 32.69 / 17.23 | 22.93 / 17.19 | 26.66 / 17.99 | 9.95 / 8.06 | 21.11 / 14.19 |

四分支在三个长数据集上把三分支的误差减半，在两个短数据集上更差（OMOMO 的原因已查明是训练时的 HP 平滑，关掉后是 19.82 / 16.62）。用这张旧表粗算：对四分支，降幅约 49% / 51%；每个数据集取更强的那个变体，约 40% / 30%。结论方向不变，量级从三分之二降到四成左右。

**(c) 人体模块的混淆成立。** 10-26 记录：IMHD 上联合阶段微调 HP 后 root 是 49.0，冻结是 21.6。11-09 记录：只在 OMOMO 上训练的三分支 IMU-HOI，在 IMHD / BEHAVE / HODome 上反而比各自域内训练的更好（Obj 66.92 对 103.24、52.86 对 95.45、58.29 对 81.24），即主表里三分支的域内长数据集行主要反映的是长序列上的训练崩溃。这正是 R3-W1(a) 的推断。

**(d) 模型选择读的是测试集，而且两行的选点规则不同。** `experiments/README.md` 的共同约定写着"单个 seed、best checkpoint 按测试窗口损失选择，这是所有实验共同的局限"。按 `paper_hpfix_20261118/specs/` 里五个数据集的主表配置：IMU-HOI++ 行的 HP 是 `best.pt`，VC 和 OT 是 `final_velocity_contact.pt`、`final_object_trans.pt`；IMU-HOI 行的三个模块都是 best。也就是说 IMU-HOI++ 的 VC / OT 没有按测试窗口早停，这对回答 C2 有利；但 HP 的选点、阶段切换（联合阶段从 OT 阶段的 best 启动）仍然读测试窗口，而且 4.1.4 的 "all stages and compared baselines uniformly monitor … for stage handoffs and early stopping" 与实际规则不完全一致，需要你核对后照实写。

**(e) 划分没有被试 / 物体隔离。** 9-26 记录：OMOMO canonical 划分是对原始 5280 / 602 的随机重划（4705 / 1173），17 名被试和 15 个物体两边都有；BEHAVE 是按序列随机 236 / 59。原始 OMOMO 划分的测试集是 sub16、sub17，可以直接恢复成被试隔离划分。同一记录：在线评估下训练序列对测试序列，HOI 的约 40% 是泛化差距。

**(f) HOI 对 refinement 不变是构造结果。** 11-17 记录：报告的 Obj / HOI 用的是评估器以 refined 手掌重新融合的结果。4.2.2 的 "while preserving local grasp alignment" 不是实验发现。

### 6.2 审稿人要的实验，已有现成结果的

| 审稿要求 | 现成材料 | 注意 |
|---|---|---|
| 交互模块的单因素消融（R3-W2(a)） | `experiments/06_vc_module_ablation/`：逐行重训重测，HP 先验整包、条件接触概率、身体部位，5 个数据集，含 J-Acc / Seg-F1 / Event-F1 面板 | 记录的结论：HP 先验整包有效；条件分解 3/5 数据集有益；身体部位分组无效。过渡监督没有单独一行 |
| 物体模块消融的多 seed（R2-W7，R3-W2(g)） | `experiments/09_ot_combination_search/ablation_table_final.md`：每个数据集 3 个 unit，final checkpoint，均值 ± 标准差，逐序列配对差 | 修复前语料，PAHOI 行已作废；IMHD 上 "w/o object-state" 在 3/3 个 unit 里反而更准（−1.31 / −1.08），jitter 约 1.7 倍 |
| oracle 接触（R3-W2(g)） | `experiments/05_contact_error_sensitivity/` | 记录：真实接触预测距完美接触 1.6 cm 以内（IMHD 除外） |
| 按 regime / 运动方式分解，非手交互（R3-W5，R3-W8） | `experiments/13_interaction_mode_strata/`：帧类型与运动方式分层，4 条主表管线，5 个数据集，含脚推、身体背负 | |
| 随时间的误差（R2-W6，R3-W5） | `experiments/08_error_drift_curves/`：逐序列漂移斜率、10 / 30 / 45 s 定点误差、`frames.npz` 逐帧误差 | warm-up 内外分段统计可以直接从逐帧误差算 |
| leave-dataset-out（R3-W4） | `experiments/07_cross_dataset_generalization/`：只在 OMOMO 训练，在其余 4 个数据集上测试；模块互换归因；与同样只在 OMOMO 训练的 IMU-HOI 对比 | 记录（修复前）：4 个目标集均值 Obj 23.06（域内）对 35.41。这是诚实的泛化数字，当前稿已经把它换成了联合训练表 |
| 噪声鲁棒性（R1-W2，R3-W3(b)） | `experiments/20_globalpose_noise_eval/`：不重训，测试时换成 GlobalPose / PNP 的物理噪声（朝向误差 5.9-6.6°、佩戴滑移、标定扰动）。五集均值 19.40 / 12.74 → 28.32 / 15.24，对 IMU-HOI 的降幅保持在 73.3% / 70.7%。`21`、`22` 是该噪声下的全套重训 | IMHD 用的是合成物体流语料 |
| IMHD² 合成对真实物体流（R1、R2、R3 都列为必须） | 12-04 换成真实物体流之前，主表 IMHD 两行是 IMU-HOI++ 30.85 / 14.97、IMU-HOI 77.26 / 31.29（`docs/backup/main.before_s2r_20261204T210022.tex`，`experiments/20` 的 Noitom 对照组复现了前者）；现在的 Table 1 是 32.07 / 16.27、83.42 / 37.94 | 需要你确认前后是同一套权重。若是，配对结果已经有了：换成真实物体流后 IMU-HOI++ 增加 1.22 / 1.30 cm，IMU-HOI 增加 6.16 / 6.65 cm |
| 会议数字对账（R3-W1(c)） | `docs/egoimu_accuracy_root_cause_20261017.md`、`docs/omomo_original_recipe_fair_comparison_20261018.md` | 见 6.1(a) |
| 四分支全表（R2-W3，R3-W1(b)） | `outputs/Comparisons/all5_baselines_vs_imuhoi_20261023/summary.md` | 修复前的数字，需重评 |
| 真实 7-IMU | `noitom/7IMU/` 下有 Noitom 录制（鞋、瓶子等）及原始 CSV | 没有参考真值，只能做定性；都是小物体，恰在 R3-W8 指出的适用范围之外 |

### 6.3 需要查的一个数

IMHD² 的 M-F1。`eval_IMUHOI.py` 的算法是逐序列的正类 F1 再对序列平均，真值只有单一类别的序列记为 NaN 被丢弃。`experiments/20` 的表里，IMHD 的这个数对两种方法、三种噪声口径都是 0.69-0.70。一个不随模型和噪声变化的数，说明它由标签或统计口径决定。投稿前应看逐序列的值和参与平均的序列数。R3-Q16 抓到的是一个真问题。

### 6.4 仍然缺、需要新训练的

- IMU-HOI 的会议配方行（5 个数据集）和冻结人体模块行。
- 被试隔离划分加训练集内验证集（或固定 epoch 的 final checkpoint）下的主表。这一项同时回答 C2 的两个问题。
- 只去掉 Eq. 10 的反馈、去掉过渡监督、去掉旋转描述子、不输入物体的 refinement 对照、前瞻 D 的消融，各带 3 个种子。
- 三个不需要训练的参照：接触起始偏移锁存规则、对 IMU-HOI 接触概率做迟滞滤波、`S_0` 扰动后对真值的误差。有在线预测缓存可以回放，成本是评测级的。

## 7. 修改清单

### P0：不处理就会按 Reject & Resubmit 处理

1. **先做对账，再定 headline。** [新训练] 按会议配方重训 IMU-HOI，加冻结人体模块行和四分支行；[文字] 对账表；headline 对最强的 IMU-HOI 变体报告。结果出来之前不要改引言里的百分比，因为它决定叙事重心：如果 OMOMO 上的优势消失，论文应当明确讲"长时程在线"这件事，那里的增益在所有口径下都在。
2. **评估独立性。** [新训练] 被试隔离划分加独立的模型选择；[文字] 4.1.4 写清楚选择用的是什么数据。
3. **关键的单因素消融加种子。** [新训练] 最小集合见 C3；[已有输出] 把 `experiments/06`、`experiments/09` 的结果重评后放进附录。
4. **把表述降到数据支持的程度。** [文字] C7 那张表逐行改；"stateless""unconstrained""zero-shot""generalization""mesh-free in training""6-DoF""genuine synergy" 全部替换或删除。
5. **写完占位部分。** [文字] 摘要里把运行条件和数字放在一起；Related Work 覆盖 C10 的先例；Conclusion 里有真正的局限性段落。

### P1：强烈建议，多数是评测级成本

6. 三个简单参照（偏移锁存、迟滞滤波的 IMU-HOI 接触、ZUPT 滤波器）。[已有输出]
7. IMHD² 合成对真实物体流的配对表，`S_0` 扰动对真值的误差，`experiments/20` 的噪声鲁棒性表。[已有输出]
8. 启动阶段的 2.3 s 写进正文，warm-up 内外分开报告。[文字] [已有输出]
9. IMU-HOI++ 自己的失败图；定性图按声明的规则选；Fig. 9 改用与表格一致的基线或给四分支命名并入表。[已有输出]
10. 附录：超参表、损失定义、标签阈值、数据集统计、状态变量表。[文字]
11. 分布统计：中位数、分位数、按 regime 和初始化后时间的分解（`experiments/08`、`experiments/13` 已有）。[已有输出]
12. 用 `experiments/07` 的 OMOMO → 其余数据集结果替换或补充 Table 6，如实称为 leave-dataset-out。[已有输出]

### P2：可选

13. 真实 Noitom 7-IMU 的定性演示。
14. 物体旋转误差、mesh 物理合理性指标。
15. 统一术语和符号（C9 的清单）；Table 2 拆分；Fig. 5、7、10 放大标注字体。
16. Table 7 移到附录，腾出的版面放前瞻消融。

### 关于写作风格

三位审稿人对实验部分的语气意见一致，这与"贡献写得有力、带数字、正文不加限定"的既定写法有交集。区分两类句子就够了：有表格数字直接支撑的强断言可以保留，三位审稿人没有反对其中任何一句；与自己表格相反的断言（C7 那 14 行）会被逐条引用出来，并连累其余结论的可信度。

## 8. 文件

- `packet/`：审稿包
- `reviews/R1_inertial_state_estimation.md`、`reviews/R2_experimental_methodology.md`、`reviews/R3_hoi_capture_extension.md`：第一轮意见（英文）
- `discussion/R1_discussion.md`、`discussion/R2_discussion.md`、`discussion/R3_discussion.md`：第二轮互评
- `AE_independent_reading.md`：我在看到意见之前的独立阅读记录
- `meta_review.md`：本文件
