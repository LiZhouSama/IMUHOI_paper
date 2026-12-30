# AE 独立阅读记录（写于看到任何审稿意见之前）

- 日期：2026-12-16，对象：`latex/` 在 22:51 的状态（`snapshot_src/` 里有原样副本和 SHA256），16 页
- 依据：三个 tex 全文、10 张图逐张看过、CVPR 2026 前作全文。本文件只用论文里的信息，不用项目记录
- 公式、表、图的编号按重编后的 PDF：Eq. 1 相对旋转，2 因子分解，3 接触损失，4 准刚性，5 五个候选，6 先验，7 gate，8 融合 HOI 损失，9 反馈向量，10 内部状态更新，11 refinement，12 发布输出，13 / 14 两个总损失，15 HOI 指标；Table 1 主表，2 plug-in，3 交互消融，4 模块互换，5 物体模块消融，6 未见被试 / 物体，7 联合训练；Fig. 1 总览，2 过渡监督，3 定性，4 姿态编码，5 事件对齐曲线，6 接触敏感性，7 漂移，8 俯视轨迹，9 失败模式，10 扰动

## A. 数值复算

全部表内均值和正文百分比我都重算了一遍。

吻合的：

- Table 1 五集均值：IMU-HOI 59.41 / 42.57，IMU-HOI (frozen HP) 47.41 / 41.44，IMU-HOI++ 19.28 / 13.00。67.5% / 69.5% 与 59.3% / 68.6% 都对。
- Table 3 的 Mean 行 8 列 × 4 行、Table 4 的 Mean 列、Table 5 的 Mean 列、Table 7 的 Mean 行，全部在四舍五入范围内（Table 7 的 3.21、12.82 比按表内两位小数重算的 3.20、12.81 高 0.01，应是用未舍入值算的）。
- 4.3.1 的 +15.8 / +14.4、2.92 / 5.25、+9.6 / +10.8、+5.1；4.4.1 的 33.9% / 28.5%、57.0% / 69.6%、38.1%、2.6×；4.5.1 的 32%-37%、27%-39%、-34.1% / -40.1%；4.5.2 的 3.7-3.9、约 3.0；4.5.3 的 75.2 fps、2.5×、参数与 FLOPs 的分项求和。
- Table 6 的 All Isolated 行等于三个分层按 clip 数加权（467 + 941 + 135 = 1543）。
- Table 3 的 "w/ IMU-HOI contact" 行与 Table 4 的 "IMU-HOI interaction + Our object" 行一致；Table 1 的 frozen HP Root 与 Table 2 的 "IMU-HOI++ w/o Ref." Root 一致。
- Fig. 4(a) 角标 0.65 / 0.57 / 0.51 / 0.45 / 0.65 → 0.86 / 0.77 / 0.64 / 0.58 / 0.86，差值 0.13-0.21 对；Fig. 5 的斜率比、Fig. 7 的 32.8 / 53.5 / 33.7、Fig. 9 的窗口误差、Fig. 10 的各个读数都与正文一致。

对不上或被表格反驳的：

1. **4.3.1 "Removing pose priors and hand–object coupling causes the steepest drop in temporal continuity across all benchmarks"。** 按 Table 3 的 Seg：BEHAVE 上 w/o pose 降 7.8，w/o factorization 降 9.6，后者更陡（Evt 同样：3.6 对 5.5）；PAHOI 上两个消融的 Seg 都比完整模型高（86.6、87.3 对 84.5）。只在 OMOMO、IMHD²、HODome 三个数据集成立。
2. **4.2.1 "13%–30% below the strongest external baseline"（Root）。** 对四个外部 X* 基线是 15.4%-29.6%。13% 只有把 PAHOI 上的 IMU-HOI（6.23）当作最强基线才得到，而它不是 external；若把两行 IMU-HOI 都算进来，IMHD² / BEHAVE / HODome 上只比 frozen HP 低 5.9% / 2.5% / 6.2%。
3. **4.2.2 "Refinement consistently improves global localization across our backbone and external hosts"。** TransPose* 在 IMHD² 上 Root 29.94 → 30.22、Obj 37.76 → 37.97、MPJPE 4.47 → 4.53，三项都变差。Table 6 里 BEHAVE 未见被试上，带 refinement 的 Root（17.73）也比同一冻结骨干（17.19）差。
4. **4.2.1 "closely matches physics-optimized GlobalPose* elsewhere"（MPJPE）。** 四个数据集上落后 8.3%-12.3%（2.68 对 2.46，3.58 对 3.24，3.56 对 3.17，1.96 对 1.81）。
5. **4.4.1 "reinforce each other"。** Table 4：换交互模块，在旧物体模块上 Obj 降 22.61 cm（66.61 → 44.00），在新物体模块上只降 2.84 cm（28.61 → 25.77）。两处改进是强次可加的，数据说的是互相替代，不是互相增强。上一稿的 "genuine synergy" 换了说法，问题还在。
6. **4.3.4 的开头句与 Fig. 6 不一致。** 正文说该图解释了"为什么接触连续性对分钟级序列影响大而对短片段几乎没有影响"。图里 OMOMO 对同样的边界偏移更敏感（提前 30 帧释放 +9.4 cm，BEHAVE 只有 +3.1 cm），对 flicker 一样敏感（约 18% 翻转帧时 +6.0 对 +5.6）。图支持的结论是"注入同样的接触错误，短片段受的影响不小于长序列"；Table 3 里短片段差别小只能来自那里的基线接触本来就错得少。"5.6–9.4 cm" 把 flicker（5.6-6.6）和 OMOMO 的提前释放（9.4）并成一个区间，BEHAVE 的提前释放只有 3.1。
7. **4.3.1 "nearly always-moving IMHD² (m_t≈1)" 与 Table 3 的 M-F1 = 70.0-70.2。** 一个几乎恒为正的类别，正类 F1 不该是 70%。而且四个变体中三个恰好是 70.2、一个 70.0，换接触预测器都不变。这个数由标签或统计口径决定，论文没有解释。

无法从论文核实的数字（没有对应的表或图）：4.2.1 的 "+1.12/+1.27 cm vs. +6.16/+6.65 cm"（合成物体 IMU 下的结果没有列出）；4.4.1 的 "pre-grasp static Obj … from <1 cm to 13.8–23.2 cm"、"bimanual HOI … ∼4 cm"、"+8.5 and +24.6 cm Obj"（分层结果没有表）。

## B. 与会议版的关系

对照 CVPR 全文后的判断：

1. **对前作的定性描述比上一稿准确得多。** "stateless"、"unconstrained gate"、"closed-loop"（上一稿 43 处）全部删掉了；3.4.2 现在写的是 "Extending the three-branch prior-biased gating of IMU-HOI"，如实承认 Eq. 7 的形式来自 CVPR Eq. 8；3.1 的 "predicted hand–object offsets and three-branch gating weights without feedback from the estimated object trajectory" 与 CVPR 3.4（FK 头输入手部运动学与物体朝向，gate 输入物体 IMU 特征）相符。
2. **仍然过头的两处。** (a) "open-loop" 在引言 2 处、方法 2 处、实验 5 处用来形容前作。CVPR Eq. 7 的惯性分支是在上一帧**融合**位置上递推的，CVPR 引言自称 "closed-loop design"；本稿 Fig. 10(a) 里 IMU-HOI 的扰动要几秒才衰减，本身说明它带状态。准确的说法是"FK 偏移和 gate 不接收上一帧物体状态"。(b) 引言第 5 段 "without feedback from previously estimated object states or stationary rest constraints"。CVPR 3.2 有 "differentiable object-stationarity gate"（压低静止时的速度和接触 logit），不是没有静止约束，只是没有"保持上一帧位置"这个候选。
3. **两篇论文的数字仍然没有对账。** OMOMO 在两版里都是短片段：

   | OMOMO | CVPR Table 2（Obj / HOI / Root） | 本稿 Table 1 |
   |---|---|---|
   | IMU-HOI | 11.31 / 17.44 / 11.07 | 17.17 / 14.64 / 7.17 |
   | GlobalPose* | 39.31 / 40.35 / 10.80 | 18.91 / 20.51 / 7.17 |
   | TransPose* | 32.09 / 40.43 / 19.36 | 26.24 / 33.15 / 15.28 |
   | IMU-only（CVPR Table 3 / 本稿 Table 5） | 11.52 / 18.07 | 24.27 / 26.49 |

   前作自己的方法变差了 52%，GlobalPose* 变好了 52%，纯速度积分变差一倍。本稿的新方法在 OMOMO 上是 10.63，与前作当年报告的 11.31 几乎相同。4.1.3 只说了 IMU-HOI "trains under the same W = 60 schedule and noise"，没有说会议版原本的窗口和训练配置是什么、噪声模型换了什么、划分是否相同。读者无法判断 17.17 是协议变难了，还是基线没有按它自己的配方训练。
4. **CVPR 4.2 写未裁剪 BEHAVE 上 "IMU-HOI remains stable for the entire sequence"，Fig. 5 到约 120 s；本稿同一方法在整段 BEHAVE 上是 95.30 / 79.60。** 引言把前作概括为 "on short clips"，没有提前作自己做过的长序列定性结论，也没有解释两者为何相反。
5. **基线在本稿内部也不自洽，这是这一稿新暴露的问题。** IMU-HOI (frozen HP) 在 BEHAVE 上：

   | BEHAVE | Obj | HOI | Root |
   |---|---|---|---|
   | Table 1，80/20 序列划分（被试重叠） | 86.75 | 75.21 | 16.71 |
   | Table 6，未见被试 [56 clips] | 38.21 | 34.33 | 17.19 |

   同一方法、同一数据集、同一冻结人体模块（Root 几乎相同），在**更难**的划分上物体误差反而减半。IMU-HOI++ 在这两个划分上是 21.37 → 25.19，方向正常。合理的解释只有两个：基线的长序列结果对训练运行极不稳定，或者两个测试集难度相差悬殊；无论哪个，Table 1 的 BEHAVE 那一格都不能代表这个方法。headline 在 BEHAVE 上的降幅，主划分是 75.4%，未见被试划分是 34.1%。
6. **本稿自己的非学习参照比会议方法强。** Table 5 的 "Offset-Latch + Rest-Hold + IMU"（规则，五集 Obj 均值 31.13）低于 Table 1 的 IMU-HOI (frozen HP)（47.41），PAHOI 上是 8.92 对 19.70，连 "FK-Latch Only"（34.26）也更低。一条不训练的规则在全部口径上胜过前作，要么说明前作的失败来自一个规则就能补上的缺口（静止时保持位置），要么说明基线没训好。论文没有讨论这一点，而它直接决定 67.5% 该怎么读。
7. **"w/ IMU-HOI contact" 仍未定义清楚。** CVPR 的接触头只输出 `p_L, p_R`，先验是 `1 − max(p_L, p_R)`，没有物体运动通道。Table 3 的图注写 "IMU-HOI's inertial predictor `(p_L, p_R, p_m)`" 并给出了它的 M-F1（96.0 等），`p_m` 从哪里来没有交代。
8. **会议版已有的内容。** plug-in（CVPR Table 4）、准刚性 FK 候选（Eq. 4-6）、先验偏置 gate（Eq. 8）、两分支 root 平移、分阶段训练。本稿对这些的引用是到位的（Eq. 4、Eq. 5 的惯性候选、3.4.2 都标了出处）。真正新增的是：姿态先行的顺序、因子分解与姿态编码、每只手独立的专家加状态反馈、静止与双手候选、refinement、两个新数据集和整段在线协议。量是够的。

## C. 方法部分

站得住的：因子分解按定义是恒等式（`c_s = 0` 当 `m = 0`），`p_s ≤ p_m` 有物理含义，同一组概率复用为融合先验；内部状态与发布输出分离（Eq. 10 / Eq. 12）；3.1 现在明确写了 "shared sensor heading reference" 和 "steady-state lookahead delay"；引言不再说 6-DoF 轨迹。

问题：

1. **Eq. 10 不能据以复现。** `x_s(t)` 只有一句 "closure-regularized hand candidates, which are temporally filtered across active contact segments"，没有公式。Eq. 5 定义了双手候选 `p^B`，Eq. 10 里却没有它；由 `w̃_s = (1−η)w_s + η/2` 反推，`x_s` 应当是 `p^{FK,s}` 与 `p^B` 的某种混合再滤波，但滤波器是什么、"closure-regularized" 指什么都没写。这是贡献 2 的核心更新式。
2. **Eq. 7 的 "remain strongly suppressed" 没有保证。** `w_k ∝ π_k exp(g_k/τ)`，`g` 无界，`τ = 5`，学到的 logit 可以翻转任何先验。除非对 `g` 有界（没写），这句话只是期望。
3. **Refinement（3.5）的设计理由和证据都薄。** (a) `u_xz` 是对速度修正的泄漏积分，`τ_ref = 5 s`：释放后 5 s 修正量衰减到 37%，所以它修不了持久的 root 漂移，只能给出随接触出现的瞬态修正；"retains contact-phase drift corrections across release transitions" 只在几秒内成立。(b) "SE(2)-equivariant" 是构造性质，没有任何实验说明它相对直接回归偏移的好处。(c) 贡献 3 的名字是 "object-aware"，但没有"同样的残差头、不输入物体与接触"的对照。DIP* 上 MPJPE 从 3.94 降到 3.38、HODome 上 7.82 降到 6.28，更像一个通用的有监督姿态校正器在修弱骨干；自家骨干上 MPJPE 只变 0.00-0.07 cm。(d) Root 的收益集中在两个短片段数据集（自家 -1.40 / -1.33 cm，约 20%），三个长数据集是 -0.4 到 -1.3 cm（2.5%-6%），未见被试的 BEHAVE 上为负。
4. **起始阶段。** 3.6.2：前 `W + D = 70` 帧填满后才发出第 0 到 59 帧，即第 0 帧延迟 2.33 s，且前 60 帧用到了最多 69 帧的未来观测。OMOMO 中位时长 5.7 s（171 帧），这 60 帧约占计分帧的三分之一。4.1.1 说 "evaluated causally online from start to finish"，没有把这一段单独说明或单独统计。
5. **`S_0` 是真值**（位置、速度、接触状态），其误差的影响没有评估；Fig. 10 是序列中途对内部状态注入偏移，度量的是回到未扰动轨迹，不是对真值的误差。
6. **可复现性没有改善。** 没有附录。`λ_mar`、`λ_ant`、类别加权、边界高斯宽度、focal 参数、scheduled sampling 日程、训练轮数、`m_t` 与 `c_s` 的标注阈值、接触阈值都没有取值；`L_vel`、`L_traj`、`L_exp`、`L_biman`、`L_ref` 只有文字。模型选择（用哪个 checkpoint、依据什么数据）全文没有一个字，上一稿那句引起争议的话被删掉了，但没有换成明确的说明。
7. **Fig. 1 与正文不一致。** 图中是 "Closed-loop object-state estimation"、`p̂^cl_O`、"internal closed loop"；正文和图注是 "Persistent"、`p̂^int_O`。refinement 现在是贡献 3，在图里只是 (a) 中的一个框，没有对应的面板。
8. **HOI 指标的记号。** Eq. 15 用 `ĥ_s`，方法里这个符号是 refinement 之前的手；发布的物体按 `ĥ^ref_s − ĥ_s` 平移过。按字面算，refinement 会改变 HOI，而 Table 2 里几乎不变，说明实际用的是 refined 的手。需要写清。另外 Eq. 8 的训练损失与 Eq. 15 同形。

## D. 实验部分

相对上一稿的实质改进：

- Table 1 增加了 IMU-HOI (frozen HP)，把人体模块的混淆从 headline 里分了出来，并且在 4.2.1 同时报告了对两行的降幅。
- 新增 Table 6（OMOMO 被试 / 物体隔离，BEHAVE 被试隔离），原来的"联合训练 = 跨数据集泛化"改成了如实的 "Unified Multi-Dataset Joint Training"。
- Table 5 增加了三个非学习参照，Table 3 把交互模块拆成了三行，Table 5 加了 jitter。
- "zero-shot"、"genuine synergy"、"eliminates drift"、"tightly bounded"、"reliably closes every trajectory"、"comfortably real-time" 都删了；4.4.3 末尾加了一句物理边界。

仍然存在的问题，按我认为的严重程度：

1. **headline 对基线的依赖没有解除**（B3-B6）。五集均值由 IMHD²、BEHAVE、HODome 三格主导（基线 46-87 cm），而 B5 表明其中至少一格不稳定。
2. **归因仍然对不上 headline。** Table 5：去掉 object-state 建模，五集 Obj 21.41；去掉 adaptive fusion，20.91；完整 19.28；IMU-HOI (frozen HP) 47.41。两个被命名的核心机制各值 2.1 和 1.6 cm，合计不到差距（28.1 cm）的 14%。差距的大部分来自没有被单独去掉的东西，最可疑的是静止候选和四路先验（B6 的规则参照已经暗示了这一点）。"只给会议方法加一个静止分支"的对照没有做。过渡监督（Fig. 2，贡献 1 的名字里有 "transition-regularized"）仍然只在 "w/o pose & coupling" 这个打包里；refinement 只有开和关。
3. **"w/o object-state mod." 这一行的含义不清。** 图注说它把 3.4.3 换成 "feedback-free frame-wise fusion"，正文说它使"抓握前静止阶段的 Obj 从 <1 cm 跳到 13.8-23.2 cm"。物体没被碰过就偏出十几厘米，说明这个变体连"保持上一帧位置"的递推也去掉了，那它消融的是整个状态递推，不是 Eq. 9 的反馈向量。两者的结论完全不同。
4. **没有随机种子、没有区间。** 全文没有 "seed" 一词。Table 2 里 0.01-0.1 cm 的差异被加粗并写成 "consistently"；Table 3 的 Mean 行靠 0.2-0.6 个点和 0.12 cm 的 HOI 支撑 "best … across all eight metrics"；Table 7 靠 5.02 对 5.01 支撑 "improves every macro-averaged metric"。Fig. 5、6 有 bootstrap 带，表格一张都没有。
5. **贡献 1 在五个数据集上并不一致。** 完整模型在 Table 3 各数据集 8 个指标中取得最优的个数：OMOMO 5、IMHD² 2、BEHAVE 7、HODome 7、PAHOI 1。IMHD² 上 "w/o factorization" 的 Obj（30.65 对 31.71）、HOI、J-Acc、Evt 都更好；PAHOI 上它的五个接触指标更好，而 Obj 最好的是 "w/ IMU-HOI contact"（8.29）。4.3.1 把这写成 "naturally approaches direct classification---trading minor local metric variations"。老实的结论是：因子分解和姿态先验在静止-活动交替频繁的 BEHAVE、HODome 上有效，在另外三个数据集上中性或略负。
6. **未见物体的代价被写轻了。** OMOMO 上 HOI：主划分 8.58，未见被试 10.14，未见物体 13.44。相对主划分 +57%，相对同表的已见物体 +33%。4.5.1 写成 "only a 2–3 cm mesh-free scale gap"。这恰恰是方法不使用 mesh、偏移靠学到的先验这一设计的直接后果，应当正面讨论。
7. **长时程的说法。** Fig. 7(a) 中 IMU-HOI++ 的累积均值从 20 s 的约 13 cm 升到 63.7 s 的 32.8 cm，后 26 s 的平均误差必须在 55 cm 左右；正文写 "stays lowest … with the ball stably cradled"，网格图是骨盆对齐的，看不到全局漂移。误差随时间增长这件事没有任何定量表述（没有分时段统计）。
8. **均值受重尾支配。** Fig. 8 的 IMHD² 例子里 IMU-HOI 是 25.6 cm，数据集均值 83.42；IMU-HOI++ 在五个例子里有四个低于自己的数据集均值。没有中位数、分位数、失败率。
9. **定性图的选择规则仍未声明。** Fig. 4(b) 那条 BEHAVE 序列：IMU-HOI++ 91.1%（数据集 J-Acc 80.5），IMU-HOI 62.9%（同口径 72.5）。Fig. 9 的五个窗口全是基线的失败，小节标题却是 "Failure-Case Analysis"；IMU-HOI++ 自己的失败一例也没有。Fig. 3、5、7、8、10 里的 "IMU-HOI" 是联合微调版还是 frozen HP 版，没有标。
10. **传感器真实性。** body IMU 全部合成，唯一的真实信号是 IMHD² 的物体 IMU；噪声模型的朝向项（1° 偏置、0.01°/√s）被称为 "realistic mid-tier MEMS"，没有引用；共享航向参考是假设，没有讨论磁干扰或航向漂移；加速度由 ±4 帧平滑差分合成，会抹掉拿起和放下的冲击。
11. **基线的训练条件。** 4.1.3：四个外部骨干 "trained from scratch per dataset … without external motion-capture pretraining"。这些方法的常规做法是 AMASS 预训练；BEHAVE、IMHD² 这样的小数据集上从零训练，Root 20-55 cm 的水平很可能反映的是数据量。公平（所有方法同条件）但不代表这些方法的实际水平，需要写明这一限制。
12. **缺失的度量。** 物体旋转误差（3.1 仍写 "forms the 6-DoF object pose alongside `R_O(t)`"）；穿透、接触帧手-表面距离等物理合理性（评估时有 mesh）；按初始化后时间的分解。

## E. 写作与版面

- 术语：人体模块在第 3 节叫 "human motion module"，第 4 节叫 "host"（14 次）/ "backbone"（17 次）/ "HP"；"Stage I–IV" 是训练阶段，而 3.1 的 "four-module cascade" 是另一组四个东西；表里是 "IMUHOI++"，正文是 "IMU-HOI++"；"Joint Acc" / "J-Acc" / "four-class contact timeline accuracy"。
- 长句和名词堆叠明显增多，例如贡献 3："performing SE(2)-equivariant posture-height and contact-gated horizontal velocity residual estimation to reciprocally improve human pose, root, and hand-aligned object tracking across sparse-IMU host backbones"。实验部分多数段落仍以评价性结论收尾（clean / cleanly 5 次，every 8 次）。
- Table 2 超出版心 56.6 pt（编译日志里唯一的 overfull）；Table 2、3、4、5 是 scriptsize 加 0.7-2 pt 的列间距，打印出来难读。
- 摘要、Related Work、Conclusion、参考文献仍是占位。没有局限性段落，而 CVPR 版有。

## F. 我的预判

比 12-11 那一稿明显更稳：上次三位审稿人逐句引用的失实表述基本清掉了，泛化和归因各补了一张实打实的表。预计结论仍是 **Major Revision**，Evidence 从 2 分区间升到 3 分区间。

我认为会决定结果的三件事：

1. 基线：与 CVPR 数字的对账，以及 BEHAVE 上 86.75 对 38.21 这个内部矛盾。偏方法学的审稿人会据此质疑 headline。
2. 归因：被命名的机制各只值 2 cm 左右，静止分支、过渡监督、refinement 的"物体感知"都没有单独的证据。
3. 可信度的基础设施：模型选择未说明、单种子、无区间、无附录。

可能出现分歧的地方：真实传感器是否必须；refinement 算不算一个独立贡献；Table 6 的规模（一个数据集的物体隔离）是否足够。
