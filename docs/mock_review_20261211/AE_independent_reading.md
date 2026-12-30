# AE 独立阅读记录（写于看到三份审稿意见之前）

范围：只依据 `packet/` 内的稿件（2026-12-11 重编 16 页 PDF + tex）和 CVPR 前作 PDF。
摘要 / Related Work / Conclusion / 参考文献为已知占位，不计入问题。

每条格式：位置 → 问题 → 审稿人会要求什么。

## A. 与会议版的关系

**A1. 会议方法的数字在两篇论文里对不上，且稿件没有一句解释。**
CVPR Table 2：IMU-HOI 在 OMOMO 上 Obj 11.31 / HOI 17.44 / Trans 11.07。本稿 Table 1：IMU-HOI 在 OMOMO 上 17.17 / 14.64 / Root 7.17，
而 IMU-HOI++ 是 11.46，与 CVPR 报告的前作数字（11.31）持平。基线也变了：GlobalPose* OMOMO Obj 39.31 → 18.91，TransPose* 32.09 → 26.24。
BEHAVE / IMHD² 从"5-10 s 随机裁剪"换成"整段在线"。OMOMO 两版都是短片段，变化无法用序列长度解释。
→ 必须有一段"相对会议版的协议变更"（噪声模型、在线滑窗、标签、指标定义、零体型模板、基线复现方式），
最好再给一张在会议版协议下的对照表。否则读过 CVPR 的审稿人第一反应是"前作被削弱、新方法其实没超过前作报告值"。

**A2. 对 IMU-HOI 的定性描述与 CVPR 原文不符。**
稿件反复称 IMU-HOI 为 open-loop / stateless / "unconstrained fusion gate" / "lacks explicit static locking"（Intro 第 5 段、3.1、4.2.1、4.2.3、4.4.2、4.4.4）。
但 CVPR Eq.(7) 的 IMU 分支就是在"上一帧融合位置"上递推；CVPR Eq.(8) 的 gate 是 softmax((z+β log π)/τ)，与本稿 Eq.(8) 同形（只是三路变四路）；
CVPR 3.2 有 object-stationarity gate，3.4 有 FK 平滑和 HOI loss；CVPR Intro 自称 "This closed-loop design"。
而且 4.4.4 里 IMU-HOI 会出现 59 帧"回声"，本身说明它有被存储并复用的状态，"stateless" 自相矛盾。
→ 把新颖性精确收窄为：FK 专家与 gate 接收上一帧融合状态的反馈；四路先验（静止分支 + 分解出的 p_m）；每只手独立专家；双手闭合；rest lock 等。
对 Eq.(8) 明确写"沿用 [imuhoi2026] 的先验调制形式并扩展为四路"。

**A3. 扩展量足够，风险在交代继承部分。** 人体模块、quasi-rigid FK 参数化、gate 公式、X* 基线构造、plug-in 实验形式都继承自 CVPR；稿件只在 3.2 和 3.4.1 各提一次。

## B. 实验（权重最大）

**B1. 没有真实 IMU 的端到端验证。**
4.1.1：七个传感器里只有 IMHD² 的物体 IMU 是真实数据，所有 body IMU 都是合成的。"zero-shot real object-IMU"（4.1.1、4.2.1、4.3.1、4.5.1）用词不当：
训练和测试是同一数据集的序列，只是一个传感器从合成换成真实，属于单传感器 sim-to-real。IMHD² 上 M-F1 只有 70.2（其余数据集 92-98），
恰好是最依赖物体 IMU 的输出，稿件没有讨论。噪声模型中朝向为 1° 偏置 + 0.01°/√s 随机游走，对真实九轴 IMU 的航向误差、磁干扰、
人体与物体 IMU 之间的航向对齐偏乐观；加速度噪声是否包含朝向误差引起的重力泄漏没有说明。
→ 必须：真实 7-IMU 采集的结果（定量最好，至少定性）；航向偏差 / 噪声强度扫描。稀疏惯性动捕的 TPAMI / TOG 论文都有真实数据。

**B2. 在测试集上做模型选择。**
4.1.4："Under the two-way split ... monitor fixed 60-frame held-out windows for stage handoffs and early stopping"。两路划分下的 held-out 就是测试集。
rest-lock 阈值、β、τ 等超参在哪里调的也没写。→ 三路划分，或至少报告固定 epoch 的结果并说明差异。

**B3. 没有未见受试者 / 未见物体的评估，却声称泛化。**
4.1.1：80/20 sequence-level 划分，同一受试者、同一物体同时出现在训练和测试（OMOMO 官方按受试者划分）。方法是"无 mesh、学习抓取偏移"，
最该回答的问题就是没见过的物体行不行。4.5.1 把"五数据集联合训练、各自测试集评估"称为 cross-dataset generalization，并写
"learns transferable interaction priors rather than dataset-specific heuristics"，证据不支持这个结论。
→ leave-one-dataset-out，或至少一个 unseen-object / unseen-subject 划分。

**B4. 被列为贡献的组件没有隔离消融。**
- 交互状态模块：4.3.1 标题是 "Ablation of Pose Priors and Contact Factorization"，Table 3 却只有"整模块替换"一组对比。
  pose prior b_t、p_m·p_{s|m} 分解、过渡监督（endpoint / ordering / consistency / anticipation）、hard-negative 加权、耦合线索都没有单独去掉过。
- 物体模块：Table 5 只有两个打包消融（"w/o adaptive fusion" 同时去三项；"w/o object-state mod." 同时去 feedback、rest locking、bimanual closure、hand filtering 四项）。
  标题级概念 closed-loop feedback 从未被单独去掉；手工规则（rest-lock 阈值、α-β 滤波、迟滞）与学习部分的贡献无法区分。
  Λ（reach quantiles）、Eq.(19) 的 v_init、旋转描述子 β_s、内部态与发布态解耦都没有证据。
- Refinement：只有 "w/o Ref."，缺"同容量但不输入物体状态"的对照，无法证明增益来自 object-aware。自家骨干上 MPJPE 只改善 0-0.07 cm，主要是 Root。

**B5. Table 4 的 swap 存在混淆变量。**
带 "IMU-HOI object" 的两行同时带着"与物体损失联合微调的人体模块"（4.4.1 自己写了 "co-fine-tuned human drift"），带 "Our object" 的两行用冻结人体模块。
Table 1 中 IMU-HOI 的 Root 是 65.84 / 26.67 / 39.31（本文 21.57 / 16.19 / 20.19），而 Obj 受 Root 下界限制。物体模块的效应与"是否冻结人体模块"纠缠。
→ 加一行"IMU-HOI 不做联合微调（冻结人体模块）"。同理 66.9% 里有多少来自"不再联合微调"需要拆开。
另外 "genuine synergy" 用词不成立：27.35 → 26.12 明显是次可加的（单换交互 -30.8，单换物体 -59.4，两者都换 -60.6）。

**B6. "four-branch static-hold IMU-HOI" 从未定义。**
4.4.3 和 Fig. 9 caption 使用这个变体，图例却标成 "IMU-HOI"。"To factor out trivial rest drift" 等于承认三分支 IMU-HOI 在长序列上的大量误差是平凡的静止漂移。
→ 审稿人会要求把四分支版本放进 Table 1 / Table 4 作为更公平的基线。Fig. 9(f) "static-gate freeze" 展示的是作者自己构造的变体的失败（CVPR 版没有静止门）。

**B7. 基线偏弱、偏窄。**
除自家前作外，全部是"姿态估计 + 学习的物体速度积分"，在分钟级序列上是米级漂移（IMHD² 上 270-354 cm）。
缺最自然的非学习基线：接触起始时用当前估计冻结 d_s = R_O^T(p_O - h_s)，抓握期间按 Eq.(5) 刚性传播，释放后静止（加 ZUPT），分别用预测接触和 GT 接触。
它直接回答"学习的 FK 专家 + gate 比几何闭式解多带来什么"。还应讨论从人体运动推物体的工作（Interaction Replica、Object Pop-Up、ECHO）以及视觉 HOI 方法在 BEHAVE 上的精度量级。

**B8. 没有任何统计可靠性信息。**
所有表都是单次运行，无种子、无方差、无置信区间；大量加粗差异在 0.02-0.5 cm（Table 2：37.76 vs 37.74、23.80 vs 23.76；Table 3 PAHOI 8.40 vs 8.41）。
→ 多种子 + 序列级 bootstrap 区间 + 配对检验；差异在噪声内的不加粗。

**B9. 在线协议的三处细节影响公平性。**
(i) 3.5.2：首窗 warm-up 在收到 W+D=70 帧后一次性发布第 0-59 帧。OMOMO / PAHOI 的中位长度是 171 / 198 帧，约三分之一被评估帧不是在 0.33 s 延迟下产生的；"fixed-latency" 只在稳态成立。
(ii) 4.1.2：IMU-HOI / IMU-HOI++ 在 [0, T-D) 上评估，基线是否用同一帧集合没有写。
(iii) 各基线的 lookahead 是否与本文一致没有写。此外全文用 "causal"，而实质是 10 帧 fixed-lag。

**B10. 绝对精度与若干表述不符。**
分钟级数据集上 Obj 21-32 cm、HOI 16-17 cm。Table 2 中给了 GT root 的 DIP* 插件版在 IMHD² / BEHAVE 上 Obj 仍有 26.18 / 16.20 cm，
所以 4.2.2 的 "eliminates object-side drift down to the host root floor" 不成立。三个长数据集上 Seg-F1@50 为 37-45、Event F1 为 23-35，
与贡献 2 的 "accurate, temporally coherent contact segmentation" 不符。
→ 给出按 regime（静止 / 单手 / 双手 / 无接触运动）分解的 Obj、HOI 和时间占比，说明剩余误差来自哪里。

**B11. 接触与运动标签的定义和质量。**
4.1.1：标签由作者离线生成（物体运动学 + 掌面到表面距离），阈值和迟滞没有给。3.3.1 把接触定义为"手作用于运动中的物体"（c 蕴含 m），静态握持算非接触，
这与读者理解的物理接触不同，且 HOI 指标只在这些帧上计算。Fig. 5 的 GT 虚线显示运动事件前后 1 s 内 GT 自身频繁翻转
（HODome motion-offset 后 30 帧 GT 均值回到约 0.6），说明标签碎片化，Seg / Event 指标的可靠性存疑。
训练依赖由 mesh 生成的标签，贡献 1 的 "mesh-free in both training and inference" 表述过强。

**B12. 零体型模板。** 4.1.1：所有序列重定向到 β=0 的中性体型。物体轨迹是否相应处理没有写，GT 的手-物相对几何可能与真实不一致；实际部署需要受试者骨架标定，稿件未讨论。

**B13. 没有本文方法的失败案例。** 4.4.3 标题是 "Failure-Case Analysis"，六个案例全是基线失败、本文成功。手以外的接触（BEHAVE 的背包、坐、踢、抱球）不在五个 regime 内；
rest lock 在匀速平移 / 缓慢推拉下会误锁，均未讨论。局限性只有 4.4.3 末尾一句话。

**B14. 初始状态 S_0。** 3.1 要求 GT 姿态、根位置、物体位置、接触状态和首窗速度。真实使用中如何获得、对初值误差是否敏感，只有 Fig. 10(b) 间接覆盖。

**B15. 4.5.2（LSTM vs Mamba-2）。** W=120 的 LSTM 在 6 项中 5 项优于默认的 W=60，与"选择 W=60"的叙述不完全一致。
Table 7 的 steady-state 数字（28.30 / 16.66 / 21.67）与 Table 4 的 Mean（26.12 / 16.52）口径不同，容易被当成不一致。该实验与主线关系弱。

**B16. 效率。** 12.1 ms / 帧依赖 RTX 4080 SUPER + CUDA Graph；每发布一帧重算 70 帧窗口；没有 CPU 数字。
实测比 IMU-HOI 慢约 2 倍（12.1 vs 6.2 ms），而文中强调 "adding only 25% parameters and 27% compute"。

## C. 方法表述

**C1. 无法复现。** 全文没有任何超参数值（β、τ、λ_mar、λ_aux、τ_bi、τ_rot、τ_acc、Δτ_s、τ_on / τ_off、α_f / β_f、Δτ_v、Δk、w_{s,t}、focal 参数、高斯 σ、学习率衰减、epoch、batch、课程进度）；
各编码器结构没有给（"bounded-lookahead window encoder" 是否双向？）；"multi-scale intensity summaries" 未定义；无附录，未承诺开源。

**C2. 记号。** Eq.(20) 的 HOI 指标用 ĥ_s(t)，在方法里它表示 baseline anchor，发布结果应对应 ĥ^ref_s。p̄_s = clip(p_s / p_m) 与 p_{s|m} 恒等却绕了一圈。
β 同时是 gate 超参、描述子 β_s(t)、滤波增益 β_f；τ 同时是温度、τ_bi、τ_rot、τ_acc、τ_on、Δτ_s、Δτ_v。"hand anchor" 是腕关节还是掌心没有定义（手部没有 IMU）。

**C3. 因果性。** 3.1 称物体模块 "steps causally"，但它的输入（ĉ_t、v̂_O、ĥ_s）已经包含 10 帧未来信息。

**C4. 自相矛盾的措辞。** 4.2.2 的 "creates a positive feedback loop" 与 3.4.4 的 output-only readout（明确不反馈）矛盾。

**C5. 动机与证据脱节。** Intro 第 4 段强调全身姿态能在物体加速之前预示交互。Fig. 5 中 onset 的斜率比是 1.0×、0.9×、1.4×，过零时刻与纯惯性预测器几乎相同；
改善集中在 release 和误报底噪。anticipation head 没有消融。

**C6.** Eq.(4) 的 L_ec 以 sg(p_t) 而不是 GT 为目标，理由未说明。

**C7. "6-DoF"。** 朝向直接取自物体 IMU，没有被估计，也没有朝向误差指标；还隐含 IMU-物体安装对齐标定。

**C8. 复杂度与密度。** 五个候选 + 先验 + gate + pair gate + fold + rest lock + 迟滞 + α-β 滤波 + reach quantiles + v_init + replay + 内外两套状态。
技巧多而单项证据少；3.3-3.5 长句和多层括注密集，读者很难分清哪些是核心机制。

## D. 数字核对

**逐项验算通过：** 66.9% / 69.5% 及 59.41、19.65、42.57、13.00；Root 15%-28%；68.5% / 70.8% 及 Table 4 全部 Mean；Table 6 全部宏平均；
10.8M 与 0.98 GFLOPs 的分项和；2.42 / 0.88 / 1.64 / 0.56；5.57；Fig. 5 斜率比 1.2-2.2× 与 1.1-2.8×；kNN 增益 0.13-0.21；
Fig. 4(b) 的 62.9% / 89 与 91.1% / 12；Fig. 7 的 32.8 与 53.5 vs 33.7；Fig. 8 的 16.5-21.8；Fig. 9 的 30.2-58.3 → <0.1-7.9；Fig. 10 全部数值；Fig. 6 的 2.57、8.01-9.40、1.45、3.96。

**对不上或易被质疑：**
1. 4.2.2 "systematically improve root-aligned pose"：TransPose* 在 IMHD² 上 MPJPE 4.47 → 4.58 变差。
2. 4.3.4 "5.6-6.6 cm at 20% flipped frames"：Fig. 6 最后一个点在约 18%。
3. 4.5.3 "25% parameters" 实为 +25.6%；"2.7×" 实为 82.7 / 30 = 2.76。
4. 4.3.1 把 HODome 归入 "dominated by clean steady grasps"，但它是分钟级数据集且 Seg-F1 只有 45.4。
5. OMOMO 上换成更好的接触后 HOI 反而变差 0.30（8.28 → 8.58），HODome 也变差 0.08，正文未提。
6. Fig. 8 的 IMHD² 示例序列上 IMU-HOI 为 25.6 cm（数据集均值 83.4），"loses loop closure" 在该例上偏强。
7. Fig. 7(b) 中 "Our interaction + IMU-HOI object"（76）比 IMU-HOI（64）更差，正文未提。
8. Fig. 8 的 IMHD² GT 轨迹呈明显锯齿，GT 质量需要说明。
9. Fig. 3 各格相机缩放不一致（正文称 "auto-zoom"），跨方法比较困难。
10. 4.2.1 称本文 MPJPE 与 GlobalPose* "closely competitive"：五个数据集中四个落后 8%-12%。

## E. 占位部分上线前必须满足

摘要；关键词（现在是另一篇论文的）；Related Work 需覆盖稀疏惯性动捕、视觉与多模态 HOI capture、从人体运动推物体、可穿戴 HOI、惯导零速约束、接触估计；
Conclusion 与独立的 Limitations 小节；三个 TODO 引用。
