# IMU-HOI++ 联合审稿总评（2026-12-23）

## 1. 结论

**四位审稿人一致给出 Major Revision，讨论后没有人改变结论。** 没有人建议拒稿。

- **站得住的部分：** 主结果算得对，增益是真的。即使换成与 IMU-HOI 完全相同的人体运动、不加精化，平均 Obj 仍低 24.1%，HOI 仍低 43.7%。论文里没有写这个比较，应当写进去。
- **挡住接收的部分：** 三项方法贡献中有两项没有单独的证据；主表里的 IMU-HOI 不是完整的前作；核心状态更新式里的 x_s(t) 没有定义。
- **只改文字、只补已有数据，不够。** 四位都明确回答，这样仍是 Major Revision。R2 和 R3 表示，补上第 3.1、3.2 节的实验后会转为 Minor：R2 的条件是主要增益仍然成立，R3 接受增益变小，只要结论跟着结果写。

## 2. 审稿设置与评分

审稿人在隔离环境里运行，只能看到这份 PDF 和前作（正文加补充材料），看不到代码、tex、项目记录和以前的审稿；可以上网，但只允许不含稿件内容的通用检索（已查日志，没有泄露）。四位审稿人先独立写意见，再读彼此的意见和我的事实核查单，写讨论意见。另有一位审计员（GPT sol）只核对数字、符号和引用。

| 审稿人 | 角色 | 模型 | 初评 | 终评 | 新颖 / 严谨 / 证据 / 清晰 / 意义 | 置信度 |
|---|---|---|---|---|---|---|
| R1 | 惯性与状态估计 | GPT（astra） | Major | **Major** | 4 / 3 / 3 / 3 / 4 | 5 |
| R2 | 实验方法 | Claude Opus 5.6 | Major | **Major** | 3 / 3 / 2 / 2 / 3 | 4 |
| R3 | 人物交互、新颖性、与前作关系 | Claude Opus 5.6 | Major | **Major** | 3 / 3 / 2 / 2 / 3 | 4 |
| R4 | 通读、可复现性 | GPT（astra） | Major | **Major** | 4 / 3 / 3 / 2 / 4 | 4 |

讨论中的分数变化：R1 的严谨性从 2 升到 3；R2 和 R3 的清晰度从 3 降到 2，原因是 x_s(t)、基线的物体运动概率等关键定义缺失。

## 3. 决定结论的五个问题

标签含义：**文字** = 只改表述；**补报告** = 用已有数据或配置，不重训；**新实验** = 需要训练。

### 3.1 贡献 1 和贡献 3 没有单独证据（新实验；贡献 1 的消融 4/4 认为不可省，其余对照 3/4）

**贡献 1（姿态先验引导的交互推断）：**
- 前视没有对齐。IMU-HOI 的接触网络是因果的（§4.1.3），IMU-HOI++ 能看未来 10 帧（§3.6.2），而 Evt 的匹配容差正好是 ±10 帧（§4.1.2）。
- 所以 Table 4 的提升同时来自全身姿态、未来帧、过渡监督、概率分解和训练流程，分不开。
- Fig. 4(a) 只说明用接触标签训练过的特征比原始输入更好分，这是必然的。
- 下游作用偏小：Table 5 中，单换物体模块就拿到 67% 的 Obj 增益和 93% 的 HOI 增益；在 HODome 上，再加交互模块几乎没有变化（24.59→24.24，16.61→16.66 cm）。

**贡献 3（物体感知的精化）：**
- 在自己的骨干上，Pos 只变 0–0.07 cm，平均 HOI 只变 0.01 cm，主要改善的是 Root。
- 没有“去掉物体输入”的对照，所以不能说明是物体信息在起作用，而不是多了一个可训练的修正头。

**贡献 2（持久物体状态）：**
- Table 6 把反馈、静止保持、双手闭合一起去掉，仍保留 72% 的 Obj 增益和 77% 的 HOI 增益。
- Fig. 10 测的是“回到未扰动的估计”。一个固定权重、没有反馈的融合也会这样收缩，所以它不能单独证明 Eq. (9) 有用。

**最小实验（R1、R3、R4 认为一个长数据集即可，R2 要两个），前视保持一致：**
1. 去掉姿态特征 b_t。
2. 去掉两个过渡损失。
3. 去掉反馈向量 z_t，保留静止和双手候选。
4. 同容量、没有物体输入的精化头。
5. 不需要训练的一项：对 IMU-HOI 已存的接触概率做 10 帧以内的滤波，再算 Seg 和 Evt。由 R2 提出，R3 认为这是性价比最高的对照。
6. 给 IMU-HOI 的接触网络同样的 10 帧前视。R1 和 R4 提醒：这是改动过的前作，要单独标明，不能当作前作本身。

第 3、4 项有分歧：R2 接受只把结论收窄到“打包机制”和“学习到的精化”，其余三位要求做实验。

### 3.2 主表里的 IMU-HOI 不是完整的前作，正文没有交代（补报告 + 新实验）

- **少了一个训练阶段。** 前作最后有人体与物体的联合微调（前作 Eq. 13）。其补充材料 Table 1 显示，去掉它后 Obj 从 11.31 / 43.97 / 20.90 升到 13.17 / 49.10 / 24.56 cm。本文 Table 1 的基线冻结了人体骨干，没有说明少了这一步。
- **物体运动概率来历不明。** 前作不输出这个量，本文没有说明 Table 4 的 M-F1、J-Acc 和 Fig. 5 的运动曲线是怎么从 IMU-HOI 得到的。
- **静止门没有提。** 前作 §3.2 有一个按静止程度抑制速度和接触的门，本文从未提到，也没说复现里有没有。
- **混合行不清楚。** Fig. 5 中，“IMU-HOI++ w/ IMU-HOI contact”和“IMU-HOI”号称用同一个预测器，曲线却不同（BEHAVE 手部释放斜率 −0.032 对 −0.025）。Table 5 的完整行带精化，两个混合行带不带没有说；若不带，交互模块的 Obj 贡献就从 2.84 cm 降到 1.94 cm。

**最小修改：**
- 补报告：写清运动概率的来源、静止门、混合行是否重训和是否带精化；把“相同人体运动下 −24.1% / −43.7%”写进 §4.2.1。
- 新实验：主表加一行恢复了联合微调的 IMU-HOI，同样跑全序列协议。R1、R2、R3 要求；R4 认为补报告就够。

### 3.3 方法无法复现，核心是 x_s(t)（补报告，4/4 认为不可省）

Eq. (11) 和 Eq. (13) 都用 x_s(t)，全文只有一句 "temporally filtered across active contact segments into x_s(t)"（p. 7）。R1 给出一个自洽的写法，可以直接对照：

x_s⁰ = [(1−η) w_s p̂^{FK,s} + (η/2) p̂^B] / [(1−η) w_s + η/2]，再写明滤波递推、坐标系、分母为零的处理和重置时机。

其余缺口可以压进一张紧凑的配置表：
- 窗口起点的循环网络隐状态如何重建，哪些量重算、哪些量沿用。
- 60 帧训练窗如何提供 10 帧未来输入和窗口末尾的 15 帧预告目标。
- 各损失的定义，窗口内没有接触帧时怎么处理。
- 接触和运动标签的阈值，预测的判定阈值，没有正样本的片段如何算 F1。
- 训练轮数、选模规则、各数据集的测试序列数。
- 方向误差是否进入重力补偿。1° 的倾斜会漏出 0.17 m/s²，是文中 0.04 m/s² 偏置的四倍。

### 3.4 长时稳定性没有总体证据（补报告，4/4 认为不可省，R4 附条件：只要还保留“抑制漂移”的说法）

Fig. 7 是全文唯一画出“相对真值的误差随时间变化”的图，只有一条 47.3 s 的序列，而且画的是**累积均值**。审稿人可以从矢量曲线反推瞬时误差：

| 时间段 | IMU-HOI++ | IMU-HOI |
|---|---|---|
| 前 24 s | 20.9 cm | 34.6 cm |
| 最后 10 s | 48.8 cm | 46.0 cm |
| 最后 5 s | 62.5 cm | 61.2 cm |

R3 和我各自独立反推，结论一致。这条序列到结尾时，两个方法的物体误差已经没有差别。

**最小修改：** 用已存的推理结果，在三个长数据集的全部序列上画瞬时 Obj、HOI、Root 随时间的曲线，附配对区间和序列数。

### 3.5 几处强结论和继承关系要写准（文字）

见第 4 节。最要紧的是 IMHD² 的数字：这是唯一有真实物体 IMU 的数据集，Obj 只降 5.8%（不加精化时 2.5%），正文没有写；HOI 降 28.4%，这个数更能说明问题，也没有写。

## 4. 可以直接改的地方

页码为论文印刷页码。每条都对照 PDF 核实过。

| # | 位置 | 现文 | 问题 | 建议 |
|---|---|---|---|---|
| 1 | p. 10 §4.2.1 | "13%–30% below the strongest external baseline" | **数字错误**，Table 1 算得 15.4%–29.6% | "15%–30% below ..." |
| 2 | p. 10 §4.2.1；p. 14 §4.4.2 | "feedback-free three-branch fusion"；"feedback-free fusion" | 前作 Eq. (7) 从上一帧融合位置积分；本文 p. 4 的说法才准确 | "three-branch fusion whose FK experts and gate do not observe the fused state" |
| 3 | p. 10 §4.2.1 | "IMU-HOI's unconstrained gating collapses onto its open-loop inertial branch under sparse contact" | 与 p. 7 "a gate biased by a contact prior" 和 p. 12 "high-recall inertial contact" 矛盾；“塌缩”没有数据 | 给出门控权重均值，否则只写误差数字 |
| 4 | p. 4 §3.1 | "from raw inertial signals alone" | 前作还输入中间运动量；本文 p. 2 写对了 | "from inertial signals and regressed velocities" |
| 5 | p. 7 §3.4.1 | "Beyond the per-expert offset supervision of IMU-HOI" | 前作 Eq. (12) 已有直接监督手物相对位姿的损失 | "IMU-HOI supervises per-hand offsets and the hand–object relative pose. We apply the hand-relative error to the recursive internal state, so its gradient reaches both experts, the gate, and the mechanisms of Section 3.4.2 through the unrolled recursion." |
| 6 | p. 8 §3.5 | "Directly regressing planar position offsets breaks SE(2) equivariance and snaps back ..." | **前半句不成立**：在航向系回归再旋转回去就是等变的 | "A memoryless planar offset snaps back to the baseline root upon release." |
| 7 | p. 7 §3.5 | "motion discrepancy against a stationary or inertially tracked object exposes horizontal root slip" | **与 Eq. (12) 矛盾**：物体静止时 ν_t→0，不做水平修正 | "the velocity discrepancy between the grasping hand and the inertially tracked object exposes horizontal root slip" |
| 8 | p. 8 §3.5 | "local articulation and vertical root height ... are instantaneously observable" | 重力给竖直方向，不给高度；这里靠的是学到的先验 | "... can be estimated from the current frame under the learned pose prior ..." |
| 9 | p. 6 §3.3；p. 5 Fig. 1 图注 | "dashed inset in Fig. 1(b)"；"transition supervision (dashed)" | **图里没有这个内容** | 改为只引 Fig. 2，图注删 "(dashed)" |
| 10 | p. 5 Fig. 1(a) | 物体 IMU 的连线汇入 Motion reconstruction 的输入线 | 与正文“人体重建只看身体 IMU（Fig. 1(a)）”矛盾 | 物体 IMU 只连到交互状态和物体状态 |
| 11 | p. 13 §4.3.2 | "eliminates false-positive chatter" | Fig. 4(b) 在 11.6–12.8 s 仍有右手误报 | "reduces contact switches from 89 to 12, against 8 in the ground truth" |
| 12 | p. 13 §4.3.3 | "stems directly from our pose-prior-guided interaction module rather than downstream trajectory supervision" | 第四阶段中交互模块也受物体损失训练；对照只排除了物体模块 | "stems from the interaction module, not from the object-state module"；同段补手部起始斜率 1.0× / 0.9× / 1.4× |
| 13 | p. 13 §4.3.4 | "premature 1 s grasp truncation and mid-grasp flicker trigger steep error growth (5.6–9.4 cm)" | BEHAVE 提前 30 帧释放只增 3.1 cm，推迟 30 帧反而增 4.0 cm | 两个数据集分开写：提前释放 9.4 cm（OMOMO）和 3.1 cm（BEHAVE）；翻转 18% 接触帧 5.6–6.6 cm（图上读数，请换成准确值） |
| 14 | p. 16 §4.5.1 | "only a 2–3 cm mesh-free scale gap" | 相对 Unseen-S，Obj 差 1.27–1.99 cm，HOI 差 2.00–3.30 cm；也不能归因于尺度 | "+1.3 to +2.0 cm Obj and +2.0 to +3.3 cm HOI over the seen-object clips" |
| 15 | p. 16 §4.5.1；p. 17 §5 | "Similar gains hold ..."；"The overall advantage persists on unseen subjects ..." | BEHAVE 新受试者的 Root 变差（17.19→17.73 cm），未提 | 写明是 Obj 和 HOI，并补一句 Root |
| 16 | p. 16 §4.5.2 | "matching single-domain accuracy on larger OMOMO and BEHAVE benchmarks" | OMOMO Root 升 9.7%，BEHAVE HOI 升 4.8% | "changing OMOMO and BEHAVE by at most 0.8 cm" |
| 17 | p. 9 §4.1.3 | "official 30 fps online architecture" | TransPose 和 GlobalPose 的原文都是 60 fps | "official online architecture, run at 30 fps"，并列出各方法的前视 |
| 18 | p. 10 §4.2.1 | "closely matches physics-optimized GlobalPose* elsewhere" | 其余四个数据集高 8%–12% | "stays within 0.4 cm of GlobalPose* elsewhere" |
| 19 | p. 10 §4.2.1 | IMHD² 只写合成与真实的差 | 没有写相对 IMU-HOI 的结果 | 补 "(−5.8% Obj, −28.4% HOI)" |
| 20 | p. 1 §1 | "Under these conditions IMU-HOI degrades markedly" | 没有给证据；IMHD² 的全序列误差（33.68 cm）反而低于短片段（43.97 cm），虽然两表条件不同 | "its Seg-F1 drops from 61.8% on short OMOMO clips to below 8% on the three minute-long benchmarks (Table 4)" |
| 21 | p. 1 摘要 | "a fixed 0.33 s lookahead"；"lowest root translation error on every benchmark" | 第一帧要等 2.3 s；DIP* 用的是真值根位置 | "0.33 s steady-state lookahead"；加 "among translation-estimating methods"（正文和结论已这样写） |
| 22 | p. 11 §4.2.2 | "Obj decreases monotonically across TIP*, GlobalPose*, TransPose*, ..." | 只对接上我们模块之后的行成立 | 加 "with our modules attached" |
| 23 | p. 10–11 §4.2.2 | （没有提前作的即插即用实验） | 前作 Table 4 已在 DIP、TransPose、GlobalPose 上做过，审稿人会认为本文重复计功 | 加一句：前作在短片段上接过三个宿主，本文扩展到四个宿主、五个数据集和在线协议，并加入精化 |
| 24 | p. 7 §3.4.2 | （没有提前作的静止门） | 前作 §3.2 有这个机制，不提会被认为隐去了前作内容 | 加一句：前作在静止时衰减速度和接触，这里用独立的位置候选保持状态 |
| 25 | p. 9 §4.1.1；p. 1 页脚 | "PAHOI [24], denoted PAHOI"；"received XX, 2023; revised XXX, 2024" | 笔误；模板残留 | "PA-HOI [24], denoted PAHOI"；更新日期 |

**需要解释的数字（审稿人一定会算）：**
- **IMHD² 的 M-F1 = 70.2。** 按定义有接触就有运动，而手部 F1 是 90.6 / 96.1，Fig. 4 又说 IMHD² 几乎没有非接触帧。若按帧合并计算，这组数会推出物体最多只有 39% 的帧在动，与上面矛盾。需要写明按片段平均和没有正样本时的约定。
- **四组只在正文出现、没有表格的数字：** 静止段 Obj（< 1→13.8–23.2 cm）、双手 HOI（约 +4 cm）、IMHD² 分工况（+8.5 / +24.6 cm）、合成物体 IMU（+1.12 / +1.27 cm）。一张小表即可。
- **Table 6 各行是否含精化。** PAHOI 上非学习的 FK-Latch 是 8.93 cm，低于我们不加精化的 9.78 cm。

**篇幅：** 现在是 19 页，还没有作者简介。[第三方投稿指南](https://manusights.com/blog/ieee-transactions-on-pattern-analysis-and-machine-intelligence-formatting-requirements)（2026-12-15 核对过官网）写 TPAMI 投稿上限 18 页，含参考文献和作者简介，定稿超过 12 页后每页 220 美元。官方页面我没能打开，投稿前请核实。如果属实，补材料的同时还要压缩篇幅。

## 5. 不采纳或降级的意见

| 意见 | 提出者 | 处理 |
|---|---|---|
| IMU-HOI 在 PAHOI 上比它自己的惯性支路还差 | R2、R3，也包括我的初读 | **撤回。** Table 6 的 IMU-only 用的是新模块输出的速度，不是 IMU-HOI 的惯性支路 |
| Fig. 9 的 2.5–6.9 cm 远好于均值 16 cm，是挑选的 | R3 | **比较不成立。** 五格中三格来自 OMOMO，均值是 8.58 cm；只有 (e) 适用 |
| 归一化体形后物体保持原尺寸 | R3 | 论文没有这样说，只能算“没有交代” |
| 连续流式运行的 IMU-HOI 就不会有窗口回声 | R2、R3 | 合理但没有证据，两人都已撤回或软化 |
| 融合只是软约束，不能保证静止和双手闭合 | R1、审计员 | 数学上对，属于措辞问题，不影响结论 |
| p. 8 对 Eq. (2)、(13) 的引用有误；"doubles" 不准确 | 审计员 | 不成立；2.16 倍写成 "doubles" 没有问题 |
| 采集七个真实 IMU 的数据 | R2、R3 初评 | **四人一致认为这次修改不需要** |
| 全因子消融、所有表格多种子、留一数据集、在每个宿主上接前作融合 | 部分初评 | **四人都没有列为接收条件** |
| 标题只有 "IMU-HOI++" | R3 | 属于偏好，不影响决定 |

## 6. 建议的顺序

**先做，不需要训练：**
1. 改第 4 节的 25 处。
2. 写出 x_s(t) 的公式，加一张配置表。
3. 把“相同人体运动下 −24.1% / −43.7%”写进 §4.2.1。
4. 用已存结果补四样：长时误差曲线、分工况小表、IMU-HOI 接触概率的滤波对照、Table 5 四行统一不加精化。

**再做，需要训练（一个长数据集起步）：**
1. 等前视下去掉 b_t；去掉过渡损失。
2. 没有物体输入的精化头。
3. 去掉 z_t。
4. 带联合微调的 IMU-HOI；接触网络加 10 帧前视的对照。

如果只能做一项，做“等前视下去掉 b_t”。它对应第一项贡献，也是四位审稿人都点名的缺口。

## 7. 我补充的一点（没有审稿人提出，不影响决定）

物体静止后再被抓起时，方法把物体重新对齐到已经漂移的手，而不是用位置已知的静止物体去校正人体根位置。结论又说物体误差主要继承根漂移。懂状态估计的审稿人可能会问：静止物体为什么不当作路标使用。可以在结论的后续工作里用一句话点到。

## 8. 证据范围

- 所有批评只依据 PDF（2026-12-21 14:09 生成，19 页，SHA-256 前 16 位 `566c0fcca29eaa75`）和前作正文及补充材料，没有打开 tex、代码、配置和实验目录。因此“没有交代”只表示论文里没写，不表示没有做过。
- Fig. 5、6、7、10 的数值有一部分是从图上读出或由矢量曲线反推，属近似值。
- 60 fps 的说法核对过公开资料：[TransPose](https://arxiv.org/pdf/2105.04605)、[GlobalPose](https://arxiv.org/html/2505.05010)。
- 哪些要求可能已有现成实验，见 `author_side_notes.md`。那份材料来自项目记忆，没有用于本总评。
- 复算脚本在 `checks/`，各轮意见原文在 `reviews/` 和 `discussion/`，我的独立初读在 `AE_independent_reading.md`。
