# 修改对照：二（两个包）与三（对会议版的三处表述）

草稿在 `docs/revision_ot_packages_20261217/draft/` ，`latex/` 没有改动。重新生成： `python docs/revision_ot_packages_20261217/build_draft.py` （每条替换要求在当前稿件里恰好匹配一次，稿件变了会直接报错）。

基准文件（生成时的 `latex/` ）：

| 文件 | 修改时间 | sha256 前 12 位 |
|---|---|---|
| `latex/main.tex` | 2026-12-16 15:32 | `a2f870de5fd8` |
| `latex/sec/Introduction.tex` | 2026-12-16 22:50 | `d01db1ad39fb` |
| `latex/sec/method.tex` | 2026-12-16 22:50 | `b3b099669990` |
| `latex/sec/experiments.tex` | 2026-12-17 20:10 | `2eca0606c67d` |

## A. 逐句替换（已应用到草稿）

### I-1　[三]　`latex/sec/Introduction.tex:7`　"short clips" 与 "open-loop"（引言第 3 段）

原文：

```latex
Our preliminary system, IMU-HOI~\cite{imuhoi2026}, demonstrated the feasibility of purely inertial HOI capture on short clips by estimating hand--object contact probabilities and adaptively fusing hand-kinematic and inertial object estimates. However, under realistic time-correlated sensor noise and uninterrupted minute-long online sequences---spanning repeated grasping, carrying, placing, and regrasping---such open-loop, co-fine-tuned estimation degrades markedly as low-frequency inertial drift accumulates across regime transitions and object-loss gradients perturb long-horizon root tracking.
```

改为：

```latex
Our preliminary system, IMU-HOI~\cite{imuhoi2026}, demonstrated the feasibility of purely inertial HOI capture by estimating hand--object contact probabilities and adaptively fusing hand-kinematic and inertial object estimates, with quantitative evaluation on clips of 5--10\,s. Uninterrupted minute-long online sequences under realistic time-correlated sensor noise---spanning repeated grasping, carrying, placing, and regrasping---expose two error sources that such clips keep small: low-frequency inertial drift accumulates across regime transitions, and the object-loss gradients of human--object co-fine-tuning perturb long-horizon root tracking.
```

理由：会议论文 4.1 节的原话是定量评测在 5–10 s 片段上（OMOMO 约 5 s，IMHD²/BEHAVE 裁成 5–10 s），同时它在 4.2 节展示了未裁剪 BEHAVE 的定性结果，所以把 "on short clips" 限定为定量评测的片段长度。"open-loop" 删除：会议版 Eq. (7) 的惯性分支在上一帧融合位置上递推，引言自称 closed-loop design。后半句改成本稿 Table 1 能支撑的事实：长序列在线协议放大了两种误差（惯性漂移、联合微调对根轨迹的扰动）。

### I-2　[三]　`latex/sec/Introduction.tex:11`　"open-loop" 与 "stationary rest constraints"（引言第 5 段）

原文：

```latex
Although IMU-HOI fuses hand-anchored forward kinematics (FK) with inertial integration, it predicts hand--object offsets and regime weights open-loop without feedback from previously estimated object states or stationary rest constraints, allowing residual velocity drift to accumulate over minute-long online sequences. In contrast, distinct interaction regimes
```

改为：

```latex
IMU-HOI fuses hand-anchored forward kinematics (FK) with inertial propagation through a contact-gated three-branch rule. Its offset predictors and gate read hand kinematics, inertial signals, and contact probabilities but not the object trajectory they produce, and whenever no hand is in contact the fused position follows the integrated velocity, so residual velocity error accumulates over minute-long online sequences. Yet distinct interaction regimes
```

理由：只写会议论文和被评测权重都成立的事实：(1) FK 头和 gate 的输入里没有已估计的物体轨迹（会议 3.4 节：FK 头读手部运动学与物体朝向，gate 读物体 IMU 特征；代码里 FK 头读本手位置、接触概率、物体与前臂 IMU、回归速度，gate 读接触概率、回归速度、物体加速度）；(2) 三分支融合在无手接触时把权重交给惯性分支（会议论文原话 "no-contact naturally shifts weight to the IMU branch"），位置由速度积分得到。不再说前作"没有静止约束"，也不评价它的 stationarity gate，因此与会议 3.2 节不冲突。

### I-3　[二]　`latex/sec/Introduction.tex:11`　引言里对物体状态估计的介绍改成两个机制各一句

原文：

```latex
Based on this principle, we propose \emph{persistent object-state estimation}, which maintains a persistent internal object trajectory via autoregressive state feedback and leverages forearm--object relative rotations to track grasp adaptations. Extending prior-guided gating to four physical regimes, an adaptive expert fusion mechanism combines decoupled per-hand FK experts, bimanual geometric closure, inertial propagation, and static-hold anchoring for long-horizon stability.
```

改为：

```latex
Based on this principle, we propose \emph{persistent object-state estimation}, which maintains an internal object state and advances it through two mechanisms. \emph{Physical-prior-guided adaptive expert fusion} extends the prior-guided gating of IMU-HOI to the four physical regimes of the factorized interaction state and trains the per-hand FK experts and the gate through the fused state. \emph{Autoregressive state feedback with regime constraints} returns the estimated state to the experts and the gate, holds it in place while the object rests, and closes the kinematic chain when both hands grasp, suppressing drift over long horizons.
```

理由：原句把双手闭合和静止保持列在 adaptive expert fusion 名下，与消融分组相反（这两项在 "w/o object-state mod." 那一行里被去掉）；相对旋转被单独点名成一个小点。改后每个包一句，小点只作为包的动作出现。"decoupled per-hand FK experts" 不再写成新设计：会议版 3.4 节与代码已经是每手一个递归 FK 头。

### E-1　[三]　`latex/sec/experiments.tex:158`　"open-loop three-branch fusion"（4.2.1 主结果）

原文：

```latex
yet open-loop three-branch fusion still drifts substantially on minute-long sequences.
```

改为：

```latex
yet its three-branch fusion, which integrates the regressed velocity whenever no hand is in contact, still drifts substantially on minute-long sequences.
```

理由：删去 "open-loop"，换成漂移的机制本身：三分支融合在无手接触时走惯性分支。

### E-2　[二]　`latex/sec/experiments.tex:361`　Table 5 表注：用小节的原话说明每一行去掉了什么

原文：

```latex
bottom: learned ablations, where ``w/o object-state mod.'' replaces Section~\ref{sec:ot_state} with feedback-free frame-wise fusion and ``w/o adaptive fusion'' replaces Section~\ref{sec:ot_fusion} with a single shared FK predictor weighted directly by $\boldsymbol{\pi}_t$ (best learned in \textbf{bold}).
```

改为：

```latex
bottom: learned ablations, each removing one mechanism of Section~\ref{sec:ot}. ``w/o state feedback \& constraints'' removes Section~\ref{sec:ot_state}, namely state feedback, the rest hold, and bimanual closure, so that the learned gate fuses the two FK experts and inertial propagation under the three-branch prior of~\cite{imuhoi2026}; ``w/o adaptive fusion'' removes Section~\ref{sec:ot_fusion}, using one shared FK predictor for both hands, fixed weights $\mathbf{w}_t=\boldsymbol{\pi}_t$, and no fused loss~\eqref{eq:hoifused} (best learned in \textbf{bold}).
```

理由：原表注说这一行 "replaces Section 3.4.3 with feedback-free frame-wise fusion"，读者无从知道静止候选和双手候选也被去掉了。改后两行各对应一个小节，去掉的内容与代码开关一致（v2n_wo_state：无反馈 / 无相对旋转 / 无滤波 / 无静止候选与静止门 / 无闭合，三路先验为会议版的 [p_L, p_R, 1-max]；v2_armrot_biclose：共享 FK 预测器 / 固定权重 π_t / 无融合态 HOI 损失）。

### E-3　[三]　`latex/sec/experiments.tex:427`　"open-loop object drift"（4.4.1 模块互换）

原文：

```latex
but remains limited by open-loop object drift, whereas
```

改为：

```latex
but leaves the drift of three-branch fusion in place, whereas
```

理由：删去 "open-loop"。这一行保留的是 IMU-HOI 的物体模块，漂移来自它的三分支融合。

### E-4　[二]　`latex/sec/experiments.tex:431`　Table 5 的解读：每个包对应它管的 regime

原文：

```latex
Between the learned ablations, IMU-HOI++ outperforms both variants on every benchmark and metric with distinct regime roles: removing persistent state modeling (\emph{w/o object-state mod.}) breaks rest and bimanual continuity---causing pre-grasp static Obj to jump from $<1$\,cm to $13.8$--$23.2$\,cm and bimanual HOI to rise by ${\sim}4$\,cm on HODome and BEHAVE while doubling mean jitter---whereas removing regime-specialized gating (\emph{w/o adaptive fusion}) primarily degrades dynamic single-hand and unheld-motion tracking on real-IMU IMHD$^{2}$ ($+8.5$ and $+24.6$\,cm Obj).
```

改为：

```latex
Between the learned ablations, IMU-HOI++ outperforms both variants on every benchmark and metric, and each mechanism shows in the regimes it governs. Removing state feedback and regime constraints (\emph{w/o state feedback \& constraints}) breaks rest and bimanual continuity: on HODome and BEHAVE, pre-grasp static frames, which the rest hold alone governs, rise from $<1$\,cm to $13.8$--$23.2$\,cm Obj and bimanual HOI rises by ${\sim}4$\,cm, while mean jitter doubles. Removing adaptive expert fusion (\emph{w/o adaptive fusion}) primarily degrades dynamic single-hand and unheld-motion tracking on real-IMU IMHD$^{2}$ ($+8.5$ and $+24.6$\,cm Obj).
```

理由：数字不变。两个包的名字换成小节标题的说法；指出接触前静止帧只受静止保持约束，这样包内的证据来自已有的分 regime 统计，而不是单点消融。

### E-5　[三]　`latex/sec/experiments.tex:443`　"open-loop branch mixing"（4.4.2 定性）

原文：

```latex
feedback-free offset prediction and open-loop branch mixing invert and detach the lever arm
```

改为：

```latex
offset prediction and branch weighting without state feedback invert and detach the lever arm
```

理由：删去 "open-loop"，保留真实区别：偏移预测和分支加权都看不到已估计的状态。

### E-6　[二]　`latex/sec/experiments.tex:401`　Table 5 行名与小节标题对齐

原文：

```latex
w/o object-state mod.
```

改为：

```latex
w/o state feedback \& constraints
```

理由："object-state mod." 是十一月小节叫 Object-State Modelling 时的名字。现在 3.4 整节叫 Persistent Object-State Estimation，这个行名读起来像去掉了整个物体模块。改成与 3.4.2 标题一致。

## B. 3.4 节整段重写

位置： `latex/sec/method.tex:99`–`173` ，新文本： `docs/revision_ot_packages_20261217/new/sec34.tex` 。

附录： `latex/main.tex:117` 处新增一行 `\input{sec/appendix_ot}` ，文本： `docs/revision_ot_packages_20261217/new/appendix_ot.tex` 。

### B.1 原文每一块的去向

行号是 `latex/sec/method.tex` 的原行号；公式号是原稿的编号。

| 原位置 | 原内容 | 新位置 | 处理 |
|---|---|---|---|
| `:102` | 开头段，三步路线图（候选、融合、状态） | 3.4 开头第 1 段、第 2 段末句 | 改写：先说每个 regime 给物体位置一条物理关系，再用一句话引出两个机制 |
| `:104`–`:105` | 3.4.1 小节标题 "Multi-Source Object Motion Candidate Formulation" | 无 | 删除。标签 `sec:ot_base` 随之删除（全文只有 `:102` 引用它） |
| `:107`–`:112` | 准刚性关系 Eq. (4)，方向乘长度的参数化 | 3.4 开头第 2 段 | 保留，首句注明沿用会议版 |
| `:114`–`:123` | 五个候选的 Eq. (5) | 拆成两个公式 | FK 和惯性两行留在 3.4 开头（标签 `eq:cand_base` 不变），它们是两行消融都保留的基础；静止和双手两行移到 3.4.2 的新公式 `eq:cand_regime` |
| `:124` | 逐个解释五个候选 | 3.4 开头、3.4.2 第 3–4 段 | 每个候选在它所属的机制里解释一次 |
| `:126` | 共享上下文 `f_t` 、reach 分位数、窗口起始初始化 | 3.4.1 第 2 段一句；其余进附录 | `f_t` 的组成留一句，分位数的定义和初始化进附录 |
| `:131` | 融合小节开头："Extending the three-branch prior-biased gating … we couple decoupled per-hand kinematic experts with a learned gate" | 3.4.1 第 1 段 | 改写：明说沿用会议版的形式（每手一个 FK 专家，加先验偏置的 gate），本文改了三件事（头看到什么、先验编码什么、gate 为什么而训练） |
| `:133` | 三个独立的递归头 | 3.4.1 第 2 段 | 保留；加上三个头读同一份双手上下文 |
| `:135`–`:140` | 四路先验 Eq. (6) | 3.4.1 第 3 段 | 保留；第四项指向 3.4.2 的静止保持候选 |
| `:141`–`:145` | gate Eq. (7) 及解释 | 3.4.1 第 3 段 | 保留，压缩 |
| `:147`–`:152` | 融合态 HOI 损失 Eq. (8) | 3.4.1 第 4 段 | 保留；加一句 gate 没有直接监督，以及它和会议版逐专家偏移监督的区别 |
| `:157` | 状态小节开头 | 3.4.2 第 1 段 | 改写成一条原则：融合后的状态成为估计器的输入，每个 regime 约束它怎么演化 |
| `:159`–`:165` | 反馈向量 Eq. (9)，相对旋转的三种变化量 | 3.4.2 第 2 段 | 保留。相对旋转写成"告诉专家偏移何时该变"，不再是并列的一项 |
| 原稿没有 | 静止保持 | 3.4.2 第 3 段 | **新增内容**： `p^S` 的定义移到这里；物体 IMU 判定静止时权重全部给 `p^S` 。最终模型有这条规则（ `object_trans_static_gate: imu` ），原稿没有写 |
| `:167` 前半 | 双手编码器、pair gate、阈值 `p_bi` | 3.4.2 第 4 段 | 保留，独立成段 |
| `:167` 后半 | 五路权重、有效权重、"closure-regularized hand candidates … temporally filtered … into x_s(t)" | 3.4.2 第 5 段 | 保留； `x_s(t)` 现在有定义（按权重份额混合 FK 候选与闭合候选，接触段内平滑），精确式在附录 |
| `:168`–`:172` | 状态更新 Eq. (10) | 3.4.2 第 5 段 | 保留 |

公式编号：新增一个带号公式 `eq:cand_regime` ，所以状态更新公式从 (10) 变成 (11)，其后的公式各加 1。全文的引用都走标签，稿件里没有手写的公式号。

### B.2 附录的内容

标题 "Implementation of Persistent Object-State Estimation"，本地排版约 0.55 页，五段：

1. 共享上下文 `f_t` （86 维的组成）、相对旋转描述子、reach 分位数的定义和训练时的模拟方式、三个头的规模、窗口起始初始化。
2. 状态反馈的投影（末层零初始化）和窗口起始时的取值。
3. 物体 IMU 判定静止的条件（5 帧内转角小于 0.6°，6 帧内自由加速度小于 0.35 m/s²）。
4. 双手编码器的输入和结构、pair gate 的输入。
5. 手锚定候选的折叠公式、接触段的迟滞阈值（0.7 进、0.3 出）、段内的常增益跟踪器（α = 0.35，β = 0.05）。

这些数值逐项对过最终模型的配置（ `outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml` ）和代码核对过的规格（ `docs/method_specs_20261117/spec_ot.md` 第 2–6 节）。

## C. 查过、不需要改的位置

| 位置 | 内容 | 结论 |
|---|---|---|
| `latex/sec/Introduction.tex:19` | 贡献 2 | 已经是两个包的说法，不改 |
| `latex/sec/method.tex:19` | 总览图 (c) 的图注：五个候选、pair gate | 与新正文一致 |
| `latex/sec/method.tex:24` | "predicted hand–object offsets and three-branch gating weights without feedback from the estimated object trajectory" | 对会议版的描述准确，与 I-2 的说法相同 |
| `latex/sec/method.tex:28` 、 `:69` 、 `:193` 、 `:224` 、 `:244` | 对 3.4 节的引用， `x_s(t)` 、 `w̃` 的使用 | 标签都还在，符号都有定义 |
| `latex/sec/experiments.tex:139` | `τ = 5` 、 `p_bi = 0.2` | 正文仍然使用这两个符号 |
| `latex/sec/method.tex:4` 、 `:248` ， `latex/sec/experiments.tex:275` 、 `:459` | 泛指惯性积分的 "open-loop" | 不涉及前作，不改 |
| `latex/sec/experiments.tex:436` | "feedback-free object drift" | 说的是预测器没有状态反馈，属实，不改 |

## D. 可选项，草稿里没有应用

1. **`latex/sec/method.tex:66` 是否提会议版的 stationarity gate。** 会议论文 3.2 节写了这个门（静止时压低速度和接触 logit），它是 `p_s ≤ p_m` 和静止保持的前身；但它在产生会议 Table 2 的代码里是注释掉的，本稿的基线复现里也没有。要不要写归属，取决于第一点里基线带不带这个门。带的话，可在 `:66` 句末加："IMU-HOI~\cite{imuhoi2026} applies object-IMU stillness to the regressed velocity and contact logits; the factorization replaces this gate by a learned object-motion probability that upper-bounds both hand probabilities."
2. **分 regime 的统计放进附录做一张表。** 数字已有（ `outputs/IMUHOI++/tpami_rebuttal_20261214/local_summary.md` 第 3 节），但那份汇总和现在的 Table 5 相差一次重评（例如 BEHAVE 抖动 4.23 对 3.79），放表之前要用同一次评估重新导出。
3. **附录放正文末还是补充材料。** 约 0.55 页。不放的话，把正文里三处 "(Appendix~\ref{app:ot})" 删掉即可，正文的完整程度与原稿相同。

## E. 核对情况

- 编译：本地 pdfLaTeX 三遍，草稿没有未定义的 `\ref` / `\eqref` 。58 条引用未定义，原稿在本地同样如此（ `latex/main.bbl` 是空文件，本地没有 `ref.bib` ）。
- 篇幅：3.4 节正文从 898 词变为 972 词，带号公式从 7 个变为 8 个，排版后短 3 行。引言多 2 行。3.5 节以后的位置与原稿相差不到一行。
- 草稿新增的一处溢出已修掉。原稿自带的一处仍在： `latex/sec/method.tex:73` 的接触损失公式在本地构建里超出栏宽 56.6 pt，压到右栏的文字。
- 没有做的：Overleaf 上的 XeLaTeX 构建，带参考文献的总页数。

