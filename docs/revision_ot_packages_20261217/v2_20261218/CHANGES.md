# 修改对照（第 2 版）：二（两个包）与三（对会议版的三处表述）

草稿在 `docs/revision_ot_packages_20261217/draft/` ， `latex/` 没有改动。上一版存档在 `docs/revision_ot_packages_20261217/v1_20261217/` 。重新生成： `bash docs/revision_ot_packages_20261217/compile_draft.sh` （每条替换要求在当前稿件里恰好匹配一次，本文件里的行号也是对着当前稿件查出来的，稿件变了会直接报错）。

基准文件（生成时的 `latex/` ）：

| 文件 | 修改时间 | sha256 前 12 位 |
|---|---|---|
| `latex/main.tex` | 2026-12-16 15:32 | `a2f870de5fd8` |
| `latex/sec/Introduction.tex` | 2026-12-18 00:01 | `315af6b37884` |
| `latex/sec/method.tex` | 2026-12-18 00:10 | `1051cb8a3eff` |
| `latex/sec/experiments.tex` | 2026-12-18 00:02 | `143764b591ba` |

## 0. 这一版相对上一版改了什么

| 你提的问题 | 这一版的处理 | 看哪里 |
|---|---|---|
| E-2 表注太长，暴露了包里的小点 | 表注不再列举包里的内容，只把两行对到两个小节上：第一行写 "omits Section 3.4.2"，第二行保留你原来的那半句。长度与你的原表注相当 | A 节 E-2 |
| I-1 破折号太多，难读 | 拆成三个短句，没有破折号：前作做了什么、在多长的片段上评测；实际使用是什么条件；它为什么退化 | A 节 I-1 |
| 不要附录 | 附录取消， `latex/main.tex` 不再改动。原稿正文里本来就有的细节回到 3.4 节正文，其余不再出现 | B.2 |
| 你改了 3.3 节和实验里的表 | 草稿重新套在当前稿件上，引用到这些内容的地方逐处对齐 | B.3 |

按同样的标准顺手改的四处，都是变短：

- **I-2** 回到你原句的骨架，只删 "open-loop"、把 "or stationary rest constraints" 换成一个事实从句。
- **I-3** 删掉 "of the factorized interaction state" 和几个冗词。
- **E-1** 只删 "open-loop"，不再加解释从句。
- **E-4** 删掉上一版加的 "which the rest hold alone governs"。它和表注是同一个问题，把包里的小点单独点了名。

E-3、E-5、E-6 与上一版相同。

**篇幅（把每个改动的段落单独按栏宽排版量出来的行数）：** 3.4 节 155 行变 154 行；引言第 3 段多 1 行，第 5 段多 2 行；实验部分行数不变。合计多 2 行，总页数仍是 15 页。上一版我报的 "引言多 2 行" 是估的，这次量出来上一版引言多 5 行、实验部分多 2 行；这一版引言多 3 行，实验部分不多。


## A. 逐句替换（已应用到草稿）

标题里的方括号依次是：属于第二点还是第三点；相对上一版是重写、压短、微调还是相同。

### I-1　[三]　[重写]　`latex/sec/Introduction.tex:7`　"short clips" 与 "open-loop"（引言第 3 段）

原文：

```latex
Our preliminary system, IMU-HOI~\cite{imuhoi2026}, demonstrated the feasibility of purely inertial HOI capture on short clips by estimating hand--object contact probabilities and adaptively fusing hand-kinematic and inertial object estimates. However, under realistic time-correlated sensor noise and uninterrupted minute-long online sequences---spanning repeated grasping, carrying, placing, and regrasping---such open-loop, co-fine-tuned estimation degrades markedly as low-frequency inertial drift accumulates across regime transitions and object-loss gradients perturb long-horizon root tracking.
```

改为：

```latex
Our preliminary system, IMU-HOI~\cite{imuhoi2026}, demonstrated the feasibility of purely inertial HOI capture by estimating hand--object contact probabilities and adaptively fusing hand-kinematic and inertial object estimates, and was evaluated quantitatively on clips of 5 to 10\,s. Real-world capture, however, runs online for minutes without interruption, through repeated grasping, carrying, placing, and regrasping, and under time-correlated sensor noise. Under these conditions IMU-HOI degrades markedly, because low-frequency inertial drift accumulates across regime transitions and its joint fine-tuning lets object losses perturb long-horizon root tracking.
```

理由：上一版把条件、插入语和两个原因压在一句里，用了一对破折号加一个冒号。现在拆成三句，每句只说一件事：前作做了什么、在多长的片段上做的定量评测；实际使用是什么条件；在这种条件下它为什么退化。三句里没有破折号。要改的两处与上一版相同："on short clips" 换成会议论文 4.1 节写明的定量评测片段长度（5–10 s，它另有未裁剪 BEHAVE 的定性结果）；"open-loop" 删去（会议版的惯性分支在上一帧融合位置上递推）。两个退化原因是你原句里的内容，没有增减。

### I-2　[三]　[压短]　`latex/sec/Introduction.tex:11`　"open-loop" 与 "stationary rest constraints"（引言第 5 段）

原文：

```latex
it predicts hand--object offsets and regime weights open-loop without feedback from previously estimated object states or stationary rest constraints, allowing residual velocity drift
```

改为：

```latex
it predicts hand--object offsets and regime weights without feedback from previously estimated object states, and its fused position follows the integrated velocity whenever no hand is in contact, allowing residual velocity drift
```

理由：你的原句只动两处：删去 "open-loop"；"or stationary rest constraints" 换成一个对会议论文和被评测权重都成立的事实，即三分支融合在没有手接触时把权重交给惯性分支（会议论文原话 "no-contact naturally shifts weight to the IMU branch"），位置由速度积分得到。不再说前作"没有静止约束"，也不评价它的 stationarity gate，因此与会议 3.2 节不冲突。上一版把这句拆成了两句并列举了预测器的输入；这一版回到你原句的骨架，只多 1 行。

### I-3　[二]　[压短]　`latex/sec/Introduction.tex:11`　引言里对物体状态估计的介绍改成两个机制各一句

原文：

```latex
Based on this principle, we propose \emph{persistent object-state estimation}, which maintains a persistent internal object trajectory via autoregressive state feedback and leverages forearm--object relative rotations to track grasp adaptations. Extending prior-guided gating to four physical regimes, an adaptive expert fusion mechanism combines decoupled per-hand FK experts, bimanual geometric closure, inertial propagation, and static-hold anchoring for long-horizon stability.
```

改为：

```latex
Based on this principle, we propose \emph{persistent object-state estimation}, which maintains an internal object state through two mechanisms. \emph{Physical-prior-guided adaptive expert fusion} extends the prior-guided gating of IMU-HOI to four physical regimes and trains the per-hand FK experts and the gate through the fused state. \emph{Autoregressive state feedback with regime constraints} returns the estimated state to the experts and the gate, holds it while the object rests, and closes the kinematic chain when both hands grasp, suppressing long-horizon drift.
```

理由：原句把双手闭合和静止保持列在 adaptive expert fusion 名下，与消融分组相反（这两项在 "w/o object-state mod." 那一行里被去掉）；相对旋转被单独点名成一个小点。改后每个包一句，小点只作为包的动作出现。"decoupled per-hand FK experts" 不再写成新设计：会议版 3.4 节与代码已经是每手一个递归 FK 头。本版删掉了 "of the factorized interaction state"（你已经把引言第 4 段和贡献 1 里的 factorization 说法拿掉），其余只删冗词。引言第 5 段（I-2 与 I-3 合计）上一版多 4 行，这一版多 2 行。

### E-1　[三]　[压短]　`latex/sec/experiments.tex:158`　"open-loop three-branch fusion"（4.2.1 主结果）

原文：

```latex
yet open-loop three-branch fusion still drifts substantially on minute-long sequences.
```

改为：

```latex
yet its three-branch fusion still drifts substantially on minute-long sequences.
```

理由：只删 "open-loop"。上一版在这里加了一个解释漂移来源的从句，引言（I-2）已经说过，这里不再重复，行数与原文相同。

### E-2　[二]　[重写]　`latex/sec/experiments.tex:347`　Table 5 表注

原文：

```latex
bottom: learned ablations, where ``w/o object-state mod.'' replaces Section~\ref{sec:ot_state} with feedback-free frame-wise fusion and ``w/o adaptive fusion'' replaces Section~\ref{sec:ot_fusion} with a single shared FK predictor weighted directly by $\boldsymbol{\pi}_t$ (best learned in \textbf{bold}).
```

改为：

```latex
bottom: learned ablations, where ``w/o state feedback \& constraints'' omits Section~\ref{sec:ot_state} and ``w/o adaptive fusion'' replaces Section~\ref{sec:ot_fusion} with a single shared FK predictor weighted directly by $\boldsymbol{\pi}_t$ (best learned in \textbf{bold}).
```

理由：表注只做一件事：把两行对到两个小节上，不列举包里的内容。3.4 节重写以后，3.4.2 里正好是第一行去掉的全部内容，所以这一行写 "omits Section 3.4.2" 就是准确的。第二行一字未动，是你原来的说法；读者需要它，否则不知道去掉自适应融合以后候选怎么合成。长度与你的原表注相当，不到上一版的一半。更短的备选（两行都只指向小节）：bottom: learned ablations that omit Section~\ref{sec:ot_state} (``w/o state feedback \& constraints'') or Section~\ref{sec:ot_fusion} (``w/o adaptive fusion''); best learned in \textbf{bold}.

### E-3　[三]　[同上一版]　`latex/sec/experiments.tex:413`　"open-loop object drift"（4.4.1 模块互换）

原文：

```latex
but remains limited by open-loop object drift, whereas
```

改为：

```latex
but leaves the drift of three-branch fusion in place, whereas
```

理由：删去 "open-loop"。这一行保留的是 IMU-HOI 的物体模块，漂移来自它的三分支融合。

### E-4　[二]　[微调]　`latex/sec/experiments.tex:417`　Table 5 的解读：每个包对应它管的 regime

原文：

```latex
Between the learned ablations, IMU-HOI++ outperforms both variants on every benchmark and metric with distinct regime roles: removing persistent state modeling (\emph{w/o object-state mod.}) breaks rest and bimanual continuity---causing pre-grasp static Obj to jump from $<1$\,cm to $13.8$--$23.2$\,cm and bimanual HOI to rise by ${\sim}4$\,cm on HODome and BEHAVE while doubling mean jitter---whereas removing regime-specialized gating (\emph{w/o adaptive fusion}) primarily degrades dynamic single-hand and unheld-motion tracking on real-IMU IMHD$^{2}$ ($+8.5$ and $+24.6$\,cm Obj).
```

改为：

```latex
Between the learned ablations, IMU-HOI++ outperforms both variants on every benchmark and metric, and each mechanism shows in the regimes it governs. Removing state feedback and regime constraints breaks rest and bimanual continuity: on HODome and BEHAVE, pre-grasp static Obj rises from $<1$\,cm to $13.8$--$23.2$\,cm and bimanual HOI rises by ${\sim}4$\,cm, while mean jitter doubles. Removing adaptive expert fusion primarily degrades dynamic single-hand and unheld-motion tracking on real-IMU IMHD$^{2}$ ($+8.5$ and $+24.6$\,cm Obj).
```

理由：数字不变。一句带一对破折号的长句拆成三句；两个包直接用小节标题的说法称呼，行名与它们一一对应，所以不再加括号重复行名。本版删掉了上一版加的 "which the rest hold alone governs"：它和上一版的表注是同一个问题，把包里的一个小点单独点了名。

### E-5　[三]　[同上一版]　`latex/sec/experiments.tex:429`　"open-loop branch mixing"（4.4.3 定性）

原文：

```latex
feedback-free offset prediction and open-loop branch mixing invert and detach the lever arm
```

改为：

```latex
offset prediction and branch weighting without state feedback invert and detach the lever arm
```

理由：删去 "open-loop"，保留真实区别：偏移预测和分支加权都看不到已估计的状态。

### E-6　[二]　[同上一版]　`latex/sec/experiments.tex:387`　Table 5 行名与小节标题对齐

原文：

```latex
w/o object-state mod.
```

改为：

```latex
w/o state feedback \& constraints
```

理由："object-state mod." 是十一月小节叫 Object-State Modelling 时的名字。现在 3.4 整节叫 Persistent Object-State Estimation，这个行名读起来像去掉了整个物体模块。改成与 3.4.2 标题一致，表注才能只写 "omits Section 3.4.2"。应用这一条时， `docs/paper_tables_protocol_registry.md` 里 Table 5 的两处行名要同步。

## B. 3.4 节整段重写

位置： `latex/sec/method.tex:76`–`150` ，新文本： `docs/revision_ot_packages_20261217/new/sec34.tex` 。没有附录， `latex/main.tex` 不需要改。

### B.1 原文每一块的去向

行号是当前 `latex/sec/method.tex` 的行号；公式号是当前稿件的编号。

| 原位置 | 原内容 | 新位置 | 处理 |
|---|---|---|---|
| `:79` | 开头段，三步路线图（候选、融合、状态） | 3.4 开头第 1 段、第 2 段末句 | 改写：先说每个 regime 给物体位置一条物理关系，再用一句话引出两个机制 |
| `:81`–`:82` | 3.4.1 小节标题 "Multi-Source Object Motion Candidate Formulation" | 无 | 删除。标签 `sec:ot_base` 随之删除（全文只有开头段引用它） |
| `:84`–`:89` | 准刚性关系 Eq. (4)，方向乘长度的参数化 | 3.4 开头第 2 段 | 保留，首句注明沿用会议版 |
| `:91`–`:99` | 五个候选的 Eq. (5) | 拆成两个公式 | FK 和惯性两行留在 3.4 开头（标签 `eq:cand_base` 不变），它们是两行消融都保留的基础；静止和双手两行移到 3.4.2 的新公式 `eq:cand_regime` |
| `:101` | 逐个解释五个候选；双手候选不接收状态反馈 | 3.4 开头、3.4.2 第 3–4 段 | 每个候选在它所属的机制里解释一次；"不接收状态反馈" 保留为双手一段里的半句 |
| `:103` | 共享上下文 `f_t` 、reach 分位数、窗口起始初始化 | 3.4.1 第 2 段 | 全部保留在正文：上下文的组成、分位数的作用、窗口起始初始化各一句 |
| `:108` | 融合小节开头："Extending the three-branch prior-biased gating … we couple decoupled per-hand kinematic experts with a learned gate" | 3.4.1 第 1 段 | 改写：明说沿用会议版的形式（每手一个 FK 专家，加先验偏置的 gate），本文改了三件事（头看到什么、先验编码什么、gate 为什么而训练） |
| `:110` | 三个独立的递归头 | 3.4.1 第 2 段 | 保留；加上三个头读同一份双手上下文 |
| `:112`–`:115` | 四路先验 Eq. (6) | 3.4.1 第 3 段 | 保留，沿用你改过的说法 "interaction probabilities"；第四项指向 3.4.2 的静止保持候选 |
| `:117`–`:122` | gate Eq. (7) 及解释 | 3.4.1 第 3 段 | 保留，压缩 |
| `:124`–`:129` | 融合态 HOI 损失 Eq. (8) | 3.4.1 第 4 段 | 保留；加一句 gate 没有直接监督，以及它和会议版逐专家偏移监督的区别 |
| `:134` | 状态小节开头 | 3.4.2 第 1 段 | 改写成一条原则：融合后的状态成为估计器的输入，每个 regime 约束它怎么演化 |
| `:136`–`:142` | 反馈向量 Eq. (9)，相对旋转的三种变化量 | 3.4.2 第 2 段 | 保留。相对旋转写成 "告诉专家偏移何时该变"，不再是并列的一项 |
| 原稿没有 | 静止保持 | 3.4.2 第 3 段 | `p^S` 的定义移到这里。**新增一句**：物体 IMU 判定静止时权重全部给 `p^S` ，阈值直接写在句子里（ `t-5` 到 `t` 之间转角小于 0.6°、自由加速度小于 0.35 m/s²）。最终模型有这条规则（ `object_trans_static_gate: imu` ），原稿没有写 |
| `:144` 前半 | 双手编码器、pair gate、阈值 `p_bi` | 3.4.2 第 4 段 | 保留，独立成段 |
| `:144` 后半 | 五路权重、有效权重、"closure-regularized hand candidates … temporally filtered … into x_s(t)" | 3.4.2 第 5 段 | 保留； `x_s(t)` 现在有文字定义（按权重份额混合 FK 候选与闭合候选，接触段内做时间滤波） |
| `:146`–`:149` | 状态更新 Eq. (10) | 3.4.2 第 5 段 | 保留 |

公式编号：新增一个带号公式 `eq:cand_regime` ，所以状态更新公式从 (10) 变成 (11)，其后的公式各加 1。全文的引用都走标签，稿件里没有手写的公式号。

新的 3.4 节里没有破折号（当前稿件这一节有 4 处，上一版草稿有 5 处）。

### B.2 附录取消以后，原来放在附录里的内容

| 内容 | 现在在哪 |
|---|---|
| reach 分位数及其作用、窗口起始初始化、相对旋转的三种变化量 | 3.4 节正文，各一句。当前稿件正文里本来就有，上一版我把它们挪进了附录，这一版挪回来 |
| `x_s(t)` 的含义 | 3.4.2 第 5 段的文字定义（当前稿件只有 "closure-regularized … temporally filtered" 一句，没有说怎么混合） |
| 物体 IMU 判定静止的阈值 | 3.4.2 第 3 段句内 |
| 以下不再出现在论文里，当前稿件也没有： `f_t` 的逐项组成与维度、旋转描述子的公式、分位数的档位（10 / 50 / 90 %）与置信接触阈值 0.25、训练时对分位数的模拟、三个头的规模、反馈投影的结构、双手编码器与 pair gate 的输入清单、候选折叠公式、接触段的迟滞阈值（0.7 / 0.3）、段内滤波的增益（0.35 / 0.05） | 文本存档在 `docs/revision_ot_packages_20261217/v1_20261217/appendix_ot.tex` |

### B.3 对齐你对稿件的修改

草稿是从当前 `latex/` 重新生成的。本地文件里，实验部分只有接触表（ `tab:vc_ablation` ，Table 3）一个表有变化，其余六个表与上一版的基准逐字节相同；如果第二个表的改动还没存盘或在 Overleaf 上，重新生成一次即可。

| 你改的 | 草稿里对应的处理 |
|---|---|
| 3.3 节不再用 factorization 的说法，改称 "interaction probabilities"、"four-way regime prior"（ `latex/sec/method.tex:68` ），并把 3.4 节里的 "factorized interaction outputs" 改成了 "interaction probabilities"（ `:112` ） | 新 3.4.1 的先验一段："The prior turns the interaction probabilities of Eq. (2) into scores for four physical regimes"；3.4.1 首句 "The interaction probabilities … indicate which regimes are physically plausible"；I-3 删去 "of the factorized interaction state"；D.1 的备选句不再出现 factorization |
| 3.3 节取消了两个小节，标签 `sec:vc_fact` 、 `sec:vc_pose` 不再存在 | 草稿和当前稿件里都没有对它们的引用，草稿编译后没有未定义的 `\ref` |
| 接触损失公式改成了 `multline` | 上一版报告的那处 56.6 pt 溢出已经消失，草稿没有新增溢出 |
| 3.3 节变短，3.4 节整体上移 | 3.4 节的替换范围从 `99`–`173` 变成当前的行号（见 B 节开头）；B.1 表里的行号全部按当前稿件重查 |
| 接触表去掉了 "w/o pose & coupling"、"w/o factorization" 两行和 Obj / HOI 两列，4.3.1 的正文重写 | 草稿没有引用被删的行、列或数字。Table 5 及其后的行号上移 14 行，E-2 到 E-6 的位置已更新 |
| 4.4.3 那句的前半句改成 "transition-aware pose priors and motion-conditioned gating"（ `latex/sec/experiments.tex:429` ） | E-5 只替换同一句的后半句，两处改动不冲突，草稿里两者都在 |
| 引言第 4 段和贡献 1 改写（ `latex/sec/Introduction.tex:9` 、 `:17` ） | I-1、I-2、I-3 所在的两段你没有动，三条替换都能唯一匹配；I-3 的措辞已与新的第 4 段一致 |

## C. 查过、不需要改的位置

| 位置 | 内容 | 结论 |
|---|---|---|
| `latex/sec/Introduction.tex:19` | 贡献 2 | 已经是两个包的说法，不改 |
| `latex/sec/method.tex:19` | 总览图 (c) 的图注：五个候选、pair gate | 与新正文一致 |
| `latex/sec/method.tex:24` | "predicted hand–object offsets and three-branch gating weights without feedback from the estimated object trajectory" | 对会议版的描述准确，与 I-2 的说法相同 |
| `latex/sec/method.tex:28` 、 `:68` | 对 3.4 节的概述和引用 | 标签都还在，说法一致 |
| `latex/sec/method.tex:156` 、 `:170` | 3.5 节用到 `w̃` 和 `x_s(t)` | 两个符号在新 3.4.2 里都有定义 |
| `latex/sec/method.tex:201` 、 `:221` | 训练损失引用 `eq:hoifused` ，算法引用 `eq:published` | 标签都还在 |
| `latex/sec/experiments.tex:140` | `τ = 5` 、 `p_bi = 0.2` | 正文仍然使用这两个符号 |
| `latex/sec/method.tex:4` 、 `:225` ， `latex/sec/experiments.tex:261` 、 `:445` | 泛指惯性积分的 "open-loop" | 不涉及前作，不改 |
| `latex/sec/experiments.tex:422` | "feedback-free object drift" | 说的是预测器没有状态反馈，属实，不改 |
| `latex/sec/experiments.tex:158` 、 `:424` | "short clips" | 说的是本文自己的短序列，不是前作的评测，不改 |

## D. 可选项，草稿里没有应用

1. **`latex/sec/method.tex:68` 是否提会议版的 stationarity gate。** 会议论文 3.2 节写了这个门（静止时压低速度和接触 logit），它是 `p_s ≤ p_m` 和静止保持的前身；但它在产生会议 Table 2 的代码里是注释掉的，本稿的基线复现里也没有。要不要写归属，取决于第一点里基线带不带这个门。带的话，可在 "Bounding $p_{s,t}\le p_{m,t}$ …" 那句后加一句："IMU-HOI~\cite{imuhoi2026} down-weights its regressed velocity and contact logits when the object IMU indicates near-zero motion; here a learned object-motion probability bounds both hand probabilities instead."
2. **行名不改的话。** 撤掉 E-6，表注里把行名换回去即可：``w/o object-state mod.'' omits Section~\ref{sec:ot_state}。
3. **B.2 最后一行的常数要不要进论文。** 要的话，位置是 Implementation Details 那句（ `latex/sec/experiments.tex:140` ），加半句即可；草稿没有加。

## E. 核对情况

- 编译：本地 pdfLaTeX 三遍。草稿 15 页，没有未定义的 `\ref` / `\eqref` ，没有新增溢出（当前稿件第 12 页自带一处 0.6 pt 的纵向溢出，草稿里同样有）。引用未定义 57 条，当前稿件 58 条，原因相同： `latex/main.bbl` 是空文件，本地没有 `ref.bib` 。
- 数值：静止判定的三个数逐一对过代码（ `model/rnn/object_trans.py` 的 `_imu_rest_flags` 与 `_apply_static_gate` ）和五个数据集的最终模型配置，五个数据集取值相同。两行消融去掉的内容对过 `scripts/run_behave_full_pipeline_trust.py` 里的开关："omits Section 3.4.2" 对应的那一行关掉了状态反馈、相对旋转、静止候选与静止判定、双手闭合和段内滤波，正是新 3.4.2 的全部内容。
- I-1 里 "clips of 5 to 10 s"：会议论文 4.1 节原文是 OMOMO 片段约 5 s，IMHD² 和 BEHAVE 在训练和评测时裁成 5–10 s。
- 没有做的：Overleaf 上的构建，带参考文献的总页数。

