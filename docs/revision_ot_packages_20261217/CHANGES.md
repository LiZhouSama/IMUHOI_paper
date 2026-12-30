# 修改对照（第 3 版）：二（两个包）与三（对会议版的三处表述）

草稿在 `docs/revision_ot_packages_20261217/draft/` ， `latex/` 没有改动。前两版存档在 `docs/revision_ot_packages_20261217/v1_20261217/` 和 `docs/revision_ot_packages_20261217/v2_20261218/` 。重新生成： `bash docs/revision_ot_packages_20261217/compile_draft.sh` （每条替换要求在当前稿件里恰好匹配一次，本文件里的行号也是对着当前稿件查出来的，稿件变了会直接报错）。

基准文件（生成时的 `latex/` ）：

| 文件 | 修改时间 | sha256 前 12 位 |
|---|---|---|
| `latex/main.tex` | 2026-12-16 15:32 | `a2f870de5fd8` |
| `latex/sec/Introduction.tex` | 2026-12-18 00:01 | `315af6b37884` |
| `latex/sec/method.tex` | 2026-12-18 00:10 | `1051cb8a3eff` |
| `latex/sec/experiments.tex` | 2026-12-18 00:02 | `143764b591ba` |

## 0. 第 3 版：你 12-18 提的四点，改法与位置

这一版只动了 3.4 节里的四句话，全部是删减。九条逐句替换（A 节）与第 2 版逐字相同。下表的位置是当前 `latex/` 里的行号。

| 你的意见 | 改法 | 正式稿位置 |
|---|---|---|
| 静止保持（物体 IMU 判定静止）是工程细节，不写 | 整句删掉，阈值不再出现。静止这一路只剩公式里的一行和一句话（0.1） | 正式稿里本来就没有这条规则，生效时不涉及删除。正式稿对静止候选的两处描述在 `latex/sec/method.tex:101` 末尾和 `:117` ，随 3.4 节整段替换 |
| 原来放在附录里的内容不在论文里出现 | 正文里删掉三处（0.2）， `x_s(t)` 那半句回到你的原话，常数不进 Implementation Details | `latex/sec/method.tex:103` （两句）、 `:142` （半句）、 `:144` （不变）； `latex/sec/experiments.tex:140` 不加内容 |
| 会议版的 stationarity gate 不提 | 草稿全文没有提到它，上一版 D 节里那句备选作废（0.3） | `latex/sec/method.tex:68` 不加句子； `latex/sec/Introduction.tex:11` 由 I-2 替换，新句不涉及这个门 |
| E-6 要改 | 行名改成 "w/o state feedback \& constraints"，表注和正文里的旧行名一并换掉（0.4） | `latex/sec/experiments.tex:387` （行名）、 `:347` （表注）、 `:417` （正文）；稿件外 `docs/paper_tables_protocol_registry.md` 三处 |

### 0.1 静止保持

第 2 版（3.4.2 第 3 段，公式之后）：

```latex
A resting object does not move, so the rest-hold candidate $\hat{\mathbf{p}}^{\mathrm{S}}(t)$ carries the state over unchanged. It takes the prior mass $1-p_{m,t}$ in Eq.~\eqref{eq:prior}, and the entire weight whenever the object IMU itself certifies rest, that is, when between frames $t-5$ and $t$ its orientation changes by less than $0.6^{\circ}$ and its free acceleration stays below $0.35\,\mathrm{m/s^2}$. A certified resting interval thus adds no displacement to the state, and the next grasp re-anchors the object through the FK experts.
```

第 3 版：

```latex
A resting object does not move, so the rest-hold candidate $\hat{\mathbf{p}}^{\mathrm{S}}(t)$ carries the state over unchanged until the next grasp re-anchors the object through the FK experts.
```

静止候选在 3.4 节里现在共出现三处，都是结构上需要的：3.4.1 里先验第四项对应它（一个短语），3.4.2 的公式 `eq:cand_regime` 里它的定义（一行），以及上面这一句。它的权重来自先验的第四项，这一点 3.4.1 在公式 (6) 后面已经说过，这里不重复。

### 0.2 原附录内容

| 内容 | 当前正式稿 | 第 3 版草稿 |
|---|---|---|
| reach 分位数 | `:103` ："…, and empirical hand--object reach quantiles accumulated over confident past contact frames to preserve object-scale cues across sliding windows." | 删除。上下文一句变成 "All three heads read one shared context $\mathbf{f}_t$ covering both hands: object and forearm inertial signals, $\hat{\mathbf{v}}_O(t)$, $\hat{\mathbf{c}}_t$, and the hand anchors $\hat{\mathbf{h}}_s(t)$." |
| 窗口起始初始化 | `:103` ："At window start $t_0$, each predictor initializes its recurrent state from the window-start hand--object geometry, interaction state, relative rotations $B_s(t_0)$, and historical reach statistics." | 删除。3.6.2 节对所有递归模块的窗口起始初始化有一句总述（ `:225` ），不动 |
| 相对旋转的三种变化量 | `:142` ："$\mathbf{f}_t$ simultaneously encodes the current, frame-to-frame, and window-relative variations of $B_s(t)$ so the experts preserve offsets under stable coupling and adapt them upon relative rotation." | 不再列举，句尾变成 "so $\mathbf{f}_t$ also includes $B_s(t)$ and its variation over time." |
| `x_s(t)` 怎么得到 | `:144` ："and closure-regularized hand candidates, which are temporally filtered across active contact segments into $\mathbf{x}_s(t)$" | 与正式稿这半句逐字相同。第 2 版加的混合规则（"blend … in proportion to their shares of $\tilde{w}_{s,t}$"）已删 |
| 实现常数（维度、分位档位、迟滞阈值、滤波增益等） | 没有 | 没有， `latex/sec/experiments.tex:140` 的 Implementation Details 也不加 |

"temporally filtered across active contact segments" 是你原稿里的说法，我保留了，因为公式 (11) 和 3.5 节要用 $\mathbf{x}_s(t)$ ，它需要一个出处。如果连这半句也不要，改成 "and closure-regularized hand candidates $\mathbf{x}_s(t)$" 即可。

### 0.3 会议版的 stationarity gate

草稿和当前正式稿的正文里都没有提到会议版的这个门。查过的位置：

- `latex/sec/method.tex:68` （"Bounding $p_{s,t}\le p_{m,t}$ …" 那句）：不加归属句，保持你的原文。
- `latex/sec/Introduction.tex:11` ：原句说前作没有 "stationary rest constraints"，I-2 把它换成 "its fused position follows the integrated velocity whenever no hand is in contact"。新句不提这个门，也不再断言前作没有静止约束。
- `latex/main.tex:105` ：注释掉的旧贡献列表里有 "an IMU-certified stationarity gate"，说的是本文方法，不进 PDF。草稿没有动 `latex/main.tex` ；要让源文件里也不出现，删掉 `:98`–`:108` 这个注释块即可。

### 0.4 E-6

| 位置 | 现在 | 改为 | 编号 |
|---|---|---|---|
| `latex/sec/experiments.tex:387` | Table 5 行名 `w/o object-state mod.` | `w/o state feedback \& constraints` | E-6 |
| `latex/sec/experiments.tex:347` | 表注里 "w/o object-state mod." replaces Section 3.4.3 with feedback-free frame-wise fusion | "w/o state feedback \& constraints" omits Section 3.4.2 （小节号随 3.4 节重排变化，源码里是同一个标签 `sec:ot_state` ） | E-2 |
| `latex/sec/experiments.tex:417` | 正文里 removing persistent state modeling (*w/o object-state mod.*) | Removing state feedback and regime constraints （整句见 A 节） | E-4 |
| `docs/paper_tables_protocol_registry.md:57` 、 `:211` 、 `:216` | `w/o object-state mod.` | `w/o state feedback & constraints` | 生效时同步 |

行名变长以后 Table 5 仍在版心内（跨栏表，草稿编译没有新增溢出）。 `latex/Figures` 里的图都没有用到旧行名，不需要重出图。

**篇幅（把每个改动的段落单独按栏宽排版量出来的行数）：** 3.4 节从 155 行变成 143 行（第 2 版是 154 行）；引言第 3 段多 1 行，第 5 段多 2 行；实验部分行数不变。合计比当前正式稿少 9 行，总页数仍是 15 页。


## A. 逐句替换（已应用到草稿，九条都与第 2 版相同）

标题里的方括号表示这一条属于第二点（两个包）还是第三点（对会议版的表述）。

### I-1　[三]　`latex/sec/Introduction.tex:7`　"short clips" 与 "open-loop"（引言第 3 段）

原文：

```latex
Our preliminary system, IMU-HOI~\cite{imuhoi2026}, demonstrated the feasibility of purely inertial HOI capture on short clips by estimating hand--object contact probabilities and adaptively fusing hand-kinematic and inertial object estimates. However, under realistic time-correlated sensor noise and uninterrupted minute-long online sequences---spanning repeated grasping, carrying, placing, and regrasping---such open-loop, co-fine-tuned estimation degrades markedly as low-frequency inertial drift accumulates across regime transitions and object-loss gradients perturb long-horizon root tracking.
```

改为：

```latex
Our preliminary system, IMU-HOI~\cite{imuhoi2026}, demonstrated the feasibility of purely inertial HOI capture by estimating hand--object contact probabilities and adaptively fusing hand-kinematic and inertial object estimates, and was evaluated quantitatively on clips of 5 to 10\,s. Real-world capture, however, runs online for minutes without interruption, through repeated grasping, carrying, placing, and regrasping, and under time-correlated sensor noise. Under these conditions IMU-HOI degrades markedly, because low-frequency inertial drift accumulates across regime transitions and its joint fine-tuning lets object losses perturb long-horizon root tracking.
```

理由：原句把条件、插入语和两个原因压在一句里，中间夹一对破折号。拆成三句，每句只说一件事：前作做了什么、在多长的片段上做的定量评测；实际使用是什么条件；在这种条件下它为什么退化。"on short clips" 换成会议论文 4.1 节写明的定量评测片段长度（5–10 s，它另有未裁剪 BEHAVE 的定性结果）；"open-loop" 删去（会议版的惯性分支在上一帧融合位置上递推）。两个退化原因是你原句里的内容，没有增减。

### I-2　[三]　`latex/sec/Introduction.tex:11`　"open-loop" 与 "stationary rest constraints"（引言第 5 段）

原文：

```latex
it predicts hand--object offsets and regime weights open-loop without feedback from previously estimated object states or stationary rest constraints, allowing residual velocity drift
```

改为：

```latex
it predicts hand--object offsets and regime weights without feedback from previously estimated object states, and its fused position follows the integrated velocity whenever no hand is in contact, allowing residual velocity drift
```

理由：你的原句只动两处：删去 "open-loop"；"or stationary rest constraints" 换成一个对会议论文和被评测权重都成立的事实，即三分支融合在没有手接触时把权重交给惯性分支（会议论文原话 "no-contact naturally shifts weight to the IMU branch"），位置由速度积分得到。句子不再说前作"没有静止约束"，也不提会议版的 stationarity gate。

### I-3　[二]　`latex/sec/Introduction.tex:11`　引言里对物体状态估计的介绍改成两个机制各一句

原文：

```latex
Based on this principle, we propose \emph{persistent object-state estimation}, which maintains a persistent internal object trajectory via autoregressive state feedback and leverages forearm--object relative rotations to track grasp adaptations. Extending prior-guided gating to four physical regimes, an adaptive expert fusion mechanism combines decoupled per-hand FK experts, bimanual geometric closure, inertial propagation, and static-hold anchoring for long-horizon stability.
```

改为：

```latex
Based on this principle, we propose \emph{persistent object-state estimation}, which maintains an internal object state through two mechanisms. \emph{Physical-prior-guided adaptive expert fusion} extends the prior-guided gating of IMU-HOI to four physical regimes and trains the per-hand FK experts and the gate through the fused state. \emph{Autoregressive state feedback with regime constraints} returns the estimated state to the experts and the gate, holds it while the object rests, and closes the kinematic chain when both hands grasp, suppressing long-horizon drift.
```

理由：原句把双手闭合和静止保持列在 adaptive expert fusion 名下，与消融分组相反（这两项在 "w/o object-state mod." 那一行里被去掉）；相对旋转被单独点名成一个小点。改后每个包一句，小点只作为包的动作出现。"decoupled per-hand FK experts" 不再写成新设计：会议版 3.4 节与代码已经是每手一个递归 FK 头。措辞与你改过的引言第 4 段一致，不出现 factorization。

### E-1　[三]　`latex/sec/experiments.tex:158`　"open-loop three-branch fusion"（4.2.1 主结果）

原文：

```latex
yet open-loop three-branch fusion still drifts substantially on minute-long sequences.
```

改为：

```latex
yet its three-branch fusion still drifts substantially on minute-long sequences.
```

理由：只删 "open-loop"，行数与原文相同。

### E-2　[二]　`latex/sec/experiments.tex:347`　Table 5 表注

原文：

```latex
bottom: learned ablations, where ``w/o object-state mod.'' replaces Section~\ref{sec:ot_state} with feedback-free frame-wise fusion and ``w/o adaptive fusion'' replaces Section~\ref{sec:ot_fusion} with a single shared FK predictor weighted directly by $\boldsymbol{\pi}_t$ (best learned in \textbf{bold}).
```

改为：

```latex
bottom: learned ablations, where ``w/o state feedback \& constraints'' omits Section~\ref{sec:ot_state} and ``w/o adaptive fusion'' replaces Section~\ref{sec:ot_fusion} with a single shared FK predictor weighted directly by $\boldsymbol{\pi}_t$ (best learned in \textbf{bold}).
```

理由：表注只把两行对到两个小节上，不列举包里的内容。3.4 节重写以后，3.4.2 里写的每一项都在第一行里被去掉，所以写 "omits Section 3.4.2" 是准确的。第二行一字未动，是你原来的说法。长度与你的原表注相当。更短的备选是两行都只指向小节，但第二行仍在用 3.4.1 定义的先验，说 omit 不够准，所以没有默认用它：bottom: learned ablations that omit Section~\ref{sec:ot_state} (``w/o state feedback \& constraints'') or Section~\ref{sec:ot_fusion} (``w/o adaptive fusion''); best learned in \textbf{bold}.

### E-3　[三]　`latex/sec/experiments.tex:413`　"open-loop object drift"（4.4.1 模块互换）

原文：

```latex
but remains limited by open-loop object drift, whereas
```

改为：

```latex
but leaves the drift of three-branch fusion in place, whereas
```

理由：删去 "open-loop"。这一行保留的是 IMU-HOI 的物体模块，漂移来自它的三分支融合。

### E-4　[二]　`latex/sec/experiments.tex:417`　Table 5 的解读：每个包对应它管的 regime

原文：

```latex
Between the learned ablations, IMU-HOI++ outperforms both variants on every benchmark and metric with distinct regime roles: removing persistent state modeling (\emph{w/o object-state mod.}) breaks rest and bimanual continuity---causing pre-grasp static Obj to jump from $<1$\,cm to $13.8$--$23.2$\,cm and bimanual HOI to rise by ${\sim}4$\,cm on HODome and BEHAVE while doubling mean jitter---whereas removing regime-specialized gating (\emph{w/o adaptive fusion}) primarily degrades dynamic single-hand and unheld-motion tracking on real-IMU IMHD$^{2}$ ($+8.5$ and $+24.6$\,cm Obj).
```

改为：

```latex
Between the learned ablations, IMU-HOI++ outperforms both variants on every benchmark and metric, and each mechanism shows in the regimes it governs. Removing state feedback and regime constraints breaks rest and bimanual continuity: on HODome and BEHAVE, pre-grasp static Obj rises from $<1$\,cm to $13.8$--$23.2$\,cm and bimanual HOI rises by ${\sim}4$\,cm, while mean jitter doubles. Removing adaptive expert fusion primarily degrades dynamic single-hand and unheld-motion tracking on real-IMU IMHD$^{2}$ ($+8.5$ and $+24.6$\,cm Obj).
```

理由：数字不变。一句带一对破折号的长句拆成三句；两个包直接用小节标题的说法称呼，行名与它们一一对应，所以不再加括号重复行名。不单独点名包里的任何一个小点。

### E-5　[三]　`latex/sec/experiments.tex:429`　"open-loop branch mixing"（4.4.3 定性）

原文：

```latex
feedback-free offset prediction and open-loop branch mixing invert and detach the lever arm
```

改为：

```latex
offset prediction and branch weighting without state feedback invert and detach the lever arm
```

理由：删去 "open-loop"，保留真实区别：偏移预测和分支加权都看不到已估计的状态。

### E-6　[二]　`latex/sec/experiments.tex:387`　Table 5 行名与小节标题对齐

原文：

```latex
w/o object-state mod.
```

改为：

```latex
w/o state feedback \& constraints
```

理由：已确定要改。"object-state mod." 是十一月小节叫 Object-State Modelling 时的名字。现在 3.4 整节叫 Persistent Object-State Estimation，这个行名读起来像去掉了整个物体模块。改成与 3.4.2 标题一致，表注才能只写 "omits Section 3.4.2"。旧行名在稿件里还有两处，分别由 E-2（表注）和 E-4（正文）替换掉；稿件外需要同步的位置见 D 节。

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
| `:103` | 共享上下文 `f_t` 、reach 分位数、窗口起始初始化 | 3.4.1 第 2 段 | 上下文的组成保留一句。**reach 分位数和窗口起始初始化删除**（0.2）。旋转描述移到 3.4.2 |
| `:108` | 融合小节开头："Extending the three-branch prior-biased gating … we couple decoupled per-hand kinematic experts with a learned gate" | 3.4.1 第 1 段 | 改写：明说沿用会议版的形式（每手一个 FK 专家，加先验偏置的 gate），本文改了三件事（头看到什么、先验编码什么、gate 为什么而训练） |
| `:110` | 三个独立的递归头 | 3.4.1 第 2 段 | 保留；加上三个头读同一份双手上下文 |
| `:112`–`:115` | 四路先验 Eq. (6) | 3.4.1 第 3 段 | 保留，沿用你改过的说法 "interaction probabilities"；第四项指向 3.4.2 的静止候选 |
| `:117`–`:122` | gate Eq. (7) 及解释 | 3.4.1 第 3 段 | 保留，压缩 |
| `:124`–`:129` | 融合态 HOI 损失 Eq. (8) | 3.4.1 第 4 段 | 保留；加一句 gate 没有直接监督，以及它和会议版逐专家偏移监督的区别 |
| `:134` | 状态小节开头 | 3.4.2 第 1 段 | 改写成一条原则：融合后的状态成为估计器的输入，每个 regime 约束它怎么演化 |
| `:136`–`:142` | 反馈向量 Eq. (9)，相对旋转的三种变化量 | 3.4.2 第 2 段 | 反馈向量保留。相对旋转写成 "告诉专家偏移何时该变"。**三种变化量不再列举**（0.2） |
| `:101` 末尾、 `:117` | 静止候选的两处描述（"anchors the object in place during static rest"、"to the static anchor during rest"） | 3.4.1 第 3 段、3.4.2 第 3 段 | 定义移到 `eq:cand_regime` ，文字只有一句（0.1）。不写物体 IMU 的静止判定 |
| `:144` 前半 | 双手编码器、pair gate、阈值 `p_bi` | 3.4.2 第 4 段 | 保留，独立成段 |
| `:144` 后半 | 五路权重、有效权重、"closure-regularized hand candidates … temporally filtered … into x_s(t)" | 3.4.2 第 5 段 | 保留； `x_s(t)` 那半句与原文逐字相同 |
| `:146`–`:149` | 状态更新 Eq. (10) | 3.4.2 第 5 段 | 保留 |

公式编号：新增一个带号公式 `eq:cand_regime` ，所以状态更新公式从 (10) 变成 (11)，其后的公式各加 1。全文的引用都走标签，稿件里没有手写的公式号。

新的 3.4 节里没有破折号（当前稿件这一节有 4 处）。

### B.2 生效以后不再出现在论文里的细节

当前正式稿里有、草稿删掉的，只有三处，都在 3.4 节：

| 正式稿位置 | 内容 |
|---|---|
| `latex/sec/method.tex:103` | reach 分位数（"empirical hand--object reach quantiles accumulated over confident past contact frames to preserve object-scale cues across sliding windows"） |
| `latex/sec/method.tex:103` | 物体模块的窗口起始初始化（"At window start $t_0$, each predictor initializes its recurrent state from …"） |
| `latex/sec/method.tex:142` | 相对旋转三种变化量的列举（"the current, frame-to-frame, and window-relative variations of $B_s(t)$"），改成 "and its variation over time" |

当前正式稿里没有、草稿里也不写的：物体 IMU 的静止判定及其阈值， `f_t` 的逐项组成与维度，旋转描述子的公式，分位数的档位与置信接触阈值，训练时对分位数的模拟，三个头的规模，反馈投影的结构，双手编码器与 pair gate 的输入清单，候选折叠公式，接触段的迟滞阈值，段内滤波的增益。这些的成文版本只留在存档 `docs/revision_ot_packages_20261217/v1_20261217/appendix_ot.tex` 里。

### B.3 对齐你对稿件的修改

草稿是从当前 `latex/` 重新生成的。本地文件里，实验部分只有接触表（ `tab:vc_ablation` ，Table 3）一个表有变化，其余六个表与 12-17 的基准逐字节相同；如果第二个表的改动还没存盘或在 Overleaf 上，重新生成一次即可。

| 你改的 | 草稿里对应的处理 |
|---|---|
| 3.3 节不再用 factorization 的说法，改称 "interaction probabilities"、"four-way regime prior"（ `latex/sec/method.tex:68` ），并把 3.4 节里的 "factorized interaction outputs" 改成了 "interaction probabilities"（ `:112` ） | 新 3.4.1 的先验一段："The prior turns the interaction probabilities of Eq. (2) into scores for four physical regimes"；3.4.1 首句 "The interaction probabilities … indicate which regimes are physically plausible"；I-3 不出现 factorization |
| 3.3 节取消了两个小节，标签 `sec:vc_fact` 、 `sec:vc_pose` 不再存在 | 草稿和当前稿件里都没有对它们的引用，草稿编译后没有未定义的 `\ref` |
| 接触损失公式改成了 `multline` | 12-17 报告的那处 56.6 pt 溢出已经消失，草稿没有新增溢出 |
| 3.3 节变短，3.4 节整体上移 | 3.4 节的替换范围按当前行号重查（见 B 节开头），B.1 表里的行号同样 |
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
| `latex/sec/method.tex:225` | 3.6.2 对窗口起始初始化的总述 | 保留。3.4 节删掉的那句是它在物体模块上的细化，全文没有别处引用 reach 分位数 |
| `latex/sec/experiments.tex:140` | `τ = 5` 、 `p_bi = 0.2` | 正文仍然使用这两个符号，不加别的常数 |
| `latex/sec/method.tex:4` 、 `:225` ， `latex/sec/experiments.tex:261` 、 `:445` | 泛指惯性积分的 "open-loop" | 不涉及前作，不改 |
| `latex/sec/experiments.tex:422` | "feedback-free object drift" | 说的是预测器没有状态反馈，属实，不改 |
| `latex/sec/experiments.tex:158` 、 `:424` | "short clips" | 说的是本文自己的短序列，不是前作的评测，不改 |
| `latex/sec/experiments.tex:415` 及 Table 5 上半部分的同名行 | 规则参考行 "Offset-Latch + Rest-Hold + IMU" | 这是非学习的对照规则，不是本文方法的描述，不改 |

## D. 生效到正式版本时要做的事

1. `latex/sec/method.tex` 的 3.4 节（行号见 B 节开头）整段换成 `docs/revision_ot_packages_20261217/new/sec34.tex` 。
2. A 节的九条替换： `latex/sec/Introduction.tex` 三条， `latex/sec/experiments.tex` 六条。
3. `docs/paper_tables_protocol_registry.md` 里三处行名同步（行号见 0.4）。表里的数字、检查点和协议都不变。
4. `latex/main.tex` 和所有图不用动。
5. 不需要改、仅供知情： `scripts/tpami_20261214/analyze_local_results.py:214` 和 `scripts/tpami_20261214/build_master_summary.py:444` 的内部汇总标签仍是旧行名，它们不进论文。

第 1、2 步可以由脚本完成：草稿就是这样生成的， `draft/sec/` 下的三个文件即生效后的结果。

## E. 核对情况

- 编译：本地 pdfLaTeX 三遍。草稿 15 页，没有未定义的 `\ref` / `\eqref` ，没有重复定义的标签，没有新增溢出（当前稿件第 12 页自带一处 0.6 pt 的纵向溢出，草稿里同样有）。引用未定义 57 条，当前稿件 58 条，原因相同： `latex/main.bbl` 是空文件，本地没有 `ref.bib` 。
- 两行消融去掉的内容对过 `scripts/run_behave_full_pipeline_trust.py` 里的开关。新 3.4.2 里写的每一项（状态反馈、相对旋转、静止候选、双手闭合、段内滤波）都在 "w/o state feedback \& constraints" 那一行里被关掉，所以表注写 "omits Section 3.4.2" 成立。这一行同时关掉了物体 IMU 的静止判定，这条规则仍在最终模型里，论文按你的决定不写。
- I-1 里 "clips of 5 to 10 s"：会议论文 4.1 节原文是 OMOMO 片段约 5 s，IMHD² 和 BEHAVE 在训练和评测时裁成 5–10 s。
- 没有做的：Overleaf 上的构建，带参考文献的总页数。

