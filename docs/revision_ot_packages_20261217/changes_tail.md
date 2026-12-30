### B.1 原文每一块的去向

行号是当前 `latex/sec/method.tex` 的行号；公式号是当前稿件的编号。

| 原位置 | 原内容 | 新位置 | 处理 |
|---|---|---|---|
| `:<<L:sec/method.tex|Over extended interactions, an object transitions repeatedly>>` | 开头段，三步路线图（候选、融合、状态） | 3.4 开头第 1 段、第 2 段末句 | 改写：先说每个 regime 给物体位置一条物理关系，再用一句话引出两个机制 |
| `:<<L:sec/method.tex|\subsubsection{Multi-Source Object Motion Candidate Formulation}>>`–`:<<L:sec/method.tex|\label{sec:ot_base}>>` | 3.4.1 小节标题 "Multi-Source Object Motion Candidate Formulation" | 无 | 删除。标签 `sec:ot_base` 随之删除（全文只有开头段引用它） |
| `:<<L:sec/method.tex|Under a quasi-rigid grasp by hand>>`–`:<<L:sec/method.tex|In the absence of object geometry>>` | 准刚性关系 Eq. (4)，方向乘长度的参数化 | 3.4 开头第 2 段 | 保留，首句注明沿用会议版 |
| `:<<L:sec/method.tex|To cover all physical interaction regimes>>`–`:<<L:sec/method.tex|\label{eq:cand_base}>>` | 五个候选的 Eq. (5) | 拆成两个公式 | FK 和惯性两行留在 3.4 开头（标签 `eq:cand_base` 不变），它们是两行消融都保留的基础；静止和双手两行移到 3.4.2 的新公式 `eq:cand_regime` |
| `:<<L:sec/method.tex|is the inter-hand midpoint. Here,>>` | 逐个解释五个候选；双手候选不接收状态反馈 | 3.4 开头、3.4.2 第 3–4 段 | 每个候选在它所属的机制里解释一次；"不接收状态反馈" 保留为双手一段里的半句 |
| `:<<L:sec/method.tex|At each step, the recurrent predictors observe a shared context>>` | 共享上下文 `f_t` 、reach 分位数、窗口起始初始化 | 3.4.1 第 2 段 | 上下文的组成保留一句。**reach 分位数和窗口起始初始化删除**（0.2）。旋转描述移到 3.4.2 |
| `:<<L:sec/method.tex|Even with informative contact probabilities>>` | 融合小节开头："Extending the three-branch prior-biased gating … we couple decoupled per-hand kinematic experts with a learned gate" | 3.4.1 第 1 段 | 改写：明说沿用会议版的形式（每手一个 FK 专家，加先验偏置的 gate），本文改了三件事（头看到什么、先验编码什么、gate 为什么而训练） |
| `:<<L:sec/method.tex|The object-state module employs three causal recurrent heads>>` | 三个独立的递归头 | 3.4.1 第 2 段 | 保留；加上三个头读同一份双手上下文 |
| `:<<L:sec/method.tex|Using the interaction probabilities from Eq.>>`–`:<<L:sec/method.tex|\label{eq:prior}>>` | 四路先验 Eq. (6) | 3.4.1 第 3 段 | 保留，沿用你改过的说法 "interaction probabilities"；第四项指向 3.4.2 的静止候选 |
| `:<<L:sec/method.tex|normalized to unit sum. Physically>>`–`:<<L:sec/method.tex|controls logit modulation scale>>` | gate Eq. (7) 及解释 | 3.4.1 第 3 段 | 保留，压缩 |
| `:<<L:sec/method.tex|To align expert predictions and gating decisions>>`–`:<<L:sec/method.tex|propagating end-to-end gradients through>>` | 融合态 HOI 损失 Eq. (8) | 3.4.1 第 4 段 | 保留；加一句 gate 没有直接监督，以及它和会议版逐专家偏移监督的区别 |
| `:<<L:sec/method.tex|resolves instantaneous regime weighting>>` | 状态小节开头 | 3.4.2 第 1 段 | 改写成一条原则：融合后的状态成为估计器的输入，每个 regime 约束它怎么演化 |
| `:<<L:sec/method.tex|denote the previous internal object offset from hand>>`–`:<<L:sec/method.tex|as a residual context so each FK expert>>` | 反馈向量 Eq. (9)，相对旋转的三种变化量 | 3.4.2 第 2 段 | 反馈向量保留。相对旋转写成 "告诉专家偏移何时该变"。**三种变化量不再列举**（0.2） |
| `:<<L:sec/method.tex|is the inter-hand midpoint. Here,>>` 末尾、 `:<<L:sec/method.tex|normalized to unit sum. Physically>>` | 静止候选的两处描述（"anchors the object in place during static rest"、"to the static anchor during rest"） | 3.4.1 第 3 段、3.4.2 第 3 段 | 定义移到 `eq:cand_regime` ，文字只有一句（0.1）。不写物体 IMU 的静止判定 |
| `:<<L:sec/method.tex|During bimanual manipulation, independent upper-limb errors>>` 前半 | 双手编码器、pair gate、阈值 `p_bi` | 3.4.2 第 4 段 | 保留，独立成段 |
| `:<<L:sec/method.tex|During bimanual manipulation, independent upper-limb errors>>` 后半 | 五路权重、有效权重、"closure-regularized hand candidates … temporally filtered … into x_s(t)" | 3.4.2 第 5 段 | 保留； `x_s(t)` 那半句与原文逐字相同 |
| `:<<L:sec/method.tex|\hat{\mathbf{p}}^{\mathrm{int}}_O(t)=\sum_{s\in\{L,R\}}\tilde{w}_{s,t}\,\mathbf{x}_s(t)+\tilde{w}_{\mathrm{I},t}>>`–`:<<L:sec/method.tex|advancing the state recursion to frame>>` | 状态更新 Eq. (10) | 3.4.2 第 5 段 | 保留 |

公式编号：新增一个带号公式 `eq:cand_regime` ，所以状态更新公式从 (10) 变成 (11)，其后的公式各加 1。全文的引用都走标签，稿件里没有手写的公式号。

新的 3.4 节里没有破折号（当前稿件这一节有 4 处）。

### B.2 生效以后不再出现在论文里的细节

当前正式稿里有、草稿删掉的，只有三处，都在 3.4 节：

| 正式稿位置 | 内容 |
|---|---|
| `latex/sec/method.tex:<<L:sec/method.tex|At each step, the recurrent predictors observe a shared context>>` | reach 分位数（"empirical hand--object reach quantiles accumulated over confident past contact frames to preserve object-scale cues across sliding windows"） |
| `latex/sec/method.tex:<<L:sec/method.tex|At each step, the recurrent predictors observe a shared context>>` | 物体模块的窗口起始初始化（"At window start $t_0$, each predictor initializes its recurrent state from …"） |
| `latex/sec/method.tex:<<L:sec/method.tex|as a residual context so each FK expert>>` | 相对旋转三种变化量的列举（"the current, frame-to-frame, and window-relative variations of $B_s(t)$"），改成 "and its variation over time" |

当前正式稿里没有、草稿里也不写的：物体 IMU 的静止判定及其阈值， `f_t` 的逐项组成与维度，旋转描述子的公式，分位数的档位与置信接触阈值，训练时对分位数的模拟，三个头的规模，反馈投影的结构，双手编码器与 pair gate 的输入清单，候选折叠公式，接触段的迟滞阈值，段内滤波的增益。这些的成文版本只留在存档 `docs/revision_ot_packages_20261217/v1_20261217/appendix_ot.tex` 里。

### B.3 对齐你对稿件的修改

草稿是从当前 `latex/` 重新生成的。本地文件里，实验部分只有接触表（ `tab:vc_ablation` ，Table 3）一个表有变化，其余六个表与 12-17 的基准逐字节相同；如果第二个表的改动还没存盘或在 Overleaf 上，重新生成一次即可。

| 你改的 | 草稿里对应的处理 |
|---|---|
| 3.3 节不再用 factorization 的说法，改称 "interaction probabilities"、"four-way regime prior"（ `latex/sec/method.tex:<<L:sec/method.tex|directly parameterizes the downstream four-way regime prior>>` ），并把 3.4 节里的 "factorized interaction outputs" 改成了 "interaction probabilities"（ `:<<L:sec/method.tex|Using the interaction probabilities from Eq.>>` ） | 新 3.4.1 的先验一段："The prior turns the interaction probabilities of Eq. (2) into scores for four physical regimes"；3.4.1 首句 "The interaction probabilities … indicate which regimes are physically plausible"；I-3 不出现 factorization |
| 3.3 节取消了两个小节，标签 `sec:vc_fact` 、 `sec:vc_pose` 不再存在 | 草稿和当前稿件里都没有对它们的引用，草稿编译后没有未定义的 `\ref` |
| 接触损失公式改成了 `multline` | 12-17 报告的那处 56.6 pt 溢出已经消失，草稿没有新增溢出 |
| 3.3 节变短，3.4 节整体上移 | 3.4 节的替换范围按当前行号重查（见 B 节开头），B.1 表里的行号同样 |
| 接触表去掉了 "w/o pose & coupling"、"w/o factorization" 两行和 Obj / HOI 两列，4.3.1 的正文重写 | 草稿没有引用被删的行、列或数字。Table 5 及其后的行号上移 14 行，E-2 到 E-6 的位置已更新 |
| 4.4.3 那句的前半句改成 "transition-aware pose priors and motion-conditioned gating"（ `latex/sec/experiments.tex:<<L:sec/experiments.tex|Holding the human motion backbone fixed to isolate>>` ） | E-5 只替换同一句的后半句，两处改动不冲突，草稿里两者都在 |
| 引言第 4 段和贡献 1 改写（ `latex/sec/Introduction.tex:<<L:sec/Introduction.tex|Accurate interaction-state estimation is challenging>>` 、 `:<<L:sec/Introduction.tex|\item We propose \emph{pose-prior-guided interaction-state inference}>>` ） | I-1、I-2、I-3 所在的两段你没有动，三条替换都能唯一匹配；I-3 的措辞已与新的第 4 段一致 |

## C. 查过、不需要改的位置

| 位置 | 内容 | 结论 |
|---|---|---|
| `latex/sec/Introduction.tex:<<L:sec/Introduction.tex|\item We develop \emph{persistent object-state estimation}>>` | 贡献 2 | 已经是两个包的说法，不改 |
| `latex/sec/method.tex:<<L:sec/method.tex|\caption{Overview of our mesh-free IMU-HOI++ framework>>` | 总览图 (c) 的图注：五个候选、pair gate | 与新正文一致 |
| `latex/sec/method.tex:<<L:sec/method.tex|inferred contact and velocity from raw inertial signals alone>>` | "predicted hand–object offsets and three-branch gating weights without feedback from the estimated object trajectory" | 对会议版的描述准确，与 I-2 的说法相同 |
| `latex/sec/method.tex:<<L:sec/method.tex|\item \emph{Persistent object-state estimation}>>` 、 `:<<L:sec/method.tex|directly parameterizes the downstream four-way regime prior>>` | 对 3.4 节的概述和引用 | 标签都还在，说法一致 |
| `latex/sec/method.tex:<<L:sec/method.tex|we gate this correction by active hand coupling>>` 、 `:<<L:sec/method.tex|\hat{\mathbf{p}}_O(t)=\sum_{s\in\{L,R\}}\tilde{w}_{s,t}\big(\mathbf{x}_s(t)+>>` | 3.5 节用到 `w̃` 和 `x_s(t)` | 两个符号在新 3.4.2 里都有定义 |
| `latex/sec/method.tex:<<L:sec/method.tex|per-hand offset geometry and fused hand--object consistency>>` 、 `:<<L:sec/method.tex|\textbf{Object \& human refinement:}>>` | 训练损失引用 `eq:hoifused` ，算法引用 `eq:published` | 标签都还在 |
| `latex/sec/method.tex:<<L:sec/method.tex|At each window start $t_0$, recurrent modules re-initialize>>` | 3.6.2 对窗口起始初始化的总述 | 保留。3.4 节删掉的那句是它在物体模块上的细化，全文没有别处引用 reach 分位数 |
| `latex/sec/experiments.tex:<<L:sec/experiments.tex|gating temperature $\tau=5$>>` | `τ = 5` 、 `p_bi = 0.2` | 正文仍然使用这两个符号，不加别的常数 |
| `latex/sec/method.tex:<<L:sec/method.tex|open-loop inertial integration rapidly accumulates>>` 、 `:<<L:sec/method.tex|rather than open-loop velocity chaining>>` ， `latex/sec/experiments.tex:<<L:sec/experiments.tex|out of hand anchoring into open-loop drift>>` 、 `:<<L:sec/experiments.tex|whereas open-loop integration retains>>` | 泛指惯性积分的 "open-loop" | 不涉及前作，不改 |
| `latex/sec/experiments.tex:<<L:sec/experiments.tex|because feedback-free object drift remains unanchored>>` | "feedback-free object drift" | 说的是预测器没有状态反馈，属实，不改 |
| `latex/sec/experiments.tex:<<L:sec/experiments.tex|On short PAHOI clips where integration drift stays mild>>` 、 `:<<L:sec/experiments.tex|On short clips in Fig.~\ref{fig:topdown_traj}(a)>>` | "short clips" | 说的是本文自己的短序列，不是前作的评测，不改 |
| `latex/sec/experiments.tex:<<L:sec/experiments.tex|further compares non-learned physical rules against learned object-state ablations>>` 及 Table 5 上半部分的同名行 | 规则参考行 "Offset-Latch + Rest-Hold + IMU" | 这是非学习的对照规则，不是本文方法的描述，不改 |

## D. 生效到正式版本时要做的事

1. `latex/sec/method.tex` 的 3.4 节（行号见 B 节开头）整段换成 `docs/revision_ot_packages_20261217/new/sec34.tex` 。
2. A 节的九条替换： `latex/sec/Introduction.tex` 三条， `latex/sec/experiments.tex` 六条。
3. `docs/paper_tables_protocol_registry.md` 里三处行名同步（行号见 0.4）。表里的数字、检查点和协议都不变。
4. `latex/main.tex` 和所有图不用动。
5. 不需要改、仅供知情： `scripts/tpami_20261214/analyze_local_results.py:<<L:@scripts/tpami_20261214/analyze_local_results.py|"w/o object-state mod. (B2-Gate)">>` 和 `scripts/tpami_20261214/build_master_summary.py:<<L:@scripts/tpami_20261214/build_master_summary.py|"w/o object-state mod. (B2-Gate)">>` 的内部汇总标签仍是旧行名，它们不进论文。

第 1、2 步可以由脚本完成：草稿就是这样生成的， `draft/sec/` 下的三个文件即生效后的结果。

## E. 核对情况

- 编译：本地 pdfLaTeX 三遍。草稿 15 页，没有未定义的 `\ref` / `\eqref` ，没有重复定义的标签，没有新增溢出（当前稿件第 12 页自带一处 0.6 pt 的纵向溢出，草稿里同样有）。引用未定义 57 条，当前稿件 58 条，原因相同： `latex/main.bbl` 是空文件，本地没有 `ref.bib` 。
- 两行消融去掉的内容对过 `scripts/run_behave_full_pipeline_trust.py` 里的开关。新 3.4.2 里写的每一项（状态反馈、相对旋转、静止候选、双手闭合、段内滤波）都在 "w/o state feedback \& constraints" 那一行里被关掉，所以表注写 "omits Section 3.4.2" 成立。这一行同时关掉了物体 IMU 的静止判定，这条规则仍在最终模型里，论文按你的决定不写。
- I-1 里 "clips of 5 to 10 s"：会议论文 4.1 节原文是 OMOMO 片段约 5 s，IMHD² 和 BEHAVE 在训练和评测时裁成 5–10 s。
- 没有做的：Overleaf 上的构建，带参考文献的总页数。
