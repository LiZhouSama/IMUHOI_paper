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
