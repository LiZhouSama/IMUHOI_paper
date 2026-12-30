## 0. 第 3 版：你 12-18 提的四点，改法与位置

这一版只动了 3.4 节里的四句话，全部是删减。九条逐句替换（A 节）与第 2 版逐字相同。下表的位置是当前 `latex/` 里的行号。

| 你的意见 | 改法 | 正式稿位置 |
|---|---|---|
| 静止保持（物体 IMU 判定静止）是工程细节，不写 | 整句删掉，阈值不再出现。静止这一路只剩公式里的一行和一句话（0.1） | 正式稿里本来就没有这条规则，生效时不涉及删除。正式稿对静止候选的两处描述在 `latex/sec/method.tex:<<L:sec/method.tex|is the inter-hand midpoint. Here,>>` 末尾和 `:<<L:sec/method.tex|normalized to unit sum. Physically>>` ，随 3.4 节整段替换 |
| 原来放在附录里的内容不在论文里出现 | 正文里删掉三处（0.2）， `x_s(t)` 那半句回到你的原话，常数不进 Implementation Details | `latex/sec/method.tex:<<L:sec/method.tex|At each step, the recurrent predictors observe a shared context>>` （两句）、 `:<<L:sec/method.tex|as a residual context so each FK expert>>` （半句）、 `:<<L:sec/method.tex|During bimanual manipulation, independent upper-limb errors>>` （不变）； `latex/sec/experiments.tex:<<L:sec/experiments.tex|gating temperature $\tau=5$>>` 不加内容 |
| 会议版的 stationarity gate 不提 | 草稿全文没有提到它，上一版 D 节里那句备选作废（0.3） | `latex/sec/method.tex:<<L:sec/method.tex|directly parameterizes the downstream four-way regime prior>>` 不加句子； `latex/sec/Introduction.tex:<<L:sec/Introduction.tex|Even with reliable interaction states>>` 由 I-2 替换，新句不涉及这个门 |
| E-6 要改 | 行名改成 "w/o state feedback \& constraints"，表注和正文里的旧行名一并换掉（0.4） | `latex/sec/experiments.tex:<<E:E-6>>` （行名）、 `:<<E:E-2>>` （表注）、 `:<<E:E-4>>` （正文）；稿件外 `docs/paper_tables_protocol_registry.md` 三处 |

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
| reach 分位数 | `:<<L:sec/method.tex|At each step, the recurrent predictors observe a shared context>>` ："…, and empirical hand--object reach quantiles accumulated over confident past contact frames to preserve object-scale cues across sliding windows." | 删除。上下文一句变成 "All three heads read one shared context $\mathbf{f}_t$ covering both hands: object and forearm inertial signals, $\hat{\mathbf{v}}_O(t)$, $\hat{\mathbf{c}}_t$, and the hand anchors $\hat{\mathbf{h}}_s(t)$." |
| 窗口起始初始化 | `:<<L:sec/method.tex|At each step, the recurrent predictors observe a shared context>>` ："At window start $t_0$, each predictor initializes its recurrent state from the window-start hand--object geometry, interaction state, relative rotations $B_s(t_0)$, and historical reach statistics." | 删除。3.6.2 节对所有递归模块的窗口起始初始化有一句总述（ `:<<L:sec/method.tex|At each window start $t_0$, recurrent modules re-initialize>>` ），不动 |
| 相对旋转的三种变化量 | `:<<L:sec/method.tex|as a residual context so each FK expert>>` ："$\mathbf{f}_t$ simultaneously encodes the current, frame-to-frame, and window-relative variations of $B_s(t)$ so the experts preserve offsets under stable coupling and adapt them upon relative rotation." | 不再列举，句尾变成 "so $\mathbf{f}_t$ also includes $B_s(t)$ and its variation over time." |
| `x_s(t)` 怎么得到 | `:<<L:sec/method.tex|During bimanual manipulation, independent upper-limb errors>>` ："and closure-regularized hand candidates, which are temporally filtered across active contact segments into $\mathbf{x}_s(t)$" | 与正式稿这半句逐字相同。第 2 版加的混合规则（"blend … in proportion to their shares of $\tilde{w}_{s,t}$"）已删 |
| 实现常数（维度、分位档位、迟滞阈值、滤波增益等） | 没有 | 没有， `latex/sec/experiments.tex:<<L:sec/experiments.tex|gating temperature $\tau=5$>>` 的 Implementation Details 也不加 |

"temporally filtered across active contact segments" 是你原稿里的说法，我保留了，因为公式 (11) 和 3.5 节要用 $\mathbf{x}_s(t)$ ，它需要一个出处。如果连这半句也不要，改成 "and closure-regularized hand candidates $\mathbf{x}_s(t)$" 即可。

### 0.3 会议版的 stationarity gate

草稿和当前正式稿的正文里都没有提到会议版的这个门。查过的位置：

- `latex/sec/method.tex:<<L:sec/method.tex|directly parameterizes the downstream four-way regime prior>>` （"Bounding $p_{s,t}\le p_{m,t}$ …" 那句）：不加归属句，保持你的原文。
- `latex/sec/Introduction.tex:<<L:sec/Introduction.tex|Even with reliable interaction states>>` ：原句说前作没有 "stationary rest constraints"，I-2 把它换成 "its fused position follows the integrated velocity whenever no hand is in contact"。新句不提这个门，也不再断言前作没有静止约束。
- `latex/main.tex:105` ：注释掉的旧贡献列表里有 "an IMU-certified stationarity gate"，说的是本文方法，不进 PDF。草稿没有动 `latex/main.tex` ；要让源文件里也不出现，删掉 `:98`–`:108` 这个注释块即可。

### 0.4 E-6

| 位置 | 现在 | 改为 | 编号 |
|---|---|---|---|
| `latex/sec/experiments.tex:<<E:E-6>>` | Table 5 行名 `w/o object-state mod.` | `w/o state feedback \& constraints` | E-6 |
| `latex/sec/experiments.tex:<<E:E-2>>` | 表注里 "w/o object-state mod." replaces Section 3.4.3 with feedback-free frame-wise fusion | "w/o state feedback \& constraints" omits Section 3.4.2 （小节号随 3.4 节重排变化，源码里是同一个标签 `sec:ot_state` ） | E-2 |
| `latex/sec/experiments.tex:<<E:E-4>>` | 正文里 removing persistent state modeling (*w/o object-state mod.*) | Removing state feedback and regime constraints （整句见 A 节） | E-4 |
| `docs/paper_tables_protocol_registry.md:<<L:@docs/paper_tables_protocol_registry.md|`w/o object-state mod.`, `w/o adaptive fusion`>>` 、 `:<<L:@docs/paper_tables_protocol_registry.md|#### 5.2 下半表学习消融行>>` 、 `:<<L:@docs/paper_tables_protocol_registry.md|规格 `abl__wo_state__{ds}.json`>>` | `w/o object-state mod.` | `w/o state feedback & constraints` | 生效时同步 |

行名变长以后 Table 5 仍在版心内（跨栏表，草稿编译没有新增溢出）。 `latex/Figures` 里的图都没有用到旧行名，不需要重出图。

**篇幅（把每个改动的段落单独按栏宽排版量出来的行数）：** 3.4 节从 155 行变成 143 行（第 2 版是 154 行）；引言第 3 段多 1 行，第 5 段多 2 行；实验部分行数不变。合计比当前正式稿少 9 行，总页数仍是 15 页。

