# 符号与公式自洽性审计（2026-12-18）

对象：第 3 版生效后的正式稿 `latex/main.tex` 与 `latex/sec/{Introduction,method,experiments}.tex` 。
修改前备份： `docs/backup/latex_before_symbol_audit_20261218T012723/` （即第 3 版生效后的状态）。
`new/sec34.tex` 仍是你批准的第 3 版原文，不含下面 A 表里落在 Sec. 3.4 的五处修正。

| 文件 | 修改前 sha256 前 12 位 | 修改后 |
|---|---|---|
| `latex/sec/method.tex` | `54b9872355bb` | `1ad7096e251b` |
| `latex/sec/experiments.tex` | `1934ee21c11d` | `4775f4f363dc` |
| `latex/sec/Introduction.tex` | `f222909c1db9` | 未改 |
| `latex/main.tex` | `a2f870de5fd8` | 未改 |

## A. 已写入的修正（12 处，行号是当前文件的行号）

| 编号 | 位置 | 问题 | 修改前 | 修改后 | 依据 |
|---|---|---|---|---|---|
| M1 | `method.tex:12` | `R_P(t)` 定义后全文再未出现 | the pelvis orientation `$R_P(t)\in\mathrm{SO}(3)$` maps | the pelvis orientation maps | 全文检索仅此一处 |
| M2 | `method.tex:74` | `BCE_{m=1}` 的下标没有定义，只说了加权 | `BCE_{m=1}` up-weights passive unheld-motion negatives (`m_t=1, c_{L,t}=c_{R,t}=0`) | `BCE_{m=1}` is restricted to frames with `m_t=1`, where it up-weights passive unheld-motion negatives (`c_{L,t}=c_{R,t}=0`) | `train/rnn/loss/velocity_contact_loss.py:297-340` ：条件项只在物体运动帧上求和并归一化 |
| M3 | `method.tex:81` | 不带帽的 `h_s(t)` 首次出现时未说明是真值（到 l.115 才说明） | from the hand anchor `h_s(t)` | from the true hand anchor `h_s(t)` | 此前只定义过估计量 `\hat h_s(t)` |
| M4 | `method.tex:113` | 下标顺序与 l.147 相反，且指标 `k` 的取值集合没有给出 | `w_{t,k}\propto\pi_{t,k}\exp(g_{t,k}/\tau)` ； `\pi_{t,k}\approx 0` | `w_{k,t}\propto\pi_{k,t}\exp(g_{k,t}/\tau)` for each regime `k\in\{L,R,I,S\}` ； `\pi_{k,t}\approx 0` | l.147 及式 (11)(13) 都写作 `w_{s,t}` 、 `\tilde w_{k,t}` |
| M5 | `method.tex:117` | 式 (8) 用 `\rVert_2` ，同一量的式 (16) 及其余范数都不带下标 | `\big\rVert_2` | `\big\rVert` | 与 `experiments.tex:124` 一致 |
| M6 | `method.tex:133` | 式 (9) 里的 `\tilde{\mathbf w}_{t-1}` 先于定义出现，且粗体向量全文没有定义 | which a learned projection adds to `f_t` as a residual, so that | where `\tilde{\mathbf w}_{t-1}\in\mathbb R^4` holds the fusion weights applied at the previous frame (Eq. (11)). A learned projection adds `z_t` to `f_t` as a residual, so that | `model/rnn/object_trans.py:1867-1919` ：反馈的是并入闭合权重后的四维权重 |
| M7 | `method.tex:147` | 同上，在分量定义处补上向量 | gives the hand-anchored weights `\tilde w_{s,t}=…`, with `\tilde w_{k,t}=…` | gives the hand-anchored weights `\tilde{\mathbf w}_t`, with entries `\tilde w_{s,t}=…` and `\tilde w_{k,t}=…` | 同 M6 ； l.159 的 `(\tilde{\mathbf w}_t,\hat{\mathbf c}_t)` 由此有定义 |
| M8 | `method.tex:159` | `\min(1,\cdot)` 恒不起作用：三个自变量都在 [0,1] 内 | `\nu_t=\min(1,\max(p_{L,t},p_{R,t},\tilde w_{L,t}+\tilde w_{R,t}))` | `\nu_t=\max(p_{L,t},p_{R,t},\tilde w_{L,t}+\tilde w_{R,t})\in[0,1]` | `\tilde w_L+\tilde w_R=(1-\eta)(w_L+w_R)+\eta\le 1` ；代码里的 clamp 只是数值保护（ `model/rnn/object_trans.py:832-834` ） |
| M9 | `method.tex:196` | 式 (14) 里的 `\lambda_{ant}` 全文没有定义 | via `L_2` regression. | via `L_2` regression and `\lambda_{ant}>0` weights the anticipation term. | 式 (14) 是它唯一的出现处 |
| E1 | `experiments.tex:127` | 式 (16) 的 `\hat h_s(t)` 在 Method 里指基线手部锚点，而指标实际用的是发布人体的手部锚点 | where two-handed frames count both palms. | where `\hat h_s(t)` is the hand anchor of the published body (`\hat h^{ref}_s(t)` for IMU-HOI++) and two-handed frames count both palms. | `eval_IMUHOI.py:812-813, 945-947` ：由发布关节取手部锚点，与发布物体轨迹配对 |
| E2 | `experiments.tex:140` | `\lambda_{mar}` 、 `\lambda_{ant}` 没有给值； `\tau_{ref}` 在 Method 里叫 time constant ，这里叫 decay | we set anticipation horizon …, and refinement decay `\tau_{ref}=5` s | we set loss weights `\lambda_{mar}=\lambda_{ant}=0.5`, anticipation horizon …, and refinement time constant `\tau_{ref}=5` s | 五个论文检查点的配置都是 `hand_contact_marginal: 0.5` 、 `contact_anticipation: 0.5` |
| E4 | `experiments.tex:526` | `N_{m(i)}` 里的 `i` 没有定义， `m` 与物体运动标签 `m_t` 撞名 | with weight `\propto N_{m(i)}^{-1/2}`, where `N_{m(i)}` is benchmark `m(i)`'s training sequence count | with weight `\propto N_j^{-1/2}` for benchmark `j`, where `N_j` is its training sequence count | 语义不变 |

E2 里 `\lambda_{mar}=\lambda_{ant}=0.5` 是新增内容（其余都是改写已有内容）。它沿用该段已有的做法，即 Method 里出现的超参数符号在此给值；如果不想写，删掉 “loss weights … ,” 这半句即可。

## B. 核对过、结论是不用改的

| 项 | 结论 |
|---|---|
| 式 (6) 先验 | 四项之和为 `1+p_m p_{L|m} p_{R|m}` ，所以 “normalized to unit sum” 是必要的 |
| 式 (7) 门控 | 代码是 `softmax((g+\beta\log\pi)/\tau)` ， `\beta=\tau=5` ，等于式 (7) 取 `\tau=5` |
| 式 (9) 反馈 | 13 维（3+3+3+4），与 `model/rnn/object_trans.py:1656-1664` 一致 |
| 式 (11)(13) | 手锚定权重之和为 1 ；式 (13) 与 `eval_IMUHOI.py:352-415` 的发布重放逐项一致 |
| 式 (12) 泄漏积分 | `u_{xz,0}=0` 与 `build_leaky_toeplitz` 的约定一致； `\gamma=\exp(-\Delta t/\tau_{ref})` 一致 |
| 实现细节里的常数 | `\Delta k=15` 、 `\tau=5` 、 `p_{bi}=0.2` 、 `\tau_{ref}=5` s 在五个检查点配置里相同 |
| 时延 | `D\Delta t=10/30=0.33` s ，两处一致 |
| 未被引用的编号公式 | (3)(4)(6)(7)(14)(15) 。 IEEE 体例对所有行间公式编号，符号都在下文使用，保留 |
| 未被引用的章节标签 | 18 个，只是源码里的标签，不影响稿面 |
| 摄动实验里的相对时间 `t` | 图内标注 “Contact start (t = 0)” ，正文与图一致 |

## C. 没有改、需要你决定的

1. **总览图与正文的符号不一致**（ `latex/Figures/pipeline.pdf` ）。图里印的是 `\hat p^{cl}_O(t)` 、 `\hat p^{cl}_O(t-1)` 、 “internal closed loop” 、 “(c) Closed-loop object-state estimation” ；图注和正文用的是 `\hat p^{int}_O` 和 “Persistent object-state estimation” ，正文里没有 “closed-loop” 一词。图是你手改过的 Figma 稿，没有动。
2. **式 (10) 的 `\hat m(t)` 、 `\hat d_B(t)`** 在下一段解释该行时才定义（隔一句）。可接受；若要严格做到首次出现即定义，在式 (10) 后加一句 where 即可，约多 1 行。
3. **同一字母的复用**（修饰不同，可区分）：粗体 c（ `\hat c_t` 与 `\delta c_{xz,t}` ）、粗体 u（ `\hat u_s` 与 `u_{xz,t}` ）、粗体 a（ `\hat a_t` 与 `a_O` ）、 m（ `m_t` 与 `\hat m(t)` ）。若只改一处，建议把精修的 `u_{xz,t}` / `\delta c_{xz,t}` 改为 `\Delta r_{xz,t}` / `\delta r_{xz,t}` ，与已有的 `\Delta r_{y,t}` 平行，涉及 `method.tex` 的 l.159 、164–165 、169 、224 。
4. **`x_s(t)` 只有文字定义**，这是你上一轮的决定；它与式 (11)(13) 自洽。

## D. 验证

- 临时目录编译（pdfLaTeX 三遍）：15 页， 0 个未定义引用， 0 个重复标签， 0 个错误， 57 个未定义文献（本地没有参考文献库，一直如此）， 1 个 overfull（第 12 页 0.61 pt ，修改前就有）。
- 逐段单独排版测得的行数：M6 +1.0 ，M9 +1.0 ，E1 +2.2 ，E2 +0.2 ，E4 −0.1 ，其余 0 ；合计 +4.3 行。
- 版面：所有图表标签的页码不变； 4.1.4 的标题从第 8 页底移到第 9 页顶， 4.2.3 的标题从第 9 页移到第 10 页，表 3 在第 10 页内从左栏移到右栏，第 8 页右栏在 4.1.3 标题上下略松。本地没有文献编号，换行与 Overleaf 不同，版面以 Overleaf 为准。
- 没有验证： Overleaf 上带参考文献的编译。

## E. 后续：精修符号改名与总览图（2026-12-18 01:56 起，对应 C.1 与 C.3）

修改前备份： `docs/backup/latex_before_refine_rename_and_pipeline_20261218T015606/` （含 `sec/*.tex` 、 `main.tex` 、 `Figures/pipeline.pdf` ）。

| 文件 | 修改前 sha256 前 12 位 | 修改后 |
|---|---|---|
| `latex/sec/method.tex` | `1ad7096e251b` | `53f29820269d` |
| `latex/Figures/pipeline.pdf` | `4079ddab67c7` | `5ed2fa75a278` |
| `latex/sec/experiments.tex` | `faaeda7667c3` （你在 01:54 自己改过表格，之后未动） | 未改 |

### E.1 改名（ `method.tex` 5 行， 9 处符号）

`\mathbf{u}_{xz,·}` → `\Delta\mathbf{r}_{xz,·}` （ 6 处）， `\delta\mathbf{c}_{xz,t}` → `\delta\mathbf{r}_{xz,t}` （ 3 处）。 `\hat{\mathbf u}_s` 未动。

| 行 | 修改前 | 修改后 |
|---|---|---|
| 159 | the per-frame step `\delta c_{xz,t}=…` … correction state `u_{xz,t}\in\mathbb R^2` from `u_{xz,0}=0` | `\delta r_{xz,t}=…` … `\Delta r_{xz,t}\in\mathbb R^2` from `\Delta r_{xz,0}=0` |
| 164 | `\hat r_{xz,t} = \hat r^{base}_{xz,t}+u_{xz,t}` | `… +\Delta r_{xz,t}` |
| 165 | `u_{xz,t} = \gamma\,u_{xz,t-1}+\delta c_{xz,t}` | `\Delta r_{xz,t} = \gamma\,\Delta r_{xz,t-1}+\delta r_{xz,t}` |
| 169 | Gating enforces `\delta c_{xz,t}=0` | `\delta r_{xz,t}=0` |
| 224 | 算法 1 ： `(u_{xz,t},\hat\theta_t,\hat r_t)` via (12) | `(\Delta r_{xz,t},\hat\theta_t,\hat r_t)` via (12) |

实测（ `\prevgraf` 计数）：式 (12) 前的正文从 16 行变成 17 行（末行只剩 “ `\tau_{ref}>0:` ”，宽 35 pt ）；式 (12) 本身、其后的 where 段、算法 1 行数不变。本地编译里这一行把 3.6 / 3.6.1 的标题从第 6 页底推到第 7 页顶，第 6 页右栏变松，第 7 、 8 页跟着重排，第 9 页起不变；图、表、公式的页码都不变。

收回这一行的改法（各自单独就够，均实测回到 16 行，未写入）：
- “accumulate it into a” → “accumulate it in a” （只差两个字母）；
- 或去掉 `\Delta r_{xz,t}` 后面的 `\in\mathbb R^2` （前文 `\hat r^{base}_{xz,t}` 、 `\delta v^{loc}_{xz,t}` 已标过维度）；
- 或 “with decay factor” → “with decay” 。

### E.2 总览图（ Figma 文件 `EnaKohHNm96DUQx5EHjWZP` ，帧 `107:2` ，原地改）

| 位置 | 修改前 | 修改后 | 节点 |
|---|---|---|---|
| (a) 模块 (c) 输出线上的标注 | `\hat p^{cl}_O` | `\hat p^{int}_O` | `107:50` → `180:10` |
| (a) 橙色反馈箭头下的标注 | `\hat p^{cl}_O(t-1)` | `\hat p^{int}_O(t-1)` | `89:29` → `180:24` |
| (c) 顶部反馈母线上的标注 | `\hat p^{cl}_O(t-1)` | `\hat p^{int}_O(t-1)` | `107:274` → `180:38` |
| (c) internal state 框内 | `\hat p^{cl}_O(t)` | `\hat p^{int}_O(t)` | `107:392` → `180:50` |
| (a) 模块框第一行 | Closed-loop | Persistent | `107:71` |
| (c) 面板标题 | Closed-loop object-state estimation | Persistent object-state estimation | `107:242` |
| (a) 反馈箭头下的说明 | internal closed loop | internal state | `107:58` |

公式标注是轮廓路径：用生成器同一套 LaTeX → dvisvgm 流程（字号 8 ）重新生成，颜色、基线、缩放与原标注一致，各自保持原来的中心（ “int” 比 “cl” 宽 6.1 px ，左右各让 3.05 px ）。相应图层名同步改了。帧内其余 22 个公式标注和 78 个文字标注逐个对过正文，没有别的不一致。

版本历史里存了两个点：改前 “Before notation fix in Overview v5 (restore point)” ，改后 “Overview v5: internal-state notation aligned with the text (int / Persistent)” 。

导出：帧自带的导出设置（ PDF ），经 Figma MCP 的 `download_assets` 取回。改前先导出了一份，与稿件里 12-09 的 `pipeline.pdf` 逐像素相同，说明这条导出路径与你手动导出等价。改后的 PDF ： 1032 × 532 pt ， Type 3 字体（与之前相同）。逐形状比对改前改后两份 PDF ： 388 个形状里 352 个坐标完全一致，变化的只有上表 7 处（另有 Σ 字形整体偏移 0.00024 pt ，是浮点舍入）。

### E.3 验证

- 临时目录编译（改名前 / 改名后各一次， pdfLaTeX 三遍）：都是 15 页， 0 个未定义引用， 0 个重复标签， 0 个错误， 56 个未定义文献， 1 个 overfull（ 0.61 pt ，原有）。 70 个标签里只有 `sec:training` 、 `sec:schedule` 的页码从 6 变成 7 。
- 编译稿第 4 页的图 1 与其图注逐项一致。
- 没有验证： Overleaf 上带参考文献的编译；生成器脚本 `~/.local/share/imuhoi-overview-fig/v5/fig5.py` 里仍是 `cl` / “Closed-loop” 字样（ v5 帧是手改稿，不从生成器重导；做新版本时要先改这几处）。
