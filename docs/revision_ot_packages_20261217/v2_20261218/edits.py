# -*- coding: utf-8 -*-
"""Sentence-level edits of the draft revision (points 2 and 3 of the 2026-12-17 discussion), version 2.

Each entry replaces one exact substring of a manuscript source under latex/.
`old` must occur exactly once in the file at the time the edit is applied (edits are applied in order).
`show_old` / `show_new` (optional) are the surrounding clause, used only for display in CHANGES.md.
The Section 3.4 rewrite lives in new/sec34.tex. Version 2 has no appendix and leaves latex/main.tex untouched.

`v2` says what happened to the entry since version 1 (archived in v1_20261217/): "重写", "微调" or "同上一版".
"""

EDITS = [
    # ------------------------------------------------------------------ Introduction
    dict(
        id="I-1", topic="三", file="sec/Introduction.tex", v2="重写",
        title='"short clips" 与 "open-loop"（引言第 3 段）',
        old=r"""Our preliminary system, IMU-HOI~\cite{imuhoi2026}, demonstrated the feasibility of purely inertial HOI capture on short clips by estimating hand--object contact probabilities and adaptively fusing hand-kinematic and inertial object estimates. However, under realistic time-correlated sensor noise and uninterrupted minute-long online sequences---spanning repeated grasping, carrying, placing, and regrasping---such open-loop, co-fine-tuned estimation degrades markedly as low-frequency inertial drift accumulates across regime transitions and object-loss gradients perturb long-horizon root tracking.""",
        new=r"""Our preliminary system, IMU-HOI~\cite{imuhoi2026}, demonstrated the feasibility of purely inertial HOI capture by estimating hand--object contact probabilities and adaptively fusing hand-kinematic and inertial object estimates, and was evaluated quantitatively on clips of 5 to 10\,s. Real-world capture, however, runs online for minutes without interruption, through repeated grasping, carrying, placing, and regrasping, and under time-correlated sensor noise. Under these conditions IMU-HOI degrades markedly, because low-frequency inertial drift accumulates across regime transitions and its joint fine-tuning lets object losses perturb long-horizon root tracking.""",
        why="上一版把条件、插入语和两个原因压在一句里，用了一对破折号加一个冒号。现在拆成三句，每句只说一件事："
            "前作做了什么、在多长的片段上做的定量评测；实际使用是什么条件；在这种条件下它为什么退化。三句里没有破折号。"
            "要改的两处与上一版相同：\"on short clips\" 换成会议论文 4.1 节写明的定量评测片段长度（5–10 s，它另有未裁剪 BEHAVE 的定性结果）；"
            "\"open-loop\" 删去（会议版的惯性分支在上一帧融合位置上递推）。两个退化原因是你原句里的内容，没有增减。",
    ),
    dict(
        id="I-2", topic="三", file="sec/Introduction.tex", v2="压短",
        title='"open-loop" 与 "stationary rest constraints"（引言第 5 段）',
        old=r"""it predicts hand--object offsets and regime weights open-loop without feedback from previously estimated object states or stationary rest constraints, allowing residual velocity drift""",
        new=r"""it predicts hand--object offsets and regime weights without feedback from previously estimated object states, and its fused position follows the integrated velocity whenever no hand is in contact, allowing residual velocity drift""",
        why="你的原句只动两处：删去 \"open-loop\"；\"or stationary rest constraints\" 换成一个对会议论文和被评测权重都成立的事实，"
            "即三分支融合在没有手接触时把权重交给惯性分支（会议论文原话 \"no-contact naturally shifts weight to the IMU branch\"），位置由速度积分得到。"
            "不再说前作\"没有静止约束\"，也不评价它的 stationarity gate，因此与会议 3.2 节不冲突。"
            "上一版把这句拆成了两句并列举了预测器的输入；这一版回到你原句的骨架，只多 1 行。",
    ),
    dict(
        id="I-3", topic="二", file="sec/Introduction.tex", v2="压短",
        title="引言里对物体状态估计的介绍改成两个机制各一句",
        old=r"""Based on this principle, we propose \emph{persistent object-state estimation}, which maintains a persistent internal object trajectory via autoregressive state feedback and leverages forearm--object relative rotations to track grasp adaptations. Extending prior-guided gating to four physical regimes, an adaptive expert fusion mechanism combines decoupled per-hand FK experts, bimanual geometric closure, inertial propagation, and static-hold anchoring for long-horizon stability.""",
        new=r"""Based on this principle, we propose \emph{persistent object-state estimation}, which maintains an internal object state through two mechanisms. \emph{Physical-prior-guided adaptive expert fusion} extends the prior-guided gating of IMU-HOI to four physical regimes and trains the per-hand FK experts and the gate through the fused state. \emph{Autoregressive state feedback with regime constraints} returns the estimated state to the experts and the gate, holds it while the object rests, and closes the kinematic chain when both hands grasp, suppressing long-horizon drift.""",
        why="原句把双手闭合和静止保持列在 adaptive expert fusion 名下，与消融分组相反（这两项在 \"w/o object-state mod.\" 那一行里被去掉）；"
            "相对旋转被单独点名成一个小点。改后每个包一句，小点只作为包的动作出现。"
            "\"decoupled per-hand FK experts\" 不再写成新设计：会议版 3.4 节与代码已经是每手一个递归 FK 头。"
            "本版删掉了 \"of the factorized interaction state\"（你已经把引言第 4 段和贡献 1 里的 factorization 说法拿掉），其余只删冗词。引言第 5 段（I-2 与 I-3 合计）上一版多 4 行，这一版多 2 行。",
    ),
    # ------------------------------------------------------------------ Experiments
    dict(
        id="E-1", topic="三", file="sec/experiments.tex", v2="压短",
        title='"open-loop three-branch fusion"（4.2.1 主结果）',
        old=r"""yet open-loop three-branch fusion""",
        new=r"""yet its three-branch fusion""",
        show_old=r"""yet open-loop three-branch fusion still drifts substantially on minute-long sequences.""",
        show_new=r"""yet its three-branch fusion still drifts substantially on minute-long sequences.""",
        why="只删 \"open-loop\"。上一版在这里加了一个解释漂移来源的从句，引言（I-2）已经说过，这里不再重复，行数与原文相同。",
    ),
    dict(
        id="E-2", topic="二", file="sec/experiments.tex", v2="重写",
        title="Table 5 表注",
        old=r"""``w/o object-state mod.'' replaces Section~\ref{sec:ot_state} with feedback-free frame-wise fusion""",
        new=r"""``w/o state feedback \& constraints'' omits Section~\ref{sec:ot_state}""",
        show_old=r"""bottom: learned ablations, where ``w/o object-state mod.'' replaces Section~\ref{sec:ot_state} with feedback-free frame-wise fusion and ``w/o adaptive fusion'' replaces Section~\ref{sec:ot_fusion} with a single shared FK predictor weighted directly by $\boldsymbol{\pi}_t$ (best learned in \textbf{bold}).""",
        show_new=r"""bottom: learned ablations, where ``w/o state feedback \& constraints'' omits Section~\ref{sec:ot_state} and ``w/o adaptive fusion'' replaces Section~\ref{sec:ot_fusion} with a single shared FK predictor weighted directly by $\boldsymbol{\pi}_t$ (best learned in \textbf{bold}).""",
        why="表注只做一件事：把两行对到两个小节上，不列举包里的内容。3.4 节重写以后，3.4.2 里正好是第一行去掉的全部内容，所以这一行写 \"omits Section 3.4.2\" 就是准确的。"
            "第二行一字未动，是你原来的说法；读者需要它，否则不知道去掉自适应融合以后候选怎么合成。"
            "长度与你的原表注相当，不到上一版的一半。"
            "更短的备选（两行都只指向小节）：bottom: learned ablations that omit Section~\\ref{sec:ot_state} (``w/o state feedback \\& constraints'') or Section~\\ref{sec:ot_fusion} (``w/o adaptive fusion''); best learned in \\textbf{bold}.",
    ),
    dict(
        id="E-3", topic="三", file="sec/experiments.tex", v2="同上一版",
        title='"open-loop object drift"（4.4.1 模块互换）',
        old=r"""but remains limited by open-loop object drift, whereas""",
        new=r"""but leaves the drift of three-branch fusion in place, whereas""",
        why="删去 \"open-loop\"。这一行保留的是 IMU-HOI 的物体模块，漂移来自它的三分支融合。",
    ),
    dict(
        id="E-4", topic="二", file="sec/experiments.tex", v2="微调",
        title="Table 5 的解读：每个包对应它管的 regime",
        old=r"""Between the learned ablations, IMU-HOI++ outperforms both variants on every benchmark and metric with distinct regime roles: removing persistent state modeling (\emph{w/o object-state mod.}) breaks rest and bimanual continuity---causing pre-grasp static Obj to jump from $<1$\,cm to $13.8$--$23.2$\,cm and bimanual HOI to rise by ${\sim}4$\,cm on HODome and BEHAVE while doubling mean jitter---whereas removing regime-specialized gating (\emph{w/o adaptive fusion}) primarily degrades dynamic single-hand and unheld-motion tracking on real-IMU IMHD$^{2}$ ($+8.5$ and $+24.6$\,cm Obj).""",
        new=r"""Between the learned ablations, IMU-HOI++ outperforms both variants on every benchmark and metric, and each mechanism shows in the regimes it governs. Removing state feedback and regime constraints breaks rest and bimanual continuity: on HODome and BEHAVE, pre-grasp static Obj rises from $<1$\,cm to $13.8$--$23.2$\,cm and bimanual HOI rises by ${\sim}4$\,cm, while mean jitter doubles. Removing adaptive expert fusion primarily degrades dynamic single-hand and unheld-motion tracking on real-IMU IMHD$^{2}$ ($+8.5$ and $+24.6$\,cm Obj).""",
        why="数字不变。一句带一对破折号的长句拆成三句；两个包直接用小节标题的说法称呼，行名与它们一一对应，所以不再加括号重复行名。"
            "本版删掉了上一版加的 \"which the rest hold alone governs\"：它和上一版的表注是同一个问题，把包里的一个小点单独点了名。",
    ),
    dict(
        id="E-5", topic="三", file="sec/experiments.tex", v2="同上一版",
        title='"open-loop branch mixing"（4.4.3 定性）',
        old=r"""feedback-free offset prediction and open-loop branch mixing invert and detach the lever arm""",
        new=r"""offset prediction and branch weighting without state feedback invert and detach the lever arm""",
        why="删去 \"open-loop\"，保留真实区别：偏移预测和分支加权都看不到已估计的状态。",
    ),
    # applied last: by now the only remaining occurrence is the row label of Table 5
    dict(
        id="E-6", topic="二", file="sec/experiments.tex", v2="同上一版",
        title="Table 5 行名与小节标题对齐",
        old=r"""w/o object-state mod.""",
        new=r"""w/o state feedback \& constraints""",
        why="\"object-state mod.\" 是十一月小节叫 Object-State Modelling 时的名字。现在 3.4 整节叫 Persistent Object-State Estimation，"
            "这个行名读起来像去掉了整个物体模块。改成与 3.4.2 标题一致，表注才能只写 \"omits Section 3.4.2\"。"
            "应用这一条时， `docs/paper_tables_protocol_registry.md` 里 Table 5 的两处行名要同步。",
    ),
]

# Section 3.4 block: replaced as a whole by new/sec34.tex
SEC34_START = r"\subsection{Persistent Object-State Estimation}"
SEC34_END = r"\subsection{Object-Aware Human Motion Refinement}"
