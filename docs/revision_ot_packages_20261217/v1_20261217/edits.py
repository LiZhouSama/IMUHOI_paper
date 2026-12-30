# -*- coding: utf-8 -*-
"""Sentence-level edits of the draft revision (points 2 and 3 of the 2026-12-17 discussion).

Each entry replaces one exact substring of a manuscript source under latex/.
`old` must occur exactly once in the file at the time the edit is applied (edits are applied in order).
The Section 3.4 rewrite and the appendix live in new/sec34.tex and new/appendix_ot.tex.
"""

EDITS = [
    # ------------------------------------------------------------------ Introduction
    dict(
        id="I-1", topic="三", file="sec/Introduction.tex",
        title='"short clips" 与 "open-loop"（引言第 3 段）',
        old=r"""Our preliminary system, IMU-HOI~\cite{imuhoi2026}, demonstrated the feasibility of purely inertial HOI capture on short clips by estimating hand--object contact probabilities and adaptively fusing hand-kinematic and inertial object estimates. However, under realistic time-correlated sensor noise and uninterrupted minute-long online sequences---spanning repeated grasping, carrying, placing, and regrasping---such open-loop, co-fine-tuned estimation degrades markedly as low-frequency inertial drift accumulates across regime transitions and object-loss gradients perturb long-horizon root tracking.""",
        new=r"""Our preliminary system, IMU-HOI~\cite{imuhoi2026}, demonstrated the feasibility of purely inertial HOI capture by estimating hand--object contact probabilities and adaptively fusing hand-kinematic and inertial object estimates, with quantitative evaluation on clips of 5--10\,s. Uninterrupted minute-long online sequences under realistic time-correlated sensor noise---spanning repeated grasping, carrying, placing, and regrasping---expose two error sources that such clips keep small: low-frequency inertial drift accumulates across regime transitions, and the object-loss gradients of human--object co-fine-tuning perturb long-horizon root tracking.""",
        why="会议论文 4.1 节的原话是定量评测在 5–10 s 片段上（OMOMO 约 5 s，IMHD²/BEHAVE 裁成 5–10 s），同时它在 4.2 节展示了未裁剪 BEHAVE 的定性结果，所以把 \"on short clips\" 限定为定量评测的片段长度。"
            "\"open-loop\" 删除：会议版 Eq. (7) 的惯性分支在上一帧融合位置上递推，引言自称 closed-loop design。"
            "后半句改成本稿 Table 1 能支撑的事实：长序列在线协议放大了两种误差（惯性漂移、联合微调对根轨迹的扰动）。",
    ),
    dict(
        id="I-2", topic="三", file="sec/Introduction.tex",
        title='"open-loop" 与 "stationary rest constraints"（引言第 5 段）',
        old=r"""Although IMU-HOI fuses hand-anchored forward kinematics (FK) with inertial integration, it predicts hand--object offsets and regime weights open-loop without feedback from previously estimated object states or stationary rest constraints, allowing residual velocity drift to accumulate over minute-long online sequences. In contrast, distinct interaction regimes""",
        new=r"""IMU-HOI fuses hand-anchored forward kinematics (FK) with inertial propagation through a contact-gated three-branch rule. Its offset predictors and gate read hand kinematics, inertial signals, and contact probabilities but not the object trajectory they produce, and whenever no hand is in contact the fused position follows the integrated velocity, so residual velocity error accumulates over minute-long online sequences. Yet distinct interaction regimes""",
        why="只写会议论文和被评测权重都成立的事实：(1) FK 头和 gate 的输入里没有已估计的物体轨迹（会议 3.4 节：FK 头读手部运动学与物体朝向，gate 读物体 IMU 特征；"
            "代码里 FK 头读本手位置、接触概率、物体与前臂 IMU、回归速度，gate 读接触概率、回归速度、物体加速度）；"
            "(2) 三分支融合在无手接触时把权重交给惯性分支（会议论文原话 \"no-contact naturally shifts weight to the IMU branch\"），位置由速度积分得到。"
            "不再说前作\"没有静止约束\"，也不评价它的 stationarity gate，因此与会议 3.2 节不冲突。",
    ),
    dict(
        id="I-3", topic="二", file="sec/Introduction.tex",
        title="引言里对物体状态估计的介绍改成两个机制各一句",
        old=r"""Based on this principle, we propose \emph{persistent object-state estimation}, which maintains a persistent internal object trajectory via autoregressive state feedback and leverages forearm--object relative rotations to track grasp adaptations. Extending prior-guided gating to four physical regimes, an adaptive expert fusion mechanism combines decoupled per-hand FK experts, bimanual geometric closure, inertial propagation, and static-hold anchoring for long-horizon stability.""",
        new=r"""Based on this principle, we propose \emph{persistent object-state estimation}, which maintains an internal object state and advances it through two mechanisms. \emph{Physical-prior-guided adaptive expert fusion} extends the prior-guided gating of IMU-HOI to the four physical regimes of the factorized interaction state and trains the per-hand FK experts and the gate through the fused state. \emph{Autoregressive state feedback with regime constraints} returns the estimated state to the experts and the gate, holds it in place while the object rests, and closes the kinematic chain when both hands grasp, suppressing drift over long horizons.""",
        why="原句把双手闭合和静止保持列在 adaptive expert fusion 名下，与消融分组相反（这两项在 \"w/o object-state mod.\" 那一行里被去掉）；"
            "相对旋转被单独点名成一个小点。改后每个包一句，小点只作为包的动作出现。"
            "\"decoupled per-hand FK experts\" 不再写成新设计：会议版 3.4 节与代码已经是每手一个递归 FK 头。",
    ),
    # ------------------------------------------------------------------ Experiments
    dict(
        id="E-1", topic="三", file="sec/experiments.tex",
        title='"open-loop three-branch fusion"（4.2.1 主结果）',
        old=r"""yet open-loop three-branch fusion still drifts substantially on minute-long sequences.""",
        new=r"""yet its three-branch fusion, which integrates the regressed velocity whenever no hand is in contact, still drifts substantially on minute-long sequences.""",
        why="删去 \"open-loop\"，换成漂移的机制本身：三分支融合在无手接触时走惯性分支。",
    ),
    dict(
        id="E-2", topic="二", file="sec/experiments.tex",
        title="Table 5 表注：用小节的原话说明每一行去掉了什么",
        old=r"""bottom: learned ablations, where ``w/o object-state mod.'' replaces Section~\ref{sec:ot_state} with feedback-free frame-wise fusion and ``w/o adaptive fusion'' replaces Section~\ref{sec:ot_fusion} with a single shared FK predictor weighted directly by $\boldsymbol{\pi}_t$ (best learned in \textbf{bold}).""",
        new=r"""bottom: learned ablations, each removing one mechanism of Section~\ref{sec:ot}. ``w/o state feedback \& constraints'' removes Section~\ref{sec:ot_state}, namely state feedback, the rest hold, and bimanual closure, so that the learned gate fuses the two FK experts and inertial propagation under the three-branch prior of~\cite{imuhoi2026}; ``w/o adaptive fusion'' removes Section~\ref{sec:ot_fusion}, using one shared FK predictor for both hands, fixed weights $\mathbf{w}_t=\boldsymbol{\pi}_t$, and no fused loss~\eqref{eq:hoifused} (best learned in \textbf{bold}).""",
        why="原表注说这一行 \"replaces Section 3.4.3 with feedback-free frame-wise fusion\"，读者无从知道静止候选和双手候选也被去掉了。"
            "改后两行各对应一个小节，去掉的内容与代码开关一致（v2n_wo_state：无反馈 / 无相对旋转 / 无滤波 / 无静止候选与静止门 / 无闭合，三路先验为会议版的 [p_L, p_R, 1-max]；"
            "v2_armrot_biclose：共享 FK 预测器 / 固定权重 π_t / 无融合态 HOI 损失）。",
    ),
    dict(
        id="E-3", topic="三", file="sec/experiments.tex",
        title='"open-loop object drift"（4.4.1 模块互换）',
        old=r"""but remains limited by open-loop object drift, whereas""",
        new=r"""but leaves the drift of three-branch fusion in place, whereas""",
        why="删去 \"open-loop\"。这一行保留的是 IMU-HOI 的物体模块，漂移来自它的三分支融合。",
    ),
    dict(
        id="E-4", topic="二", file="sec/experiments.tex",
        title="Table 5 的解读：每个包对应它管的 regime",
        old=r"""Between the learned ablations, IMU-HOI++ outperforms both variants on every benchmark and metric with distinct regime roles: removing persistent state modeling (\emph{w/o object-state mod.}) breaks rest and bimanual continuity---causing pre-grasp static Obj to jump from $<1$\,cm to $13.8$--$23.2$\,cm and bimanual HOI to rise by ${\sim}4$\,cm on HODome and BEHAVE while doubling mean jitter---whereas removing regime-specialized gating (\emph{w/o adaptive fusion}) primarily degrades dynamic single-hand and unheld-motion tracking on real-IMU IMHD$^{2}$ ($+8.5$ and $+24.6$\,cm Obj).""",
        new=r"""Between the learned ablations, IMU-HOI++ outperforms both variants on every benchmark and metric, and each mechanism shows in the regimes it governs. Removing state feedback and regime constraints (\emph{w/o state feedback \& constraints}) breaks rest and bimanual continuity: on HODome and BEHAVE, pre-grasp static frames, which the rest hold alone governs, rise from $<1$\,cm to $13.8$--$23.2$\,cm Obj and bimanual HOI rises by ${\sim}4$\,cm, while mean jitter doubles. Removing adaptive expert fusion (\emph{w/o adaptive fusion}) primarily degrades dynamic single-hand and unheld-motion tracking on real-IMU IMHD$^{2}$ ($+8.5$ and $+24.6$\,cm Obj).""",
        why="数字不变。两个包的名字换成小节标题的说法；指出接触前静止帧只受静止保持约束，"
            "这样包内的证据来自已有的分 regime 统计，而不是单点消融。",
    ),
    dict(
        id="E-5", topic="三", file="sec/experiments.tex",
        title='"open-loop branch mixing"（4.4.2 定性）',
        old=r"""feedback-free offset prediction and open-loop branch mixing invert and detach the lever arm""",
        new=r"""offset prediction and branch weighting without state feedback invert and detach the lever arm""",
        why="删去 \"open-loop\"，保留真实区别：偏移预测和分支加权都看不到已估计的状态。",
    ),
    # applied last: by now the only remaining occurrence is the row label of Table 5
    dict(
        id="E-6", topic="二", file="sec/experiments.tex",
        title="Table 5 行名与小节标题对齐",
        old=r"""w/o object-state mod.""",
        new=r"""w/o state feedback \& constraints""",
        why="\"object-state mod.\" 是十一月小节叫 Object-State Modelling 时的名字。现在 3.4 整节叫 Persistent Object-State Estimation，"
            "这个行名读起来像去掉了整个物体模块。改成与 3.4.2 标题一致。",
    ),
]

# Section 3.4 block: replaced as a whole by new/sec34.tex
SEC34_START = r"\subsection{Persistent Object-State Estimation}"
SEC34_END = r"\subsection{Object-Aware Human Motion Refinement}"

# Appendix: one line added to main.tex before the bibliography
MAIN_ANCHOR = "\\input{sec/experiments}\n"
MAIN_INSERT = "\\input{sec/appendix_ot}\n"
