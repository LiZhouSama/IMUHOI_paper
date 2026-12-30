<!-- Mock review, round 1. Reviewer 3: HOI capture / journal extension. Model: fresh Claude instance (general-purpose agent).
     Paper-only (packet/), independent of the other reviewers. The run was interrupted once by a gateway error (HTTP 502)
     and resumed in the same context. Saved verbatim from the agent's final answer, 2026-12-17. -->

# Reviewer 3 report: "IMU-HOI++" (journal extension of the CVPR 2026 paper "IMU-HOI")

## 1. Summary

**Problem.** Online, camera-free capture of full-body motion, the 3D trajectory of one manipulated rigid object, and the hand–object interaction state, from six body-worn IMUs plus one object-mounted IMU, with no object mesh at inference and a known initial state.

**Method.** A four-module cascade (Fig. 1): (i) a frozen part-based pose and root estimator; (ii) an interaction-state module that predicts object motion p_m and motion-conditioned hand attribution p_{s|m}, with p_s = p_m · p_{s|m}, from inertial streams, hand–object coupling cues and a yaw-aligned whole-body pose feature trained with auxiliary transition heads; (iii) an object-state module that fuses per-hand FK, bimanual, inertial and static candidates through a prior-biased learned gate and feeds the previous fused state back to its predictors; (iv) a residual head that refines pose, height and a contact-gated, leaky-integrated horizontal root correction. Inference is a sliding window (W = 60, D = 10 at 30 fps; 0.33 s delay).

**Claimed contributions.** (1) Pose-prior-guided, factorized interaction-state inference; (2) persistent object-state estimation; (3) object-aware human motion refinement; (4) a five-benchmark, full-sequence online evaluation with five-dataset mean Obj/HOI errors 67.5%/69.5% below the conference method, plus plug-in, joint-training and unseen-subject/object studies.

## 2. Extension over the conference version

**What is new.** The cascade order (pose before contact), the whole interaction-state module, the static and bimanual candidates, per-hand experts, state feedback to the predictors, the refinement head, freezing instead of co-fine-tuning the pose module, two added datasets (HODome, PA-HOI), the full-sequence online protocol, and nearly all analyses (Tables 3, 5–7; Figs. 4–10). The text is rewritten (the two texts share no 10-word sequence) and the figures are new. In volume this is enough for a TPAMI extension.

**What is carried over, and whether it is disclosed.** Carried over: the quasi-rigid model and the object-frame direction/length offset (the first line of Eq. (5) is CVPR Eq. (6)); the inertial candidate chained on the previous fused position (CVPR Eq. (7)); the prior-biased softmax gate (Eq. (7) is CVPR Eq. (8) with β = τ, extended to four regimes); the fused hand–object loss (Eq. (8); the conference L_HOI already includes "an HOI error term that directly supervises the hand–object relative pose"); the part-based pose module with two-branch root head (CVPR Sec. 3.3); the X* baselines; and a plug-in study (CVPR Table 4). The gate, the inertial candidate and Eq. (4) are attributed. The offset parameterization, Eq. (8) and the pose module are not attributed where they are introduced, and contribution 4 lists the plug-in study without saying the conference had one. The manuscript does not say whether Stage I is the conference module unchanged: its OMOMO Root error (6.56 cm, "frozen HP", Table 1) is 41% below the published 11.07 cm. There is no "differences from the conference version" statement, which TPAMI extensions normally carry.

**Is the conference method characterized correctly?** In part.

- Correct: contact inferred before pose from IMUs and regressed velocities; three-branch gate; Stage II+III co-fine-tuning (CVPR Eq. (13)); FK heads and gate that do not observe the fused trajectory.
- Wrong as worded: "open-loop" (Introduction, paragraphs 3 and 5; Secs. 4.2.1, 4.4.3). CVPR Eq. (7) propagates the inertial branch from "the previous fused position", exactly like p^I here, and the conference paper calls itself "this closed-loop design". What is new is that the *predictors* see the fused state.
- Wrong as worded: "without ... stationary rest constraints" (Introduction, paragraph 5). CVPR Sec. 3.2 has "a differentiable object-stationarity gate" that suppresses velocity and contact logits at rest. It is the direct precursor of both p_s ≤ p_m and the static candidate, and it is never mentioned.
- Incomplete: "feasibility ... on short clips". The conference tables use 5–10 s crops, but its Figs. 4–5 claim stability on untrimmed BEHAVE sequences up to about 120 s. Table 1 here (IMU-HOI on BEHAVE: 95.30/79.60 cm) contradicts that claim, and the manuscript does not say so.
- Reversed without discussion: the conference presents co-fine-tuning as beneficial ("slightly adjusts human pose and root translation to better support object translation"); here it causes "root collapse". Table 1 supports the new reading, but it is not presented as a correction.
- Fig. 1 still labels the new module "Closed-loop object-state estimation", with superscript "cl" and "internal closed loop"; the caption and text say "Persistent" and "int".

**Is the comparison against it fair?** Not demonstrably. See W1.

## 3. Strengths

- The setting has few direct competitors, and the manuscript evaluates what the conference paper only illustrated: uninterrupted minute-long online rollouts.
- The "IMU-HOI (frozen HP)" row and the cross-module swap (Table 4) are the right controls. The non-learned references in Table 5 are baselines most papers omit.
- Breadth: five datasets, four host pose estimators, unseen-subject/object splits, a perturbation study measured against the unperturbed rollout (Fig. 10), and event-aligned curves with bootstrap bands.
- The arithmetic is clean. I recomputed every "Mean" row (Tables 3, 4, 5, 7), the 67.5/69.5 and 59.3/68.6 figures, the percentages in Secs. 4.4.1 and 4.5.1, the clip-weighted "All Isolated" row, the efficiency totals, and every value repeated across tables. All agree to rounding.
- Tables bold the ablations that beat the full model, so the mixed cells are visible.
- One test uses real object-IMU recordings (IMHD²).
- The system is small and fast: 11.1 M parameters, 13.3 ms per frame.

## 4. Major weaknesses

Ordered by how much each moves my recommendation. W1–W5 are the five to fix first. W6–W7 are also required, but are mostly text and appendix work.

### W1. The comparison against the conference method cannot be trusted as presented, and the headline rests on it

**Where.** Introduction (paragraph 3); Table 1; Secs. 4.1.3, 4.2.1; contribution 4; Tables 4–5; Fig. 10.

**What.**

(a) *The IMU-HOI numbers are not reconciled with the published ones.* OMOMO is the one benchmark with short clips in both papers:

| OMOMO: Obj / HOI / Root (cm) | CVPR Table 2 | This manuscript, Table 1 |
|---|---|---|
| IMU-HOI | 11.31 / 17.44 / 11.07 | 17.17 / 14.64 / 7.17 |
| GlobalPose* | 39.31 / 40.35 / 10.80 | 18.91 / 20.51 / 7.17 |
| TransPose* | 32.09 / 40.43 / 19.36 | 26.24 / 33.15 / 15.28 |

IMU-HOI's Obj is 52% worse than published, while these two baselines are 18–52% better (DIP* with ground-truth root moves the other way, 25.84 to 66.63; CVPR Table 1). The conference's 3.5× Obj margin over GlobalPose* shrinks to 1.1×, and on PAHOI IMU-HOI (19.71) loses to three of the four velocity-integrating baselines. Against the published OMOMO Obj, IMU-HOI++ (10.63) is 6% better, not 38%. The Introduction blames "minute-long" sequences, which cannot apply to OMOMO, and "realistic time-correlated sensor noise", which is never isolated and would have to hurt IMU-HOI while helping baselines that integrate the same kind of velocity. The manuscript does not say which change (noise model, labels, window length, metric, re-implementation) produces this.

(b) *The baseline looks handicapped by the new protocol.* It is retrained on W = 60 (2 s) windows where the conference reports 5–10 s sequences, and run through "the same (W,D) sliding-window engine", which is built around the new model's stored-state re-initialization. The conference describes its model as a "causal RNN" with one pass per step; how its states are re-initialized each window is not stated. The "59-frame window echo" that Fig. 10(a) attributes to IMU-HOI is a property of this wrapper. The new interaction module reads D = 10 future frames while IMU-HOI's contact RNN is "causal", and Evt is scored at ±10 frames. The outcome is implausible for a hand-anchored method: with identical pose and interaction inputs, the conference object module scores 62.68/67.62 cm on BEHAVE (Table 4), 1.6× worse than the authors' own non-learned onset-latch rule (39.48/43.40, Table 5). A 68–80 cm *hand-relative* error means the anchoring is not operating. That needs a diagnosis.

(c) *The headline uses the weaker variant.* 67.5%/69.5% is against the co-fine-tuned model whose Root collapses (IMHD²: 65.84 vs 22.42 cm). Like for like it is 59.3%/68.6%, and that mean is dominated by BEHAVE and HODome: per-dataset Obj reductions against frozen HP are 39/32/75/64/57%.

**Why it matters.** Improvement over the conference version is the central claim of a journal extension. A reader who compares the two papers sees the old method getting worse and the baselines getting better with no explanation.

**To resolve.** (i) A protocol-bridge table: reproduce CVPR Table 2 with the current IMU-HOI code, then change one factor at a time (noise model, labels and metric, full sequences, windowed engine), with IMU-HOI++ evaluated at every step. (ii) IMU-HOI in native streaming mode, trained on its original window length, with the same lookahead as IMU-HOI++. (iii) The headline against the strongest IMU-HOI variant, per dataset. (iv) An explanation of the BEHAVE failure of the conference object module.

### W2. The claimed components are not isolated, the largest gain is unattributed, and two statements contradict Tables 3–4

**Where.** Sec. 4.3.1 and Table 3; Sec. 4.4.1 and Tables 4–5.

**What.**

*Contribution 1.*
(i) No ablation removes the transition heads, although they have a subsection (3.3.2), a figure (Fig. 2) and the term "transition-regularized" in the contribution.
(ii) "w/o pose & coupling" removes the pose feature and the coupling cues together, so the pose prior that names the contribution is never tested alone.
(iii) About half of the gain arises without either: from IMU-HOI's contact to "w/o pose & coupling", mean Seg and Evt already rise by 6.6 and 8.7 of the 15.8 and 14.4 total. Whether that comes from lookahead, factorization or training is not separated.
(iv) Factorization is mixed: the full model is third of four on L-F1, R-F1, J-Acc and Obj on IMHD², and third or last on L-F1, R-F1, J-Acc, Seg and Evt on PAHOI.
(v) "Removing pose priors and hand–object coupling ... causes the steepest drop in temporal continuity across all benchmarks" is wrong. On BEHAVE, removing factorization drops more (Seg −9.6 vs −7.8, Evt −5.5 vs −3.6). On PAHOI, the removal *raises* Seg by 2.1 and Evt by 1.8.
(vi) The downstream effect is small: replacing IMU-HOI's contact with the new module changes mean Obj by −8.2% and HOI by −3.1%, and by at most 0.35 cm on OMOMO, HODome and PAHOI, despite +24 and +12 Seg points on the first two. Fig. 6 does not explain this as Sec. 4.3.4 says: under the same injected errors OMOMO is *more* sensitive than BEHAVE (about 9.4 vs 3.1 cm for a 1 s early release, read from the plot; the quoted "5.6–9.4 cm" leaves the BEHAVE value out).

*Contribution 2.* Table 5 removes two bundles. Either removal leaves the system within about 10% of the full model in Obj (three long sets: 28.75 and 28.13 vs 25.77 cm). Yet the conference object module under the same interaction inputs gives 44.00/40.62 (Table 4). Most of the gain from 44 to 26 cm is therefore explained by neither named component. There is no "without both" row and no list of what else differs (static candidate, training procedure, reach statistics, rotation descriptors, initialization). The per-regime figures that carry the interpretation in Sec. 4.4.1 ("<1 cm to 13.8–23.2 cm", "~4 cm", "+8.5 and +24.6 cm") appear in no table.

*Interaction of the two.* The claim that "clean contact transitions and persistent state tracking reinforce each other" is not what Table 4 shows. The new interaction module is worth 33.9% of Obj with the conference object module and 9.9% with the new one (HOI: 28.5% and 4.5%). The new object module makes the new interaction module less necessary.

*Statistics.* Every table is a single run without intervals, and many conclusions rest on differences of 0.05–0.5 cm.

**Why it matters.** Contributions 1 and 2 are the paper. The evidence shows that the system works, not that these components are the reason.

**To resolve.** Single-factor rows: transition heads; pose feature alone; coupling cues alone; D for every contact predictor; static candidate; feedback z_t; per-hand decoupling; learned gate; bimanual candidate. A bridge row from the conference object module to the new one. A per-regime table (static, unimanual, bimanual, unheld) for all rows. At least three seeds or paired sequence-bootstrap intervals. Correct the two sentences.

### W3. Nothing is measured with real body-worn IMUs, and the synthetic protocol removes the error sources this method is most exposed to

**Where.** Secs. 3.1, 4.1.1, 4.1.3; Introduction ("practical online capture").

**What.**

- Body IMUs are synthesized on all five benchmarks. Only the IMHD² object IMU is real, and its synthetic counterpart is reported as an aside ("+1.12/+1.27 cm vs. +6.16/+6.65 cm") with no table.
- The orientation noise is a 1° offset, 0.1° white noise and a 0.01°/√s walk, and Sec. 3.1 assumes "a shared sensor heading reference". The model lists no inter-sensor heading error or magnetic disturbance, no sensor-to-segment or sensor-to-object mounting error, no lever arm between the object reference point and the sensor, and no synchronization error. The FK candidate R_O·u·ℓ and the cue B_s = R_O^T R_F,s ("directly observable", Eq. (1)) are exactly what these errors corrupt: a 10° relative heading error moves a 40 cm offset by 7 cm.
- Every subject is replaced by a "neutral zero-shape template". Unless object trajectories were re-targeted (not stated), the hands of a mean-shape body are not where the subject's hands were, while the object keeps its metric pose. Ground-truth offsets, the contact labels ("palm-to-surface proximity on the canonical zero-shape skeleton") and the HOI metric then contain shape mismatch. A real user has a shape.
- S_0 now includes velocities and contact state (the conference S_0 did not). How p_O(0) would be obtained in use is not discussed.
- External hosts are "trained from scratch per dataset ... without external motion-capture pretraining", which is not how those methods are used, and their lookahead is not matched to the 0.33 s used here (DIP and TransPose use about 83 ms, to my knowledge). The Root and MPJPE rankings of Sec. 4.2.1 say little about those methods.

**Why it matters.** Sparse-IMU capture papers at this level, from DIP to GlobalPose, report real-IMU results, and the conference paper's Fig. 1 advertises "Portable stick-on IMU Sensors". Without such results the paper speaks to a simulation.

**To resolve.** A real recording with six body IMUs, an object IMU and optical ground truth, even a small one (to my knowledge no public set offers raw body and object streams; if so, say it). Sensitivity curves for relative heading error, mounting offset and S_0 error. Per-subject shape. Hosts pretrained and then fine-tuned. A latency sweep over D in {0, 2, 5, 10}.

### W4. "Long-horizon stability" is overclaimed, the error budget points away from the stated limitation, and no failure of IMU-HOI++ is shown

**Where.** Introduction and contribution 2 ("suppress long-horizon drift", "long-horizon stability"); Secs. 4.2.2, 4.4.2–4.4.3; Figs. 3, 7, 8, 9; Table 2.

**What.**

- Fig. 7 plots a cumulative mean. Reading the yogaball curve (about 18 cm at 38 s, 32.8 cm at 63.7 s), the mean instantaneous error of IMU-HOI++ over the last 26 s is about 55 cm and still rising. On monitor it sits at 35–40 cm from about 10 s on. The pelvis-anchored renderings hide this. These two BEHAVE sequences are the only time-resolved evidence.
- With ground-truth root (DIP* host, Table 2), Obj is still 16.27 cm on BEHAVE, against 21.37 with the authors' root at comparable MPJPE. HOI stays at 15–18 cm on the three long sets for every host and every interaction ablation (Tables 2–3; DIP* on HODome is the one exception). The dominant term is therefore what Sec. 4.2.2 calls the "mesh-free palm–object offset baseline", not root drift. Yet Sec. 4.4.3 names only root drift and unheld motion as "physical boundaries". Sixteen centimetres of hand-relative error is about two palm widths; the figures show selected windows where the object sits in the hands.
- Contact quality on the long sets remains low in absolute terms: Seg 37–45%, Evt 23–35%.
- Sec. 4.4.3 is titled "Failure-Case Analysis", but Fig. 9 shows only failures of the baseline. Fig. 3 shows only two-handed windows, the regime with a dedicated expert. No figure states how its examples were chosen. In Fig. 8 the IMU-HOI++ sequence error is below its dataset mean in four of five rows (IMHD²: 17.3 vs 31.71).
- Scope is not stated: one rigid object, hands only (the benchmarks include sitting), no sliding, flat floor, known S_0, object rotation taken from the sensor and never evaluated.

**Why it matters.** Long-horizon online capture is the claim that separates this paper from its conference version. A reader needs to know what error to expect after a minute and where it comes from.

**To resolve.** Dataset-level instantaneous error against elapsed time (Obj, HOI, Root, with intervals) for all pipelines. An oracle table for IMU-HOI++ (ground-truth root, pose, interaction state, offset). Percentiles and success rates. Mesh-based plausibility at evaluation time (penetration, hand–surface distance). A failure gallery for IMU-HOI++ with a stated selection rule. A limitations section that states the drift that remains.

### W5. Object-aware refinement (contribution 3) is small, not shown to be object-driven, and sometimes harmful

**Where.** Sec. 3.5; Table 2 ("w/o Ref."); Table 6.

**What.** On the authors' backbone, refinement lowers Root by 1.3–1.4 cm on four sets and by 0.41 cm on BEHAVE, which is 2.5–6% on the three long sets. MPJPE changes by 0.00–0.07 cm and HOI by at most 0.05 cm. With TransPose* on IMHD², Obj, MPJPE and Root all get worse. On the unseen-subject BEHAVE split, Root rises from 17.19 (frozen HP, which carries the unrefined root in Table 1) to 17.73; the text does not mention it. There is no object-blind control: a residual head trained on a frozen estimator's errors can help with no object input. None of the design claims of Sec. 3.5 (yaw-aligned decomposition against direct regression, the gate ν_t, the leak τ_ref) is ablated. By construction (Eq. (11)) the horizontal correction is a leaky integral with a 5 s time constant that excludes root–object offsets, so it decays after release and cannot hold a standing correction of accumulated drift. The one absolute cue an object offers, a resting object as a landmark when it is re-grasped, is used in the other direction: the object is re-anchored to the drifted body (Fig. 10(b)).

**Why it matters.** It is one of three method contributions, and "reciprocal" coupling is how the Introduction motivates it.

**To resolve.** An object-blind refinement control, the three design ablations, and Root error split into in-contact and free-walking phases. Otherwise present it as a component, not a contribution.

### W6. The account of the conference method and the disclosure of overlap need correcting

**Where.** Introduction; Secs. 3.1, 3.2, 3.4; Fig. 1. Details are in Section 2 above.

**Why it matters.** An extension must state exactly what it inherits and must describe its predecessor as published. "Open-loop" and "no stationary constraint" make the delta look larger than it is.

**To resolve.** Text only: a differences paragraph; attribution at Eqs. (5) and (8) and in Sec. 3.2; the precise statement in place of "open-loop"; a mention of the stationarity gate; an acknowledgment of the conference's long-horizon claim and of the co-fine-tuning reversal; a corrected Fig. 1.

### W7. The method cannot be reimplemented from the 16 pages, and the evaluation protocol has gaps

**Where.** Secs. 3.4.3, 3.6.1, 4.1.

**What.** x_s(t), which appears in the central updates Eqs. (10) and (12), is never defined: neither how p^B enters it nor what "temporally filtered" means. L_traj, L_exp, L_biman, L_ref and the "boundary-consistency regularization" have no formulas. λ_mar, λ_ant, the loss weights, the scheduled-sampling schedule, the number of epochs, the thresholds that define m_t and c_s, and the decision threshold for binary contact are not given. No validation split is mentioned, so how checkpoints and the hyper-parameters shared across benchmarks were selected is unknown. HOI is computed over "active" contact, and c_s = 0 whenever m_t = 0, so hands holding a stationary object are excluded, which is the regime where the static anchor can separate from the estimated hands. There is no supplementary video, which is standard for judging temporal quality in this area.

**To resolve.** An appendix with definitions and settings (page 16 is two-thirds empty), a stated selection protocol, HOI over physical contact as well, and a video.

## 5. Minor issues

**Text against tables and figures**

- Sec. 4.2.1, Root "13%–30% below the strongest external baseline": against TIP*/TransPose*/GlobalPose* the range is 15.4–29.6%. The 13% arises only if the authors' own IMU-HOI (PAHOI, 6.23) counts as external.
- "closely matches physics-optimized GlobalPose* elsewhere": MPJPE is 8–12% higher on four sets.
- Sec. 4.2.2: unmentioned, on PAHOI attaching the modules raises Obj above the raw host for TransPose* (11.84 to 13.46) and GlobalPose* (8.29 to 9.15).
- Sec. 4.3.1 calls IMHD² "nearly always-moving" ("m_t ≈ 1"), yet M-F1 there is 70.0/70.2/70.2/70.2 for four different predictors. A constant "moving" output scoring 70.2 implies about 54% moving frames. Please explain.
- Sec. 4.3.3 reports only release slopes. Fig. 5 shows hand-contact onset slopes of 1.0×, 0.9× and 1.4×. The motivation (Introduction, paragraph 4; Fig. 2) is anticipation of onsets, where there is no gain on OMOMO and BEHAVE.
- Sec. 4.3.2: b_t is trained with the labels that color Fig. 4(a), so beating raw kinematics under k-NN does not test whether "posture alone" is discriminative. A supervised probe on raw kinematic windows is the control. The phrase "clean cross-subject clusters" does not describe 0.58–0.64 on HODome and BEHAVE, and "cross-subject" is undefined on a split where subjects overlap.
- Sec. 4.5.2, "matching single-domain accuracy": joint training is worse on all five OMOMO metrics (Root +9.7%) and on BEHAVE HOI (+4.8%), and the mean MPJPE gain comes from IMHD² alone. The unified model is tested in-domain only.
- Sec. 4.5.1, "only a 2–3 cm ... gap" compares different clips. Against the main split, OMOMO HOI goes from 8.58 to 13.44. The held-out objects (large box, small table) have seen siblings.
- Table 1: IMU-HOI and GlobalPose* have the same OMOMO Root (7.17). Please check.

**Notation and wording**

- Eq. (2) is an identity under the label definition (c_s = 0 if m = 0), not a modelling assumption. Say which inductive bias the parameterization adds.
- Sec. 3.1 reads as if DIP ran at 30 fps with W = 60, D = 10.
- "Causal" describes a protocol with a 10-frame lookahead, and an encoder that reads it (Sec. 3.3.1). "Fixed-lag" is the accurate term.
- "HOI" names both the task and a metric. "Offset" names the hand–object vector and, in Fig. 5, a release. "PA-HOI"/"PAHOI", "IMU-HOI++"/"IMUHOI++" and "Obj"/"Obj Err" alternate. "HP" is never expanded.
- MPJRE as "mean absolute axis-angle component error" is non-standard; use the geodesic angle.
- The 6D rotation representation, scheduled sampling, t-SNE and AdamW are uncited.
- The title should say what the paper does.

**Layout and figures**

- Eq. (3) runs out of its column and overprints the right column (page 5).
- Tables 2–4 are set with about 1 pt column separation; in Table 4 the row labels touch the first number. Table 2 (20 columns) is hard to read in print.
- Fig. 5: the slope annotations overlap the curves.
- Fig. 6: the caption says "3–10-frame flicker"; the axis is "Flipped contact frames (%)".
- Fig. 10(a): the time axis is nonlinear and the counts in the panel titles are unexplained.
- Fig. 1 has no panel for the refinement head.
- A dataset table is missing (sequences, hours, subjects, objects, share of static, unimanual, bimanual and unheld frames).

**Unwritten parts, briefly.** Related work must position against: wearable HOI without object instrumentation (Interaction Replica, ECHO, and the recent IMU4D preprint, which uses wearable IMUs alone); ranging-aided inertial capture (Ultra Inertial Poser, cited by the conference paper, and successors), the obvious remedy for the unobservable non-contact phase; learned inertial odometry (RoNIN, TLIO); zero-velocity updates, contact-aided filtering and interacting-multiple-model estimation, of which the four-regime fusion is a learned counterpart; and boundary-aware action segmentation (ASRF, BCN), whose boundary heads the endpoint head resembles. The conclusion needs a limitations paragraph.

## 6. Questions for the authors

1. Can the current IMU-HOI code reproduce CVPR Table 2? Which protocol change accounts for 11.31 to 17.17 cm on OMOMO?
2. Is Stage I the conference pose module unchanged?
3. How are IMU-HOI's recurrent states initialized at each window in your engine? Does "w/o pose & coupling" keep the D-frame lookahead?
4. Why does the conference object module reach 67–75 cm HOI on BEHAVE, with or without your interaction state, when latching the onset offset gives 43 cm?
5. How were checkpoints and hyper-parameters selected? Is there a validation split?
6. Which thresholds define m_t and c_s? What share of physical-contact frames has m_t = 0? Which hand estimate (baseline or refined) enters Eq. (15), and does the conference use the same HOI definition?
7. Is p_O the object origin or the sensor location? For the real IMHD² IMU, how are lever arm, frame alignment and time offset handled? Please tabulate the synthetic-object-IMU results.
8. Table 5 "IMU-only" and GlobalPose* (Table 1) both integrate a learned object velocity from p_O(0), yet differ by 2–3× on the long sets (182.52 vs 83.90 on BEHAVE). Why, and why not use the better estimator for p^I?
9. Training windows start from ground-truth states (Sec. 3.6.1), while each test window starts from the model's stored state. Is the recursion ever trained on its own accumulated error?
10. Is the hand anchor the wrist or the palm? A forearm IMU does not observe wrist articulation.

## 7. Requested additional experiments and analyses

**Must-have**

1. A protocol-bridge table from the conference setting to the new one, for IMU-HOI and IMU-HOI++; IMU-HOI in native streaming mode with matched lookahead (W1).
2. Single-factor ablations for contributions 1–3, the bridge row for the object module, a per-regime table, and seeds or intervals (W2, W5).
3. Real-IMU evidence: a recording with real body and object IMUs; sensitivity to relative heading, mounting and S_0 error (W3).
4. Dataset-level error-against-time curves, an oracle error budget, and a failure analysis of IMU-HOI++ with a stated selection rule (W4).
5. An object-blind refinement control (W5).
6. A stated model-selection protocol, and HOI over physical contact (W7).

**Nice-to-have**

- Lookahead and window sweeps (D, W) for accuracy against latency; CPU timing.
- Leave-one-dataset-out generalization for the unified model.
- A variant given coarse object dimensions, as an upper bound on what mesh-freeness costs.
- A classical switching-filter baseline (IMM or EKF with contact-switched constraints) on the same inputs.
- Mesh-based plausibility metrics and object rotation error.
- A resting-object landmark correction of the root at re-grasp.

## 8. Scores

| Criterion | Score (1–5) |
|---|---|
| Novelty | 3 |
| Technical soundness | 3 |
| Experimental evidence | 2 |
| Clarity | 3 |
| Significance | 3 |

Novelty: a substantial system-level extension, but the individual ideas (regime-switched fusion with a static hold, factorized contact, boundary heads, residual refinement) have clear precedents. Soundness: I found no error in the formulation; several statements contradict the tables, and the baseline protocol is undocumented. Evidence: large in volume, weak where it counts (W1–W4).

**Recommendation: Major Revision.** W1 and W2 decide it. If the bridge experiment shows that the gain over a fairly run IMU-HOI is far below what Table 1 suggests, or if the named components cannot be isolated, my recommendation moves to Reject and Resubmit. If both hold up and real-IMU evidence is added, the paper would be acceptable.

**Confidence: 4.** Limited by having no code, supplement or video: I cannot check how the baselines were run, and the values I cite from Figs. 6 and 7 are read off plots.

## 9. Access statement

**Packet files opened.** Nothing outside the packet folder was opened, and no file was created or modified; recomputation used in-memory scripts.

- `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/README.md`
- `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/paper/tex/` : `main.tex`, `Introduction.tex`, `method.tex`, `experiments.tex`, in full.
- `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/paper/figures/` : all ten PNGs.
- `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/paper/pages/` : `page-01.png` to `page-16.png`.
- `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/paper/main.pdf` : page 5 only, to confirm the Eq. (3) overflow.
- `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/prior_cvpr/IMUHOI-CVPR2026.txt` in full.
- `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/prior_cvpr/pages/` : `page-01.png` to `page-08.png`. Pages 9–10 (references) were read as text only. The conference PDF was not opened.

All figure and page images were viewable. Numbers cited from Figs. 4, 5, 8 and 10 are printed in the figures; those from Figs. 6 and 7 are approximate readings. Project information present in my context was not used.

**Web queries issued** (literature only; no manuscript text, numbers or figures):

1. sparse inertial sensors human-object interaction capture object-mounted IMU full-body pose and object trajectory without cameras
2. wearable IMU human object interaction motion capture contact estimation object tracking arXiv 2025
3. inertial motion capture human-object interaction 2026 IMU on object diffusion or transformer "object IMU" full-body sparse sensors new method
4. ultra-wideband ranging sparse IMU motion capture object tracking human-object interaction drift-free position
5. IMU4D 4D human-object understanding from wearable IMUs (plus one fetch of that preprint's arXiv abstract page)
6. HiT calibration-free wearable IMU human object 4D arXiv 2611.36562
7. dataset real IMU attached to objects and body human-object interaction inertial benchmark sparse IMU 2025 2026
