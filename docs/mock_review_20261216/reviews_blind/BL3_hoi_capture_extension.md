<!-- Blind control, round 1. Reviewer BL3: same profile and prompt as R3 (HOI capture / journal extension). Model: Claude claude-fable-5-2, effort xhigh, run headless from an isolated directory holding only a copy of the packet (no project instructions, no memory index, no git information in context). Saved verbatim from the run's final result, 2026-12-17. -->

**Reviewer 3 report: "IMU-HOI++" (mock review, target venue IEEE TPAMI)**

Bottom line: Major Revision. The engineering direction is right and the arithmetic is clean. Three things block acceptance: the headline comparison is against a re-trained conference baseline that nothing ties to the published method, no experiment uses real body-worn IMUs, and the ablations do not show where the improvement comes from.

## 1. Summary

**Problem.** Camera-free capture of a person manipulating one rigid object from six body-worn IMUs and one object-mounted IMU, with no object mesh. Outputs are SMPL pose, root translation, object translation, and per-hand contact and object-motion probabilities, produced online from a ground-truth initial state. Object rotation is read directly from the object IMU.

**Method.** A four-module cascade:
- a frozen part-based human module carried over from the conference paper;
- an interaction module that encodes reconstructed body motion in a yaw-aligned frame, predicts object motion p_m and conditional hand attribution p_{s|m}, and multiplies them (Eq. 2), with two training-only heads for transition boundaries and upcoming transitions;
- an object module that fuses per-hand FK offsets, a bimanual midpoint candidate, velocity propagation and a static hold through a prior-biased softmax gate (Eqs. 5–7, 10), with the previous fused state fed back to the predictors (Eq. 9);
- a residual refinement of pose, height and contact-gated, leaky-integrated horizontal root velocity (Eq. 11).

Inference uses a 60-frame window plus 10 future frames at 30 fps (0.33 s delay).

**Claimed contributions.** (1) pose-prior-guided, factorized interaction-state inference; (2) persistent object-state estimation; (3) object-aware human refinement; (4) five benchmarks under a full-sequence online protocol, with 67.5%/69.5% lower mean Obj/HOI than IMU-HOI, plus plug-in, joint-training and unseen-subject/object analyses.

## 2. Extension over the conference version

**What is new.** The pipeline is reordered (pose before contact). New elements are the pose encoding, the p_m·p_{s|m} factorization, the transition heads, the static and bimanual candidates, state feedback, the refinement module and the fixed-lag window engine. HODome and PA-HOI are added, as are full-sequence evaluation, a time-correlated noise model, contact metrics, cross-module swaps, non-learned references, unseen splits, joint training and a perturbation test. All figures are new and I found no reused text.

**Carried over.** The human module, the quasi-rigid model and direction-times-length offset (CVPR Eqs. 4–6), the velocity-propagation branch (CVPR Eq. 7), the prior-biased softmax gate (CVPR Eq. 8), the starred baselines, the 80/20 split and the plug-in idea (CVPR Table 4). Most of this is acknowledged by citation at the point of use.

**Is it enough for TPAMI?** In volume, yes. In demonstrated substance, not yet: the ablations attribute only a small part of the gain to the named mechanisms (W3), and one conference design choice (co-fine-tuning) is simply removed.

**Disclosure.** Partial. There is no consolidated statement of differences, and three reversals of the conference paper are not stated as such:
- The CVPR paper presents joint fine-tuning of pose and object stages as beneficial (Sec. 3.5). The manuscript calls the result "co-fine-tuning root collapse".
- The CVPR paper claims state-of-the-art pose error on all datasets. In manuscript Table 2, GlobalPose* has lower MPJPE on four of five benchmarks.
- The CVPR paper claims long-horizon stability on untrimmed BEHAVE sequences ("IMU-HOI remains stable for the entire sequence", Fig. 4; "Fusion remains stable and attached" at about 120 s, Fig. 5). The manuscript says IMU-HOI was shown "on short clips" and reports 95.30 cm Obj for it on full BEHAVE sequences.

**Characterization of the conference method.**
- Accurate: contact was inferred before pose from inertial signals and regressed velocities; offsets and gate weights received no trajectory feedback (FK heads see "hand kinematics and object orientation", the gate sees "object IMU features"); three-branch gating; co-fine-tuning.
- Incomplete or inaccurate:
  - "Open-loop" omits that CVPR Eq. 7 chains the IMU branch on the previous fused position, and that the paper calls itself a "closed-loop design".
  - "Without … stationary rest constraints" omits the conference's "differentiable object-stationarity gate" that down-weights velocity and contact logits when the object is still (CVPR Sec. 3.2). That gate is the functional precursor of the new factorization and is never mentioned.
  - "Decoupled per-hand kinematic experts" (Sec. 3.4.2) are presented as part of the new design, but CVPR Sec. 3.4 and Fig. 2 already describe one recurrent head per hand.

**Numbers.** The manuscript quotes no figure from the conference tables. Every IMU-HOI number is a re-run under a new protocol. The same named systems on the same datasets compare as follows (Obj / HOI / root, cm):

| Dataset | System | CVPR Table 2 | Manuscript Table 1 |
|---|---|---|---|
| OMOMO | IMU-HOI | 11.31 / 17.44 / 11.07 | 17.17 / 14.64 / 7.17 |
| OMOMO | GlobalPose* | 39.31 / 40.35 / 10.80 | 18.91 / 20.51 / 7.17 |
| IMHD² | IMU-HOI | 43.97 / 43.39 / 18.37 | 83.42 / 37.94 / 65.84 |
| IMHD² | GlobalPose* | 103.27 / 108.33 / 58.36 | 270.24 / 262.96 / 43.12 |
| BEHAVE | IMU-HOI | 20.90 / 25.74 / 11.14 | 95.30 / 79.60 / 26.67 |
| BEHAVE | GlobalPose* | 42.38 / 45.47 / 16.05 | 83.90 / 97.58 / 20.84 |

Longer sequences explain the IMHD² and BEHAVE rows in direction. They do not explain OMOMO, where clips are about 5 s in both papers: IMU-HOI's Obj rose by half while GlobalPose*'s halved. The manuscript does not comment.

**Fairness.** Not established; see W1. The "IMU-HOI (frozen HP)" row is a fair and useful control, and it should be the headline.

## 3. Strengths

1. The extension attacks the real weakness of the conference system (long sequences with repeated grasp, release and regrasp) instead of only adding datasets.
2. The frozen-HP control, the cross-module swap (Table 4) and the non-learned references (Table 5) are the right experiments. They expose more than the text says.
3. Table 2 includes "w/o Ref." rows and a ground-truth-root host, which lets a reader separate root drift from offset error.
4. The perturbation test (Fig. 10) is a sensible check of a recursive estimator and reports the unobservable out-of-contact case honestly.
5. Every macro average and almost every percentage I recomputed from Tables 1–7 reproduces. Exceptions are listed in Section 5.
6. Fig. 7 does not use best-case sequences: IMU-HOI++ ends at 32.8 and 33.7 cm against a BEHAVE mean of 21.37 cm.
7. Eq. 6 is a correctly normalizable regime score, and the staged training is reasonable.

## 4. Major weaknesses

**W1. The comparison with IMU-HOI is against a re-trained variant under a changed protocol, with no link to the published method.** (Sec. 4.1.3; Tables 1, 3, 4, 6; Figs. 5, 10; contribution 4.)

- *Changed by the authors' own description.* IMU-HOI is retrained on 60-frame (2 s) windows, whereas it was designed for 5–10 s crops. It is trained under a new noise model. It is run through the sliding-window engine with "causal contact", while IMU-HOI++'s interaction module reads 10 future frames. The conference describes "a single feed-forward pass per step". The window "echoes" attributed to IMU-HOI in Fig. 10(a) (r ≈ 0.56–0.71) can only come from that engine.
- *Not stated.*
  - Where IMU-HOI's p_m comes from (Table 3 caption, Fig. 5). The conference predictor outputs p_L and p_R only.
  - Whether the baseline was trained on the new "moving-object-only" contact labels.
  - Whether its stationarity gate, calibration loss and consistency losses were kept.
  - How the co-fine-tuning weight and stopping point were chosen.
- *Signs the baseline is not behaving like a tuned method.*
  - On BEHAVE Obj it is worse than three of four naive velocity-integration baselines (95.30 vs 83.90, 84.91, 88.10).
  - On six-second PAHOI clips it is also worse than three of four (19.71 vs 8.29, 11.84, 15.01).
  - The non-learned "Offset-Latch + Rest-Hold + IMU" rule (Table 5) beats IMU-HOI (frozen HP) on four of five benchmarks, though the rule uses the new contact outputs.
  - With identical contacts on the long benchmarks, that rule matches the conference object module (44.70/43.56 vs 44.00/40.62 cm).
  - IMU-HOI (frozen HP) scores 86.75/75.21 cm on the seen-subject BEHAVE split but 38.21/34.33 cm on the harder unseen-subject split (Table 6). The relative Obj gain on BEHAVE falls from 75% to 34% between two tables.
  - IMU-HOI and GlobalPose* have identical OMOMO Root (7.17) in Table 1. This may be a coincidence; please verify.

*Why it matters.* The 67.5%/69.5% figure is the paper's central claim, and Tables 3–6 and Figs. 4–10 all lean on this baseline.

*To resolve.*
- (a) Reproduce CVPR Tables 1–2 with the current code under the conference protocol and print them beside the published values.
- (b) Evaluate IMU-HOI on full sequences in native streaming mode, trained with its own crop length and losses, and with the same lookahead given to its contact head.
- (c) Add one table that changes a single protocol factor per row (noise model, sequence length, training window, inference engine).
- (d) Explain the BEHAVE seen/unseen discrepancy and the PAHOI result.
- (e) Lead with the frozen-HP reductions (59.3%/68.6%, which I confirm), and state that the conference's long-horizon claims did not survive the new conditions.

**W2. No experiment uses real body-worn IMUs, and the simulated conditions are milder than capture.** (Sec. 4.1.1.)

All body IMUs on all five benchmarks are synthesized from motion capture retargeted to a zero-shape template, with ±4-frame (±0.13 s) smoothing. Only the IMHD² object IMU is real. The manuscript does not discuss the following consequences:

- (i) Hand anchors, contact labels and the HOI metric all live on a mean-shape body. HOI is therefore not the error between a real hand and the object, and the bone-length problem of a real system is removed.
- (ii) The orientation error model (1° offset, 0.01°/√s walk) leaves R_O almost exact. R_O is used unfiltered as the object's rotation, in the lever arm R_O·d and in B_s. Indoor heading errors of several degrees are common. No object rotation error is reported, even for the real IMHD² sensor.
- (iii) Smoothing removes the impact transients at pick-up and put-down that a real object IMU shows.
- (iv) The noise parameters are called "realistic mid-tier MEMS" without citation, fit or sweep, although the Introduction blames this noise for the conference method's degradation.
- (v) The real-versus-synthetic shifts in Sec. 4.2.1 (+1.12/+1.27 cm; +6.16/+6.65 cm for IMU-HOI) come from a synthetic-IMU IMHD² run that appears in no table.
- (vi) The system needs a ground-truth initial state including velocities and contact.

*Why it matters.* The Introduction promises "practical online capture" in "unconstrained environments". DIP, TransPose, PIP and the consumer-device papers all report at least one real-sensor evaluation.

*To resolve.* Add a real end-to-end recording, even a small one (a few subjects and objects with optical ground truth). Failing that, the minimum set is:
- the human module on a public real-IMU benchmark;
- noise-level and object-heading-error sweeps (up to about 10°);
- true-shape evaluation;
- object rotation error on IMHD²;
- a synthetic-versus-real IMHD² table;
- initial-state error sensitivity;
- claims reworded accordingly.

**W3. The ablations do not show where the gain over the conference method comes from.** (Tables 3–5; Sec. 4.4.1.)

On the three long benchmarks, with the new interaction module in every row, mean Obj/HOI are:

| Object module | Obj / HOI (cm) |
|---|---|
| Conference object module (Table 4) | 44.00 / 40.62 |
| "w/o object-state mod." (my average of the three long benchmarks from Table 5) | 28.75 / 19.56 |
| "w/o adaptive fusion" (same) | 28.13 / 17.08 |
| Full system | 25.77 / 16.50 |

About 85% or more of the object-module improvement is therefore already present with either named mechanism removed. Over five benchmarks each removal costs 1.6–2.1 cm Obj.

Things never ablated: the static candidate, the bimanual candidate and pair gate, the B_s features, the reach quantiles, the temporal filter producing x_s, window-start initialization, scheduled sampling and BPTT, and Stage IV.

On the interaction side:
- The transition heads (L_end, L_ant) are named in contribution 1 and have no ablation.
- "w/o pose & coupling" removes two things at once.
- Lookahead D is not varied.
- "w/o adaptive fusion" uses "a single shared FK predictor", which is weaker than the conference's per-hand heads.

Sec. 4.4.1 concludes that the two modules "reinforce each other". Table 4 shows the opposite of synergy: interaction alone −22.61 cm Obj, object alone −38.00, both −40.84. Given the new object module, the new interaction module adds 2.84 cm Obj (9.9%) and 0.79 cm HOI (4.6%).

*Why it matters.* TPAMI accepts an extension for its identified technical advance. At present the reader cannot tell whether "persistence", the static hold, the training recipe or the baseline's handicap (W1) does the work.

*To resolve.* Add an incremental path from IMU-HOI (frozen HP) to IMU-HOI++, one change per row, on all five benchmarks with confidence intervals. Add single-factor rows for L_end, L_ant, pose prior, coupling cues, and D ∈ {0, 5, 10}.

**W4. Main results are on a split where subjects and objects are shared between train and test.** (Sec. 4.1.1; Tables 1–5, 7.)

For a mesh-free method that must infer the hand-to-sensor offset, a random 80/20 sequence split is the favorable case. The only disjoint evidence is Table 6:
- It compares against IMU-HOI (frozen HP) alone.
- It tests unseen objects only on OMOMO, where each withheld category (large box, small table, floor lamp) has a close sibling left in training (small box, large table, clothes stand/tripod). HOI still rises from 10.14 cm (unseen subject) to 13.44 cm (unseen object); the main-split figure is 8.58 cm.
- There is no unseen-object test on any minute-long benchmark and no cross-dataset test. Table 7 is joint training, not transfer.

OMOMO and BEHAVE publish subject- or sequence-defined splits that the main tables do not use.

*To resolve.* Make subject-disjoint splits the main protocol. Add unseen-object strata on BEHAVE or HODome. Add leave-one-dataset-out. Include all baselines in Table 6.

**W5. Contribution 3 (object-aware human refinement) is weakly supported.** (Sec. 3.5; Tables 2, 6.)

- On the authors' backbone, refinement changes MPJPE by 0.00–0.07 cm (mean 3.24 → 3.20), and by 0.01 cm or less on unseen OMOMO strata.
- HOI changes by at most 0.24 cm anywhere in Table 2.
- The Obj gain equals the Root gain to within about 0.2 cm on the authors' own backbone. This is a root correction passed through to the object, not improved "hand-aligned object tracking".
- Root improves by 2.5–6.2% on the three long benchmarks.
- Root gets worse on TransPose*/IMHD² (29.94 → 30.22).
- If the frozen-HP row is the unrefined backbone, as in Tables 1–2, Root also gets worse on unseen-subject BEHAVE (17.19 → 17.73). The text does not mention this.
- The largest pose gains are on the weakest host (DIP*, −1.54 cm on HODome), which is what a generic pose corrector would produce.
- No control removes the object inputs at equal capacity.
- With τ_ref = 5 s the correction decays with a 5 s time constant, including during contact. It cannot hold accumulated drift, and it relaxes back to the baseline after release, which is the behavior Sec. 3.5 criticizes.
- "SE(2)-equivariant" is true by construction and untested.

*To resolve.* Add the no-object control and a τ_ref sweep including no leak, report significance, and narrow the claim to what the data support.

**W6. Evidence for contribution 1 is mixed, and parts of the text contradict Table 3.** (Sec. 3.3, 4.3; Table 3; Figs. 4–6.)

- (i) Under the label definition (c_s = 0 whenever m = 0), Eq. 2 is the chain rule. Its stated benefit (stationarity suppresses contact) is what the conference stationarity gate did.
- (ii) "w/o factorization" is better or tied on seven of eight metrics on IMHD² and six of eight on PAHOI, and on Seg and M-F1 on OMOMO. Mean differences in F1 and J-Acc are 0.6 points or less, from single runs.
- (iii) *Incorrect as written:* "w/o pose & coupling causes the steepest drop in temporal continuity across all benchmarks". On BEHAVE, removing factorization drops more (Seg −9.6 vs −7.8; Evt −5.5 vs −3.6). On PAHOI both ablations beat the full model.
- (iv) Downstream, replacing IMU-HOI contact changes mean Obj by 8.2% and HOI by 3.1%. On OMOMO, HODome and PAHOI the change is within ±0.35 cm, and three of six entries favor IMU-HOI contact.
- (v) Absolute Seg-F1 is 37–45% and Event-F1 23–35% on the long benchmarks, at a ±10-frame tolerance equal to the lookahead. The lookahead advantage over IMU-HOI's causal head is not controlled.
- (vi) On IMHD², M-F1 is 70.2 for three variants and 70.0 for the fourth, while the text says m_t ≈ 1 and J-Acc is 82–84%. If nearly all frames are positive, positive-class F1 cannot be below motion accuracy, which is at least J-Acc. One of the three statements, or the metric definition, is off.
- (vii) Label thresholds are not given, and labels come from a mean-shape body. The ground-truth motion curves in Fig. 5 show frequent short pauses.
- (viii) Fig. 6 is introduced to explain why contact errors matter on long streams and not on short clips. It shows OMOMO at least as sensitive as BEHAVE (9.4 and 8.0 cm vs 3.1 and 2.2 cm for 30-frame shifts).
- (ix) Fig. 5: the "w/ IMU-HOI contact" tail sits roughly midway between IMU-HOI and IMU-HOI++ on BEHAVE and HODome, not "nearly the same". Onset slopes (0.9×–1.4×) go unmentioned.
- (x) b_t is a function of body IMUs only. The t-SNE shows that supervised features separate their own labels, not that pose adds information beyond the raw signals.

*To resolve.* Add the single-factor ablations from W3. Add absolute Obj/HOI with ground-truth contact as an upper bound. Specify the labels and show sensitivity to them. Explain the M-F1 value. Correct the text.

**W7. The method cannot be reproduced from the paper, and there is no supplement.** (Sec. 3.3–3.6.)

Not specified:
- x_s(t) in Eq. 10 ("closure-regularized … temporally filtered") and how p^B enters it;
- the pair gate;
- the reach quantiles (computed from the model's own estimates?);
- encoder architectures;
- every loss weight (λ_mar, λ_ant, the terms of L_obj);
- where the synthetic object IMU sits on each object;
- whether training windows include the D future frames;
- what "w/o object-state mod." removes (a pre-grasp static error of 13.8–23.2 cm suggests even the static hold is gone);
- per-dataset sequence counts.

*To resolve.* Give equations for every term in Eq. 10, a hyperparameter table, a dataset table, and an appendix or code release.

**W8. Statistical reporting and example selection.** (All tables; Figs. 3, 4, 8, 9; Sec. 4.4.1, 4.4.3.)

- No table has seeds, intervals or medians. The long benchmarks have a few dozen test sequences each (no counts are given), and the errors are heavy-tailed: in Fig. 8 the IMHD² example gives IMU-HOI 25.6 cm against its 83.42 cm mean, and GlobalPose* 55.1 cm against 270.24 cm.
- Several quoted numbers appear in no table: the W2(v) shifts, "<1 cm to 13.8–23.2 cm", "~4 cm", and "+8.5 and +24.6 cm".
- No selection rule is stated for any qualitative example, and the examples are favorable:
  - Fig. 9 windows have IMU-HOI++ HOI of 2.5–6.9 cm against dataset means of 8.6–16.6 cm.
  - The Fig. 8 IMHD² sequence is at 17.3 cm against a 31.71 cm mean.
  - The Fig. 4(b) accuracy gap (28 points) is about 3.5 times the mean J-Acc gap in Table 3.
  - Fig. 3 shows only 2–3 s two-handed windows with per-cell zoom.
- Sec. 4.4.3 is titled "Failure-Case Analysis" but shows only baseline failures. Limitations get two sentences.

*To resolve.* Report intervals and medians. Add a regime-stratified table. Use random or percentile-based example selection. Add a figure of IMU-HOI++'s own worst cases.

**W9. Baselines, positioning, and an incomplete account of the remaining error.** (Sec. 4.1.3, 4.2, 4.4.3.)

- The starred baselines are the authors' constructions (open-loop velocity integration), not "existing methods" for this task. They are trained from scratch per dataset without large-scale motion-capture pretraining, which the conference paper itself noted handicaps GlobalPose*.
- No estimator from the regime-switching filtering tradition is compared. Interacting-multiple-model or Kalman filtering with zero-velocity updates and contact-gated hand pseudo-measurements is the textbook counterpart of Sec. 3.4.
- Learned inertial odometry is not positioned, although it is the counterpart of the velocity encoder.
- "FK-Latch" is essentially the Interaction Replica attachment heuristic and should be credited.
- ECHO (head and wrist tracking to body, object and contact) and UWB-aided inertial capture are the nearest alternatives and need discussion.
- On remaining error, the text says Obj "largely inherits host Root drift". The ground-truth-root host in Table 2 still has 16.27 cm (BEHAVE), 25.73 cm (IMHD²) and 24.94 cm (HODome) Obj. HOI sits at 15–17 cm on the long benchmarks for every host and every Table 3 variant. The offset floor, not root drift, appears to be the main limit, and it is not analyzed.

*To resolve.* Add a filter baseline and oracle rows (ground-truth pose, root, contact). Add a per-object error breakdown. Rename Sec. 4.2.

## 5. Minor issues

1. Fig. 1 uses "Closed-loop object-state estimation", p̂_O^cl and "internal closed loop". The caption and text use "persistent" and p̂_O^int.
2. Eq. 3 overruns the column and overprints the right-hand text on page 5.
3. "Causal" is used for a protocol with 0.33 s lookahead (Sec. 4 opening, 4.1.1), and in "a causal temporal encoder … within the D-frame lookahead". Use "fixed-lag".
4. Sec. 3.1 reads as if DIP operates at 30 fps with W = 60 and D = 10.
5. Eq. 15 pairs the published p̂_O with ĥ_s, which Sec. 3.2 defines as the pre-refinement anchor. It should be ĥ_s^ref.
6. "13%–30% below the strongest external baseline": against external baselines the range is 15.4–29.6%. The 13.0% arises only against IMU-HOI on PAHOI.
7. "Refinement consistently improves global localization" has the TransPose*/IMHD² counterexample, which the table itself bolds.
8. On PAHOI, attaching the modules worsens Obj for TransPose* (11.84 → 13.46) and GlobalPose* (8.29 → 9.15). Say so.
9. Table 7: "matching single-domain accuracy on larger OMOMO and BEHAVE" is generous. Joint training is worse on OMOMO Root (5.16 → 5.66), BEHAVE HOI (16.61 → 17.40), and MPJPE on four of five benchmarks. The printed Single MPJPE entries average 3.20, not 3.21 (rounding).
10. One configuration has three names: "w/ IMU-HOI contact", "IMU-HOI interaction + Our object", and "IMU-HOI++ w/ IMU-HOI contact". Also "PAHOI"/"PA-HOI" and "IMUHOI++"/"IMU-HOI++".
11. Fig. 2 caption says "solid predictions against dashed targets". Are these network outputs or drawn curves?
12. Tables 2 and 3 are set so tightly that columns merge at print size. The slope annotations in Fig. 5 are unreadable at column width.
13. "Jit." is an acceleration magnitude in mm/frame². The conference "Jitter" was joint jerk. Rename one.
14. Efficiency is reported on a desktop GPU only, with no baseline timings and no CPU figure.
15. Stubs: the abstract should state the synthetic-data scope and the lookahead. Related Work must cover the items in W9. A Conclusion with real limitations is needed. Check the length limit once these and the references are added (page 16 is two-thirds empty).

## 6. Questions for the authors

1. What noise model did the conference experiments use, and can the current code reproduce CVPR Tables 1–2?
2. How is p_m obtained for IMU-HOI, and were both methods trained on identical contact labels?
3. What thresholds define m_t and c_{s,t}? How many segments per minute result on each dataset?
4. How is M-F1 computed, and why is it 70.2 on IMHD² for three different models?
5. Where is the synthetic object IMU placed on each object, and is the placement the same across train and test?
6. How were the sequences and windows in Figs. 3, 4(b), 7, 8 and 9 chosen?
7. How many test sequences does each benchmark have, and how many training runs lie behind each table entry?
8. What happens when the object moves without hand contact for a long time (a worn backpack, a chair pushed with the body or foot)?
9. Are OMOMO's two articulated objects (vacuum, mop) included, given the rigid-object assumption?
10. Is the window-start object state perturbed during training?

## 7. Requested additional experiments and analyses

**Must-have**
1. Baseline bridge: W1 (a)–(d).
2. Real-sensor evaluation, or the fallback set in W2.
3. Incremental ablation path and the missing single-factor ablations (W3), including lookahead D.
4. Subject-disjoint main tables, an unseen-object test on a long benchmark, and leave-one-dataset-out, all with all baselines (W4).
5. Refinement control without object inputs, and a τ_ref sweep (W5).
6. Confidence intervals and medians in every table; a regime-stratified table for the numbers quoted in the text; oracle rows for ground-truth contact, pose and root.
7. Failure cases of IMU-HOI++ and a limitations section.

**Nice-to-have**
1. A switching-filter baseline with the same candidates.
2. A latency–accuracy curve and CPU timing.
3. Per-object and per-regime error distributions.
4. Operation without a ground-truth initial object position (initialize at first grasp).
5. True-shape evaluation.
6. Discussion of adding a single UWB range.

## 8. Scores

| Criterion | Score (1–5) |
|---|---|
| Novelty | 3 |
| Technical soundness | 3 |
| Experimental evidence | 2 |
| Clarity | 3 |
| Significance | 3 |

**Recommendation:** Major Revision. If W1 and W2 cannot be addressed with new experiments, my recommendation becomes Reject and Resubmit.

**Confidence:** 4. It is limited by the absence of the conference supplement and any code or appendix, so I could not check the conference noise model, the baseline re-implementation, or the numbers quoted without tables.

## 9. Access statement

**Packet files opened.**
- `README.md`.
- `paper/tex/`: `main.tex`, `Introduction.tex`, `method.tex`, `experiments.tex`, all in full.
- `paper/figures/`: all ten PNGs, viewed.
- `paper/pages/`: pages 1–16, all viewed.
- `paper/main.pdf`: text extraction only, to confirm figure, table and equation numbering.
- `prior_cvpr/IMUHOI-CVPR2026.txt` in full, and `prior_cvpr/pages/` pages 3–8 viewed. Pages 1, 2, 9 and 10 were read as text only. The conference PDF itself was not opened.

Nothing outside `packet/` was opened. No file was created or modified, and no sub-agent was used. Recomputation was done in memory from numbers typed from the tables.

**Web queries (generic, no manuscript content).**
1. Human-object interaction capture from sparse wearable IMUs with an object-mounted IMU.
2. OMOMO dataset object list and subject split.
3. ECHO and Interaction Replica.
4. Sparse inertial capture with UWB ranging.
5. PA-HOI dataset capture setup.
6. BEHAVE official split and HODome statistics.
7. TPAMI policy on conference extensions (no primary source found, so I cite no numeric threshold).

The first query returned public listings of the authors' conference paper and a third-party note about it. I did not open them and relied only on the packet copy.

Sources consulted from search results:
- [OMOMO](https://arxiv.org/pdf/2309.16237)
- [ECHO](https://arxiv.org/abs/2508.21556)
- [Interaction Replica](https://arxiv.org/abs/2205.02830)
- [Ultra Inertial Poser](https://arxiv.org/abs/2404.19541)
- [Ultra Diffusion Poser](https://arxiv.org/pdf/2606.02153)
- [IMU4D](https://arxiv.org/html/2604.21926)
- [PA-HOI](https://arxiv.org/abs/2508.06205)
- [BEHAVE dataset repository](https://github.com/xiexh20/behave-dataset)
- [NeuralDome/HODome](https://arxiv.org/abs/2212.07626)
- [CHOIS](https://arxiv.org/pdf/2312.03913)

**Other information in my context, by category.** Besides the packet and the editor's instructions, my context held tool and environment configuration, an automatically attached account identifier, generic commit-attribution text, the working-directory path, and the location of a memory directory, which I neither read nor wrote. It held no project or repository instructions, no memory index or notes, no summaries of earlier reviews and no git status (the folder was reported as not a repository). I did not know the outcome of any earlier review of this manuscript.
