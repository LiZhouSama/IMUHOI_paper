# Reviewer 4 — TPAMI

## 1. Summary

The manuscript addresses online reconstruction of human motion, object translation, and hand–object interaction from six body-worn IMUs and one object-mounted IMU, given an initial state. It extends IMU-HOI by estimating human motion before interaction states, using whole-body kinematics to disambiguate contact transitions, and feeding previous object estimates into a learned fusion of hand-based, inertial, stationary, and bimanual position hypotheses. A final residual module adjusts human motion and correspondingly transports the object. The authors report improvements in object localization, hand–object alignment, contact continuity, and root translation over the conference system on five benchmarks, together with experiments on external pose estimators, held-out subjects and objects, and joint training. The results are promising, but important parts of the estimator and evaluation protocol cannot be reconstructed from the manuscript.

## 2. Relation to the conference paper

**The extension is substantial enough for TPAMI in scope.** The pose-conditioned interaction representation, transition supervision, explicit feedback to the FK experts and gate, stationary and bimanual candidates, and output-side human refinement are meaningful additions. Full-sequence quantitative evaluation, two additional datasets, and the generalization experiments materially expand the evidence.

The distinction from [23] nevertheless needs greater precision:

- CVPR p. 5, Eq. (7), already updates the inertial candidate from the **previous fused position**. The journal paper correctly identifies the narrower distinction on p. 4, §2, “FK experts and gate lack explicit feedback,” but “feedback-free three-branch fusion” (p. 10, §4.2.1) is not an accurate general description. Similarly, [23] p. 3 already has a “differentiable object-stationarity gate”; the new contribution is an explicit rest-position candidate, not the first use of stationarity.
- Journal p. 7, §3.4.1, “Beyond the per-expert offset supervision of IMU-HOI,” implies a contrast that CVPR p. 5, Eq. (12), complicates: the earlier loss already includes “an HOI error term that directly supervises the hand–object relative pose.” **TEXT:** Identify exactly which loss, state, or gradient path is new.
- The conference evaluation was primarily on short clips, as stated, but CVPR p. 7 also evaluates untrimmed sequences and p. 8, Fig. 5, includes a roughly 120 s example. The advance is systematic full-sequence benchmarking. Plug-in fusion was also already demonstrated in CVPR Table 4.

The shared-host comparison is useful but not a reproduction of the complete conference training procedure. Table 2 is an important complementary comparison: I verified all nine corresponding published errors against CVPR Table 2, and recomputed the reported 30.5% and 52.6% mean reductions. The remaining comparability problems are detailed in W4.

## 3. Strengths

- The decomposition into manipulation, rest, and unheld motion gives a convincing physical motivation for the architecture.
- The distinction between the recursively maintained internal object position and the published, human-refined position is valuable. Eqs. (12)–(13) explain why simply moving every object with the corrected root would be inappropriate.
- Evaluation includes meaningful exceptions rather than only favorable results: GlobalPose* wins PAHOI Obj (8.29 versus 8.43 cm, Table 1), and the earlier method wins PAHOI Seg (87.9 versus 84.5, Table 4).
- The cross-module swap, contact perturbations, and state perturbation experiments are more informative than a conventional collection of module-removal results.
- The headline arithmetic checks out. From Table 1, the macro means are 26.840 → 19.276 cm Obj and 23.118 → 12.996 cm HOI, reductions of 28.18% and 43.78%. Table 4’s large segment-level gains also survive recomputation.

## 4. Major weaknesses

### W1. The central recursive estimator is not fully specified

**Location and evidence:** pp. 7–8, §§3.4.2–3.5, Eqs. (9)–(13); Fig. 1(c). The manuscript introduces “closure-regularized hand candidates, which are temporally filtered across active contact segments into \(x_s(t)\).” (`manuscript/text/p07.txt:117–126`)

**Problem:** I can compute the four prior weights, the five candidate positions, and the redistributed weights \(\tilde w\). I cannot compute \(x_s(t)\). Neither the closure regularization nor the temporal filter is defined. The redistribution of the bimanual weight does not specify how its position enters each hand candidate. Different plausible choices need not reproduce the five-way mixture described immediately beforehand.

This is particularly consequential because \(x_s\) enters **both** the internal recursion (11) and the published trajectory (13). The pair gate's “inter-hand consistency cues” are likewise unspecified. Fig. 1(c) depicts a direct weighted sum, not this intermediate transformation.

**Why it matters:** This is the central new estimator, not a peripheral network detail. The missing operation can itself materially affect the claimed continuity, jitter, and perturbation recovery.

**Smallest fix — REPORT:** Give the exact candidate transformation and filter recurrence, including coordinate frame, coefficients or learned inputs, active-segment decision, initialization, release/regrasp reset, and zero-weight handling. Specify the pair-gate inputs and show where the filter enters Fig. 1(c).

**Confidence:** High.

### W2. Ground truth, sensor geometry, and evaluation cannot be regenerated

**Location and evidence:** pp. 5–6, §§3.2–3.4; p. 9, §§4.1.1–4.1.2, Eq. (16): “object-pose kinematics and palm-to-surface proximity,” “thresholded binary predictions,” and “±4-frame smoothed second-order finite differences.” (`manuscript/text/p09.txt:27–54,85–97`)

**Problem:** The paper provides noise magnitudes, body templates, and the definition \(c_{s,t}=0\) when \(m_t=0\). It does not provide:

- The translational/rotational criteria for motion, palm-to-surface threshold, temporal processing, or exact palm landmarks defining active contact.
- The correspondence between FK hand anchors, annotated palms, and the anchors in Eq. (16); or the object-frame point used to synthesize the IMU and define its position target. Eq. (4) specifies the **IMU position**, whereas the conference supplement p. 3 describes “object mesh centers.” The relationship, particularly for real IMHD² sensors, requires clarification.
- The synthetic sensor attachment points and differentiation/smoothing rule, noise distributions, or how real IMHD² measurements are registered to the benchmark world and object frames.
- Binary decision thresholds, handling of clips with no positives or boundaries in F1 calculations, and a reproducible specification of the main “80/20 sequence-level” splits. Table 7 supplies held-out identities for the additional experiments, not the main splits.

**Why it matters:** The generated labels determine the contact losses, all of Table 4, the samples entering HOI, and several ablations. In particular, proximity and motion labeling can change fragmentation substantially. Sensor placement also changes the physical quantity being predicted. These are not recoverable from the numerical results.

**Smallest fix — REPORT:** Add compact annotation and IMU-generation algorithms, a landmark/frame convention table, and a split/metric specification with sequence counts, deterministic split-generation details, thresholds, and empty-set conventions.

**Confidence:** High.

### W3. The online protocol is not an executable state-transition specification

**Location and evidence:** p. 4, §3.1; p. 8, §3.6.2; p. 10, §4.1.4; p. 16, Fig. 10 discussion. “All recurrent modules reinitialize strictly from stored internal history,” but object estimation and refinement “step causally at frame \(t\)” (`manuscript/text/p08.txt:117–132`). The perturbation study refers to “internal object, tracker, and FK states” (p. 16), including a 59-frame echo.

**Problem:** The \(W=60,D=10\) buffer and three-frame object-velocity differencing are specified. Nevertheless, to implement one iteration I must decide which recurrent hidden states are reconstructed by replaying the prefix, which are carried forward, which historical predictions are recomputed versus fixed, and how window-start states initialize each RNN. “Tracker” is not defined as a state variable. Eq. (9) requires two previous positions and previous weights; the initialization of these quantities and early backward differences is absent.

The source of the test-time initial velocities and contact state in \(S_0\) is also unclear. The conclusion acknowledges the known initial object position, but §3.1 assumes considerably more.

Finally, filling 70 frames before emitting frames 0–59 means frame 0 waits **2.30 s** at 30 fps, not 0.33 s. The body correctly qualifies 0.33 s as steady-state; the abstract does not. The last ten frames and any sequence shorter than the startup buffer have no specified processing rule. This matters on median 5.7 s OMOMO clips (p. 9).

**Why it matters:** The online claim and the interpretation of the 59-frame perturbation echoes depend on precisely these implementation choices. Different implementations can also expose early frames to different amounts of future information.

**Smallest fix — REPORT:** Supply indexed startup, steady-state, and termination pseudocode, listing the stored state, history replay, available observations, initial-state sources, and evaluation masks. **TEXT:** Distinguish startup from steady-state latency in the abstract.

**Confidence:** High.

### W4. The principal comparator and module swaps are insufficiently documented to establish what is being compared

**Location and evidence:** pp. 9–10, §§4.1.3–4.2.1; Tables 1–5; p. 13, §4.3.3. The retrained IMU-HOI uses the “identical frozen Stage I human motion backbone” and “official loss weights.” Table 5 calls the experiment a controlled swap.

**Problem:** There are three distinct issues.

1. CVPR p. 5, Eq. (13), jointly fine-tunes the human and object modules. Its supplement p. 4 explicitly studies removing this step. The journal comparator freezes the human backbone, while the new system adds trainable human refinement. This is a legitimate controlled variant, but its Root scores are precisely the unrefined host scores in Table 3. The headline Root comparison against IMU-HOI therefore does not test the original system's full human-training procedure.
2. The CVPR formulation predicts two hand probabilities and a three-branch prior (Eq. (3)), with a stationarity gate. The journal Table 4 reports a separate IMU-HOI M-F1, and Eq. (6) requires \(p_m,p_{L|m},p_{R|m}\). How are these produced from the preliminary model for Table 5 and Fig. 5? Were the hybrids retrained, jointly fine-tuned, or literally swapped? Which include refinement? The green and orange contact curves in Fig. 5 differ despite ostensibly using the same preliminary interaction predictor.
3. Table 2 reproduces [23]'s numbers exactly, but neither CVPR §4.1 nor its supplement §2 specifies the journal's claimed “Gaussian white sensor noise” or all details of the single-pass implementation. The old supplement also defines HOI over contact frames, whereas Eq. (16) explicitly counts both hands. The caption promises the old definitions but does not explain their implementation for the new model.

**Why it matters:** The effects of better contact recognition, object fusion, changed supervision, and human refinement cannot be attributed reliably without knowing these interfaces. Table 2 partly addresses the system-level comparison, not these attribution questions.

**Smallest fix — REPORT:** Give a comparator/ablation matrix specifying inputs, output mappings, trainable modules, refinement, losses, and inference protocol. Explain the exact released-checkpoint versus copied-row procedure and old metric implementation. Report the existing Table 3 common-host comparison explicitly: using its unrefined row, the new system still improves mean Obj by **24.1%** and HOI by **43.7%** against Table 1 IMU-HOI.

**Confidence:** High.

### W5. The staged training description omits information needed to reproduce the learned model

**Location and evidence:** pp. 5–8, §§3.2–3.6.1, Eqs. (3), (8), (14)–(15); p. 10, §4.1.4: “2-layer LSTM and GRU encoders of width 64–192,” “step learning-rate decay and linear scheduled sampling.”

**Problem:** The stage order, optimizer, initial learning rates, batch size, and several constants are given. They do not determine the training algorithm:

- The module-specific recurrent architectures, lookahead implementation, feature normalization, and time scales of the “multi-scale” inputs (p. 6) remain unspecified.
- The Gaussian width, focal-loss parameters, temporal consistency term, and weight for the “passive unheld-motion negatives” in Eq. (3) are absent.
- Eq. (15) names offset, trajectory, and bimanual losses without defining all their constituent operations, reductions, and relative scales. \(L_{\rm ref}\) is described only as including “multi-horizon horizontal displacement increments” (p. 8), without the horizons or formula. Eq. (8) divides by \(|C_s|\), potentially zero in a 60-frame window.
- Training duration, decay milestones, initial-velocity perturbations, scheduled-sampling probabilities and substituted tensors are not specified. Nor is it clear how 60-frame training windows supply the ten future observations and 15-frame anticipation targets at their ends.

**Why it matters:** The claimed benefits depend on transition supervision and stable recursive training. A competent reader could implement the architecture family but not the reported model.

**Smallest fix — REPORT:** Provide one architecture/hyperparameter table and stage-wise training pseudocode, with explicit loss definitions, masking, schedule, teacher-forcing inputs, and freeze/unfreeze decisions.

**Confidence:** High.

### W6. The evidence does not isolate two central explanations for the gains

**Location and evidence:** p. 2, contributions; pp. 12–13, Table 4 and Figs. 4–5; p. 11, Table 3. The authors conclude that “clean contact termination stems directly from our pose-prior-guided interaction module rather than downstream trajectory supervision” (p. 13) and describe “object-aware” human correction.

**Problem:** Table 4 changes the entire interaction predictor. Fig. 4 establishes useful representation separability, and Table 5 tests whole modules, but neither separates whole-body conditioning from new motion gating, auxiliary supervision, or the new predictor's temporal context. Fig. 5's comparison does not establish the effect of the transition losses.

Similarly, Table 3 compares a trained refinement network against no refinement. It establishes that the network helps, not that the localized object provides the improvement rather than additional human-motion regression capacity. The distinction is material: for the native backbone, mean Pos changes only from 3.238 to 3.204 cm, whereas Root changes from 14.758 to 13.600 cm.

**Why it matters:** These are two of the three advertised methodological contributions. The system-level improvements are substantially better supported than the claimed mechanisms.

**Smallest fix — NEW:** On one long benchmark with appreciable gains, run matched interaction variants without the pose stream and without the two transition losses, retaining the motion gate and temporal context. Report Seg/Evt and downstream Obj/HOI. Compare the refinement head with a retrained human-only counterpart of comparable capacity and report Root/Pos. These targeted controls would suffice; a complete factorial study is unnecessary.

**Confidence:** High.

## 5. Minor issues

1. **p. 10, §4.2.1, Table 1 — TEXT.** “13%–30% below the strongest external baseline” should be approximately **15.4%–29.6%**. The smallest reduction is HODome, \(1-20.03/23.69\).
2. **p. 13, §4.3.4, Fig. 6 — TEXT.** The reported “5.6–9.4 cm” does not cover premature one-second release on BEHAVE, approximately 3.1 cm in the upper-right panel. Separate the two datasets and specify the flicker fraction associated with the stated range.
3. **p. 7, Eq. (7) — TEXT.** “\(\pi_{k,t}\approx0\) stays suppressed” is not guaranteed with unrestricted logits. Only zero prior mass guarantees exclusion in the idealized formula. State the numerical treatment of \(\log 0\) and distinguish a bias from a hard constraint.
4. **p. 8, §3.5 — TEXT.** “Directly regressing planar position offsets breaks SE(2) equivariance” is too strong. A yaw-local offset rotated back to world coordinates can be equivariant. The release-memory argument is the convincing reason for the velocity formulation.
5. **p. 5, Fig. 1(b); p. 6, §3.3 — TEXT.** The referenced “dashed inset in Fig. 1(b)” for auxiliary supervision is not identifiable in the pipeline. Point to Fig. 2, which actually illustrates the targets.
6. **p. 16, Table 7 — TEXT.** The “2–3 cm” unseen-object gap needs a metric and comparison group. Against Unseen-S, the Obj gaps are 1.99 and 1.27 cm; HOI gaps are 3.30 and 2.00 cm. Also note that cross-subject BEHAVE Root worsens from 17.19 to 17.73 cm.
7. **pp. 1, 17 — TEXT.** The abstract's “purely inertial” description concerns the input modality, not full hardware validation. State there that all body streams are synthesized and only one benchmark uses recorded object IMUs, as already explained on p. 9 and acknowledged on p. 17.

## 6. Questions to the authors

1. What exact recurrence produces \(x_s(t)\), and which states are actually replayed at each window boundary?
2. Which components of \(S_0\) are supplied from ground truth at test time, and how much future context enters the startup predictions?
3. How were the preliminary model's motion probabilities and conditional hand probabilities obtained, and what was retrained for each Table 5 hybrid?
4. Do the contact-continuity and human-localization gains survive the matched controls proposed in W6?

## 7. Scores

| Criterion | Score |
|---|---:|
| Novelty | 4/5 |
| Technical soundness | 3/5 |
| Experimental evidence | 3/5 |
| Clarity | 2/5 |
| Significance | 4/5 |

**Recommendation: Major Revision**  
**Confidence: 4/5**

The major deficiencies appear repairable without replacing the proposed architecture. Most require accurate reporting of work already performed, but the causal attribution of the gains requires additional evidence.

## 8. Decisive considerations

**Most likely reason for rejection:** The manuscript leaves the central state update, training procedure, and comparative evaluation insufficiently specified for an independent reader to reproduce or audit the principal claims.

**Strongest reason to accept:** The substantial, numerically consistent improvements over the conference system on sustained interactions, including the common-host comparison and the recorded object-IMU benchmark, suggest a meaningful advance in mesh-free inertial HOI tracking.

## 9. Access statement

Read all 19 manuscript page images, inspected manuscript PDF pp. 6–8, all eight high-resolution table crops, and figure crops 1, 2, and 4–10; searched the manuscript reading-order text and consulted individual text extracts. Read all ten conference-paper page images and all six supplementary page images, and searched both conference text files. Recomputed reported quantities using Python. No web queries were issued. No files were created or modified.