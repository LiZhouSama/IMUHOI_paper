<!-- Mock review, round 1. Reviewer 1: inertial sensing / state estimation. Model: GPT gpt-6.3-astra, effort max.
     Paper-only (packet/), independent of the other reviewers. Saved verbatim from the agent's final answer, 2026-12-16. -->

# Reviewer 1 — IMU-HOI++ (IEEE TPAMI)

## 1. Summary

**Problem.** The manuscript considers online reconstruction of full-body human motion, the translation of a manipulated rigid object, and hand–object interaction states from six body-worn IMUs and one object-mounted IMU. It assumes synchronized, calibrated orientation and free-acceleration streams in a common reference frame and a known initial human–object state. Object geometry is not required at inference.

**Method.** A frozen human motion estimator supplies skeletal kinematics to a pose-conditioned interaction estimator. The latter factorizes active hand contact through object motion and provides velocities and contact probabilities to a recurrent object tracker. The tracker combines two hand-anchored estimates, a bimanual estimate, velocity propagation, and a stationary hypothesis. A final recurrent stage corrects human posture and translation and adjusts the published object trajectory without feeding those corrections back into the tracker.

**Claimed contributions.** Relative to the authors’ CVPR 2026 paper, the principal claims concern improved interaction-state inference, persistent object-state estimation, reciprocal human motion refinement, and substantially better long-horizon performance. The reported five-dataset mean errors of 19.28 cm for object translation and 13.00 cm for hand–object alignment represent approximately 67.5% and 69.5% reductions against the authors’ re-evaluated conference baseline.

## 2. Extension over the conference version

**There is sufficient new material in principle for a journal extension.** Conditioning contact inference on reconstructed pose, feeding fused trajectory information into grasp prediction and gating, introducing an explicit stationary candidate and a learned bimanual candidate, and adding a separate human refinement stage constitute a substantial architectural revision. The full-sequence quantitative evaluation, two additional datasets, and dedicated generalization experiments also extend the conference study meaningfully.

However, the account of the previous method needs correction in several places.

- **Recursion was already present.** CVPR §3.4, Eq. (7), explicitly propagates the IMU hypothesis from the *previous fused object position*. CVPR Eq. (9) then fuses it with the FK hypotheses. The distinction in journal §3.1 that the offset and gating predictors did not receive trajectory feedback is meaningful and supported. Repeatedly describing the previous estimator itself as “open-loop” (§§1, 4.2.1, 4.4.1) is misleading. The new contribution is feedback **into candidate generation and regime selection**, not the first recursive object trajectory.
- **Stationarity was already exploited.** CVPR §3.2 describes a differentiable object-stationarity gate suppressing both velocity and contact logits. The new stationary position hypothesis is different, but the introduction should distinguish these mechanisms rather than suggest that stationarity was previously ignored.
- **Other inherited components need clearer attribution.** CVPR Eqs. (4)–(6) already specify object-frame direction–length estimation; Eq. (8) already uses additive log-prior gating; §3.4 describes a recurrent head for each hand, FK smoothing, and kinematic–inertial consistency. CVPR Table 4 already demonstrates the plug-in principle. Clarify which parameters were previously shared and which are newly decoupled. Conversely, the characterization of human–object co-fine-tuning is accurate against CVPR §3.5, Eq. (13).
- **Long sequences were not entirely absent.** CVPR §4.1 crops IMHD² and BEHAVE to 5–10 s for the main comparisons, but §4.2 explicitly discusses untrimmed BEHAVE sequences, and Fig. 5 includes an approximately 120 s example. The journal contribution is systematic full-sequence quantitative evaluation, not the first examination of long-horizon behavior.

The central unresolved issue is whether the journal baseline faithfully represents the published estimator under the new conditions. The magnitude of the claimed advance depends on this distinction (W1).

## 3. Strengths

- The separation of global object error from hand-relative error is appropriate for a problem in which common-mode translation drift can dominate global accuracy.
- The frozen-backbone comparisons and cross-module swaps are substantially more informative than comparisons against velocity integration alone. On BEHAVE, even the unrefined new pipeline achieves 21.73/16.57 cm Obj/HOI versus 86.75/75.21 cm for the frozen conference baseline.
- The paper examines contact fragmentation, transitions, state perturbations, and unseen objects rather than reporting only aggregate pose errors. Fig. 10 is an especially useful diagnostic idea.
- Testing transfer to a real object IMU on IMHD², while explicitly identifying the body streams as synthetic, is a meaningful step beyond wholly synthetic evaluation.
- Keeping published corrections separate from the upstream state is a sensible way to prevent a secondary refinement network from destabilizing the main estimator.

## 4. Major weaknesses

### W1. The conference comparison does not yet establish the claimed improvement

**Location:** §§1, 4.1.3, 4.2.1, Tables 1 and 4; CVPR §§3.2–3.5, 4.1–4.2, Tables 1–3.

The relevant published reference is CVPR Table 2, **with estimated root translation**, not its GT-root Table 1. The numbers are substantially different:

| Dataset | Published CVPR Obj / HOI / Root | Journal IMU-HOI Obj / HOI / Root |
|---|---:|---:|
| OMOMO | 11.31 / 17.44 / 11.07 | 17.17 / 14.64 / 7.17 |
| IMHD² | 43.97 / 43.39 / 18.37 | 83.42 / 37.94 / 65.84 |
| BEHAVE | 20.90 / 25.74 / 11.14 | 95.30 / 79.60 / 26.67 |

These differences are **not by themselves errors**: the evaluation protocols differ. However, the deterioration cannot be attributed to duration alone. Even on short OMOMO, the reference Obj increases by 5.86 cm while Root and HOI improve. The journal's 10.63 cm is only 0.68 cm below the published 11.31 cm, although those two values are not directly comparable either.

The journal specifies a common training window and sliding-window engine, but not the deviations from the original training recipe, velocity and consistency losses, stationarity gate, prior calibration, recurrent initialization, or original single-pass inference. Moreover, CVPR §3.2 specifies two hand logits and a stationarity gate, whereas journal Table 3 attributes a three-output predictor \((p_L,p_R,p_m)\) to IMU-HOI. Its precise implementation cannot be inferred from the conference paper.

**Resolution:** Establish a reproducibility bridge on the three original datasets. First reproduce the published configuration under its original protocol. Then apply the new sensor model, evaluation duration, and online state-management changes in controlled steps. Report a faithfully configured conference model alongside the common-training-budget variant and frozen-backbone variant. Specify the old-to-new contact-prior conversion and all modifications to the original model. The headline should be based on the strongest defensible matched comparison. This is the most important experiment for evaluating the journal extension.

### W2. The sensing model leaves the physical measurement and the real-transfer claim insufficiently specified

**Location:** §§3.1–3.3, Eqs. (1), (4), (5); §§4.1.1, 4.2.1.

The system consumes orientation and world-frame free acceleration, not raw inertial measurements. This is a legitimate interface, but orientation estimation, shared heading, gravity compensation, mounting calibration, and synchronization are essential parts of the measurement model.

For example, a conventional free-acceleration estimate is
\[
\hat a^W=\hat R_S^W f^S+g^W,
\]
where \(f^S\) is measured specific force. A one-degree **tilt** error produces approximately \(0.17\ {\rm m/s^2}\) of gravity leakage, greater than several listed noise terms. It matters whether orientation noise is applied before gravity compensation, jointly with acceleration errors, or independently to an already ideal free-acceleration stream. The paper does not say. A common rotation cancels in Eq. (1); independent heading errors between wrist and object sensors do not.

There is also a potentially consequential **reference-point ambiguity**. Eq. (4) identifies the tracked point as the object IMU position. Is this where synthetic acceleration is generated and where ground-truth translation is evaluated? If the benchmark supplies a mesh-origin trajectory \(p_C\) and the physical sensor is displaced by \(r\), then
\[
p_S=p_C+R_Or,
\]
and the acceleration contains tangential and centripetal lever-arm terms. These are particularly important for the bat swing in Fig. 9(e). A rigid attachment does not make accelerations at distinct points equal. The forearm–object acceleration discrepancy is a reasonable learned feature, not a rigid-grasp invariant.

The IMHD² result is encouraging, but the journal does not specify real-stream calibration, coordinate transformations, time alignment, filtering, or how the sensor and annotation origins are reconciled. The dataset paper, Zhao et al., describes a dedicated visual–inertial calibration procedure; explain what information is inherited from it. The claimed real-versus-synthetic differences imply synthetic Obj/HOI of 30.59/14.95 cm for IMU-HOI++ and 77.26/31.29 cm for IMU-HOI, but those paired results are not tabulated.

**Resolution:** Provide the complete sensor-to-model equations, synthetic sensor locations and orientations, noise distributions and injection order, and IMHD² processing protocol. Report paired synthetic/real object results with uncertainty. Test differential heading drift, mounting errors, synchronization offsets, and realistically coupled attitude–acceleration errors. For the practical wearable-system claims, include a quantitative evaluation with **all seven real sensors** and independent reference tracking, even on a modest collection of subjects and objects. Otherwise narrow the claim to the calibrated synthetic-body/real-object setting actually demonstrated.

### W3. The central state estimator cannot be reimplemented from the paper

**Location:** §§3.4.1–3.4.3, Eqs. (5)–(10), §3.6, Algorithm 1, §4.1.4.

The most consequential missing definition is \(\mathbf{x}_s(t)\) in Eq. (10). The text introduces five candidates, distributes the bimanual weight symmetrically, and then invokes “closure-regularized hand candidates” that are “temporally filtered across active contact segments.” Neither operation is defined.

For example, an algebraically consistent *unfiltered* reduction of the five-way mixture would satisfy
\[
\tilde w_s y_s=(1-\eta)w_s\hat p^{\mathrm{FK},s}
+\tfrac{\eta}{2}\hat p^{\mathrm B}.
\]
Is this the actual reduction? How are zero weights handled? What is filtered, in which frame, with what update gain, and how are tracks initialized, reset, and carried through contact interruptions? Filtering generally destroys the instantaneous equivalence to the original five-way mixture. These are not peripheral implementation details: they directly determine the claimed continuity, jitter reduction, and perturbation recovery.

Other missing definitions include:

- The object-state context features, historical reach quantiles, qualifying contact thresholds, empty-history behavior, and whether the history has bounded storage.
- The precise recurrent initialization and treatment of the first two frames in Eq. (9), the prefix replay in Algorithm 1, and which quantities are overwritten when old human and interaction estimates are recomputed.
- The velocity, endpoint-consistency, bimanual, and multi-horizon refinement losses, their weights, focal-loss parameters, and handling of windows with empty contact sets in Eq. (8).
- The actual layer assignments, input normalization, temporal scales, training lengths, scheduled-sampling schedules, and which velocity/refinement parameters remain frozen or become trainable in Stage IV.

The description “2-layer LSTM and GRU encoders of width 64–192” is not an architecture specification.

**Resolution:** Supply an executable-level mathematical description of one state update, including every persistent variable and its initialization, and a compact architecture/training table. Distinguish recurrent hidden-state replay from direct propagation of stored physical states. A reader should be able to reproduce Eqs. (10) and (12) without guessing the estimator between them.

### W4. Evaluation reproducibility, model selection, and the contact ground truth need an audit

**Location:** §§4.1.1–4.1.4, 4.3.1, Tables 1–3 and 6.

An 80/20 sequence split is specified, but there are no main-split counts, sequence identifiers or deterministic split procedure, validation protocol, checkpoint-selection criterion, number of training seeds, or uncertainty estimates for the principal tables. The manuscript does **not** establish that the test sets were used for selection; equally, it does not establish independent selection. This matters particularly for a staged pipeline with many competing checkpoints and claimed improvements below one centimeter.

The definition of active manipulation also requires more than “object-pose kinematics and palm-to-surface proximity.” Specify motion thresholds, rotational versus translational criteria, distance thresholds, temporal filtering, minimum durations, and skeleton-to-object registration after zero-shape retargeting. Proximity to a moving surface does not establish that the nearby hand is driving the object. Eq. (2) is exact for the stipulated labels, but these labels deliberately exclude stationary grasps. The evaluation therefore concerns **moving-object-associated hand contact**, not physical contact or causal agency generally.

There is a numerical diagnostic worth investigating. Table 3 reports IMHD² M-F1 of 70.2% and joint accuracy of 82.2%, while §4.3.1 describes \(m_t\approx1\). If M-F1 is ordinary positive-class F1 pooled over frames, let \(e\) be the motion classification error rate. Then \(e\le0.178\), and
\[
P(m=1)\le TP+e
=\frac{2-F_1}{2(1-F_1)}e\le0.388,
\]
where \(TP\) is normalized by frame count. The paper indicates sequence averaging, for which this pooled bound need not hold. Even with common per-sequence averaging, however, \(F_1\ge TP\) implies mean motion prevalence at most \(0.702+0.178=0.880\). Different averaging conventions or a macro-class F1 could explain the apparent discrepancy. The near-constant M-F1 across variants also warrants explanation.

**Resolution:** Publish the exact splits and annotation algorithm, class prevalences, per-channel confusion counts and metric aggregation rules, including empty-positive sequences. Specify independent validation and model selection for every stage and baseline; rerun comparisons if the selection protocol was test-informed. Provide paired sequence-level confidence intervals and training-seed variation for the principal comparisons and smaller ablation effects.

### W5. The experiments establish the value of a redesigned pipeline more convincingly than the value of its claimed mechanisms

**Location:** §§4.2.2, 4.3.1–4.3.3, 4.4.1; Tables 2–5.

The new object module plainly matters. Table 4 also shows that the marginal contribution of interaction inference is strongly context-dependent. Using the displayed means, substituting the new interaction module reduces Obj/HOI by 22.61/16.19 cm with the old object module, but by only 2.84/0.78 cm with the new one. This is evidence of substantial overlapping benefit, not by itself evidence that the mechanisms “reinforce each other.”

The component ablations remain bundled:

- **Interaction:** Removing pose and coupling simultaneously does not identify how much is due to reconstructed posture, relative inertial features, or transition supervision. There is no isolated endpoint/anticipation ablation. The t-SNE and nearest-neighbor analysis demonstrates discriminative encoding, not the causal contribution of transition regularization.
- **Object estimation:** “w/o object-state mod.” removes a collection of feedback, closure and filtering mechanisms; “w/o adaptive fusion” changes both predictor sharing and weighting. The combined differences of 2.13/2.31 cm and 1.63/0.72 cm in mean Obj/HOI, respectively, do not isolate the new autoregressive input of Eq. (9). The striking regime-specific numbers in §4.4.1 are not supported by a stratified table with sample counts.
- **Refinement:** Table 2 compares refinement on versus off, not object-informed refinement versus an equally capable human-only residual estimator. On the authors’ own backbone, the mean gains recompute to 1.158 cm Root, 1.088 cm Obj, **0.034 cm MPJPE and 0.014 cm HOI**. The position gains are interesting; the evidence for reciprocal articulation and grasp improvement is much weaker. The large improvements on weaker hosts could reflect an additional learned human-motion correction network.

**Resolution:** Perform single-factor, retrained ablations of pose conditioning, coupling, transition auxiliaries, autoregressive input, stationary hypothesis, pair candidate, temporal filter, and learned versus fixed gating with identical experts. Include a matched human-only refinement control and separate posture/height from horizontal velocity refinement. A particularly informative baseline would be a soft contact-aided complementary estimator using the same learned offsets, velocity, and contact scores but no learned trajectory-feedback network. This would locate the improvement relative to established kinematic–inertial fusion principles.

### W6. The online protocol has a substantial startup exception and potentially unequal effective latency

**Location:** §§1, 3.1, 3.6.2, Algorithm 1, §§4.1.3 and 4.5.3.

The steady-state arithmetic is sound: \(10/30=0.333\) s observation delay plus 13.3 ms computation gives approximately 347 ms before sensor transport and preprocessing. This is bounded-delay online estimation, not zero-lookahead causal estimation at the estimated timestamp.

Algorithm 1 first accumulates 70 observations and then emits frames 0–59. The first output therefore waits approximately 2.30 s from the first sample. Those first 60 frames constitute approximately 35% and 30% of median OMOMO and PAHOI clips. The available future context for early frames can also exceed ten frames unless explicitly masked. The last ten frames and sequences shorter than the startup buffer are not addressed.

The external-host comparison is similarly ambiguous. TransPose, for example, has its own future-frame inference convention; GlobalPose uses angular velocity as well as acceleration and orientation. Describing all methods as using their “official 30 fps online architecture” does not explain resampling, angular-rate generation, or whether host lookahead is added to downstream lookahead when training and evaluating the plug-ins.

Finally, journal \(\mathcal S_0\) includes velocities and contact state beyond CVPR Eq. (1). Their availability is a substantive assumption, especially for sequences beginning in motion.

**Resolution:** Give a timestamp-level processing diagram, startup and termination policies, actual observation horizon for each method, and separate steady-state-only results. Evaluate at least one lower-lookahead setting and realistic initialization using estimated or zero initial velocities and uncertain initial contact. The claimed 15-frame “anticipation” regularizer should also be distinguished from forecasting: ten frames may already be visible to its encoder.

### W7. The refinement properties and the published HOI metric are not established as written

**Location:** §3.5, Eqs. (11)–(12), §4.1.2, Eq. (15).

The horizontal update is conditionally equivariant: if the local residual and gate are invariant and the heading transforms as \(R'_\psi=QR_\psi\), induction gives \(u'_t=Qu_t\). The full claim does not follow without specifying how the root rotation in the baseline 6D representation, upstream geometry, inertial features and learned weights transform. In particular, an additive residual on a world-oriented root rotation is not automatically yaw-equivariant. Direct prediction of an offset does not intrinsically break translation equivariance either.

The gate is soft. A no-contact ground-truth interval does not imply \(\nu_t=0\). Even when innovations vanish, the correction decays toward zero: with the stated time constant, only 36.8% remains after five seconds and 5% after fifteen. This bounds a correction driven by suitably bounded inputs; it does not bound the underlying root error or permanently preserve a corrected displacement.

More importantly, Eq. (15) uses \(\hat h_s\), defined in §3.2 as the **baseline** hand, while Eq. (12) produces positions aligned with \(\hat h_s^{\rm ref}\). Which hand is actually evaluated? Subtracting Eq. (10) from Eq. (12) gives
\[
\Delta p_t=\sum_s\tilde w_{s,t}\Delta h_{s,t}
+(\tilde w_{I,t}+\tilde w_{S,t})\Delta p_{t-1}.
\]
For a pure single-hand weight, the published relative displacement to the refined hand is unchanged by construction. Thus preservation of HOI under refinement can be an algebraic property of the readout rather than evidence of improved interaction estimation.

**Resolution:** Correct the metric notation or recompute the published-output metric as necessary. Report internal and published errors separately. Specify the group action on every refinement input and output, provide a numerical rotation/translation equivariance test, and characterize residual behavior across long releases. Restrict the claims to the properties actually guaranteed.

### W8. Observability and stability language exceeds what the formulation and perturbation study demonstrate

**Location:** §§1, 3, 3.4.2–3.5, 4.4.2–4.4.4; Fig. 10.

Contact provides a relative kinematic constraint, not an independent world-position measurement. With an unknown grasp offset, Eq. (4) is itself underdetermined instantaneously. Rest provides a zero-displacement constraint but does not correct an existing constant position error. Common human–object translation error remains invisible to the relative grasp constraint. Known initialization fixes the initial reference; it does not create subsequent absolute position observations. Similarly, uninstrumented articulation and vertical height errors are not generally “instantaneously observable” as stated in §3.5.

The distinction is familiar from contact-aided inertial navigation, including Bloesch et al. and Hartley et al., and from zero-velocity updates and stationary-body-point reasoning. The journal should distinguish physical constraints, learned priors, and actual observability. This positioning is important to the technical novelty, not merely bibliographic completeness.

Fig. 10 measures recovery toward an **unperturbed estimate**, not toward truth. If gates, velocities and FK candidates were held fixed and independent of the perturbed position, Eq. (10) would already attenuate its perturbation by \(\tilde w_I+\tilde w_S\) at each step. Rapid contraction could therefore arise without Eq. (9). Conversely, derivatives through the learned feedback and window initialization can amplify perturbations. Median recovery from one perturbation magnitude does not establish stability of that recursion.

**Resolution:** Rephrase observability claims as conditional constraints unless a model-specific analysis is provided. Repeat Fig. 10 with the trajectory-feedback input removed but the same anchoring mechanism retained. Report tail behavior, absolute tracking errors by elapsed time across the full test sets, and sensitivity to persistent rather than impulsive errors. A formal global stability proof is unnecessary if the claims are explicitly empirical.

### W9. The contact factorization is valid, but its probabilistic interpretation does not extend to the fusion rule

**Location:** §§3.3.1 and 3.4.2, Eqs. (2), (3), (6), (7).

Eq. (2) is correct because the authors define \(c_s=1\Rightarrow m=1\). It requires no hand-independence assumption. Eq. (6) is a different matter. Writing \(a=p_{L\mid m}\), \(b=p_{R\mid m}\), its unnormalized scores sum to \(1+p_mab\). Normalization makes this a valid heuristic weight vector, but the unheld-motion term is the probability of neither hand acting only under conditional independence. Bimanual manipulation makes that assumption particularly questionable. For \(a=b=0.5\), the true conditional probability of neither hand can range from zero to 0.5; the formula assigns 0.25 before normalization.

Furthermore, class-dependent up-weighting of passive negatives in Eq. (3) changes the optimum of ordinary probability estimation. Marginal BCE does not by itself prove calibrated outputs. Eq. (7) suppresses very small priors only relative to the learned logit differences; suppression is not guaranteed for nonzero entries.

**Resolution:** Clearly describe Eq. (6) as a physically motivated routing heuristic, specify numerical handling of zero probabilities, and avoid implying probability calibration without reliability measurements. A comparison against learning the joint hand configuration conditional on motion would be useful, particularly for bimanual and unheld regimes.

## 5. Minor issues and numerical audit

- **Headline arithmetic:** From Table 1, the macro means are 59.406/42.572 cm for IMU-HOI, 47.412/41.440 cm for frozen HP and 19.276/12.996 cm for IMU-HOI++. Ratios of these means give 67.55%/69.47% and 59.34%/68.64%. The reported percentages are consistent to rounding precision. Clarify that these are reductions of macro means, not means of the five relative reductions; the latter are 61.02%/63.51% against IMU-HOI.
- **Tables 1–7:** Repeated Obj/HOI/Root entries agree across the relevant tables, including Table 3's conference-contact row against Table 4. The swap percentages, Table 5's 38.1% reduction and approximately 2.6-fold jitter ratio, and Table 6's generalization percentages check out. The three isolated OMOMO counts sum to 1,543. A few means differ by 0.01 from arithmetic on displayed cells (e.g., Table 7 single MPJPE and joint HOI), plausibly from unrounded inputs.
- **§4.2.1:** Relative to the strongest *external starred host* in each dataset, the Root reductions are 28.0%, 29.6%, 21.8%, 15.4%, and 18.5%. The stated lower bound of 13% uses the authors’ own IMU-HOI on PAHOI. Define the comparison set.
- **§4.2.2:** The reported maxima of 6.65 cm Root, 6.39 cm Obj and 1.54 cm MPJPE are correct. “Consistently improves” needs qualification: TransPose on IMHD² worsens by 0.28 cm Root, 0.21 cm Obj, and 0.06 cm MPJPE.
- **§4.3.1:** The +15.8 Seg and +14.4 Evt macro improvements check out. Removing pose and coupling does not produce the steepest continuity drop “across all benchmarks”: on PAHOI that variant actually improves Seg and Evt over the full model.
- **§4.1.2:** Mean second-difference magnitude measures physical acceleration as well as jitter. Report acceleration error against ground truth or a frequency-resolved measure. Axis-angle component MAE is representation-dependent; add geodesic rotation error.
- **Figs. 4–6:** The displayed 15-NN improvements and release-slope ranges broadly agree with the text. Specify whether nearest neighbors are computed in original feature space, the event-selection and slope-fitting procedure, and the flicker injection rate. Fig. 6's 9.4 cm effect is the extreme OMOMO early-release case, not a typical effect across both datasets.
- **Presentation:** Eq. (3) on page 5 visibly overlaps the neighboring column. Fig. 1 uses superscript “cl” where the text and caption use “int.” Its velocity and pair-gate pathways would benefit from a clearer connection to the actual filtered update. Tables 2–4 and Fig. 10 are difficult to read at publication size. Fig. 9 illustrates failures of the predecessor, not actual failure cases of IMU-HOI++; show some of the latter.

## 6. Questions for the authors

1. What exact model, training recipe and initialization produced the journal's IMU-HOI numbers, and can it recover the published results under the original evaluation protocol?
2. In IMHD², are the input orientation and acceleration independently measured sensor outputs, and what transformations or annotations are used to align them with the reference object trajectory?
3. Are the hand anchors anatomical wrist joints, regressed palm centers, or fixed surface points? How are they transferred across SMPL-H, SMPL-X and external hosts?
4. What is the effective information horizon of each plug-in system, including its host? How are the initial 60 and final ten frames scored?
5. What physical point and which hand trajectory enter the published HOI metric? Are the Table 2 changes computed with the same trained checkpoint and a readout switch?
6. How were validation checkpoints selected for the full model, ablations, and competing methods? Were any decisions informed by the evaluation sequences?

## 7. Requested additional experiments and analyses

### Must-have

1. **Conference reproduction and protocol bridge**, including matched initialization, training, noise, and inference comparisons.
2. **Sensor validity:** documented real-object calibration, paired synthetic-to-real results, and robustness to mounting, heading and synchronization errors. Include all-real evaluation if retaining practical wearable-capture claims.
3. **Independent evaluation protocol:** reproducible splits, validation-based selection, label and metric audit, paired uncertainty estimates and replicated key comparisons.
4. **Mechanism-specific controls:** separate feedback, stationary handling, filtering, bimanual estimation, pose conditioning and transition supervision; compare object-informed refinement with matched human-only refinement.
5. **Online and stability characterization:** startup versus steady-state results, lower-lookahead and initialization sensitivity, aggregate error-versus-duration analysis, and perturbation recovery without learned trajectory feedback.

### Nice-to-have

- A matched contact-aided filtering baseline with explicit uncertainty or adaptive gains.
- Joint rather than independent conditional hand-state modeling, with probability reliability diagrams.
- Leave-one-dataset-out evaluation, distinguishing transfer to a new capture domain from joint training on all five.
- Error distributions for grasp changes, prolonged static holds, sliding contact, and extended unheld motion, including representative failures of the proposed method.

## 8. Scores and recommendation

| Criterion | Score | Rationale |
|---|---:|---|
| Novelty | 3/5 | Substantial system extension, but several underlying principles are inherited or standard in estimation. |
| Technical soundness | 2/5 | Plausible design; incomplete core recursion and unsupported physical and mathematical properties. |
| Experimental evidence | 2/5 | Broad evaluation with promising results, but the decisive comparison and measurement protocol remain insufficiently established. |
| Clarity | 3/5 | Good conceptual organization and illustrations; important implementation and evaluation definitions are missing. |
| Significance | 4/5 | Reliable sparse-inertial HOI tracking over extended interactions would be a valuable contribution. |

**Recommendation: Reject and Resubmit.**

The apparent long-horizon improvement is large enough to merit serious further evaluation. However, the necessary revisions involve reproducing the central baseline, establishing the physical measurement model, completing the estimator specification, and potentially rerunning important experiments. These are not changes I would treat as a routine revision of an otherwise established result.

**Confidence: 4/5.** I am confident in the estimation, mathematical, and protocol issues identified above; the principal limitation is that the supplied manuscripts do not allow independent verification of the implementations or underlying sequence-level results.

## 9. Access statement

I reviewed the following packet files, including all ten standalone manuscript figures, all sixteen manuscript page images, and all ten conference page images. All images were viewable. I used in-memory arithmetic on the manuscript tables for the numerical checks. I did not inspect project code, other reviews, or experiment records.

```text
/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/README.md
/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/paper/tex/Introduction.tex
/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/paper/tex/method.tex
/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/paper/tex/experiments.tex
/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/paper/figures/*.png
/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/paper/pages/page-{01..16}.png
/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/prior_cvpr/IMUHOI-CVPR2026.txt
/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/prior_cvpr/pages/page-{01..10}.png
```

**Literature-search queries issued:**

1. `inertial human object interaction tracking sparse wearable IMUs object pose estimation research`
2. `inertia aware monocular capture human object interaction dataset object IMU calibration tracking ground truth`
3. `contact aided inertial navigation observability kinematic inertial fusion legged robots invariant Kalman filter`
4. `IMU4D 4D human object understanding wearable inertial sensors object motion tracking interaction methods input sensors`
5. `site:arxiv.org/html IMHD inertial dataset tracking objects sensor alignment translation IMU calibration annotation mesh origin Xsens`
6. `inertial motion capture sparse object tracking IMUs manipulation without cameras human objects inertial odometry rigid hand contact sensors 3D pose`
7. `GlobalPose physics sparse inertial motion capture gyroscope sensor frequency input synthesis accelerations sampling rate TransPose DIP online latency`
8. `IMU wearable hand object manipulation sensors contact detection inertial matching motion correlations object use grasp recognition wrist accelerometer`
9. `Zhao IMHD dataset object motion annotation optimization inertial term translations IMU multi-view tracking ground truth object pose paper`
10. `site:arxiv.org/html/2505.05010 GlobalPose input angular velocity IMUs data synthesis fps physics`

For the eventual literature positioning, I would specifically distinguish contact-aided inertial estimation from learned routing, and metric tracking of an instrumented rigid object from wearable-only object inference approaches such as IMU4D and Interaction Replica.

**Sources:**

- [Hartley et al., Contact-Aided Invariant Extended Kalman Filtering for Legged Robot State Estimation](https://www.roboticsproceedings.org/rss14/p50.pdf)
- [Hartley et al., Contact-Aided Invariant Extended Kalman Filtering for Robot State Estimation](https://arxiv.org/abs/1904.09251)
- [Zhao et al., I'M HOI: Inertia-aware Monocular Capture of 3D Human-Object Interactions](https://arxiv.org/html/2312.08869)
- [Yi et al., TransPose](https://arxiv.org/abs/2105.04605)
- [Yi et al., Improving Global Motion Estimation in Sparse IMU-based Motion Capture with Physics](https://arxiv.org/html/2505.05010)
- [Guzov et al., Interaction Replica](https://virtualhumans.mpi-inf.mpg.de/papers/guzov23ireplica/guzov23ireplica.pdf)
- [IMU4D: 4D Human-Object Understanding from Wearable IMUs](https://arxiv.org/html/2604.21926v2)
