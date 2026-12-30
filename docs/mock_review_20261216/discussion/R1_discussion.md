<!-- Mock review, round 2 (discussion). Reviewer 1: inertial sensing / state estimation. Model: GPT gpt-6.3-astra, effort max. Inputs: the other two first-round reports, discussion/inputs/common_questions.md and specific_R1.md. Saved verbatim from the agent transcript, 2026-12-17. -->

# Reviewer 1 — Round 2 discussion

**My recommendation remains Reject and Resubmit.** The reports converge on the substantive value of the extension and the inadequacy of the current evidence for its headline comparison. The discussion has strengthened my concern about attribution of the object-tracking improvement, but I would not make an all-real seven-IMU experiment an unconditional requirement for publication.

## 1. Other reports

### Reviewer 2

| Weakness | Assessment | Reasoning |
|---|---|---|
| W1. Model selection | **Agree** | Independent selection is particularly important when short-window training losses and uninterrupted tracking errors may rank checkpoints differently. |
| W2. Conference baseline | **Agree** | The common schedule is a useful control, not a substitute for a competitive, faithful implementation of the predecessor. |
| W3. Labels and metrics | **Agree** | The IMHD² statistics and Eq. (15) both require clarification before interpreting the contact and refinement results. |
| W4. Attribution | **Strongly agree** | The comparison of the feedback-free variant against the conference object tracker identifies a substantially larger unexplained improvement than my first report emphasized. |
| W5. Online protocol | **Agree** | The proposed suffix-perturbation test is an excellent, inexpensive way to verify the actual observation horizon. |
| W6. Refinement | **Agree** | A supervised residual estimator is not necessarily an object-informed correction mechanism. |
| W7. Uncertainty | **Agree** | Training variability and conditional uncertainty across evaluation sequences are distinct and should not substitute for one another. |
| W8. Reimplementation | **Agree** | The missing transition from the five candidates to the filtered hand states is an omission in the core algorithm. |

I have no substantial disagreement with R2. I would assign greater importance to relative-heading and mounting robustness if the authors retain claims about practical wearable capture.

### Reviewer 3

| Weakness | Assessment | Reasoning |
|---|---|---|
| W1. Conference baseline | **Partly agree** | The comparison is not established as fair. However, the present evidence does not establish deliberate or actual handicapping, and the conference's 5–10 s cropping protocol does not necessarily specify its recurrent training-window length. |
| W2. Attribution | **Agree, with qualification** | The component effects are inadequately isolated. That neither bundled removal destroys performance does not prove that neither component explains the gain; they could be redundant or compensatory. |
| W3. Real sensors | **Partly agree** | Essential for a demonstrated real-world system; not necessarily essential for a carefully delimited algorithmic contribution evaluated on synthesized streams. |
| W4. Stability and error budget | **Partly agree** | The cumulative-error criticism is correct. The inference that the unknown grasp offset is the dominant error source is not established by comparing different hosts or subtracting mean Euclidean errors. |
| W5. Refinement | **Agree, with qualification** | The object-blind control is necessary. A resting object is not automatically an absolute landmark; exploiting it requires a reliable previously established world position and an identifiable subsequent grasp constraint. |
| W6. Conference disclosure | **Agree** | The inherited mechanisms should be attributed more explicitly, and the change in conclusions about co-fine-tuning should be explained rather than implied. |
| W7. Reimplementation | **Agree** | I would not make a supplementary video a hard condition, although it would materially improve assessment of temporal coherence. |

Three additional qualifications to R3:

- CVPR §3.4 already describes a recurrent head for each hand. I would not credit **per-hand prediction itself** as new without a more precise account of the architectural difference.
- The 59-frame recurrence in Fig. 10 is evidence about the evaluated sliding-window implementation. It is not sufficient to conclude that the conference architecture intrinsically produces those echoes.
- A hypothetical constant-positive motion classifier with M-F1 of 70.2% would imply approximately 54% positive prevalence under pooled-frame F1. But such a classifier could not simultaneously achieve the reported 82.2% joint accuracy under that convention. Even with common sequence averaging, an always-positive classifier satisfies mean M-F1 ≥ mean motion accuracy ≥ mean joint accuracy. The discrepancy therefore needs the actual metric definitions, not an assumed explanation.

## 2. Your own report

I would make four adjustments.

**Strengthen W5 (attribution).** R2's cross-table comparison is particularly important. On the three long benchmarks, the new interaction module with the old object tracker gives 44.00/40.62 cm. The new pipeline without the object-state modeling package already gives 28.75/19.56 cm, against 25.77/16.50 cm for the full pipeline.

Consequently, approximately **84% of the Obj improvement and 87% of the HOI improvement** from the first configuration to the full configuration are already present without that package. This arithmetic assumes otherwise comparable variants; establishing that comparability is itself part of the requested audit. The strongest empirical result is currently about the redesigned object pipeline, not specifically the new autoregressive feedback.

**Strengthen W4 (selection).** I would explicitly require an independent evaluation after architecture development, not merely a statement of how the final checkpoint was chosen.

**Soften W2 (all-real evaluation).** My requirement is conditional on the claims, as detailed in R1-a. I do not require a new seven-device dataset simply because the application involves wearables.

**Clarify W8 (stability).** I do not require a global stability theorem for a learned recurrent estimator. I require that the manuscript distinguish measured perturbation attenuation, stability of a recursion, and bounded global localization error. These are different properties.

I retract no numerical finding from my first report. I would, however, move the attribution problem ahead of several secondary physical-interpretation issues in the priority ordering.

## 3. B1–B5

### B1. BEHAVE split sensitivity

**Correct and highly material.** The frozen predecessor's Obj/HOI fall from 86.75/75.21 cm to 38.21/34.33 cm, while Root changes by only 0.48 cm. The proposed method moves in the opposite direction. The quoted relative reductions reproduce.

This is not a comparison of the same trained estimator on two controlled populations: both the training and evaluation distributions change. The cross-subject split may contain easier objects, trajectories, or interaction regimes for the predecessor despite its stricter subject separation.

Nonetheless, it exposes the **instability of the denominator** underlying the largest headline gain. I would request error distributions stratified by sequence length, object identity, amount of motion, and interaction regime, with particular attention to catastrophic predecessor failures.

It would be inappropriate to substitute the cross-subject baseline into the main-split comparison. The correct response is to report both paired comparisons prominently and establish the strongest faithful baseline separately under each protocol.

### B2. Non-learned rule versus learned predecessor

**The arithmetic is correct; the final inference needs qualification.**

The five-dataset comparison changes the interaction estimator as well as the tracker. The more relevant three-long-dataset comparison is:

| Object estimator with new interaction inference | Obj | HOI |
|---|---:|---:|
| Offset-Latch + Rest-Hold + IMU | 44.70 | 43.56 |
| Conference object tracker | 44.00 | 40.62 |
| Full proposed pipeline | 25.77 | 16.50 |

The conference tracker is numerically better by 0.70 cm Obj and 2.94 cm HOI on average, not literally no better. More importantly, the average conceals substantial reversals: the learned tracker improves Obj by 19.60 cm on IMHD² but worsens it by 23.20 cm on BEHAVE relative to the rule.

This is a strong reason to investigate the predecessor's failure mechanism and report a competitive static-hold extension. It is not evidence that learned tracking is generally inferior to latching.

**Headline implication of B1 and B2:** I would distinguish three comparisons:

1. The complete method versus a faithfully reproduced, competitively configured conference system.
2. The tracking mechanism versus a frozen-host predecessor, with refinement held fixed or disabled.
3. The incremental advantage over a strong, simple stationary-aware tracker.

Among the current rows, the frozen predecessor is preferable to the co-fine-tuned predecessor as the leading controlled comparison of interaction and tracking design. For a strictly identical human-output comparison, the unrefined proposed model is the appropriate counterpart. The full-system comparison can still be reported separately.

The definitive denominator should be chosen through a prespecified validation procedure, **not** by selecting the lowest-error baseline retrospectively on each test set.

### B3. Uniformity of contribution 1

**Correct, counting ties.** On IMHD², one of the two best entries is a three-way tie for M-F1. The evidence supports improved mean temporal segmentation, particularly on BEHAVE and HODome, rather than uniform improvement in the contact estimator or downstream localization.

I would retain interaction inference as a contribution, but require the isolated pose-conditioning and transition-supervision controls. The current claim about the steepest drop across all benchmarks should be removed.

### B4. Unseen objects

**Correct arithmetic, but neither comparison isolates object novelty.** The main-split-to-Unseen-O changes are +3.55 cm Obj and +4.86 cm HOI, or approximately 33% and 57%. Relative to Unseen-S within the isolated experiment, the corresponding differences are +1.99 and +3.30 cm.

The latter comparison changes subject novelty as well as object novelty. The “Both Unseen” versus “Unseen-S” comparison is somewhat more informative about objects under withheld subjects, yielding +1.27/+2.00 cm, but still changes the sampled interactions.

The phrase “only a 2–3 cm mesh-free scale gap” should be replaced by the actual stratum-specific results. Neither geometric scale nor the cost of mesh-freeness is isolated.

### B5. Short-clip averages

**The startup observation is correct; the stationary-candidate statement is too strong.**

The first 60 frames constitute the stated fractions of the median clips. Whether every early output uses all available future observations remains unspecified.

However, Eq. (5) defines the stationary candidate as the previous **estimated internal position**, not a permanent latch to \(p_O(0)\). It remains at the supplied initial position only if the preceding updates have preserved that position. Neither the fusion weights nor the protocol guarantee this before the first grasp.

The concern remains material: a known initial position and a long genuinely stationary prefix can make all-frame Obj substantially easier. Report startup versus steady-state results and errors before first motion, during manipulation, and after release. This does not directly explain HOI, which excludes static frames by definition.

## 4. Novelty accounting

I would credit the following as genuinely new relative to the supplied conference paper:

- **Interaction inference:** explicit conditioning on reconstructed whole-body kinematics; motion-conditioned hand attribution; relative inertial coupling features; and the transition-supervised pose representation.
- **Object estimation:** previous fused-state information delivered directly to the grasp predictors and gate; forearm–object rotational descriptors and reach-history conditioning; an explicit stationary displacement candidate; and a distinct bimanual midpoint candidate and blending mechanism.
- **Human refinement:** a separate downstream human correction stage with posture/height residuals, a gated and leaky horizontal velocity correction, and a published trajectory readout separated from the upstream internal recursion.
- **System and evaluation:** freezing the baseline human estimator while co-adapting downstream modules, and systematic full-sequence, cross-module, perturbation and generalization evaluation.

I would not credit object-frame offsets, recursive inertial propagation, hand-specific FK prediction as such, prior-biased softmax gating, stationary-motion awareness, hand-relative supervision, or plug-in modularity as newly introduced principles.

**This is sufficient for a TPAMI extension if the experimental and specification issues are resolved.**

My evidence ranking is:

1. **Persistent object-state estimation:** strongest evidence for the complete redesign; still inadequate attribution to its individual mechanisms.
2. **Interaction-state inference:** credible segmentation gains, with mixed dataset-level results and incomplete evidence for the proposed explanation.
3. **Object-aware refinement:** measurable global improvements, but the contribution of object information remains unidentified, and articulation gains on the authors’ backbone are very small.

## 5. Decision calibration

### (a) Smallest deliverables moving me from Reject and Resubmit to Major Revision

I would move one category up upon receiving the following four deliverables, even if some secondary experiments remained outstanding.

1. **[text]** Complete executable definitions of the object recurrence, initialization, sensor coordinate conventions, annotation procedure, and evaluated hand/object quantities; correct the conference attribution and restrict unsupported physical claims.
2. **[new training]** A credible conference-protocol bridge on the three original datasets, including native streaming and competitive matched-protocol results, with independently selected models.
3. **[re-analysis of existing outputs]** A paired audit of the reported metrics, actual observation horizons, BEHAVE split sensitivity, and dataset-level elapsed-time errors with uncertainty. If the existing outputs are not independently evaluated, this deliverable instead requires fresh evaluation.
4. **[new training]** A focused attribution study on at least one short and one long benchmark, including feedback-only removal, stationary-hold addition/removal, isolated pose conditioning and transition supervision, and an object-blind human refinement control.

I would not require a complete five-dataset factorial experiment for this change in recommendation.

### (b) Hypothetical protocol-bridge outcomes

**Outcome X — yes, still a TPAMI-level extension.** Comparable short-clip localization is entirely compatible with a meaningful contribution in sustained tracking and hand-relative accuracy.

An acceptable headline would be:

> Under the original estimated-root evaluation protocol, IMU-HOI++ achieves comparable object translation accuracy on OMOMO, improves it on IMHD² and BEHAVE, and reduces hand–object error on all three benchmarks.

The uninterrupted-sequence results should follow separately. The original cropped protocol cannot itself establish a long-horizon advantage.

**Outcome Y — potentially yes, but the scientific claim changes substantially.** A simple stationary hypothesis accounting for half of the predecessor's error would be an important finding. It would also demonstrate that the original two-thirds reduction substantially overstates the incremental value of the more elaborate tracker.

An acceptable headline, assuming the stated comparison concerns mean Obj, would be:

> On uninterrupted long-sequence benchmarks, adding a stationary-hold hypothesis to IMU-HOI approximately halves its mean object translation error; IMU-HOI++ reduces the remaining error by a further one third.

That is still a meaningful result if independently reproduced and supported by mechanism-level evidence. A journal extension need not achieve a particular percentage reduction. It does need to identify what accounts for the reduction.

### (c) Fixed final checkpoints, with test results visible throughout development

**Not sufficient.** Fixed-schedule checkpointing removes one form of selection but does not remove architecture or hyperparameter selection against the evaluation data.

I would require fresh, locked evaluation data for the confirmatory claims. This need not mean collecting a new sensor dataset: genuinely untouched sequences, subjects, objects, or an untouched external benchmark could suffice. If all existing evaluation partitions have repeatedly informed development, merely relabeling or reusing those partitions does not restore independence.

The existing experiments remain useful as development evidence and diagnostic analyses.

## 6. Final position

My recommendation is **Reject and Resubmit**, with unchanged numerical scores. The central uncertainty is not whether the proposed pipeline can produce substantially better results than the evaluated predecessor. It is whether that improvement persists against a faithful, competitive predecessor and whether the proposed scientific explanation survives controlled experiments.

### Top five author actions

1. **[new training]** Reproduce and bridge the conference baseline, including a simple static-hold extension and the native streaming protocol.
2. **[new training]** Establish independent selection and locked evaluation of the principal comparisons, with training replicates for the decisive contrasts.
3. **[text]** Specify the actual tracker, measurement frames, training recipe, contact labels, metric implementation and online boundary handling; correct the extension narrative.
4. **[new training]** Isolate the major tracker and interaction mechanisms and test refinement against a matched object-blind residual estimator.
5. **[re-analysis of existing outputs]** Report dataset-wide drift distributions, split sensitivity, initialization effects, publication-versus-internal errors, and paired uncertainty.

---

## R1-a. Real sensors

**An all-real seven-IMU evaluation is not an unconditional acceptance requirement.** Narrowing the claims is sufficient if the manuscript establishes the validity of its stated measurement model and the IMHD² transfer experiment.

The following Introduction changes are necessary:

- **Paragraph 1:** Retain unconstrained capture as motivation, not as a demonstrated operating condition.
- **Paragraph 2:** Qualify “attaching only a single additional IMU” with the requirement for synchronized, calibrated streams in a common heading frame and known initial states.
- **Paragraph 3:** Replace “measures orientation and free acceleration” with a description of supplied attitude estimates and gravity-compensated acceleration. Replace the unqualified “realistic time-correlated sensor noise” with “the specified time-correlated synthetic noise model.” The causal explanation involving low-frequency drift and object-loss gradients should be presented as a hypothesis unless independently established.
- **Paragraph 5:** Replace “drift-free object trajectories” with reducing accumulated tracking error. Contrast predictor-level feedback and explicit stationary anchoring with the actual conference mechanisms.
- **Paragraph 6:** Replace the claim that interaction with a heavy object constrains global root drift with the more limited proposition that interaction dynamics can provide cues for correcting estimated motion. Object mass is neither measured nor explicitly modeled.
- **Final overview and contribution 4:** State that the benchmarks use synthesized body IMUs, that IMHD² additionally tests real object measurements, and that the primary models are trained per dataset. Call the protocol fixed-lag online inference, with the startup exception.

A real-system experiment would remain highly valuable. Without it, the manuscript should not imply that seven-device deployment robustness has been demonstrated.

## R1-b. W7 and the HOI column of Table 2

“Preserving hand–object alignment” is partly an experimental finding, but substantially a **designed property of the readout**.

Let \(\alpha_t=\tilde w_{I,t}+\tilde w_{S,t}\). For hand \(s\), the change in its relative object displacement is

\[
\Delta p_t-\Delta h_{s,t}
=
\tilde w_{\bar s,t}(\Delta h_{\bar s,t}-\Delta h_{s,t})
+\alpha_t(\Delta p_{t-1}-\Delta h_{s,t}).
\]

Under pure single-hand anchoring, this vanishes exactly. Under mixed weights and bimanual tracking, preservation is not automatic. Table 2 provides evidence of limited aggregate disruption in those cases, **provided Eq. (15) actually uses the refined hands**.

To establish reciprocal benefit, I would require:

1. Identically trained body-only and object-conditioned refinement heads, preventing the body-only control from indirectly receiving object-derived probabilities or weights.
2. World-space hand error, root-relative hand error, horizontal Root error and height error against independently defined ground truth.
3. Internal versus published Obj and HOI, separated into single-hand, bimanual, and transition intervals.

The decisive result would be better human motion from object-conditioned refinement than from the matched body-only correction, together with a genuine improvement in global object localization. Near-invariant HOI alone cannot establish this.

## R1-c. W8 and Fig. 10

Fig. 10(a) establishes that the **complete evaluated system** attenuates the tested perturbations during contact. It contains no isolated evidence that Eq. (9) causes this attenuation.

The conditional argument is important: contraction by \(\tilde w_I+\tilde w_S\) follows only when other candidates, velocities and weights are unaffected by the shock. The actual recurrent estimator violates those simplifying assumptions, which is precisely why Fig. 10 remains useful as a system-level diagnostic.

**The single decisive control:** retrain an otherwise identical model with the entire Eq. (9) input removed from the FK predictors and gate. Retain recursive position propagation, the stationary branch, bimanual candidate, temporal filtering, reach history, and window initialization. Repeat the identical paired perturbations.

- **For feedback:** materially faster recovery, smaller window echoes or better upper-tail recovery, without worse unperturbed tracking accuracy.
- **Against the claimed stabilization mechanism:** indistinguishable recovery, or stronger contraction without feedback. Feedback might still improve ordinary trajectory accuracy, but Fig. 10 would no longer support attributing shock recovery to it.

## R1-d. W2 and the lever arm

Yes. If synthetic measurement and tracking points coincide by construction, there is no internal reference-point inconsistency for those streams. The remaining synthetic concern is representativeness of the chosen virtual mounting locations.

For IMHD², the issue is not confined to gravity compensation: it also concerns translation and acceleration at different points on a rotating rigid body.

Three sentences of the following form would settle it, **if factually accurate**:

> For synthetic streams, we use the same object-fixed point for acceleration synthesis, initialization and translation evaluation, with its position defined as [specify reference point]. For IMHD², we synchronize and transform the recorded object measurements into the common world frame using [specify calibration and time alignment], obtaining world-frame free acceleration by [specify measurement convention and gravity compensation]. The tracked reference is the physical IMU location, whose ground-truth position is computed as \(p_S^W=p_C^W+R_C^Wr_{CS}^C\), using the independently determined sensor-to-object mounting offset [specify source].

If the actual target is the annotated object origin instead, the last sentence must describe the corresponding lever-arm compensation or explicitly acknowledge its omission. None of these corrections should silently require ground-truth object motion as an inference input.

## R1-e. Soundness score

I retain **2/5 for technical soundness as submitted**, principally because two central components cannot be assessed as claimed.

| Issue | Required repair |
|---|---|
| Undefined bimanual redistribution and filtering into \(x_s(t)\), and incomplete state reinitialization | **Text alone**, if the implemented operations are coherent. |
| Ambiguous sensor and object reference frames | **Text alone** if consistently implemented; otherwise corrected preprocessing and re-evaluation. |
| Baseline versus refined hand in Eq. (15) | **Text alone** if a notation error; otherwise recomputation of the affected results. |
| Unqualified observability, probability-calibration, gating and stability assertions | **Text alone** if explicitly restricted to the properties supported by the equations. |
| Claimed equivariance of the full refinement mapping and stabilization attributed to feedback | A complete derivation or restricted claim for equivariance; **new controlled evidence** for the feedback attribution. |

I do not consider Eq. (2) erroneous, Eq. (6) unusable, or the leaky integrator inherently unsound. My score reflects an incomplete specification of the central estimator combined with unsupported claims about its properties, rather than a demonstrated fatal algebraic error. A complete specification and appropriately restricted claims could raise soundness to **3/5** independently of the remaining experimental concerns.

## R1-f. Positioning against contact-aided inertial estimation

The manuscript should position its contribution as learned, regime-dependent kinematic–inertial fusion with estimated moving hand anchors, uncertain grasp offsets, and an explicit zero-displacement hypothesis, building on the principles of contact-aided inertial estimation associated with Bloesch et al. and Hartley et al. The stationary candidate is not equivalent to a conventional zero-velocity update that corrects navigation states and potentially sensor biases through a measurement innovation. The paper should stop suggesting that contact or stationarity creates absolute position observability, that recursive fusion itself is new, or that empirical perturbation recovery establishes estimator stability.

---

## Final scores, recommendation and access statement

| Criterion | Final score |
|---|---:|
| Novelty | 3/5 |
| Technical soundness | 2/5 |
| Experimental evidence | 2/5 |
| Clarity | 3/5 |
| Significance | 4/5 |

**Recommendation: Reject and Resubmit.**  
**Confidence: 4/5.** The principal uncertainty is whether the missing specifications and evaluation controls would confirm the proposed mechanisms or materially change the reported advantage.

**Files opened in Round 2, in order:**

1. `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/reviews/R2_experimental_methodology.md`
2. `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/reviews/R3_hoi_capture_extension.md`
3. `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/discussion/inputs/common_questions.md`
4. `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/discussion/inputs/specific_R1.md`

I used the manuscript and conference-paper material already inspected in Round 1. I opened no additional files, issued no new web queries, and created or modified no files in this round.
