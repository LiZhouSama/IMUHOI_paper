<!-- Mock review, round 2 (discussion). Reviewer 2: experimental methodology. Model: GPT gpt-6.3-astra, effort max. Inputs: the other two first-round reports, discussion/inputs/common_questions.md and specific_R2.md. Saved verbatim from the agent transcript, 2026-12-17. -->

## 1. Other reports

### Reviewer 1

| Weakness | Position | Reason |
|---|---|---|
| W1 — Conference comparison | **Agree** | The protocol bridge is indispensable, particularly given the unexplained OMOMO discrepancy and the change in recurrent state management. |
| W2 — Measurement model | **Agree** | The distinction between an accelerometer measurement and a synthesized world-frame free acceleration matters directly to the transfer claim. The reference-point ambiguity is particularly consequential. |
| W3 — Reimplementability | **Agree** | The missing definition of \(\mathbf{x}_s(t)\) prevents reconstruction of the central estimator, not just replication of a peripheral implementation detail. |
| W4 — Selection and contact ground truth | **Agree** | R1's pooled-F1 bound is correct under the specified aggregation assumption. Neither reviewer has established a metric implementation error. |
| W5 — Mechanism attribution | **Agree** | The proposed complementary-estimator control is particularly valuable. It would distinguish learned trajectory feedback from the benefits of ordinary contact-aided anchoring. |
| W6 — Online protocol | **Agree** | Equal nominal window lengths do not establish equal access to future observations. I would accept a narrower fixed-lag claim without an exhaustive latency sweep. |
| W7 — Refinement | **Agree** | R1's subtraction of Eqs. (10) and (12) makes the ambiguity of Eq. (15) and the interpretation of the small HOI changes especially clear. |
| W8 — Observability and stability | **Agree** | Fig. 10 does not establish that learned feedback causes perturbation contraction. The proposed feedback-free control is necessary for that attribution. |
| W9 — Probabilistic interpretation | **Partly agree** | The independence issue is real if the unheld score is interpreted as a probability. Eq. (6) remains a legitimate heuristic routing rule without independence; the estimator is not mathematically invalid. |

### Reviewer 3

| Weakness | Position | Reason |
|---|---|---|
| W1 — Conference comparison | **Partly agree** | The concern is justified, but the published 5–10 s crops do not establish the exact recurrent training unroll. Nor is “6% better, not 38%” a valid matched estimate: 6% compares different protocols. |
| W2 — Attribution | **Agree, with qualification** | The large unexplained gap is important. However, individual remove-one ablations cannot establish that neither component accounts for it: the components may be redundant. The missing remove-both row matters. |
| W3 — Real IMUs | **Partly agree** | The physical validation gap is real. I would not make all-real recordings or pretrained external hosts unconditional requirements if the claims are restricted to controlled in-domain evaluation. |
| W4 — Long-horizon stability | **Partly agree** | The cumulative-mean criticism is sound. The assertion that grasp offset dominates root drift is not established by comparing different pose estimators, even at comparable MPJPE. That requires a within-model oracle intervention. |
| W5 — Refinement | **Agree** | A capacity-matched object-blind control is essential if refinement remains a principal contribution. |
| W6 — Conference disclosure | **Agree** | The manuscript should credit the inherited ingredients and distinguish predictor feedback from position recursion. The conference's favorable long examples and the journal's unfavorable aggregate results are in tension, not logically contradictory. |
| W7 — Reproducibility | **Agree** | I would additionally distinguish an independently selected model from one merely trained for a fixed duration. |

Two further qualifications to R3:

- A 68–80 cm hand-relative error on BEHAVE is strong evidence of a failure requiring diagnosis. It does not establish which component failed or that anchoring was universally inactive.
- R3's observation that an always-moving predictor scoring 70.2% would imply approximately 54% prevalence is correct for pooled positive-class F1. It does not explain the simultaneous joint accuracy above 80% under that same convention.

## 2. My own report

I retain the central conclusions and make four adjustments.

**Strengthen W2.** The conference comparison should now include a *minimal stationary-hold extension* of the predecessor. This is motivated by B2 and the fact that CVPR already had stationarity suppression. It tests whether the new system solves a difficult long-horizon estimation problem substantially better than a straightforward repair of its predecessor.

**Strengthen W4, but qualify the inference.** The gap between 44.00/40.62 and 28.75/19.56 establishes a substantial unexplained difference between configurations. It does not establish that feedback is unnecessary or that its removal would have the same effect in the old architecture. A progressive comparison and a remove-both control are preferable to assigning a percentage of the gain to each mechanism independently.

**Strengthen W5.** The physical sensor model deserves separate treatment from the latency audit. R1 identifies consequential ambiguities in gravity compensation, sensor origins, and differential heading that my first report addressed too briefly.

**Soften the burden of replication.** I would accept an independently evaluated, deeply replicated primary study on fewer benchmarks, with the remaining experiments explicitly designated exploratory, rather than require every row in all seven tables to be retrained multiple times.

I retract no numerical finding from my first report. I would explicitly distinguish the absolute importance of the contact-estimation improvement from its relatively modest incremental effect on the *new* object tracker.

## 3. B1–B5

### B1. BEHAVE across two splits

**Correct and highly material.**

| Method | Main split Obj / HOI | Unseen-S Obj / HOI |
|---|---:|---:|
| IMU-HOI (frozen HP) | 86.75 / 75.21 | 38.21 / 34.33 |
| IMU-HOI++ | 21.37 / 16.61 | 25.19 / 20.56 |
| Relative reduction | 75.4% / 77.9% | 34.1% / 40.1% |

The frozen predecessor's Obj falls by 48.54 cm while its Root worsens by 0.48 cm. This requires an explanation beyond host localization. Sequence composition, training-set composition, initialization, training variability, or a small number of catastrophic failures could all contribute.

The main-split BEHAVE result alone accounts for approximately **46.5% of the summed five-dataset Obj improvement** against frozen IMU-HOI. Its robustness therefore matters considerably to the headline.

I would request paired error distributions, median and upper-tail errors, and comparisons stratified by duration, motion regime, and object category on both splits. Where the test sets overlap, compare the same sequences under the two trained models.

This does not establish that the unseen-subject split is intrinsically easier or that its result should replace the main split selectively. It establishes that the headline is sensitive to the sampled population and/or trained baseline.

### B2. Non-learned rule versus predecessor

**The arithmetic is correct; the final interpretation is too strong.**

The rule beats frozen IMU-HOI on both metrics in four datasets. Against the hybrid with the new interaction module, however:

| Dataset | Rule Obj / HOI | Conference tracker with new interaction |
|---|---:|---:|
| IMHD² | 59.65 / 50.31 | **40.05 / 30.27** |
| BEHAVE | **39.48 / 43.40** | 62.68 / 67.62 |
| HODome | 34.98 / 36.98 | **29.28 / 23.96** |
| Mean | 44.70 / 43.56 | **44.00 / 40.62** |

The conference tracker wins on two of three datasets, sometimes substantially. The near-tie in aggregate Obj arises from large opposing effects. I would say it has **little aggregate advantage over the rule and a pronounced BEHAVE failure**, not that it is demonstrably no better.

Also, the rule uses learned upstream outputs. “Non-learned” describes its fusion policy, not the complete estimator. Table 4 and Table 5 do not establish that the interaction predictions are numerically identical after any joint fine-tuning.

**Headline implication of B1 and B2:** Use a faithfully reproduced, independently validation-selected conference baseline under matched conditions as the historical comparison. Separately headline the strongest defensible simple extension or matched contemporary control. Do not choose the best baseline per dataset retrospectively using test errors. With only the currently reported rows, the frozen-backbone comparison is the more conservative architectural headline, and the **38.1% Obj and 57.5% HOI reductions against rule-based fusion** deserve prominent reporting as well.

### B3. Uniformity of contribution 1

**Correct, counting a tied best as a best.** The IMHD² count includes the M-F1 tie. The manuscript supports a substantial mean improvement in temporal contact structure, particularly on BEHAVE and HODome; it does not support uniform superiority or a universal downstream benefit. The distinction is material to contribution 1, not a reason to dismiss it entirely.

### B4. Unseen objects

**Correct numerically, but neither comparison isolates scale.**

Relative to the main split, Unseen-O increases Obj by 3.55 cm (33.4%) and HOI by 4.86 cm (56.6%). Relative to Unseen-S within Table 6, the increases are 1.99 and 3.30 cm. The latter is closer to what the manuscript describes.

The comparison changes subjects, objects, and activity composition. The main-split comparison additionally changes training conditions. Neither establishes a specifically *mesh-free scale* penalty. The meaningful finding is that the proposed method retains a substantial advantage over the predecessor on held-out categories despite worse absolute accuracy.

### B5. Short-clip averages

**The startup observation is correct; the stationary-hold assertion needs qualification.**

The stationary candidate holds the **previous internal position**, not necessarily \(p_O(0)\). It preserves that initial value exactly only if intervening updates leave it unchanged. The fusion weights are soft, and movement before the first active grasp is possible.

Nevertheless, known initial position plus extended initial rest can make part of the task nearly trivial for a tracker with a stationary candidate. Report Obj separately by startup/steady state and pre-first-motion/post-first-motion, including the frame proportions and initialization policy. Cross these partitions rather than counting their effects twice. The issue affects Obj more directly than active-contact HOI.

## 4. Novelty accounting

I regard the following as genuinely new relative to the supplied conference paper:

1. **Pose-conditioned interaction inference:** the reordered cascade, explicit learned motion probability and motion-conditioned hand attribution, the reconstructed whole-body representation, and auxiliary boundary/anticipation supervision.
2. **Extended object-state estimation:** feedback of fused position geometry, displacement, and previous weights into the FK predictors and gate; an explicit stationary candidate; learned midpoint-relative bimanual estimation and pair gating; and additional rotational and historical grasp features.
3. **Detached human refinement:** separate posture/height and contact-gated horizontal velocity corrections, persistent leaky correction state, and a hand-consistent published object readout distinct from the internal trajectory.
4. **Training and evaluation:** freezing the human estimator while jointly adapting interaction and object estimation, systematic full-sequence evaluation, additional datasets, and the expanded diagnostics.

I would not independently credit per-hand recurrent heads as new without clarification of parameter sharing in the conference implementation. Nor would I credit the first recursive object estimator, first prior-biased fusion, first stationarity treatment, first relative-offset supervision, or first plug-in demonstration.

**This is sufficient for a TPAMI extension if validated.**

My ranking by current evidence is:

1. **Persistent object-state estimation:** strongest evidence of system-level benefit, although mechanism-specific attribution remains incomplete.
2. **Interaction-state inference:** substantial direct Seg/Evt improvements, mixed factorization results, and limited isolation of the pose and auxiliary-supervision mechanisms.
3. **Object-aware refinement:** credible evidence of improved global errors, little evidence that the improvement specifically requires object information.

## 5. Decision calibration

### 5(a). Minimum deliverables for Major Revision

I would move from Reject and Resubmit to Major Revision on the following minimum package:

- **[text]** A complete, credible account of split construction, model-selection history, baseline deviations, sensor processing, metric definitions, and the missing tracker update.
- **[re-analysis of existing outputs]** A verified published-output HOI metric, motion-label and F1 audit, paired error distributions, startup/steady-state breakdown, and aggregate elapsed-time curves.
- **[new training]** Independent confirmation of the central comparison, including the faithful predecessor, frozen predecessor, minimally extended stationary-hold control, and proposed method, on at least one short and one long benchmark.
- **[new training]** A focused mechanism bridge sufficient to distinguish the principal object-tracking improvement from initialization, training, and stationary handling; plus an object-blind refinement control if contribution 3 is retained.

The new training requirement could be reduced if the authors demonstrate that suitable independently selected models and genuinely untouched evaluations already exist.

### 5(b). Hypothetical bridge outcomes

**Outcome X — Yes, the extension remains substantial.** Near parity on OMOMO Obj would not materially diminish the value of better relative alignment and improved tracking elsewhere. It would, however, rule out a broad claim that object translation is substantially improved in every original setting.

Acceptable headline:

> Under the reproduced conference protocol, IMU-HOI++ improves hand–object alignment on all three original benchmarks and object translation on IMHD² and BEHAVE, with comparable object translation on OMOMO.

Because the conference quantitative protocol uses crops, the uninterrupted tracking improvement should be reported separately.

**Outcome Y — Yes, conditionally.** If the static-hold extension reduces baseline error from a normalized 1 to 0.5 and the full method reaches approximately 0.33, the simple extension accounts for roughly three-quarters of the original absolute reduction. That changes the scientific interpretation substantially. The remaining one-third relative improvement over the stronger control is still potentially important.

Acceptable headline:

> On uninterrupted long-sequence benchmarks, IMU-HOI++ reduces mean object translation error by approximately one third relative to a conference-style tracker augmented with stationary holding.

I would require the residual advantage to survive independent selection and a controlled comparison of the remaining mechanisms. The original two-thirds figure could remain as a historical comparison, not the principal characterization of the novel machinery.

### 5(c). Fixed final checkpoints after test-visible development

**Not sufficient for confirmatory evaluation.** A fixed final checkpoint removes one selection pathway; it does not undo adaptive architecture, loss, initialization, or hyperparameter selection based on test performance.

I would require a genuinely untouched confirmatory evaluation. This need not mean collecting a new dataset if previously unused recordings, subjects, or object categories exist. A new random partition of recordings whose outcomes were repeatedly inspected is weaker evidence and does not fully restore independence.

## 6. Final position

My recommendation remains **Reject and Resubmit**, with the following priorities:

1. **[new training]** Establish an independently evaluated, faithful conference comparison, including a minimal stationary-hold extension.
2. **[re-analysis of existing outputs]** Resolve the contact-label, HOI-hand, sensor-origin, and temporal-access questions; quantify the BEHAVE split discrepancy and uncertainty.
3. **[new training]** Account for the object-tracker gain through a progressive bridge and matched mechanism controls.
4. **[new training]** Isolate pose conditioning, transition supervision, and the contribution of object information to human refinement.
5. **[text]** Complete the estimator and measurement specifications, correct the predecessor characterization, and restrict claims about observability, stability, generalization, and deployment.

The distinction from R3's Major Revision is principally procedural: I do not think the current manuscript establishes a sufficiently reliable comparison to treat its central empirical conclusion as provisionally settled.

## R2-a. The path from the old tracker to the new one

### What actually differs?

The manuscript establishes less than the row labels suggest.

| Component | Conference object tracker | New tracker without object-state modeling |
|---|---|---|
| Position propagation | Previous fused position, CVPR Eq. (7) | Presumably retained through journal Eq. (5); exact recurrence unspecified |
| Stationarity | Upstream velocity/contact suppression | Explicit static position candidate appears to remain |
| Prior and learned gate | Three-way, CVPR Eqs. (3), (8) | Four-way conditional-motion prior and logit modulation, Eqs. (6)–(7) |
| FK predictors | Recurrent prediction for each hand | Explicitly independent experts; whether this changes parameter sharing is unclear |
| Predictor context | Hand kinematics and object orientation; gate observes object IMU | Richer shared context, including interaction and hand features; retained features in this ablation unspecified |
| Bimanual candidate and filtering | No explicit midpoint candidate; FK smoothing described | Candidate introduced in §3.4.1, but its use is defined in the removed §3.4.3; status ambiguous |
| Losses | Position, consistency, relative HOI, smoothing | Internal trajectory and expert losses, potentially different supervision and refinement losses |
| Initialization and joint tuning | Hybrid implementation unspecified | Journal velocity initialization and Stage IV appear relevant, but the comparison does not establish whether these differ |
| Published readout | Conference fused position | Potentially refined hand-aligned publication; not specified for the ablation |

The last four rows in particular should not be treated as verified implementation differences. They are unresolved degrees of freedom.

### Minimum progressive comparison

I would accept the following **ten-row progression**, collapsing rows only where the authors demonstrate that the corresponding operation is already identical:

| Row | Change relative to preceding row |
|---|---|
| A | Reproduce Table 4's new-interaction + conference-object hybrid |
| B | Match the journal's window-state handling and velocity initialization, retaining conference fusion |
| C | Add only stationary holding, retaining the existing predictors and otherwise preserving the original routing |
| D | Replace the routing prior and gate parameterization with Eqs. (6)–(7) |
| E | Introduce the remaining non-feedback predictor architecture and context |
| F | Introduce the journal object losses and Stage III curriculum |
| G | Add interaction–object joint fine-tuning; reproduce Table 5's feedback-free endpoint |
| H | Add only the trajectory-feedback vector of Eq. (9) |
| I | Add the bimanual candidate and pair gate |
| J | Add the temporal tracker/filter; reproduce the full estimator |

Report the unrefined output throughout, and report the refined readout separately at the relevant endpoints. If the actual feedback-free implementation retains components assigned to H–J above, reorder the progression to reflect the real code and identify the corresponding endpoint explicitly.

Add **one non-progressive control** at G: no state package and no adaptive fusion, completing the missing two-by-two comparison with the existing Table 5 variants. If the authors claim expert decoupling separately, split E accordingly.

Thus my minimum is ten progressive configurations plus one factorial control, with fewer distinct training jobs where changes are inference-only or configurations coincide. The three long benchmarks are the appropriate datasets. Ideally use three paired seeds throughout; minimally, three on BEHAVE and one prespecified run with paired intervals on each remaining long benchmark, with the latter results characterized as conditional on training.

A large jump at E would trigger a further split of that row. The goal is not to manufacture a smooth progression but to identify where the improvement actually arises.

## R2-b. What counts as independent?

| Option | Acceptable as primary evidence? |
|---|---|
| (i) Current tables plus fixed final-checkpoint statement | **No**, unless an accompanying history establishes that the evaluation sets were independent of method development. |
| (ii) Table 6 splits promoted to primary evaluation, with validation from training subjects | **Conditionally yes**, for appropriately restricted claims. |
| (iii) New locked split of every dataset | **Yes, preferably**, provided the held-out material is genuinely untouched and the protocol is fixed prospectively. |

Option (ii) is sufficient for me if the held-out examples were not used to design the final method, the comparable baselines and principal ablations are rerun on those splits, and validation respects the intended subject/object separation. The other three datasets could remain supporting exploratory evidence.

However, a previously reported Table 6 split does not become independent simply because it is redesignated primary. The authors must explain when it was first evaluated and whether its results informed subsequent development. Also, two held-out subjects per benchmark and three OMOMO object categories do not support a broad population-level generalization claim.

## R2-c. Minimum uncertainty reporting

| Table | Minimum requirement |
|---|---|
| **1** | Test counts, paired 95% sequence-bootstrap intervals on principal differences for all datasets, and independent training replicates for the proposed and principal predecessor configurations. |
| **2** | Paired intervals for refinement-on versus refinement-off with the same checkpoint. Replicate training for any claimed small, general refinement benefit. |
| **3** | Both paired intervals and training seeds for retrained mechanisms. Report eligible sequence/event counts for each metric. |
| **5** | Both for the learned ablations. For deterministic rules, paired intervals conditional on the same upstream outputs, with upstream variability covered by the main replicated study. |
| **7** | Both if claiming superiority from the small macro differences. Otherwise present one run as evidence of feasibility of a unified checkpoint, not statistically established improvement. |

**Yes, I would accept three independent training seeds on two anchor datasets, one short and one long**, preferably OMOMO and BEHAVE, as a minimum compromise. I would request additional IMHD² seeds if the principal claimed gain depends on that dataset.

Report seed-specific paired differences rather than an overprecise significance test based on three seeds. Recompute macro means inside the bootstrap using fixed dataset weights and resampling within datasets. Account for clustered subjects or objects where feasible; with only two held-out subjects, show their results separately and acknowledge that a sequence bootstrap does not quantify generalization to new subjects.

## R2-d. Points raised only by R1

- **W2 — Measurement model: material.** The origin, orientation, calibration, gravity-compensation, and synchronization questions affect the definition and validity of the experiment. Documentation may resolve some, but the real-transfer claim requires paired synthetic/real evidence and the stronger deployment claim requires additional validation.
- **W8 — Observability: partly textual, partly material.** Replace unsupported observability and bounded-error language with conditional physical constraints. To claim that Eq. (9) produces self-stabilization, repeat the perturbation experiment without Eq. (9), retaining the same anchoring mechanisms. This is a genuine missing control.
- **W9 — Conditional independence: principally a text fix.** Eq. (6) is defensible as a routing heuristic. A probability-calibration claim would require reliability evidence, and an explicit joint hand-state alternative would be useful, but neither is necessary merely to use this gate.

## R2-e. Soundness score

**I retain 3/5, at the lower end of that category.**

R1 persuades me that the estimator's stated guarantees are weaker than the paper suggests. In particular, innovation gating does not guarantee zero corrections in true non-contact, the leaky integrator does not bound the underlying root error, and contraction toward an unperturbed rollout does not establish accurate tracking.

Nevertheless, I distinguish an incomplete or overinterpreted estimator from a demonstrated invalid estimator. The conditional factorization is correct, the normalized routing rule can be used heuristically, and a coherent implementation of the proposed state update is possible. A score of 2 would become appropriate if the metric audit revealed a mismatched published-output evaluation, the sensing audit revealed incompatible physical reference points, or the causal-access audit invalidated the principal comparisons.

## R2-f. The IMHD² motion-F1 question

I would request **one small diagnostic table**, covering all four IMHD² variants:

| Variant | Test sequences / eligible sequences | GT moving prevalence: sequence mean / pooled | TP / FP / FN / TN | M-F1: sequence mean / pooled | J-Acc |
|---|---|---|---|---|---|

The caption should define the positive class, threshold, empty-class treatment, and inclusion rule for both M-F1 and J-Acc. This would resolve the apparent inconsistency more conclusively than a verbal explanation.

For reference, under common sequence averaging of ordinary positive-class F1, the 70.2% M-F1 and 84.2% J-Acc of the direct-classification row imply mean motion prevalence no greater than \(0.702+0.158=0.860\). Under pooled evaluation the corresponding upper bound is approximately 34.4%. Neither bound applies unchanged if the denominators differ.

If M-F1 was averaged only over sequences containing both ground-truth classes, I would accept that **as a supplementary mixed-sequence diagnostic, not as the unqualified occupancy metric currently described**. The evaluation would systematically exclude continuously moving and continuously stationary sequences, potentially the most relevant cases for the stated IMHD² characterization. Report an all-sequence metric alongside it, including an always-moving reference and suitable treatment of empty channels.

---

**Final scores:** Novelty **3/5**; technical soundness **3/5**; experimental evidence **2/5**; clarity **3/5**; significance **4/5**.  
**Recommendation:** Reject and Resubmit.  
**Confidence:** 4/5. The remaining uncertainty concerns actual implementation, selection history, and sequence-level outcomes not established by the manuscript.

**Files opened in Round 2, in order:**

1. `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/reviews/R1_inertial_state_estimation.md`
2. `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/reviews/R3_hoi_capture_extension.md`
3. `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/discussion/inputs/common_questions.md`
4. `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/discussion/inputs/specific_R2.md`

I used the previously inspected manuscript and conference packet for verification. I opened no other files in this round, issued no new web queries, and created or modified no files.
