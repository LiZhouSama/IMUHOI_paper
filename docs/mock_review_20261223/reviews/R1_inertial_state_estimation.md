# Reviewer 1 — TPAMI pre-submission review

**Recommendation: Major Revision.** The extension is substantial and the reported improvements are meaningful. However, the central recursive estimator is incompletely specified, several claimed physical properties do not follow from its equations, and the experiments do not sufficiently distinguish the proposed mechanisms from other changes to the learning and inference pipeline.

## 1. Summary

The paper addresses online tracking of human motion, manipulated-object translation and hand–object interaction from six body IMUs and one object IMU, given an initial state. It extends IMU-HOI by reconstructing human motion before inferring interaction, learning transition-sensitive pose features and motion-conditioned hand attribution, and feeding the estimated object state into recurrent kinematic experts and their fusion gate. Additional candidates represent stationary and bimanual regimes. A final module uses object-related information to refine human pose and root translation and correspondingly adjusts the published object trajectory. The authors evaluate the system on five benchmarks under a sliding-window protocol with ten frames of steady-state lookahead, including transfer to real object-IMU recordings. They report improved interaction continuity, object localization and root tracking, and demonstrate compatibility with four human-motion estimators.

## 2. Relation to the conference paper

**There is enough new material in principle for a TPAMI extension.** The pose-first architecture, transition supervision, conditional hand attribution, explicit input of fused-state history to the experts and gate, separate rest and bimanual candidates, and output-side human refinement constitute a substantial redesign. Full-sequence quantitative evaluation, two additional datasets, hold-out experiments and perturbation analysis add value.

The distinction from [23] nevertheless needs sharpening:

- **Recursion was already present.** CVPR p. 5, Eq. (7), explicitly updates from the “previous fused position.” Its Eq. (8) already uses a log-prior-biased gate, and p. 3 describes a “differentiable object-stationarity gate.” The manuscript correctly narrows the distinction on p. 4 to the FK experts and gate lacking explicit feedback, but subsequently calls the old system “feedback-free three-branch fusion” (p. 10) and its gating “unconstrained” (p. 10). Neither is accurate without qualification. **TEXT:** distinguish propagation through the inertial candidate from conditioning the learned experts and gate on fused history, and stationarity-based attenuation from an explicit hold-position candidate.
- **Fused-state supervision and modularity also have precedents.** P. 7 introduces Eq. (8) as going “Beyond the per-expert offset supervision of IMU-HOI.” CVPR p. 5, Eq. (12), already includes an HOI term that “directly supervises the hand–object relative pose,” alongside trajectory and consistency losses. CVPR Table 4 already demonstrates three plug-in hosts. **TEXT/REPORT:** identify the precise change in loss operands and gradient paths, and distinguish expanding and refining the plug-in interface from introducing it.

Table 2 faithfully reproduces the nine relevant CVPR Table 2 entries; its mean reductions of 30.5% and 52.6% check out. The matched-host comparison in Table 1 is valuable, but is not a comparison of two unchanged published systems. The remaining fairness issues are substantive (W2).

## 3. Strengths

- The separation of an internal estimate from an output-only refinement is a sensible way to avoid an uncontrolled feedback loop through the human estimator.
- The headline arithmetic is sound. From Table 1, macro Obj decreases from 26.840 to 19.276 cm (28.18%), and HOI from 23.118 to 12.996 cm (43.78%).
- Table 4 evaluates fragmentation and boundary detection rather than relying exclusively on frame accuracy. The BEHAVE Seg improvement from 7.8% to 37.3% is particularly informative.
- Table 3 exposes the dependence of object localization on host root quality; Table 7 usefully goes beyond sequence-random splitting.
- Figures 6 and 10 attempt interventions on contact and estimator state, which are more informative about failure mechanisms than selected reconstructions alone.

## 4. Major weaknesses

### W1. The central recursive estimator cannot be reconstructed from the manuscript

**Location and evidence:** P. 7, §3.4.2, Eqs. (9)–(11): “closure-regularized hand candidates, which are temporally filtered across active contact segments into \(\mathbf x_s(t)\).” P. 8, §3.6.2: “all recurrent modules reinitialize strictly from stored internal history.” P. 10, §4.1.4: “2-layer LSTM and GRU encoders of width 64–192.”

**Problem:** The paper defines five candidates and five weights, then redistributes the bimanual weight into two hand weights. It never defines the transformation producing the actual \(\mathbf x_s(t)\) consumed by Eqs. (11) and (13). For example, preservation of the original five-way mixture before filtering would be achieved by

\[
\mathbf x_s^{\,0}=
\frac{(1-\eta)w_s\hat{\mathbf p}^{FK,s}
      +(\eta/2)\hat{\mathbf p}^{B}}
     {(1-\eta)w_s+\eta/2}.
\]

Is this the implementation? What happens at a zero denominator? What is filtered, in which frame, with what coefficients, and when is its memory reset? The answer determines whether the estimator smooths an attachment offset or introduces lag into a moving world position.

The window description gives the buffer and backward differencing, but not how the recurrent hidden states are reconstructed from the stored prefix, which historical quantities are recomputed versus retained, or how the first displacement and previous weights in Eq. (9) are initialized. These choices are particularly consequential given the 59-frame echoes in Fig. 10.

Training is similarly underspecified: Eq. (8) divides by \(|C_s|\), which can be zero in a 60-frame window; Eq. (15) includes losses over \(C_L\cap C_R\). The masking/reduction rules, bimanual consistency loss, auxiliary heatmap width and temporal regularizer, and refinement horizons and weights are absent. The optimizer details on p. 10 do not resolve these omissions.

**Why it matters:** These are the operations responsible for the reported persistence, jitter reduction and recovery from state errors, not incidental implementation choices.

**Smallest fix — REPORT:** Supply executable-level pseudocode for startup and one sliding-window step, including the candidate/filter equations, state inventory and reset rules; give the missing loss definitions, empty-mask handling and a per-head architecture/training schedule.

**Confidence:** High.

### W2. The principal baseline and cross-module comparisons are not sufficiently defined

**Location and evidence:** P. 9, §4.1.3, “identical frozen Stage I human motion backbone”; p. 12, Table 4, IMU-HOI M-F1 **70.1** on IMHD²; p. 14, Table 5; p. 16, §4.4.4, “FK branches read only the 59-frame-old window-start state.”

**Problem:** [23] predicts left/right contact and constructs a three-way prior (CVPR Eq. (3)); its supplementary p. 1 describes a one-hot \(L,R,0\) target. It does not define the independent object-motion probability or motion-conditional hand probabilities required here. The old stationarity gate partly addresses motion, but how was it turned into the reported M-F1, J-Acc, Fig. 5 motion curves and Eq. (6) inputs for the hybrid? How were simultaneous contacts trained and decoded? Even [23]'s displayed prior sums to \(1+\min(p_L,p_R)\), not one; the actual normalization/calibration matters.

The baseline also loses [23]'s final human/object joint fine-tuning (CVPR Eq. (13)). That is defensible for a matched-host ablation, but the rationale cannot establish system-level superiority under the new protocol. The CVPR supplement explicitly studies removing this stage (Table 1). Moreover, the reported 59-frame FK initialization is not specified in [23]'s published equations.

Finally, Table 5's full row equals the **refined** Table 1 results. Table 3's unrefined counterpart averages **26.67/16.51**, not **25.77/16.50**, on these three datasets. Whether each hybrid receives its own trained refinement and whether swapped modules are retrained is unspecified.

**Why it matters:** The reader cannot tell whether the comparison measures better estimation, different output definitions, unequal adaptation, or artifacts of the new window wrapper.

**Smallest fix — REPORT:** Provide the exact old-model and hybrid adapters, labels, calibration, recurrence, training/freeze and refinement configurations. **NEW:** Add the original joint-fine-tuned IMU-HOI recipe under the full-sequence protocol, alongside the matched-host control, and report the four Table 5 rows with refinement uniformly disabled.

**Confidence:** High on the reporting gap; medium on the magnitude of any resulting bias.

### W3. The experiments do not isolate the mechanisms credited with the gains

**Location and evidence:** P. 13, §4.3.3, “clean contact termination stems directly from our pose-prior-guided interaction module rather than downstream trajectory supervision”; p. 15, Table 6, “w/o state feedback & constraints” and “single shared FK predictor”; pp. 15–16, Fig. 10 and §4.4.4.

**Problem:** The interaction comparison changes the pose input, temporal context, auxiliary supervision, probability factorization and training together. Fig. 4 establishes feature separability, not the incremental benefit of the transition losses. Fig. 5 swaps the entire interaction predictor; it does not remove downstream supervision from the new predictor, which explicitly receives it in Stage IV.

Likewise, Table 6 simultaneously removes feedback, rest holding and bimanual handling; its other ablation changes expert sharing and gating together. The accompanying regime-specific results (p. 14, “13.8–23.2 cm,” “+8.5 and +24.6 cm”) are useful but cannot separate those interventions.

Fig. 10 measures return to the **unperturbed estimate**, not truth. Even a feedback-free FK candidate independent of position error contracts an injected deviation: with fixed weights and unchanged hand candidates, the error multiplier is simply \(\tilde w_I+\tilde w_S\). The figure therefore does not identify the benefit of Eq. (9). Neither a selected 47.3 s cumulative-mean curve (Fig. 7) nor whole-sequence mean errors establish that error *growth* is reduced across the population.

**Why it matters:** Persistent feedback and transition-aware pose inference are the main scientific contributions beyond [23].

**Smallest fix — NEW:** On the three long benchmarks, separately remove the pose feature, transition losses, motion conditioning and Eq. (9), keeping other inputs and training fixed. Separate rest and bimanual candidates at least on their respective regimes. Repeat the existing perturbation analysis for the no-Eq. (9) control and report paired early/late or elapsed-time-binned ground-truth errors, with sequence-level uncertainty.

**Confidence:** High.

### W4. The sensor model does not establish the claimed realism or define the tracked physical point sufficiently

**Location and evidence:** P. 4, §3.1, “shared sensor heading reference” and “world-frame free acceleration”; p. 6, Eq. (4), “object IMU position”; p. 9, §4.1.1, “capture realistic mid-tier MEMS IMU drift”; p. 10, §4.2.1, “+1.12/+1.27 cm.”

**Problem:** Orientation and gravity-compensated acceleration are processed estimates, not independent primitive IMU measurements. The paper lists noise magnitudes but does not specify whether the orientation error affects gravity removal, whether accelerometer errors act on sensor-frame specific force or world-frame free acceleration, or the distributions, axes and inter-sensor correlations. A \(1^\circ\) **tilt** error leaks approximately \(9.81\sin 1^\circ=0.171\ \mathrm{m/s^2}\) horizontally, over four times the stated acceleration bias. A yaw-only offset has a different effect. One cannot determine which experiment was conducted.

The synthesis and IMHD² conversion also need sensor mounting points, sensor-to-segment rotations, heading alignment and synchronization. [23]'s supplement p. 3 defines Obj using “object mesh centers”; the new Eq. (4) uses the IMU position. These can differ by a rotating lever arm, affecting both location and acceleration. Table 2 says it adopts the prior metrics but does not explain this conversion.

P. 17 explicitly acknowledges that full real-system validation remains outstanding. I am not treating the mixed real-object/synthetic-body test as misrepresented; it simply cannot validate the body sensor model.

**Why it matters:** The robustness of hand coupling and long-horizon drift correction depends on precisely these errors.

**Smallest fix — REPORT:** Give the actual synthesis and real-stream conversion equations, point/frame definitions, calibration information used, and the paired synthetic IMHD² results. **NEW:** If attitude and free acceleration were independently corrupted, add one physically coupled test using perturbed orientation to rotate specific force and remove gravity, including relative heading error. A new capture campaign is not necessary for this check.

**Confidence:** High.

### W5. The mixture supplies soft preferences, not the stated physical constraints

**Location and evidence:** P. 7, Eqs. (6)–(11), “a regime that the interaction probabilities exclude (\(\pi_{k,t}\approx0\)) stays suppressed” and “it must agree with both hands”; abstract, “fixes it at rest.”

**Problem:** With \(a=p_{L|m}, b=p_{R|m}\), the unnormalized scores in Eq. (6) sum to \(1+p_mab\). Normalization is explicitly specified, so this is a valid **score prior**, but the unheld term assumes conditional independence if interpreted probabilistically, and the hand entries include overlapping bimanual mass. It is not a partition into mutually exclusive posterior modes.

More importantly, Eq. (7) guarantees exclusion only for exact zero mass under a suitable log-zero convention. At the reported \(\tau=5\), a prior of 0.001 with a 35-logit advantage over the remaining candidates gives weight approximately 0.523. No logit bound or mask is given. Eq. (11) holds position exactly only under special weights or cancelling increments. A midpoint prediction also need not satisfy either hand's attachment equation, much less both.

Subtracting Eq. (11) from Eq. (13) gives, with \(e_t=\hat p_O-\hat p_O^{int}\),

\[
e_t=\sum_s\tilde w_s(\hat h_s^{ref}-\hat h_s)
       +(\tilde w_I+\tilde w_S)e_{t-1}.
\]

Thus non-hand modes retain past human corrections; only **new** corrections are excluded in a pure non-hand mode. Two different palm corrections cannot generally both be transported exactly.

**Why it matters:** The distinction between learned soft consistency and enforced kinematic closure is central to the estimator's interpretation.

**Smallest fix — TEXT:** State the score interpretation, conditional-independence approximation, and exact limiting cases of support, holding and transport. **REPORT:** Specify numerical handling of zero probabilities and any actual masks/projections. If retaining claims of closure and rest enforcement, **NEW:** measure per-rest displacement and simultaneous attachment residuals.

**Confidence:** High.

### W6. The observability and equivariance argument for human refinement is incorrect as stated

**Location and evidence:** P. 8, §3.5, “local articulation and vertical root height ... are instantaneously observable” and “Directly regressing planar position offsets breaks SE(2) equivariance.”

**Problem:** Gravity supplies a vertical direction, not height. Sparse orientations, free accelerations and an object location partly constructed from the same estimated skeleton do not uniquely determine uninstrumented joints or instantaneous root height. Even a known hand position admits multiple articulated configurations. Floor/contact assumptions and learned anthropometric and motion priors provide additional information; they are not consequences of gravity. Conversely, the stipulated initial positions and shared heading (§3.1) fix a coordinate convention; drift is not itself an SE(2) gauge freedom.

A direct offset \(R_{\psi,t}f(\text{yaw-aligned features})\) is perfectly planar-equivariant for invariant \(f\). Snap-back depends on output gating and memory. Eq. (12) provides a sensible alternative with a specific forgetting law, not a necessary construction. Its equivariance is conditional on the input features and gate transforming appropriately; the world-space anchors in §3.4.1 do not establish that upstream property.

Table 3 removes the complete refinement, not the object information. It therefore also cannot establish that the object supplies the improvement over an additional learned human-only correction head.

**Why it matters:** The third main contribution is presented as physically derived rather than as an empirical architectural choice.

**Smallest fix — TEXT:** Replace the observability assertions with the precise assumptions and conditional transformation argument for Eq. (12). **NEW:** Compare a capacity-matched human-only refinement on the same host, reporting horizontal and vertical root errors separately.

**Confidence:** High.

## 5. Minor issues

1. **P. 10, §4.2.1:** “13%–30% below the strongest external baseline.” Table 1 gives **15.45%–29.56%**; the lower endpoint is HODome, \(23.69\to20.03\). **TEXT:** Correct the range.
2. **P. 16, §4.5.1:** “2–3 cm mesh-free scale gap.” Relative to Table 7's seen-object Unseen-S row, Obj gaps are **1.99 and 1.27 cm**, HOI gaps **3.30 and 2.00 cm**. Subject composition also changes. **TEXT:** Name the metric and comparison; do not identify the difference specifically as scale error.
3. **P. 9, §4.1.1–2:** “palm-to-surface proximity” and “thresholded binary predictions” omit the motion/contact thresholds, temporal cleanup, matching conventions and handling of empty event sets. In particular, §3.3 defines stationary holds as inactive. **REPORT:** Give the labeling and scoring algorithm, including that convention and its prevalence.
4. **P. 13, §4.3.4:** “5.6–9.4 cm” does not describe both datasets' one-second premature truncations; Fig. 6 top-right shows roughly **3.1 cm** for BEHAVE release at −30 frames. **TEXT:** Separate the shift and flicker ranges. **REPORT:** Explain how probability interventions preserve or override Eq. (2).
5. **Pp. 8–9, §§3.6.2, 4.1.1:** The 70-frame startup is disclosed, but frame zero waits **2.30 s** from the first sample, and the startup outputs comprise roughly **35%** of a median OMOMO clip. **REPORT:** Specify startup future masking, final ten-frame flushing and handling of short sequences; distinguish these from steady-state latency in the abstract.
6. **P. 9, §4.1.2:** “mean norm of the second-order finite difference” measures acceleration magnitude including genuine motion, not exclusively jitter. **TEXT:** Call it an acceleration-based smoothness proxy; distinguish it from [23]'s joint jerk.

## 6. Questions to the authors

1. What precise motion output, contact-label mapping and FK initializer were used for IMU-HOI, and do the main gains survive its published joint fine-tuning under the new protocol?
2. Does removing only the fused-state input in Eq. (9), with identical rest, bimanual and temporal filtering machinery, materially change long-horizon error and perturbation recovery?
3. Were attitude errors propagated through gravity compensation, and what calibration or ground-truth information beyond \(S_0\) was required for the real IMHD² input and target alignment?
4. Does the refinement retain an advantage over a human-only residual estimator given the same kinematic history and training supervision?

## 7. Scores

| Criterion | Score |
|---|---:|
| Novelty | 4/5 |
| Technical soundness | 2/5 |
| Experimental evidence | 3/5 |
| Clarity | 3/5 |
| Significance | 4/5 |

**Recommendation:** Major Revision  
**Reviewer confidence:** 5/5

## 8. Decisive considerations

**Most likely reason for rejection:** The paper neither specifies nor independently validates the state-feedback mechanism sufficiently to support its central claims about physically constrained, long-horizon estimation.

**Strongest reason to accept:** A substantial extension of a useful sensing paradigm delivers consistent, sizeable object and interaction improvements across diverse benchmarks, including a meaningful move from cropped evaluation to continuous tracking.

## 9. Access statement

Read `manuscript/manuscript.pdf` pp. 1–19 in full, followed by `prior_cvpr/IMU-HOI_CVPR2026.pdf` pp. 1–10 and `prior_cvpr/IMU-HOI_CVPR2026_supp.pdf` pp. 1–6. Inspected manuscript page images 04, 06–09; high-resolution Tables 1–8 and Figures 1, 4–8, 10; searched the manuscript reading-order text and both conference text files to cross-check statements. Equations, tables and figures were assessed from rendered images. Recomputed numerical comparisons using Python. No web queries or external services were used; no project files were created or modified.