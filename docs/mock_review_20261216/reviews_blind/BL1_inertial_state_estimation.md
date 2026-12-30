<!-- Blind control, round 1. Reviewer BL1: same profile and prompt as R1 (inertial sensing / state estimation). Model: GPT gpt-6.3-astra, effort max, run headless from an isolated directory holding only a copy of the packet (no project instructions, no memory index, no git information in context). Saved verbatim from the run's final result, 2026-12-17. -->

# Reviewer 1 — IMU-HOI++ (IEEE TPAMI)

## 1. Summary

**Problem.** The manuscript addresses online reconstruction of human motion, object translation and hand–object interaction states using six body-worn IMUs and one object-mounted IMU, without object geometry at inference. The principal challenge is maintaining spatially consistent human and object trajectories through transitions between manipulation, rest and unheld motion, given initial states but no subsequent external position observations.

**Method.** IMU-HOI++ first reconstructs human motion using a frozen sparse-inertial pose estimator. It then estimates object motion and motion-conditioned hand contacts using inertial and reconstructed kinematic features. A recurrent fusion module combines two hand-based kinematic hypotheses, a bimanual hypothesis, learned inertial velocity propagation and a stationary hypothesis. Finally, two residual networks refine the human motion, and a separate object readout incorporates the resulting hand corrections.

**Claimed contributions.** Relative to IMU-HOI (CVPR 2026), the authors claim improved interaction-state inference, persistent object tracking through autoregressive feedback and regime-specific fusion, reciprocal object-aware human refinement, and substantially expanded evaluation. The reported five-dataset mean object and hand–object errors are reduced from approximately 59.4/42.6 cm to 19.3/13.0 cm under the new evaluation protocol.

## 2. Extension over the conference version

**There is sufficient new material in principle for a journal extension.** The change in inference order, transition supervision, explicit feedback to the object predictors, bimanual and stationary candidates, and post-estimation human refinement are collectively substantial. Full-sequence quantitative evaluation, two additional datasets, the module swaps and the perturbation analysis are meaningful additions. My objection is not insufficient volume of new work, but an imprecise account of what is new and insufficiently controlled evidence attributing the improvements to it.

Several distinctions matter:

- **The conference estimator was already recursive.** CVPR Eq. (7) explicitly propagates from the *previous fused object position*, not from an independent open-loop inertial trajectory. Eqs. (8)–(9) then fuse that hypothesis with FK estimates. The conference introduction even calls this a “closed-loop design.” The narrower statement in the journal's §3.1, that the *offset and gating predictors* did not receive the estimated trajectory as an input, is consistent with the published equations. The broader descriptions of the predecessor as an “open-loop” estimator in §§1, 4.2 and 4.4 are misleading. The new contribution is feedback into candidate and weight prediction, additional state mechanisms and a changed recursion, not the introduction of recursive fusion itself.
- **Stationarity was not ignored previously.** CVPR §3.2 specifies a differentiable object-stationarity gate suppressing velocity and contact logits; §3.5 includes this in its calibration objective. An explicit stationary position candidate is different and potentially valuable. The journal should distinguish these mechanisms rather than suggesting that the predecessor had no rest handling.
- **Contact and expert definitions need reconciliation.** CVPR Eq. (3) specifies two hand marginals and a complement, not an independently supervised motion probability. Journal Table 3 attributes a triplet \((p_L,p_R,p_m)\) to that method. CVPR §3.4 also describes a recurrent head “for each hand.” The manuscript needs to document precisely what was shared in the former implementation versus the new independent experts. Incidentally, CVPR Eq. (3)'s vector sums to \(1+\min(p_L,p_R)\), not one as claimed there. Its use as unnormalized scores inside a subsequent log-softmax is still viable.
- **The co-fine-tuning description is accurate.** CVPR Eq. (13) explicitly unfreezes the human module while keeping contact inference frozen. The journal's reversed freezing strategy and separate refinement are real changes.
- **Long-horizon and plug-in evaluation are extensions, not first demonstrations.** CVPR §4.1 cropped IMHD² and BEHAVE to 5–10 s for quantitative evaluation, but §4.2 and Figs. 4–5 discussed untrimmed sequences, including an approximately 120 s example. CVPR Table 4 already evaluated plug-in fusion on three hosts.

I checked the conference tables themselves. In the estimated-root setting, CVPR Table 2 reports Obj/HOI/Root of **11.31/17.44/11.07**, **43.97/43.39/18.37**, and **20.90/25.74/11.14** cm on OMOMO, IMHD² and BEHAVE, respectively. Journal Table 1's re-evaluated IMU-HOI values are **17.17/14.64/7.17**, **83.42/37.94/65.84**, and **95.30/79.60/26.67** cm. These are not transcription errors: the protocols differ. Nevertheless, the scale and mixed direction of the changes require a bridge experiment (W3). The headline reductions are against newly trained/evaluated baselines, not the published conference scores.

## 3. Strengths

1. **The problem is well chosen.** A learned object trajectory estimator that can use contact to limit inertial drift without a scanned object is practically interesting. Separating active manipulation from unheld object motion is particularly worthwhile.
2. **Several geometric choices are sound.** Eq. (1) is invariant to a common change of world orientation, Eq. (4) is the correct rigid-offset relationship under the stated approximation, and Eq. (5)'s inertial and stationary candidates are dimensionally consistent. Separating the internal trajectory from the refined published readout is a sensible way to avoid an additional feedback loop.
3. **The full-sequence evaluation is substantially more informative than short-window evaluation.** Table 4, especially the frozen-pose comparisons, provides credible evidence that changing the object estimator matters beyond simply improving the human host.
4. **The paper makes an effort to diagnose temporal behavior.** Segment/event scores, error injection, module swaps, and the distinction between global Obj and translation-invariant HOI are more informative than another collection of framewise averages. Fig. 10's window echoes are an interesting observation.
5. **Most of the numerical reporting checks out.** The large gains against frozen IMU-HOI persist after recomputation; they are not an artifact of the stated percentage calculation.

## 4. Major weaknesses

### W1. The central object-state update is not specified sufficiently to implement

**Location:** §§3.4.1–3.4.3, especially the paragraph immediately preceding Eq. (10); §§3.6.1, 4.1.4; Algorithm 1.

The paper defines five candidates, then four effective weights, then introduces “closure-regularized hand candidates, which are temporally filtered across active contact segments into \(\mathbf{x}_s(t)\).” It never defines \(\mathbf{x}_s(t)\). These are the quantities actually used in both the recursive estimator and its published output.

For example, one possible redistribution preserving the original five-way mixture prior to filtering would be

\[
\mathbf{x}_s^*=
\frac{(1-\eta)w_s\hat{\mathbf p}^{\mathrm{FK},s}
      +(\eta/2)\hat{\mathbf p}^{\mathrm B}}
     {(1-\eta)w_s+\eta/2}.
\]

The text does not establish that this is the implemented rule, what happens at zero denominator, what exactly is filtered, or how filtering begins, terminates and resets. Filtering absolute positions, offsets in the rotating object frame, and hand-relative displacement increments produce materially different estimators.

Similarly, predicting an offset from the midpoint does not by itself enforce geometric closure. Exact rigid closure would require

\[
\mathbf d_L-\mathbf d_R=R_O^\top(\mathbf h_R-\mathbf h_L).
\]

Neither a projection satisfying this condition nor the stated “bimanual consistency” loss is given. It is unclear what prevents incompatible hand offsets from simply being averaged.

Other missing implementation-critical details include the reach-history quantiles and confidence criteria, coupling feature scales, gate inputs, segment logic, hidden-state initializers, and the actual loss definitions and coefficients in Eqs. (3), (13) and (14). The phrases “temporal boundary-consistency regularization” and “multi-horizon horizontal displacement increments” do not specify objectives. Even \(\lambda_{\rm mar}\) and \(\lambda_{\rm ant}\) are unspecified. Reporting two-layer LSTMs/GRUs with widths 64–192 is not an architecture specification.

**Why it matters:** The missing operations directly determine the claimed innovation, temporal stability and jitter. Independent reproduction from this manuscript is not possible.

**Required resolution:** Give an explicit, executable mathematical recurrence for every tracked quantity, including initialization, masks, filtering, closure, resets and history updates. Provide an architecture/input table and full loss and training specifications, including window generation, epochs, decay, sampling schedules and empty-contact handling. Allocate an appendix if necessary. This is more important than several of the qualitative montages.

### W2. The sensing model and evidence do not establish practical seven-IMU operation

**Location:** §§1, 3.1–3.3, 4.1.1, 4.2.1 and 4.5.

The method assumes synchronized world-frame orientations and free accelerations with a shared heading. That is a legitimate *input specification*, but it is not what a six-axis IMU directly measures. Achieving those outputs consistently across seven devices is a significant part of this problem. Gravity fixes tilt, not heading; independent orientation estimators can have differential yaw errors even when their initial frames agree.

The manuscript needs the transformations from sensor frames to segment/object frames, the calibration procedure, the heading reference and how it is maintained. In particular, using pelvis-relative acceleration and multiplying by \(R_P\) does not recover absolute forearm acceleration if the pelvis acceleration was subtracted. That requires adding it back. The exact normalization and pelvis channel are not defined. The distinction between physical sensor orientation and calibrated segment orientation is also important for \(B_s\).

The synthetic noise parameters are listed, but their application is not. For an accelerometer measuring specific force,

\[
\tilde{\mathbf f}=R^\top(\mathbf a-\mathbf g)+\mathbf b+\mathbf n,
\qquad
\hat{\mathbf a}=\hat R\tilde{\mathbf f}+\mathbf g.
\]

A \(1^\circ\) tilt error can leave approximately \(0.17\,\mathrm{m/s^2}\) of horizontal gravity leakage, substantially exceeding the stated \(0.04\,\mathrm{m/s^2}\) bias. Independent noise on ground-truth world acceleration and orientation would miss this coupling. The text does not say whether this is what was done. The orientation random walk of \(0.01^\circ/\sqrt{\mathrm{s}}\) produces only about \(0.077^\circ\) RMS change in 60 s under the usual scalar convention; this is not evidence of robustness to practical differential heading drift.

Sensor placement is similarly consequential. An object IMU displaced from the annotated object origin experiences tangential and centripetal acceleration. Synthesizing from the center but evaluating an off-center physical mounting, or comparing IMU position to an untransformed mesh-origin target, would change the task. The paper does not specify this geometry, including for IMHD². Forearm–object acceleration discrepancy is also not a rigid-contact residual in general: even two points rigidly attached to the same rotating body can have markedly different accelerations.

Most importantly, **the paper evaluates no sequence with real body IMUs**. IMHD² is a valuable hybrid test, but it cannot expose heading disagreements between actual body sensors, strap motion, real foot-contact errors or body sensor-to-segment calibration errors. The zero-shape synthetic skeleton also removes much of the anthropometric uncertainty affecting FK anchors.

**Why it matters:** The method relies more heavily on cross-device agreement and accurate hand anchoring than ordinary body-only inertial posing. Its proposed advantage may be sensitive to precisely the errors absent from the test.

**Required resolution:** Specify the measurement and synthesis pipeline, including sensor locations, frames, noise distributions, gravity compensation, synchronization and IMHD² alignment. Evaluate a modest but quantitative fully instrumented seven-device set with independent reference trajectories, repeated placements and calibration. At minimum, additionally sweep differential yaw, tilt-induced gravity leakage, mounting and time offsets, realistic body shape errors and initialization uncertainty. Without fully real evaluation, substantially narrow the practical claims to synthetic-body and hybrid-sensor benchmarking.

### W3. The comparison to IMU-HOI is not sufficiently controlled to support the main attribution

**Location:** §§1, 4.1.3, 4.2.1, 4.4.1; Tables 1, 3–5; CVPR §§3.2–3.5 and 4.1–4.3.

The new protocol is useful, and shared noise and splits are good controls. However, the predecessor changes from a reported causal recurrent system to a particular sliding-window implementation with reinitialization, revised training windows and a more extensive initial state. Its published Eq. (1) did not include initial velocities or contact; the journal's \(\mathcal S_0\) does. The new paper does not document how the original stationarity gate, velocity consistency losses, smoothing, calibration and recurrent initializers were preserved.

The conspicuous reinitialization echoes in Fig. 10 make this especially important. An old method implemented with a different state-reset policy might acquire a failure mode not intrinsic to its predictors. The conference results also cannot explain the new BEHAVE degradation without separating sequence length, synthesis and implementation.

Table 3's old-contact hybrid presents an additional concrete interface problem. Eq. (6) requires \(p_{L\mid m}\) and \(p_{R\mid m}\); supplying \(p_m\) “directly” does not specify them. Dividing independent marginals by \(p_m\), clipping, or inserting the marginals as conditionals are different interventions. The same issue applies to “w/o factorization.”

**Why it matters:** The largest advertised improvement is relative to this baseline. The manuscript currently establishes superiority to a particular adaptation more convincingly than to the published method under a reproducibly matched protocol.

**Required resolution:** Provide a conference-to-journal implementation comparison and a bridge experiment on the original three datasets: reproduce the short-clip protocol, then vary full-sequence rollout, noise, initialization/window policy and human-module freezing separately. Include the original recurrent inference policy where different. Specify all hybrid interfaces and which parameters remain frozen, including contact networks in joint fine-tuning. Correct the historical descriptions identified in §2 of this review.

### W4. Interaction-state ground truth and evaluation are underspecified, with an apparent inconsistency on IMHD²

**Location:** §§3.3.1, 4.1.1–4.1.2, 4.3; Table 3 and Figs. 4–6.

Eq. (2) is correct **because the authors define** \(c_s=0\) whenever \(m=0\). It is not a general factorization of physical hand contact. Holding an object motionless, bracing it against a surface and maintaining a grasp through an intentional pause can all produce physical contact with \(m=0\). The manuscript sometimes uses “grasp,” “release” and “hand agency” as if these were independently measured. Surface proximity and object motion do not establish which hand exerted a force.

No translational or angular thresholds, smoothing, minimum durations, distance thresholds, palm definitions, hysteresis, handling of annotation noise or event-merging rules are given. Nor are the prediction thresholds and empty-positive-sequence conventions. These choices partially define the problem and can dominate segment and event scores.

There is a numerical reason to require clarification. IMHD² is described as nearly always moving, with minimal non-contact, yet Table 3 gives M-F1 of 70.2%, J-Acc of 82.2%, and hand F1 of 90.6/96.1%. For a sequence with motion prevalence \(\rho\) and joint accuracy \(J\),

\[
F_{1,m}\ge TP_m/T\ge \rho-(1-J).
\]

With common sequence averaging, the reported figures therefore imply mean \(\rho\le 0.880\), even under this loose bound. If movement really occupies almost every frame, the figures require explanation. This is not proof of a calculation error: different valid-sequence sets, label semantics or aggregation could explain it. But readers cannot determine which applies. The virtually unchanged M-F1 across all variants is also worth examining.

The low event scores on continuous recordings are important results in their own right: 23.3% on IMHD² and 30.8% on BEHAVE, despite a ±333 ms matching tolerance. “Reliable” transition estimation needs qualification.

**Required resolution:** Publish complete annotation and scoring pseudocode, dataset counts, state prevalences, segment lengths, confusion matrices, and macro/micro results with explicit empty-case policies. Validate a stratified sample of labels against manually inspected interactions or independent contact evidence. Separate moving-contact detection from physical grasp detection, and show sensitivity to annotation thresholds. Explain exactly how perturbed channels in Fig. 6 are converted to fusion inputs.

### W5. The ablations do not isolate several central mechanisms, and some interpretations contradict the tables

**Location:** §§4.2.2, 4.3.1–4.3.3, 4.4.1; Tables 2–5.

The strongest experiment, Table 4, suggests that most of the long-sequence improvement is attributable to the *bundle* of object-side changes. With the frozen host, replacing the object side reduces Obj from 66.61 to 28.61 cm; adding the new interaction module then reduces it to 25.77 cm. This is encouraging, but Table 5 removes multiple mechanisms together. It does not establish the individual contributions of state feedback, static anchoring, bimanual estimation, relative rotations, reach history or temporal filtering. Likewise, “w/o adaptive fusion” changes both expert sharing and gating.

On the interaction side, removing pose **and** coupling jointly does not isolate the pose prior. There is no ablation of either transition head. Because the anticipation horizon is 15 frames while the pose network sees 10 future frames, much of the auxiliary target can be recognized using observations already containing the transition. Fig. 4 demonstrates separability of a supervised representation, not anticipatory reasoning. Fig. 5 cannot distinguish the advantage of future context from that of pose conditioning against a causal contact baseline.

The statement that removing pose and coupling causes the steepest continuity drop “across all benchmarks” is false. On BEHAVE, removing factorization gives worse Seg/Evt (27.7/25.3 versus 29.5/27.2); on PAHOI, removing pose and coupling actually improves both relative to full (86.6/82.7 versus 84.5/80.9). The contact hybrid also beats the full method on some downstream entries.

Finally, the physical rule references are underdescribed. A learned velocity integrator is predictably weak over a minute. A more informative reference is a contact-conditioned kinematic–inertial estimator with object velocity and bias states, rest updates, filtered hand-offset estimates and confidence-weighted measurements. The current onset latch is not a convincing test of whether the learned recursion beats a competent conventional filter.

**Required resolution:** Perform targeted, matched-capacity ablations, prioritizing feedback alone, stationary hold alone, bimanual closure, and filtering; separate pose, coupling and auxiliary losses; match lookahead and include a zero-lookahead variant. Add a substantive conventional fusion reference. Provide paired sequence uncertainty and training-seed variability for the principal comparisons. Report the regime-specific numbers claimed in §4.4.1 in a table with counts.

### W6. Physical observability and probabilistic fusion are overstated

**Location:** §§1, 3 opening, 3.3.1, 3.4.2–3.4.3.

The manuscript conflates physical constraints, learned priors and observability. A known initial position, velocity and perfect acceleration permit propagation. With bias uncertainty, contact with an *estimated* hand and an *unknown* grasp offset does not independently measure global object position. A stationary object constrains displacement, not accumulated position error. A grasp may provide a strong relative anchor but cannot generally correct a common horizontal error of hand and object. Bimanual geometry constrains offset differences but does not uniquely identify their common component. A heavy object does not by itself furnish an absolute root reference. The admissions in §4.4.3 are more accurate than several opening claims.

The four-way prior also deserves a clearer interpretation. Put \(a=p_{L\mid m}, b=p_{R\mid m}\). The unnormalized vector in Eq. (6) sums to \(1+p_mab\). Explicit normalization makes it a valid vector of *expert scores*, but the unheld-motion expression assumes conditional independence if interpreted as a probability. Hand contacts are often strongly dependent. A separate pair gate does not establish that probabilistic assumption. Class-dependent weighting in Eq. (3) also means calibrated probabilities do not follow automatically from BCE training. Finally, Eq. (7) does not guarantee suppression for merely small, nonzero priors: unconstrained logit differences can override them.

**Why it matters:** These are defensible design heuristics, but the proposed physical and probabilistic interpretation is stronger than the equations justify.

**Required resolution:** Give a short observability/ambiguity analysis identifying known, estimated and unobservable quantities per regime. Describe Eq. (6) as a heuristic prior or estimate the joint hand state explicitly and compare. Report reliability curves or Brier scores, especially for rest/unheld motion and bimanual contact, and document probability floors and the actual gate behavior. Position the method relative to zero-velocity updates and contact-aided inertial estimation, including Foxlin's pedestrian inertial navigation work, Skog et al.'s zero-velocity detection work, Bloesch et al.'s legged state estimation and Hartley et al.'s contact-aided invariant filtering. Learned inertial odometry such as RoNIN and TLIO is also pertinent to the velocity-propagation discussion.

### W7. The refinement stage's claimed equivariance, object dependence and stability are not established

**Location:** §§1, 3.5, 4.2.2; Eqs. (11)–(12), Table 2.

The horizontal correction is equivariant under common yaw and translation *if* all local inputs and gates are invariant and the heading frame transforms appropriately. That is a sound construction. However, the posture head consumes baseline 6D rotations without specifying whether the global root rotation is removed or canonicalized. Adding a generic 6D residual to a world-frame root rotation and orthogonalizing is not automatically yaw-equivariant. The upstream object features also include world-space hand anchors. The scope of the claimed property needs to be precise.

The leaky integrator is stable as a filter of bounded corrections, not a guarantee of bounded global trajectory variance. With \(\tau_{\rm ref}=5\) s, no new correction after release leaves only \(e^{-1}=36.8\%\) of the accumulated correction after 5 s and 13.5% after 10 s. It therefore gradually returns toward the baseline. Moreover, \(\nu=0\) is not generally guaranteed outside contact with soft probabilities.

Most importantly, comparison with no refinement does not demonstrate that the improvement comes from the object. Another supervised recurrent human residual estimator could improve the frozen host without object information. The horizontal head's actual inputs are insufficiently specified to determine what object information it uses. The readout itself preserves relative alignment algebraically in the pure single-hand case; this should not be mistaken for independent evidence of improved contact reconstruction.

**Required resolution:** Specify all head inputs and frames, prove the conditional transformation law or restrict the claim, and test randomly transformed inputs numerically. Compare with a matched human-only residual head and shuffled/masked object inputs. Report error versus time since release, and vary the decay constant and gate. Qualify “consistently improves”: TransPose* on IMHD² worsens in Root, Obj and MPJPE after refinement, and BEHAVE unseen-subject Root also worsens in Table 6.

### W8. The online state semantics and evidence for long-horizon stability remain incomplete

**Location:** §§3.1, 3.6.2, 4.4.2–4.4.4, 4.5.3; Algorithm 1 and Fig. 10.

The method is **fixed-lag online**, not causal with respect to the timestamp of the published estimate. The steady-state observation delay is correctly calculated, but Algorithm 1 emits the first 60 frames after receiving 70 frames: the first estimate therefore waits about 2.30 s. The treatment of the final ten frames, shorter clips, startup lookahead and initial velocity differencing without three past frames is unspecified. This matters for datasets with median durations of 5.7–6.6 s.

More substantially, the text both reinitializes recurrent modules at every window start and steps the object module at just the latest frame using stored prefix states. Are hidden states replayed through the prefix, carried unchanged, or recomputed from stored predictions? Which historical pose estimates are overwritten when later observations arrive? Exact empirical reach quantiles over unlimited history also require a specified storage/update scheme before claiming duration-independent complexity.

Fig. 10 establishes empirical recovery toward the *unperturbed estimate*, not recovery toward truth or general contraction. In Eq. (10), holding other terms fixed, the direct propagation coefficient is \(\tilde w_I+\tilde w_S\); during rest it can equal one. With feedback-dependent weights and candidates, the full sensitivity includes their derivatives and hidden-state dynamics. The median response to one perturbation magnitude does not exclude amplification in other conditions.

**Required resolution:** Provide explicit streaming state and cache semantics, startup/flush rules and end-to-end latency by host. Report tail errors, endpoint drift and relative drift versus elapsed time over all long sequences, not just cumulative averages on selected examples. Specify the injected state variables, perturbation sampling and eligibility criteria in Fig. 10; test multiple magnitudes, persistent errors and recovery relative to ground truth. Either bound the stability statement to the empirical experiment or provide a corresponding analysis.

## 5. Minor issues and numerical audit

- **Table 1:** Recomputed five-dataset Obj/HOI means are 59.406/42.572 cm for IMU-HOI, 47.412/41.440 for frozen HP and 19.276/12.996 for IMU-HOI++. The reductions from the displayed entries are 67.552%/69.473% and 59.344%/68.639%. The stated values agree to rounding except that 67.552% ordinarily rounds to 67.6%; using rounded means or unrounded source entries could explain 67.5%.
- **§4.2.1:** Against the best external root estimator per dataset, I obtain reductions of 28.0%, 29.6%, 21.8%, 15.4% and 18.5%, i.e. approximately **15–30%**, not 13–30%. The claimed maximum plug-in improvements of 6.65 cm Root, 6.39 cm Obj and 1.54 cm MPJPE check out.
- **Tables 3–5:** All Table 3 and Table 4 means and stated swap percentages check out. The +15.8/+14.4 Seg/Evt gains and the reported dataset-specific Seg differences are correct. Table 5's rule comparison gives 38.08% Obj reduction, 57.50% HOI reduction and a 2.57-fold jitter ratio. The displayed “w/o object-state mod.” jitter entries average 11.304 rather than 11.31; likely source precision.
- **Tables 6–7:** The isolated stratum counts sum to 1,543. The reported relative improvements check out; the unseen-object-only HOI gap to unseen-subject/seen-object is 3.30 cm, and these strata do not isolate object scale. The pooled values and Table 7 means agree approximately, with some last-digit differences compatible with rounding or contact-active weighting. Joint training improves mean MPJRE by only about 0.012° from the displayed entries. Avoid implying substantive improvement without uncertainty.
- I found no substantive disagreement in repeated method/dataset entries across Tables 1–5 and 7. The synthetic-to-real differences in §4.2.1 cannot be independently verified because the synthetic IMHD² comparison rows are absent. Add them. The runtime arithmetic and component parameter/FLOP totals check out.
- **Page 5:** Eq. (3) visibly overruns the left column and overlaps the right-column text. Break it across lines. Tables 2–5 and the slope annotations in Fig. 5 are difficult to read at publication size.
- **Fig. 1:** The internal state is labeled with superscript “cl” rather than “int.” Fig. 1(c) depicts a five-way summation without the filtering/redistribution used in Eq. (10). Make the diagram reflect the implemented estimator.
- **Fig. 6 and §4.3.4:** A 30-frame premature release raises BEHAVE error by about 3 cm, not 5.6–9.4 cm. The larger flicker increases occur near 18% flipped frames, not for an arbitrary isolated 3–10-frame interruption. Distinguish burst length from corruption fraction.
- **§4.1.2:** The proposed Jit. metric measures acceleration magnitude, including true acceleration, not necessarily jitter. At 30 fps, 12.77 mm/frame² corresponds to approximately 11.5 m/s². Report reference acceleration or acceleration error and a jerk/high-frequency measure. Use geodesic rotation error alongside componentwise axis-angle MAE.
- **§4.4.3/Fig. 9:** This is an analysis of predecessor failures selected for successful correction. Include genuine failures of IMU-HOI++, particularly prolonged non-contact, sliding grasps and host-root failure, and state the example-selection procedure.

## 6. Questions for the authors

1. Is the tracked point always the physical accelerometer origin? How is its rigid transform to the annotated object frame determined on IMHD², and what information from this transform is supplied during testing?
2. Which components of \(\mathcal S_0\) are ground truth in each experiment? Can the system start from a stationary calibration pose without known contact, hand velocity or object offset?
3. How are the shared heading reference and sensor-to-bone alignment obtained for a new session? Is magnetometer information assumed?
4. Does Eq. (15) use the **refined** anchors for the full model? Its notation currently identifies the baseline anchor. How are the anchors defined consistently across SMPL-H, SMPL-X and external hosts?
5. Which velocity encoders and refinement parameters are unfrozen in Stage IV? How are the autoregressive feedback values used during scheduled sampling?
6. How are the original contact predictor's outputs converted to conditional probabilities in the swaps, and does the original stationarity gate remain active?
7. What are the test sequence counts, actual motion prevalences and numbers of contact transitions on each dataset? Are the confidence intervals based on independent sequences or repeated recordings of the same participants?
8. Does the reported per-frame computation include all window replay, FK, feature extraction and device synchronization, and what is the startup computation time?

## 7. Requested additional experiments and analyses

### Must-have

1. **Controlled conference reproduction:** short versus full sequences, matched noise and initialization, original versus adapted state handling, and frozen versus co-fine-tuned human estimation.
2. **Sensor validation:** fully real seven-IMU quantitative evaluation for the practical claim, accompanied by calibration, heading, time-alignment, mounting and initialization sensitivity tests.
3. **Interaction-label audit:** complete label/scoring definitions, prevalence and confusion statistics, annotation validation and threshold sensitivity, resolving the IMHD² discrepancy.
4. **Mechanism ablations:** isolate feedback, rest, bimanual estimation, smoothing, pose conditioning, coupling and transition losses; include equivalent-lookahead controls and a matched human-only refiner.
5. **Better fusion and stability comparisons:** a conventional contact/rest-aided filter, aggregate horizon-dependent drift and tail errors, and controlled state perturbations with ground-truth recovery measurements.
6. **Reproducibility and claim verification:** complete recurrence and training specifications, paired uncertainty estimates, streaming boundary behavior and an equivariance test.

### Nice-to-have

- Longer, multi-minute repeated manipulation trials with changing grasp geometry, stationary holds and genuinely unheld motion.
- Leave-one-dataset-out transfer, as distinct from Table 7's joint training on all target domains.
- Probability calibration and uncertainty-conditioned fusion comparisons, including an explicit joint hand-state model.
- Relative contributions of object orientation, object acceleration and body-only motion priors, especially on predictable object categories.
- Latency–accuracy curves and deployment measurements on less powerful hardware.

## 8. Scores and recommendation

| Criterion | Score | Assessment |
|---|---:|---|
| Novelty | 3/5 | Substantial extension in combination, but several mechanisms are inherited or standard estimation ideas. |
| Technical soundness | 2/5 | Plausible architecture, with an incomplete core recurrence and overstated physical and mathematical properties. |
| Experimental evidence | 3/5 | Broad and promising comparative evidence, weakened by baseline ambiguity, bundled ablations and synthetic body sensing throughout. |
| Clarity | 2/5 | Readable high-level narrative; insufficient operational precision for replication or verification. |
| Significance | 4/5 | A reliable sparse-inertial HOI tracker would be valuable, and the reported improvements warrant further investigation. |

**Recommendation: Reject and Resubmit.**

The results make a serious case that the revised system improves on the authors' earlier approach under the proposed benchmark. I would not recommend rejection for lack of novelty alone. However, the combination of an incompletely defined estimator, insufficiently documented adaptation of the principal baseline, unresolved contact evaluation, and absence of end-to-end real-sensor evidence requires more than editorial clarification or a small additional ablation. A resubmission should establish exactly what estimator produced the results and under which sensing conditions the improvements survive.

**Confidence: 4/5.** I am confident in the mathematical, sensing and protocol assessments; the unavailable implementation, underlying predictions and calibration records limit my ability to distinguish reporting omissions from actual implementation defects.

## 9. Access statement

I opened only the following material within the supplied packet:

- `README.md`.
- `paper/tex/Introduction.tex`, `paper/tex/method.tex`, and `paper/tex/experiments.tex`, in full.
- All 16 manuscript page images, `paper/pages/page-01.png` through `page-16.png`.
- All ten standalone images in `paper/figures/`: `pipeline`, `transition_supervision`, `qualitative_overlay`, `pose_encoding_map`, `vc_response_curves`, `contact_sensitivity_obj`, `drift_long_horizon`, `topdown_object_trajectories`, `interaction_modes`, and `perturbation_recovery` (PNG). All were viewable.
- `prior_cvpr/IMUHOI-CVPR2026.txt` in full and `prior_cvpr/pages/page-01.png` through `page-08.png` for the conference method, equations, results and figures.

I used in-memory arithmetic on the supplied experiment LaTeX to check the tables. I did not open the compiled PDFs separately, access project code or other documents, create or modify files, or delegate the review.

**Web queries:** None.

**Other context and independence:** Apart from the editor's instructions, I received generic runtime, workspace and account metadata, but no substantive external project instructions, project memory or notes, repository history, experiment information, previous-review summaries or other project-specific evidence. I did not know the outcome of any earlier review of this manuscript.
