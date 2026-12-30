<!-- Mock review, round 1. Reviewer 2: experimental methodology / evaluation protocol. Model: GPT gpt-6.3-astra, effort max.
     Paper-only (packet/), independent of the other reviewers. Saved verbatim from the agent's final answer, 2026-12-16. -->

# Reviewer 2 — IMU-HOI++

**Target venue:** IEEE Transactions on Pattern Analysis and Machine Intelligence  
**Recommendation:** Reject and Resubmit  
**Confidence:** 4/5

## 1. Summary

**Problem.** The manuscript addresses online reconstruction of full-body human motion, global object translation, and active hand–object contact from six body-mounted IMUs and one object-mounted IMU, given an initial human–object state. The central challenge is maintaining coherent object localization over extended interactions despite inertial drift, imperfect human motion reconstruction, and changes in grasp configuration.

**Method.** IMU-HOI++ reorganizes the authors’ CVPR 2026 system into a pose-first cascade. A frozen human motion estimator supplies kinematic features to a motion-conditioned contact estimator with auxiliary transition supervision. A recurrent object tracker maintains an internal trajectory using hand-based forward kinematics, bimanual prediction, inertial propagation, and stationary anchoring. A subsequent refinement module predicts human posture, height, and horizontal velocity corrections and adjusts the published object trajectory to the refined hands.

**Claimed contributions.** The paper claims improved interaction-state continuity, long-horizon object tracking, and reciprocal human motion refinement, with an expanded five-dataset evaluation. It reports five-dataset mean object and hand–object errors of 19.28 and 13.00 cm, respectively, corresponding to approximately 67.5% and 69.5% reductions over IMU-HOI. The reported improvements are potentially significant. My principal concern is whether the experimental protocol establishes their magnitude and attributes them to the proposed mechanisms.

## 2. Extension over the conference version

There is sufficient new technical material **in principle** for a TPAMI extension. The learned pose-conditioned interaction representation, explicit motion/contact factorization, feedback into grasp prediction and gating, bimanual candidate, stationary candidate, and detached human refinement constitute a substantive redesign rather than simply a larger evaluation. The continuous-sequence protocol, generalization experiments, and perturbation analysis also add value.

However, the manuscript should distinguish more carefully between inherited contributions and genuinely new mechanisms.

- CVPR Sections 3.3–3.4 already describe the regional pose backbone, two-branch root estimator, object-frame direction/length prediction, contact-prior-modulated learned fusion, and hand–object consistency supervision. CVPR Table 4 already demonstrates the plug-in concept. These are foundations of the extension, not new contributions.
- The description of IMU-HOI as “open-loop” requires qualification. CVPR Eq. (7) explicitly propagates the **previous fused object position**, and Eq. (9) feeds the resulting candidate into the next fused estimate. The new contribution is feedback of the estimated trajectory into the *predictors and gate*, together with additional state constraints—not the introduction of recursive position propagation itself.
- CVPR Section 3.2 already describes a differentiable object-stationarity gate suppressing velocity and contact logits. An explicit stationary position candidate is new; awareness of stationarity is not.
- The conference paper evaluates cropped sequences quantitatively but also presents untrimmed BEHAVE examples and an approximately 120-second tracking example in Figs. 4–5. The journal paper should reconcile its diagnosis with those earlier claims of long-horizon stability.

The principal numerical comparison also needs reconciliation. The appropriate published reference is **CVPR Table 2**, which evaluates estimated root translation, rather than Table 1, which supplies ground-truth translation.

| Dataset | CVPR Table 2: Obj / HOI / Root | Journal Table 1, IMU-HOI: Obj / HOI / Root |
|---|---:|---:|
| OMOMO | 11.31 / 17.44 / 11.07 | 17.17 / 14.64 / 7.17 |
| IMHD² | 43.97 / 43.39 / 18.37 | 83.42 / 37.94 / 65.84 |
| BEHAVE | 20.90 / 25.74 / 11.14 | 95.30 / 79.60 / 26.67 |

These are not directly comparable protocols, and the journal manuscript does not claim to reproduce the published numbers. Nevertheless, the discrepancy is central to the extension. In particular, OMOMO remains a short-clip dataset, yet the reimplemented predecessor's Obj increases by 5.86 cm while its Root improves by 3.90 cm. Duration alone cannot account for that discrepancy.

The extension is sufficiently distinct, but its comparison with its predecessor is not yet sufficiently controlled.

## 3. Strengths

1. **The problem formulation is useful.** Separating global object localization from relative hand–object alignment is particularly appropriate for inertial tracking, where shared translation error can dominate otherwise plausible reconstructions.

2. **The full-sequence evaluation is an important improvement.** The conference protocol of cropping long sequences into 5–10-second examples does not adequately test accumulated drift. The proposed evaluation addresses a genuine weakness.

3. **The frozen-backbone comparison and cross-module swaps are informative.** Tables 1 and 4 provide substantially more diagnostic information than an end-to-end comparison alone.

4. **The experimental scope is unusually broad.** The authors consider multiple host estimators, interaction segmentation, perturbation recovery, unseen subjects and objects, and joint training. Table 6 is particularly welcome given the limitations of random sequence splits.

5. **The principal numerical results are largely internally consistent.** I found no substantial arithmetic contradiction in the reported macro averages or duplicated results. The more serious issues concern experimental construction and interpretation.

## 4. Major weaknesses

### W1. Model selection and independence of the test sets are not established

**Location:** Sections 3.6.1, 4.1.1, 4.1.4, and 4.5; all quantitative tables.

The manuscript describes an 80/20 sequence-level train/test split, but no validation partition, checkpoint-selection criterion, stopping rule, or procedure for selecting architectural variants and hyperparameters. It does not report whether selection uses teacher-initialized training windows, uninterrupted online rollouts, contact metrics, trajectory metrics, or some combination.

This is particularly consequential here. The proposed system trains multiple modules sequentially, then jointly fine-tunes a subset of them. The quantity minimized on two-second windows initialized from ground truth need not rank checkpoints in the same order as accumulated trajectory error over one-minute rollouts. The choice of checkpoint could therefore materially affect both the proposed method and the apparent collapse of the predecessor.

The manuscript also does not provide the main split identities, numbers of training/test sequences, exclusions, or information sufficient to reproduce the partitions. Sharing noise realizations and nominal split percentages is good practice, but does not establish independent evaluation.

**Why this matters:** The central evidence consists of selected models evaluated across numerous related experiments. Without an independent selection protocol, I cannot determine whether the tables estimate generalization or performance after adaptation to these test sets. I am not asserting that test-set selection occurred; the manuscript does not establish that it did not.

**Required resolution:** Specify the complete selection history and release exact split manifests. Use validation sequences disjoint from the test sequences, with a predefined, deployment-aligned checkpoint criterion and comparable selection opportunities for all methods. If the current test sets informed model or hyperparameter selection, provide a fresh locked evaluation or independently specified outer splits. Report how the unified checkpoint was selected across domains as well.

### W2. The headline improvement depends on a predecessor whose fidelity and competitive strength are insufficiently demonstrated

**Location:** Sections 1, 4.1.3–4.1.4, 4.2.1; Tables 1–2; CVPR Sections 3.2–3.5 and 4.1–4.2.

The authors retrain IMU-HOI under a common \(W=60\) schedule and noise model. This is a legitimate controlled comparison, but it is not necessarily the strongest faithful implementation of the conference method.

The conference paper specifies focal contact training, Huber velocity regression, short-horizon displacement consistency, stationarity suppression, prior calibration, FK and gate smoothing, velocity/acceleration consistency, and a particular freezing and joint-training sequence. The journal description does not establish which of these are preserved or how their weights were chosen. Nor does it establish that the predecessor was given an appropriate training-window length, training duration, or tuning budget for the new evaluation regime.

The numerical consequences are substantial. From Table 1, IMU-HOI's five-dataset mean Obj is 59.406 cm. Simply freezing its human backbone reduces this to 47.412 cm, before introducing the proposed interaction and object modules. On IMHD² alone, freezing changes Root from 65.84 to 22.42 cm and Obj from 83.42 to 46.44 cm. This is a major training-protocol effect.

The four starred baselines are also author-constructed HOI adaptations, not published HOI systems. Their velocity heads, losses, parameter counts, training budgets, initialization, and temporal dependencies are insufficiently specified. Pure velocity integration is structurally vulnerable to drift. Demonstrating that it loses to a hand-anchored method is useful, but is a relatively weak test of the particular solution proposed here. DIP* additionally receives privileged root information.

**Required resolution:** Provide a protocol bridge on the three original datasets:

1. Reproduce the conference method under its original evaluation and training conditions.
2. Introduce the new preprocessing/noise, evaluation duration, and training changes separately.
3. Evaluate a validation-tuned conference implementation under the new full-sequence protocol, alongside the common-schedule and frozen-backbone variants.

Report both original and matched-budget comparisons. Include the conference fusion mechanism on at least one strong external host under the same plug-in protocol as Table 2. Specify the starred heads sufficiently to reproduce them.

### W3. The contact labels and evaluation metrics are underdefined, and there are two material consistency questions

**Location:** Sections 3.1–3.5, 4.1.1–4.1.2, Eq. (15), Tables 2–3, and Fig. 4.

The paper defines active contact as contact during object motion and generates the labels offline from motion and palm-to-surface proximity. It does not provide motion thresholds, rotational versus translational criteria, smoothing, hysteresis, proximity thresholds, hand-anchor definitions, or treatment of short intervals and sequence boundaries. These choices determine the task's event structure and therefore the apparent benefits of the proposed factorization and transition losses.

This is not merely annotation housekeeping. A hand maintaining a stationary grasp is explicitly negative under the proposed definition. Nearby hands can be positive under a proximity-based rule without actually driving the object. Consequently, the labels measure an operational definition of motion-associated proximity, not necessarily grasp or agency as those terms are used throughout the paper. Equation (2) is a valid decomposition under the specified label constraint; its usefulness for physical contact inference requires evidence about that constraint.

Two specific discrepancies need resolution:

- **Which hand is used for HOI?** Section 3.2 defines \(\hat{\mathbf h}_s\) from the baseline pose, while Section 3.5 introduces \(\hat{\mathbf h}^{\rm ref}_s\) for the published pose. Equation (15) uses the former symbol together with the published object. If implemented literally, the metric does not assess the relative geometry of the two published outputs. If it actually uses refined hands, the equation is wrong. This distinction directly affects the refinement evaluation.
- **IMHD² motion statistics:** Section 4.3.1 describes \(m_t\approx1\), but Table 3 reports M-F1 of 70.2% and exact three-channel accuracy of 82.2%, or 84.2% without factorization. Under ordinary positive-class F1 and equal sequence averaging, \(F_{1,m}\ge TP_m/n\), while joint accuracy cannot exceed \((TP_m+TN_m)/n\). Thus the latter row requires at least approximately 14% mean negative-motion occupancy. Under pooled-frame computation, the discrepancy would be larger. Alternative F1 conventions could explain this, but the current account is insufficient.

**Required resolution:** Publish deterministic label-generation and metric algorithms, including thresholds, event matching, empty-label conventions, and aggregation. Supply per-dataset prevalence, transition counts, and confusion statistics. Audit Eq. (15) against the actual evaluated outputs. Validate the automatically generated labels on a manually inspected subset and provide sensitivity to reasonable annotation thresholds.

### W4. The ablations do not adequately explain the source of the headline gain

**Location:** Sections 4.3.1 and 4.4.1; Tables 3–5.

The strongest evidence in the paper is Table 4, but its implications are more limited than the prose suggests.

Using the frozen-backbone rows, the three-long-dataset macro means are:

| Interaction | Object pipeline | Obj | HOI |
|---|---|---:|---:|
| Old | Old | 66.61 | 56.81 |
| New | Old | 44.00 | 40.62 |
| Old | New | 28.61 | 17.28 |
| New | New | 25.77 | 16.50 |

The new object pipeline with the old interaction module already recovers **93.0% of the total Obj reduction and 98.1% of the HOI reduction** relative to the frozen predecessor. The incremental interaction benefit is 2.84/0.78 cm with the new object pipeline, versus 22.61/16.19 cm with the old one. The two modules are beneficial in combination, but their effects are strongly subadditive on this scale. The statement that the results confirm that the mechanisms “reinforce each other” is not established by this factorial comparison.

More importantly, averaging the three long benchmarks of Table 5 gives **28.75/19.56 cm even without object-state modeling**, compared with 44.00/40.62 cm for the new interaction module with the conference object tracker. Most of that latter improvement therefore apparently occurs before the specific persistent-state package is added. The reader cannot identify its source.

The ablation definitions compound this problem:

- “w/o object-state mod.” removes an entire subsection involving feedback, relative-rotation features, bimanual closure, and temporal processing.
- “w/o adaptive fusion” changes both expert sharing and gating.
- “w/o pose & coupling” removes two distinct information sources and apparently their associated representation machinery.
- The transition endpoint and anticipation losses receive no direct ablation.
- The contribution of Stage IV, window-start velocity initialization, reach history, and the explicit stationary candidate is not isolated.
- It is unclear whether refinement accompanies each “Our object” hybrid, whether velocity predictors are swapped with contact predictors, and which modules are retrained in Tables 4–5.

**Required resolution:** Provide a controlled progression from the frozen conference tracker to the current tracker, accounting for the large improvement that remains in the feedback-free variant. At minimum, separate trajectory feedback, stationary anchoring, bimanual processing, learned gating versus expert specialization, and relative-rotation features. Separately ablate pose conditioning, coupling features, and the two transition losses. Hold the remaining architecture, losses, refinement, and selection protocol fixed. A focused study on representative short and long benchmarks would be preferable to additional bundled variants across all five.

### W5. The claimed online protocol and practical sensing assumptions require a more rigorous audit

**Location:** Sections 3.1, 3.6.2, 4.1.1, 4.1.3, 4.5.3; Algorithm 1.

The manuscript prominently describes causal online evaluation with a 0.33-second lookahead. The steady-state description is clear. The boundary behavior is not.

Algorithm 1 acquires 70 frames before emitting frames 0–59. The first output therefore arrives approximately **2.30 seconds** after the first observation. Moreover, unless processing inside that buffer is masked separately for each emitted frame, early outputs may have access to substantially more than ten future observations. This initialization block represents approximately 35% and 30% of the median OMOMO and PAHOI sequences, respectively. The paper does not specify handling of the final ten frames, sequences shorter than the initial buffer, or initialization of backward differences when fewer than three past frames exist.

For the external hosts, the issue is also whether the downstream interaction encoder's lookahead adds to the host's own observation delay. Processing previously computed “online poses” is not automatically equivalent to processing raw sensor streams at a common latency.

The supplied initial state also includes pose, positions, velocities, and contact. The conference paper's Eq. (1) does not list initial velocities or contact. The journal paper says all methods are initialized identically, but does not establish the source or precision of these quantities, or how each method can use them.

Finally, the real-sensor evidence consists of a real **object** IMU on one dataset, with all body IMUs synthesized. This is meaningful partial transfer, but it does not validate a seven-device wearable system. Sensor placement, synchronization, heading alignment, calibration, and the transformation between the IMU point and the dataset's object coordinate origin are important, particularly for rotating objects.

**Required resolution:** Document the maximum raw observation index used for every emitted frame, including initialization, external hosts, and sequence termination. Verify this with a suffix-perturbation or truncated-stream test. Report accuracy separately for initialization and steady state, and quantify sensitivity to non-oracle initialization. Explain the real-object alignment and calibration procedure. Either add an end-to-end real-sensor evaluation or narrow the deployment claims accordingly.

### W6. The evidence for object-aware human refinement does not isolate the object information

**Location:** Section 3.5; contribution 3; Section 4.2.2 and Table 2.

The with/without-refinement comparison establishes that an additional supervised residual estimator can improve several outputs. It does not establish that object observations or the estimated object trajectory are responsible.

For the authors’ own backbone, recomputation from Table 2 gives the following mean improvements:

| Metric | Improvement from refinement |
|---|---:|
| Root | 1.158 cm |
| Obj | 1.088 cm |
| MPJPE | 0.034 cm |
| HOI | 0.014 cm |

The main effect appears to be global localization. The near-constant HOI is understandable: Eq. (12) explicitly moves the object with the refined hands. Under full single-hand weighting, this translation cancels exactly from the corresponding relative-offset metric if refined hands are used.

The maximum improvements quoted in the prose are correct, but the effect is not universal. On IMHD², TransPose* refinement worsens Obj, Root, and MPJPE by 0.21, 0.28, and 0.06 cm. GlobalPose* and TransPose* also achieve better PAHOI Obj without the proposed plug-in than with the complete plug-in.

The claimed \(\mathrm{SE}(2)\) equivariance additionally depends on the transformation properties of all conditioning features and gates. Rotating a local velocity vector back to the world frame does not by itself establish equivariance of the entire refinement mapping.

**Required resolution:** Compare against equally sized, identically supervised body-only residual heads; then add contact information and object geometry/dynamics separately. Report horizontal and vertical root errors separately, ablate the two residual heads and the gate, and verify equivariance numerically under global yaw and translation transformations. Present the refinement as primarily improving global localization unless stronger evidence supports the broader claim.

### W7. Statistical uncertainty is insufficient for the conclusions drawn

**Location:** Sections 4.1.2, 4.3–4.5; Tables 1–7.

The paper supplies 95% bootstrap bands for two figures but no uncertainty estimates for the principal method comparisons, ablations, generalization results, or joint-training results. Training seeds and the number of independent runs are unreported. The fixed noise realization per sequence improves pairing between methods but provides no estimate of sensitivity to the noise draw.

The tens-of-centimeters differences on the long benchmarks are large enough to warrant serious attention. Improvements of 0.1–0.5 cm, fractional F1 points, or 0.01° should not receive the same evidentiary treatment. For example, Table 7's mean MPJRE improves from 5.02° to 5.01°, while four of five dataset-specific values worsen. Its mean MPJPE improvement is also driven by IMHD², with deterioration on the other four datasets.

**Required resolution:** Report independent training replicates for the principal comparison and decisive ablations, paired sequence-level confidence intervals for differences, and results under several independently sampled test-noise realizations. Account for repeated observations of subjects and objects where possible. Report per-sequence error distributions or robust quantiles in addition to means. Distinguish intervals conditional on a trained model from variation across training runs.

### W8. Several essential mechanisms cannot be reconstructed from the manuscript

**Location:** Sections 3.3–3.6 and 4.1.4.

The paper is detailed at the conceptual level but incomplete at the operational level. Most importantly, Section 3.4.3 says the pair weight is distributed into two hand weights and produces “closure-regularized hand candidates,” which are then temporally filtered into \(\mathbf{x}_s(t)\). Neither the candidate transformation nor the filter is defined. Equations (10) and (12) depend on these quantities; the bimanual candidate otherwise disappears from the published recurrence.

Other missing specifications include the reach quantiles and update policy, confidence thresholds, feature normalization and temporal scales, transition-target widths, focal-loss parameters, boundary regularization, loss coefficients, refinement displacement horizons, initial-state perturbations, scheduled-sampling endpoints, learning-rate milestones, and training durations. A range of 64–192 hidden units is not an architecture specification.

The non-learned references in Table 5 also need executable definitions, especially how an offset is latched at grasp onset, how contradictory hands are handled, and what happens at regrasp.

**Required resolution:** Provide equations or pseudocode for the complete tracker, a per-module architecture and training specification, and precise definitions for the reference algorithms. These details are necessary to reproduce the principal technical contribution, not optional implementation trivia.

## 5. Minor issues and numerical audit

### Numerical checks

I recomputed the reported averages and differences using the displayed table entries.

- **Table 1:** The mean Obj/HOI values are 59.406/42.572 for IMU-HOI, 47.412/41.440 for frozen IMU-HOI, and 19.276/12.996 for IMU-HOI++. The relative reductions are 67.55%/69.47% and 59.34%/68.64%. The reported percentages agree within rounding. These are ratios of macro-mean errors, not means of dataset-specific percentage reductions; the latter are 61.0%/63.5% against IMU-HOI. Approximately 91% of the absolute aggregate Obj improvement comes from the three long-sequence datasets. State the averaging convention explicitly.
- **Table 2:** The claimed maximum improvements of 6.65 cm Root, 6.39 cm Obj, and 1.54 cm MPJPE are correct. The “13%–30% below the strongest external baseline” statement is ambiguous: using only TIP*, TransPose*, and GlobalPose* gives approximately 15.4%–29.6%; including frozen IMU-HOI gives 2.5%–21.3%.
- **Table 3:** All reported macro means and the +15.8/+14.4 Seg/Evt improvements agree. The assertion that removing pose and coupling produces the steepest continuity drop “across all benchmarks” is false. On PAHOI, removal improves Seg/Evt from 84.5/80.9 to 86.6/82.7; removing factorization also improves them to 87.3/84.2. On BEHAVE, removing factorization causes the larger decline.
- **Tables 4–5:** The swap percentages, 38.1% rule-based Obj reduction, and approximately \(2.6\times\) jitter ratio check out. Table 5's feedback-free mean jitter is 11.304 from displayed cells rather than 11.31, compatible with hidden precision. The regime-specific numbers in Section 4.4.1—13.8–23.2 cm, approximately 4 cm, and 8.5/24.6 cm—have no corresponding table or figure from which they can be verified.
- **Table 6:** The 1,543 clips sum correctly, and weighted aggregation agrees within 0.01 cm. The stated unseen-stratum and BEHAVE percentage gains check out. Calling the difference a “mesh-free scale gap” is unsupported: object size is not isolated from category, motion, subject, or grasp.
- **Table 7:** The means agree within rounding. The stated IMHD²/HODome Obj and Root gains are correct. “Improves every macro-averaged metric” is numerically accurate but stronger than the evidence of consistent improvement.
- Shared Obj/HOI/Root entries across Tables 1–5 and 7 agree wherever the same result is identifiable. The reported IMHD² transfer differences imply synthetic Obj/HOI of 30.59/14.95 and 77.26/31.29 cm for the proposed method and predecessor, respectively. The underlying synthetic results are not displayed.
- Parameter and GFLOP subtotals add correctly; 13.3 ms corresponds to 75.2 fps. Steady-state observation-plus-compute delay is approximately 347 ms.

### Figures and presentation

- **Fig. 1:** Uses \(\hat p_O^{\rm cl}\) where the text and caption use \(\hat p_O^{\rm int}\). The refinement contribution is depicted mainly as an output illustration rather than an explanation of the two residual mechanisms.
- **Page 5, Eq. (3):** The equation visibly extends into the adjacent column and overlaps the text. This requires correction.
- **Fig. 2:** Clarify whether the smooth prediction curves are schematic or measured. The anticipation objective uses a 15-frame horizon but the encoding has ten frames of future context; the figure is not evidence of anticipation independent of lookahead.
- **Figs. 3, 4(b), 7–9:** All are favorable selected examples without selection criteria. Fig. 8's common row scale is useful. Fig. 3's changing zoom makes metric comparisons difficult, and Fig. 9 contains predecessor failures rather than failures of IMU-HOI++. Include representative and adverse examples of the proposed method.
- **Fig. 4:** The balanced-accuracy gains of 0.13–0.21 check out. Specify whether 15-NN operates in original feature space or the t-SNE embedding and how cross-subject neighbors are selected. The illustrated timeline still contains a conspicuous false right-hand interval near 12 seconds; “eliminates” is too strong.
- **Figs. 5–6:** The release-slope ratios are broadly consistent with the annotations, but onset slopes are not uniformly improved. The sensitivity discussion's 5.6–9.4 cm range does not describe all premature one-second releases: BEHAVE is approximately 3.1 cm. The largest flicker effects occur at approximately 18% corrupted frames. Relate these perturbation densities to actual prediction errors.
- **Fig. 7:** The 32.8 cm value is the final cumulative mean, not the error maintained from 20 seconds onward. Two selected sequences cannot establish population-level drift behavior.
- **Fig. 10:** This is an interesting diagnostic, but recovery toward an unperturbed prediction is not recovery toward ground truth. Define the parenthetical sample counts, sampling criteria, persistence of contact, and perturbation directions. Describe reported echo bounds as medians, not guarantees.
- Tables 2–4 and Figs. 5, 7, and 10 are difficult to read at the printed scale.
- The second finite-difference norm in Table 5 measures acceleration magnitude as well as jitter. A stationary prediction scores perfectly. Include acceleration error relative to GT or a measure of excess high-frequency motion. MPJRE would likewise benefit from an additional geodesic rotation metric.

## 6. Questions for the authors

1. Were any test-set results used to choose checkpoints, variants, annotation thresholds, or inference settings?
2. What specific changes account for the OMOMO discrepancy between CVPR Table 2 and journal Table 1?
3. How are the conditional probabilities required by Eq. (6) obtained for the direct-classification and conference-contact ablations? The conference paper does not explicitly define the supervised motion probability assumed in Table 3.
4. Does Eq. (15) use baseline or refined hands in the actual evaluation?
5. Which parameters are unfrozen during Stage IV, specifically the velocity encoders and refinement heads?
6. Are the first 60 outputs restricted to their own ten-frame lookahead? How are the final ten frames evaluated?
7. What fraction of total tracking improvement remains when the object sensor is removed but the human pose, initial object state, and training capacity are retained?
8. What is the distribution of object-sensor mounting positions and orientations during synthesis and real-object evaluation?

## 7. Requested additional experiments and analyses

### Must-have

1. **Independent selection and uncertainty:** Document or redo the locked evaluation, with paired confidence intervals and independent replicates of the decisive comparisons.
2. **Conference protocol bridge:** Reproduce the predecessor and separate the effects of training recipe, preprocessing, noise, sequence duration, and architecture.
3. **Annotation and metric audit:** Verify contact definitions and prevalence, published-hand HOI evaluation, and the IMHD² motion statistics.
4. **Mechanism-level ablation:** Account for the large feedback-free improvement and isolate the principal persistent-state, gating, interaction-supervision, and refinement components.
5. **Online evaluation audit:** Verify actual sample dependencies, report initialization versus steady-state accuracy, and test sensitivity to initial-state errors.
6. **Dataset-wide drift analysis:** Plot Obj, HOI, and Root versus elapsed time with uncertainty and the number of contributing sequences. Include the frozen predecessor and matched hybrids. This is substantially more important than additional selected visualizations.

### Nice-to-have

- A synchronized real seven-IMU experiment with an independent reference and a documented calibration procedure.
- Robustness to sensor misalignment, correlated orientation/acceleration errors, timing offsets, and unseen object-sensor placements.
- A latency–accuracy sweep including zero lookahead.
- Leave-one-dataset-out evaluation, distinguished from joint training on all five target domains.
- A human-only object prediction control. Recent work such as IMU4D also considers object inference from wearable body signals. ECHO and Interaction Replica have different sensing assumptions but are relevant to positioning the contribution. These are not necessarily directly comparable numerical baselines.

## 8. Scores and recommendation

| Criterion | Score | Assessment |
|---|---:|---|
| Novelty | 3/5 | Substantive extension, with several individually familiar mechanisms and significant inherited architecture. |
| Technical soundness | 3/5 | Plausible formulation, but the tracker recurrence is incompletely specified and some physical interpretations exceed the demonstrated properties. |
| Experimental evidence | 2/5 | Broad evaluation with potentially large gains, undermined by unresolved selection, baseline fidelity, attribution, and metric questions. |
| Clarity | 3/5 | Good conceptual organization; operational details and several figure and claim inconsistencies require correction. |
| Significance | 4/5 | A reliable solution to long-horizon camera-free HOI tracking would be valuable. |

**Recommendation: Reject and Resubmit.**

The manuscript presents a potentially publishable extension and credible evidence that the new object pipeline is substantially better than the particular predecessor implementation evaluated. My recommendation is driven primarily by W1–W4. Resolving those issues may require repeating enough of the experimental campaign that the central result and its interpretation could change. This is beyond a conventional revision focused on additional clarification or a few supplementary controls.

**Confidence: 4/5.** I am confident in the numerical audit and the identified experimental-design issues; the principal limitation is that the available papers do not establish the actual implementation and selection procedures, so several concerns could be resolved by evidence that is currently unreported.

## 9. Access statement

I inspected the following files in the supplied packet:

- `README.md`
- `paper/tex/Introduction.tex`, `paper/tex/method.tex`, and `paper/tex/experiments.tex`, in full.
- All 16 manuscript page images, `paper/pages/page-01.png` through `page-16.png`.
- All ten standalone figure images in `paper/figures/`: `pipeline.png`, `transition_supervision.png`, `qualitative_overlay.png`, `pose_encoding_map.png`, `vc_response_curves.png`, `contact_sensitivity_obj.png`, `drift_long_horizon.png`, `topdown_object_trajectories.png`, `interaction_modes.png`, and `perturbation_recovery.png`.
- `prior_cvpr/IMUHOI-CVPR2026.txt`, in full, and all ten conference page images in `prior_cvpr/pages/`.

All supplied figures were viewable. I used the rendered page images rather than opening the two PDF binaries. I performed arithmetic checks in memory on the manuscript's table entries. No files were created or modified, and no repository material outside the packet was inspected.

**Literature-search queries issued:**

1. `wearable inertial sensors tracking manipulated objects and human motion without vision research papers IMUs`
2. `PA-HOI physics aware interactions dataset source motions simulation retargeted datasets paper`
3. `human object interaction tracking using inertial sensor object trajectory 3D interaction capture wearable IMUs ECHO Interaction Replica input assumptions recent papers`
4. `IMHD dataset object inertial tracking calibration placement object-mounted IMU human object interactions paper`
5. `site:arxiv.org Hsu IMU4D wearable 4D motion objects input outputs movement static object trajectories datasets`
6. `site:arxiv.org ECHO ego centric modeling human-object interactions input head wrists body tracking object points geometry`
7. `site:arxiv.org PA-HOI K type rigid object inertial acceleration dataset release file motion data`
8. `site:arxiv.org IMHD2 calibration visual inertial IMU target transformation object I’m HOI initial alignment sensor coordinates`
9. `inertial human object motion capture object tracker joint translation full body sparse IMU only object wearable tracking research methods -Lin`
10. `"object-mounted IMU" "human-object" tracking interaction inertial capture ECHO motion body suit methods`
11. `inertial human object interaction capture vision free wearable tracking object 6D pose sparse sensors IMUs novel works motion 2026 arxiv`
12. `IMU motion tracking rigid body manipulable object localization hand wrist body pose inertial sensors human object tracking single IMU constraints papers`

**Sources:**

- [IMU4D: 4D Human-Object Understanding from Wearable IMUs](https://arxiv.org/abs/2604.21926)
- [ECHO: Ego-Centric Modeling of Human-Object Interactions](https://arxiv.org/abs/2508.21556)
- [Interaction Replica: Tracking Human–Object Interaction and Scene Changes From Human Motion](https://virtualhumans.mpi-inf.mpg.de/ireplica/)
- [I'M HOI: Inertia-aware Monocular Capture of 3D Human-Object Interactions](https://arxiv.org/html/2312.08869)
- [PA-HOI: A Physics-Aware Human and Object Interaction Dataset](https://arxiv.org/abs/2508.06205)
