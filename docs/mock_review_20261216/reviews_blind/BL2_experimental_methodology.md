<!-- Blind control, round 1. Reviewer BL2: same profile and prompt as R2 (experimental methodology). Model: GPT gpt-6.3-astra, effort max, run headless from an isolated directory holding only a copy of the packet (no project instructions, no memory index, no git information in context). Saved verbatim from the run's final result, 2026-12-17. -->

# Reviewer 2 — IMU-HOI++ (IEEE TPAMI)

## 1. Summary

**Problem.** The paper addresses simultaneous recovery of full-body human motion, global rigid-object translation, and hand–object interaction states from six body-worn IMUs and one object-mounted IMU, without cameras or an object mesh at inference. The principal challenge is maintaining accurate object localization over extended manipulation sequences despite inertial drift, intermittent contact, and errors in the reconstructed human motion.

**Method.** IMU-HOI++ first reconstructs human motion with a frozen sparse-inertial pose estimator. A pose-conditioned interaction module predicts object motion and motion-conditioned hand contacts, with auxiliary transition supervision. A recurrent object tracker combines hand-based kinematic hypotheses, a bimanual hypothesis, inertial propagation, and a stationary hypothesis using learned, contact-informed weights and previous-state feedback. A final residual module refines human motion and adjusts the published object trajectory without changing the internal tracking state.

**Claimed contributions.** Relative to the authors’ CVPR 2026 paper, the manuscript claims improved contact continuity, persistent object tracking across manipulation regimes, reciprocal object-aware human refinement, and substantially more extensive evaluation. It reports approximately 68% lower object translation error and 69% lower hand–object error than the conference method under a new five-dataset evaluation protocol.

## 2. Extension over the conference version

There is **potentially sufficient new technical material for a TPAMI extension**. The change in dependency structure, transition-supervised pose encoding, explicit stationary and bimanual hypotheses, feedback to the learned estimators, and separate human refinement/readout are together more than a minor architectural modification. Full-sequence quantitative evaluation, two additional datasets, and the generalization experiments are meaningful additions.

However, the description of the distinction from IMU-HOI needs correction in several places.

- **The conference tracker was not entirely open-loop.** CVPR Eq. (7) explicitly constructs its inertial candidate from the *previous fused position*, and Eqs. (8)–(9) fuse that candidate with the two hand estimates. The distinction in journal §3.1—that the previous trajectory did not condition the learned offset and gating predictors—is defensible. The recurring descriptions of the entire conference tracker as “open-loop,” “feedback-free,” or lacking persistent state in §§1, 4.2 and 4.4 are materially less precise. The new contribution is principally feedback **into the predictors**, additional state and constraints, and a differentiated internal/output recursion, not the first use of recursive position propagation.
- **Stationarity was already modeled.** CVPR §3.2 describes a differentiable object-stationarity gate suppressing velocity and contact logits. This is not equivalent to the new explicit static-hold candidate, but the distinction should be made. Similarly, CVPR §3.4 already describes recurrent per-hand offset prediction using direction and length, prior-biased gating, and FK smoothing. The paper should specify exactly what was shared or independent previously.
- **Modularity and long-sequence illustrations are not new.** CVPR Table 4 already evaluated plug-in fusion; its Figs. 4–5 included untrimmed sequences and a roughly 120-second example. The substantive evaluation advance here is systematic *quantitative* full-sequence evaluation with additional hosts, metrics and interventions.
- **Co-fine-tuning is characterized correctly.** CVPR §3.5 and Eq. (13) explicitly unfreeze the human module while keeping the contact/velocity module frozen. The additional frozen-human comparison is therefore useful, although it is a modified conference system.

I checked the original results against the journal comparison. The appropriate conference reference for the main system is **CVPR Table 2**, with estimated root, not Table 1, with ground-truth root:

| Dataset | CVPR Table 2: Obj / HOI / Root (cm) | Journal Table 1: IMU-HOI | Journal Table 1: IMU-HOI (frozen HP) |
|---|---:|---:|---:|
| OMOMO | 11.31 / 17.44 / 11.07 | 17.17 / 14.64 / 7.17 | 17.53 / 14.61 / 6.56 |
| IMHD² | 43.97 / 43.39 / 18.37 | 83.42 / 37.94 / 65.84 | 46.44 / 38.55 / 22.42 |
| BEHAVE | 20.90 / 25.74 / 11.14 | 95.30 / 79.60 / 26.67 | 86.75 / 75.21 / 16.71 |

These are **not transcription errors**: the journal describes a new training/evaluation setting, whereas CVPR §4.1 used 5–10-second crops on IMHD² and BEHAVE. Nevertheless, the differences are large, heterogeneous, and central to the extension's motivation. Even OMOMO changes substantially. The manuscript needs a controlled bridge between protocols and a more precise accounting of its conference implementation before I would accept the headline comparison as establishing the claimed advance (W1).

The completed paper should include a compact explicit conference-to-journal comparison of architecture, supervision, initialization, training, and evaluation, including acknowledgment of the inherited elements of Fig. 1.

## 3. Strengths

1. **The problem is important and technically well motivated.** Exploiting recurrent physical coupling to an independently reconstructed skeleton is a sensible response to the lack of absolute object-position measurements.
2. **The separation between global and relative accuracy is valuable.** Eq. (15) correctly cancels a common translation. Reporting Obj, HOI, and Root together exposes failures that would be hidden by any one of them.
3. **The matched frozen-backbone comparisons are particularly informative.** Tables 1–2 show that substantial object-tracking gains survive even without human refinement. This is considerably stronger evidence than comparisons against velocity integration alone.
4. **The contact evaluation goes beyond frame accuracy.** Segment and event metrics, the continuous timeline, and the deliberate contact corruption experiments address meaningful temporal failure modes.
5. **The evaluation contains useful negative results.** GlobalPose* wins PAHOI Obj; direct contact classification wins several individual comparisons; joint training does not improve every domain. The tables preserve these outcomes.
6. **The strict OMOMO hold-outs and state perturbation experiment are worthwhile additions.** Fig. 10 in particular tests a specific property of the proposed recursion rather than merely illustrating successful reconstruction.

## 4. Major weaknesses

The following are ordered by impact on my recommendation.

### W1. The primary comparison needs a validated conference reproduction and adequately specified, competitive baselines

**Location:** §§1, 4.1.3–4.2.2; Tables 1–4; CVPR §§3.2–3.5, 4.1–4.3.

The largest claimed gains are measured against substantially changed experimental conditions. The journal specifies common splits, noise realizations, initialization, and a common window engine for IMU-HOI, which is good. It does not establish how faithfully the conference architecture, calibration, losses, stationarity gate, smoothing, optimization, and online state initialization were reproduced. The conference contact prior has two explicitly predicted hand probabilities and a complement; journal Table 3 instead attributes an explicit \((p_L,p_R,p_m)\) predictor to it. The mapping is unclear.

Moreover, on IMHD² alone, freezing the old human module improves Root from 65.84 to 22.42 cm and Obj from 83.42 to 46.44 cm. That makes the optimization of the comparator unusually consequential. The text infers that object-loss gradients and correlated noise cause the collapse, but does not disentangle them from horizon, online initialization, learning rate, or checkpoint selection.

The four starred competitors are also **author-constructed HOI baselines**, not published HOI estimators. A “host-matched temporal object-velocity head” is insufficient specification of architecture, objective, access to estimated versus latent kinematics, integration, initialization, and tuning. Their performance primarily demonstrates the limitations of integrating estimated velocities over a minute. It does not by itself establish superiority to comparably trained, contact-aware alternatives. DIP* additionally receives ground-truth root throughout.

**Resolution:** Reproduce CVPR Table 2 under its original protocol, then progressively change evaluation horizon, noise, inference engine and training schedule on the shared datasets. Include the original and frozen versions, with a validation-selected co-fine-tuning strength and duration. Specify each baseline head, training budget, hyperparameter search, initialization, and effective latency. Retain the starred references, but make the strongest validated contact-aware comparator the primary reference. Include a simple competitive contact-aware tracker with learned offsets, stationary propagation and tuned temporal smoothing. Clearly separate oracle-root comparisons.

### W2. The central contact labels and metrics are insufficiently defined, with a consequential numerical inconsistency to explain

**Location:** §§3.3.1, 4.1.1–4.1.2, 4.3.1–4.3.2; Eq. (2); Table 3; Fig. 4.

The definition \(c_s=0\) whenever \(m=0\) makes Eq. (2) a valid factorization **of the chosen labels**. It does not make active hand agency observable, or make physical hand contact impossible at rest. The distinction matters because the labels are generated from object motion and palm proximity, not independently annotated grasp or force transmission. A static grasp, nearby non-driving hand, supported object and passive motion can have different semantics from what this labeling rule assigns.

The paper does not give motion thresholds, rotation/translation combination, palm definition, distance thresholds, temporal filtering, hysteresis, or treatment of gaps and simultaneous contacts. Nor does it give prediction thresholds, empty-positive F1 conventions, event matching details, or class/transition counts. These choices determine both the supervision and the evaluation of the principal new interaction module.

There is also a specific issue to reconcile. IMHD² is described as nearly always moving, \(m_t\approx1\), with minimal non-contact, yet Table 3 gives **M-F1 = 70.2% and exact J-Acc = 82.2%** for IMU-HOI++. Under the stated common sequence averaging, let \(q\) be the fraction of moving frames and normalize confusion counts by sequence length. Motion F1 is at least TP, while J-Acc is at most TP + TN. Thus

\[
\overline q \leq 1-\overline{\mathrm{J\!-\!Acc}}+
\overline{\mathrm{M\!-\!F1}}=0.880.
\]

For the direct-classification row the bound is 0.860. These are loose bounds, but inconsistent with a literal interpretation of virtually universal motion under that aggregation. Different eligibility sets or averaging conventions could explain this; the manuscript does not say.

**Resolution:** Publish executable-level label and metric definitions and per-dataset prevalence, transition, segment-duration and eligible-clip statistics. Reconcile the IMHD² results with confusion counts and averaging conventions. Validate the pseudo-labels on a manually inspected, stratified subset and assess sensitivity to plausible label thresholds. Report both active manipulation and stationary physical contact if making broader grasp claims.

### W3. The ablations do not isolate the mechanisms credited with the improvement

**Location:** §§3.3–3.6, 4.3.1, 4.4.1; Tables 2–5.

The cross-module swap is a good starting design, but its interpretation is too strong. Recomputing Table 4's long-sequence means:

| Change relative to frozen IMU-HOI | Obj reduction (cm) | HOI reduction (cm) |
|---|---:|---:|
| New interaction, old object | 22.61 | 16.20 |
| Old interaction, new object | 38.00 | 39.53 |
| Both new | 40.84 | 40.32 |

With the new object system already present, changing interaction saves only **2.84 cm Obj and 0.79 cm HOI**. With the old object system, it saves 22.61 and 16.20 cm. The combined system is best on average, but the effects exhibit substantial diminishing returns, not evidence of superadditive reinforcement. The old-contact/new-object configuration obtains approximately 93% and 98% of the full reductions relative to the frozen comparator. This should materially change the empirical attribution.

More importantly, the new-object package appears to include refinement: its full row matches Table 2's refined output, not its unrefined output. A frozen Stage I does not imply identical *published* human poses. The swapping procedure also does not explain how non-factorized probabilities are converted for Eq. (6), which requires conditional hand probabilities, or how the new interaction module interfaces with the old gate.

Table 5 removes whole sets of mechanisms simultaneously. Removing §3.4.3 changes feedback, bimanual closure, filtering and possibly other state behavior; removing adaptive fusion changes both expert sharing and learned weighting. The feedback-free learned variant still obtains 21.41/15.31 cm, versus 19.28/13.00 for the full method and 47.41/41.44 for frozen IMU-HOI. Most of the headline improvement therefore already exists in a variant said to lack object-state modeling. The paper does not explain which remaining design changes account for it.

Table 3 similarly removes pose and coupling together, and contains no isolation of either transition head. The statement that removing pose and coupling causes the steepest continuity drop “across all benchmarks” is false as written: on PAHOI that removal **increases** Seg/Evt from 84.5/80.9 to 86.6/82.7.

**Resolution:** Provide a controlled progression from the frozen conference tracker to the new tracker, with identical human outputs and explicit hybrid interfaces. Separately remove predictor feedback, static hold, bimanual closure, filtering, reach history, relative rotation features, expert separation and adaptive weighting. Isolate pose from coupling and endpoint from anticipation supervision. Include a matched-lookahead direct classifier and a simple smoothed contact baseline. Report the principal effects with uncertainty and interpret Table 4 as a factorial comparison, not proof of mutual reinforcement.

### W4. The fixed-delay evaluation does not establish equal information access or realistic initialization

**Location:** §§3.1, 3.6.2, 4.1.1, 4.1.3, 4.5.3; Algorithm 1.

The steady-state delay is disclosed, but “causal online from start to finish” is misleading without qualification. Algorithm 1 waits for 70 observations before emitting the first 60 frames. At 30 Hz the first output therefore waits approximately **2.3 seconds**, not 0.33 seconds. Those 60 frames constitute approximately 35% of a median OMOMO clip and 30% of a median PAHOI clip. The permitted future context per startup prediction is not specified. Nor is the handling of the final ten frames or sequences shorter than the initial buffer.

The new method uses bounded-lookahead pose and interaction encoders, while the reproduced IMU-HOI is described as having causal contact and fusion RNNs. A common window engine does not establish a common receptive field. Further, a black-box host producing its own delayed poses cannot necessarily provide poses through \(t+D\) when raw sensor frame \(t+D\) arrives. The paper must explain whether it recomputes truncated host outputs, incurs additional delay, or uses another protocol. The centered ±4-frame synthetic acceleration construction also supplies information from future underlying motion; this is a simulation issue, not necessarily a violation of the sensor-stream delay, but deserves disclosure and sensitivity analysis.

Finally, the journal's \(\mathcal S_0\) includes velocities and contact, beyond CVPR Eq. (1). Their source, noise and use by each method are not detailed. Exact initial hand/object geometry and contact can reveal a useful grasp offset. Fig. 10's internal position shocks do not test uncertain initial velocities, contact, body pose, heading or calibration.

**Resolution:** Specify sensor-time availability for every method, including nested host lookahead, startup, flushing and padding. Report startup and steady-state performance separately, and compare matched \(D=0\) and \(D=10\) systems. Evaluate a practical initialization procedure and controlled errors in \(\mathcal S_0\), alongside the ideal initialization. Use “fixed-lag online” consistently.

### W5. Model selection, statistical uncertainty, and split reproducibility are inadequate for the claimed conclusions

**Location:** §§4.1, 4.3–4.5; Tables 1–7.

The 80/20 sequence-level split and common sensor noise are stated. The actual split identifiers, dataset sizes, validation procedure, training seeds, noise seeds, number of runs, model-selection objective and checkpoint rules are not. “Without per-dataset tuning” does not say where the shared settings were selected. There is no evidence of test-set tuning, but the reader cannot exclude it or recreate the experiment.

The only stated confidence bands are for Figs. 5–6. The principal tables provide no uncertainty. This is particularly problematic for 0.01–0.2 cm improvements, modest contact differences, and the claims about reciprocal refinement and joint training. For example, Table 7's mean MPJRE improvement is approximately 0.012°, and the native refinement in Table 2 improves mean MPJPE by only 0.034 cm. These cannot be interpreted as reliable improvements from point estimates.

Table 6 is useful but holds out just two subjects per dataset and three OMOMO categories. Its 941 unseen-object clips are not 941 independent samples of unseen geometry. The claim of a “mesh-free scale gap” also attributes a difference between non-matched strata to scale without measuring or controlling scale.

**Resolution:** Provide split lists and counts, validation and selection rules, training/evaluation seeds and independent reruns for the central comparisons. Report paired confidence intervals for per-sequence differences, accounting where feasible for repeated subjects, objects and sessions; separately quantify training and noise variation. Give per-held-out-subject/category results and repeat hold-outs where possible. Distinguish strong, reproducible effects from small numerical wins.

### W6. The evidence for real inertial deployment is substantially weaker than the framing

**Location:** §§1, 3.1, 4.1.1, 4.2.1, 4.5; Fig. 9(e).

All body IMUs are synthetic, including in IMHD². Only the object sensor in one dataset is real. The manuscript states this clearly in §4.1.1, but the Introduction's practical motivation and claims about realistic noise and transferable coupling go beyond what this experiment validates. A tracker relying on human anchors is particularly sensitive to real body-sensor calibration, orientation drift, attachment motion and shape mismatch.

The sensor simulation specifies magnitudes but not distributions, correlation structure across axes/sensors, coordinate frame of corruption, gravity-removal procedure, or sensor locations relative to the body and object. On IMHD² the real sensor's extrinsic calibration, synchronization, heading alignment, and conversion between tracked object origin and IMU position are essential. A lever arm can change both target position and measured acceleration during rotation.

The synthetic-to-real differences quoted in §4.2.1 have no tabulated synthetic counterpart. They imply synthetic Obj/HOI of 30.59/14.95 cm for IMU-HOI++ and 77.26/31.29 for IMU-HOI, but these cannot be independently checked from the manuscript.

**Resolution:** Provide the full paired synthetic/real comparison and calibration protocol, including orientation and reference-point errors. Validate the noise assumptions empirically and test stronger calibration, heading, attachment and timing perturbations. For practical capture claims, supply at least a modest synchronized real seven-IMU evaluation with independent reference motion. Otherwise narrow the conclusions explicitly to synthetic-body tracking and real-object transfer.

### W7. Core implementation details are missing, including part of the actual state update

**Location:** §§3.2–3.6, 4.1.4; Eqs. (3), (6)–(14); Algorithm 1.

The mathematical exposition is organized, but several omissions prevent independent reconstruction. Most importantly, §3.4.3 introduces the closure-regularized, temporally filtered candidates \(\mathbf x_s(t)\) without defining their construction. They enter both the internal recursion and published output. Redistributing a bimanual scalar weight is not itself a specification of how the bimanual *position* is incorporated. The filtering rule, contact threshold, initialization and reset behavior could materially determine the stability results.

Other missing details include reach quantile computation and history limits, multiscale feature definitions, recurrent initialization, the treatment of absent contacts in Eq. (8), auxiliary loss parameters and boundary-consistency regularization, constituent loss weights, displacement horizons, and stage lengths. Stating two-layer LSTM/GRU widths of 64–192 and two initial learning rates does not specify an architecture or training recipe. The relationship between reinitializing recurrent modules at \(t_0\) and stepping the tracker only at \(t\) in Algorithm 1 is also ambiguous.

The asserted \(\mathrm{SE}(2)\) equivariance in §3.5 requires specifying the transformations of all conditioning features, particularly baseline rotations including any global root rotation, and upstream interaction weights. A heading-aligned horizontal correction alone does not prove equivariance of the full refinement.

**Resolution:** Supply explicit candidate/filter equations and state-update pseudocode, a module/feature dimension table, complete loss definitions, and training schedules. Describe all stored versus recomputed variables. Give a short equivariance derivation or a numerical transformation test, and narrow the claim if it holds only for the residual update conditional on invariant inputs.

### W8. The long-horizon and reciprocal-refinement conclusions need more direct evidence

**Location:** §§4.2.2, 4.4.1–4.4.4; Tables 2, 5; Figs. 6–10.

Full-sequence mean Obj is useful, but it does not establish how error evolves over time or after successive releases. Fig. 7 shows two BEHAVE examples and Fig. 8 one example per dataset. Fig. 9 shows failures of the predecessor that the new system resolves, not representative failures of the new system. The example-selection procedure is unspecified. The regime-specific numbers in §4.4.1—pre-grasp errors of 13.8–23.2 cm, bimanual increases of about 4 cm, and dynamic increases of 8.5/24.6 cm—are absent from Table 5 and cannot be verified.

Fig. 10 measures return toward an **unperturbed prediction**, not toward ground truth. This is a useful sensitivity test, but a stable wrong estimate also contracts. Contact-conditioned selection, perturbation counts and directions, injection into comparable states, and the fraction of trajectories with amplification should be specified.

Finally, Table 2 establishes the effect of adding the entire refinement module, not the value of *object information* to the human estimator. An extra temporal residual network trained on human supervision could also improve the host. For the native model, mean Root improves by 1.158 cm and Obj by 1.088 cm, but HOI improves by only 0.014 cm, consistent with the hand-aligned readout largely preserving relative geometry.

**Resolution:** Add population-level time-binned and final errors, upper-tail failures, errors by manipulation regime and number of regrasp events, with support counts. Compare against a capacity-matched human-only refiner, and separately test contact gating and the object-aligned readout. Show actual IMU-HOI++ failures and report perturbation recovery against GT as well as against the unperturbed rollout.

## 5. Minor issues and numerical audit

### Numerical checks

I recomputed the table means and principal textual comparisons from the displayed entries.

- **Table 1:** IMU-HOI, frozen IMU-HOI and IMU-HOI++ have five-dataset mean Obj/HOI of respectively 59.406/42.572, 47.412/41.440 and 19.276/12.996 cm. The reported reductions agree to rounding: 67.55%/69.47% and 59.34%/68.64%. The 67.5% versus 67.6% distinction depends on rounding order and is immaterial.
- **Table 1, §4.2.1:** The reductions versus the *best external* Root baseline are 28.0%, 29.6%, 21.8%, 15.4% and 18.5%, respectively. The stated range should be approximately **15%–30%**, not 13%–30%, unless “external” includes the conference method on PAHOI.
- **Table 2:** The maximum improvements of 6.65 cm Root, 6.39 cm Obj and 1.54 cm MPJPE check out. “Consistently improves” needs qualification: on IMHD² TransPose* refinement worsens Obj 37.76→37.97, Root 29.94→30.22 and MPJPE 4.47→4.53. On PAHOI, both TransPose* and GlobalPose* have lower Obj before attaching the full plug-in.
- **Table 3:** All eight macro means in each row reproduce at the displayed precision. The +15.8 Seg, +14.4 Evt, 2.92/5.25 cm Obj, and +9.6/+10.8/+5.1 Seg comparisons are correct. The full model does lead on all eight macro metrics, though not on every dataset.
- **Tables 4–5:** The reported 33.9%/28.5% and 57.0%/69.6% reductions check out. Relative to the combined rule reference, the full method reduces Obj by 38.1%, HOI by 57.5%, and the acceleration statistic by a factor of 2.57. Table 5's feedback-free mean jitter computes to 11.304 rather than 11.31 from displayed cells, compatible with rounding.
- **Table 6:** The three OMOMO counts sum to 1,543, and weighted pooled values agree within 0.01 cm using those counts. Exact HOI aggregation requires contact-active counts. The stated relative improvement ranges and BEHAVE reductions of 34.1%/40.1% are correct. BEHAVE Root worsens by 0.54 cm and should be mentioned.
- **Table 7:** The reported macro means reproduce within 0.01. The joint Obj/Root improvements on IMHD² and HODome are correct. Joint training worsens four of five reported measures on BEHAVE and all five on OMOMO; “matching” is plausible descriptively but not demonstrated statistically.
- I found **no substantive inconsistency in repeated entries** across Tables 1–5 and 7, including shared host outputs and the old-contact/new-object hybrid. Parameter and FLOP subtotals sum correctly; 13.3 ms corresponds to 75.2 fps and approximately 2.5 times the sensor rate.

### Presentation, notation and figures

- **Page 5:** Eq. (3) visibly runs into the adjacent column and obscures part of §3.4. Break the equation over lines. Tables 2–4 and Fig. 5 are exceptionally dense at journal size.
- **Fig. 1:** The internal-state superscript appears as “cl,” versus “int” in the text. Clarify the change and show the bimanual-to-filtered-candidate operation. Fig. 2 is an effective schematic; state whether its prediction curves are illustrative or measured.
- **Eq. (15):** The method distinguishes baseline \(\hat{\mathbf h}_s\) from refined \(\hat{\mathbf h}^{\rm ref}_s\). Use unambiguous evaluation notation for the published hands.
- **§4.1.2:** The norm of the second positional difference measures acceleration magnitude, including legitimate physical acceleration. It is not an error relative to GT. Report GT values and acceleration error or a high-frequency residual. CVPR's jitter was joint jerk in different units and is not directly comparable. Prefer geodesic rotation error to componentwise axis-angle MAE.
- **Fig. 4:** The 15-NN balanced-accuracy gains (0.21, 0.20, 0.13, 0.13, 0.21) match the prose. Specify the neighbor pool, subject exclusion, feature normalization and whether evaluation is in original feature space rather than t-SNE space. Cross-subject neighbors are not equivalent to holding out subjects during representation learning.
- **Figs. 5–6:** The stated release-slope ranges are broadly supported by the plotted values. Specify slope estimation and event inclusion. Fig. 6 does not show a universal 5.6–9.4 cm penalty for one-second truncation: early release on BEHAVE costs about 3 cm; the larger numbers concern particular datasets and flicker rates. Separate these effects.
- **Figs. 3, 7–10:** The renderings support the illustrated differences, and Fig. 8's common spatial scales are particularly helpful. Auto-zoom and pelvis anchoring in other figures make global comparisons difficult. Fig. 9's contact spheres are difficult to see at print size. Identify sequences, timestamps and selection criteria; distinguish global metrics from aligned renderings.

## 6. Questions for the authors

1. What exact changes were made to the published IMU-HOI implementation to produce Table 1? How are its \(p_m\) and the conditional probabilities required by Eq. (6) obtained?
2. What fraction of IMHD² frames and sequences is moving, contact-active or transition-free? How are undefined F1 cases handled?
3. Which quantities in \(\mathcal S_0\) are ground truth, and which are estimated? Are initial hand–object offsets supplied to any predictor or latch?
4. What observations are available to each external host and downstream module at the instant its output is emitted?
5. Which checkpoint and validation criterion were used for each stage, baseline and ablation? Were the five test sets consulted when choosing shared hyperparameters?
6. Does “IMU-only” in Table 5 integrate measured acceleration, a frozen learned velocity, or another estimate? How are the latch references initialized and reset?
7. How exactly are the object sensor location, world heading, and reference pose registered for real IMHD² recordings?
8. Do all “Our object” rows in Table 4 include human refinement? What changes when the human outputs, not merely the backbone parameters, are held identical?

## 7. Requested additional experiments and analyses

### Must-have

1. **Conference reproduction and protocol bridge**, including matched-delay contact baselines and a validation-tuned old tracker.
2. **Auditable label and metric evaluation**, including IMHD² confusion counts, label validation and threshold sensitivity.
3. **Controlled component ablation**, separating predictor feedback, stationary and bimanual constraints, temporal filtering, interaction supervision, and object-aware versus human-only refinement.
4. **A reproducible statistical evaluation**, including validation policy, paired uncertainty, multiple training/noise realizations and disaggregated hold-out results.
5. **Latency, initialization and long-horizon stress tests**, with population-level drift curves, endpoint errors, regime statistics and genuine failure cases.
6. **Real-sensor evidence commensurate with the claims**: complete the paired real-object transfer analysis and either demonstrate real-body operation or substantially restrict deployment claims.

The implementation and state-update specifications in W7 are also necessary regardless of additional experiments.

### Nice-to-have

- Leave-one-dataset-out transfer, rather than only pooled training on domains represented in the training set.
- Additional object placements, variable morphology, sliding grasps, extended stationary holds, and prolonged unheld motion.
- Accuracy/latency curves for several lookahead and history lengths, with CPU or mobile-class timing.
- An oracle-contact and oracle-human-pose decomposition to estimate the remaining attainable improvements.

## 8. Scores and recommendation

| Criterion | Score (1–5) |
|---|---:|
| Novelty | 3 |
| Technical soundness | 3 |
| Experimental evidence | 2 |
| Clarity | 3 |
| Significance | 4 |

**Recommendation: Reject and Resubmit.**

The proposed system is promising, and the frozen-backbone comparisons make a substantial improvement in object tracking credible. My recommendation is not driven by the unwritten portions of the draft. It is driven by the absence of a validated bridge to the conference comparator, the insufficiently specified contact evaluation and state recursion, and the mismatch between the strength of the architectural attribution and the available controls. Addressing these issues requires meaningful new experiments, not just revision of the presentation.

**Confidence: 4/5.** I could inspect the full relevant manuscript, figures and conference paper and independently check the reported arithmetic, but without individual predictions, implementation details or experimental records I cannot determine whether the unresolved discrepancies originate in reporting or in the evaluation itself.

## 9. Access statement

I opened the following files within the supplied packet:

- `README.md`.
- `paper/tex/Introduction.tex`, `paper/tex/method.tex`, `paper/tex/experiments.tex`.
- All 16 page images under `paper/pages/`.
- All ten standalone PNGs under `paper/figures/`: `pipeline`, `transition_supervision`, `qualitative_overlay`, `pose_encoding_map`, `vc_response_curves`, `contact_sensitivity_obj`, `drift_long_horizon`, `topdown_object_trajectories`, `interaction_modes`, and `perturbation_recovery`.
- `prior_cvpr/IMUHOI-CVPR2026.txt` and conference page images 01 and 03–08 under `prior_cvpr/pages/`.

I used the page images rather than opening either PDF directly. All requested manuscript figures were viewable. Numerical checks were performed in memory from the supplied table source and displayed values. I did not create or modify files, access material outside the packet, delegate the review, or issue web queries.

**Additional context disclosure:** My context contained the handling editor's task description and generic workspace/environment and tool instructions. It contained no additional project-specific repository instructions, memory or notes index, experimental records, project git history/status, or earlier review summaries. I did not know the outcome of any earlier review of this manuscript.
