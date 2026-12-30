# Reviewer 1 (inertial motion capture / state estimation) — GPT gpt-6.2-astra, max effort

*Round 1, independent. Returned inline by the reviewer and saved verbatim by the organiser.*
*The reviewer viewed all ten manuscript figures, all 16 manuscript page images, and all 10 pages of the CVPR paper as images.*

**Recommendation: Major Revision · Confidence: 4/5**
**Scores:** Novelty 3/5 · Technical soundness 2/5 · Experimental evidence 3/5 · Clarity 3/5 · Significance 4/5

- W1. The tracked point, calibration, and initial state are not operationally defined.
- W2. The real-sensor experiment validates one stream, not the wearable system.
- W3. The contact labels and fusion weights have different probabilistic meanings.
- W4. Re-anchoring is not global observability, and perturbation decay is not tracking stability.
- W5. The 0.33 s delay applies only after a retrospective startup.
- W6. Critical training and recursive updates cannot be reproduced from the text.
- W7. The comparisons do not isolate what improved over IMU-HOI.
- W8. Test-set independence and unseen-domain generalization are unresolved.

## 1. Summary

**Problem.** The paper estimates full-body motion, the translation of a manipulated rigid object, and two hand-activity indicators from six body IMUs and one object IMU. It assumes synchronized streams of orientation and free acceleration and a known initial human and object state. Object rotation is supplied by the orientation stream; the new object estimation problem is principally translation and its relation to the hands.

**Method.** A frozen inertial poser supplies hand anchors and whole-body features. A second module estimates object motion and attributes active manipulation to each hand conditional on motion. A third combines left-hand, right-hand, bimanual, velocity-propagation, and static-position candidates. Its previous estimate conditions subsequent predictions. A separate readout refines the skeleton and shifts the published object position to follow the refined hands, without feeding those published corrections back into the internal estimator.

**Claimed contributions.** The authors report reductions of 66.9% in macro-mean object error and 69.5% in contact-conditioned hand–object error relative to IMU-HOI, improved contact segmentation, and 12.1 ms computation per published frame with fixed lookahead. Table 1 supports the two headline percentages. My reservation is not about their arithmetic: it is about which estimator was compared, what information it received, and what those reductions establish about physical tracking.

## 2. Extension over the conference version

There is sufficient new material for a journal extension **in principle**. Conditioning contact on reconstructed posture, supervising transitions, feeding fused-state errors into the grasp experts and gate, introducing a two-hand candidate and hard rest lock, and separating the internal and published trajectories are substantive changes. Evaluating continuous sequences rather than mainly short crops is especially worthwhile.

The paper nevertheless misidentifies an important part of its own advance. CVPR Eq. (7) propagates the **previous fused position**, not an independent open-loop trajectory. CVPR Eq. (8) already uses the same log-contact-prior softmax form as journal Eq. (8). CVPR §3.2 has a stationarity gate that suppresses velocity and contact; §3.4 describes per-hand recurrent offset prediction and FK smoothing. Plug-in operation was demonstrated in CVPR Table 4. Thus, “stateless IMU-HOI” (§4.2.1) and its “unconstrained fusion gate” (§1) are not accurate descriptions of the published method. What is new is **where feedback goes**, the information in the prior, and how contact, rest and the published outputs are handled—not the first recurrence or the introduction of prior-guided fusion.

The journal's common streams, splits, and full-sequence protocol are preferable to comparing numbers across papers. But a bridge is needed. For example, CVPR Table 2 reports BEHAVE Obj/HOI of 20.90/25.74 cm on its cropped protocol; journal Table 1 reports 95.30/79.60 cm for IMU-HOI. That difference is not itself evidence of an implementation error: CVPR §4.1 explicitly cropped long sequences to 5–10 s. It is a compelling reason to run the same documented conference estimator on both horizons. Fig. 9 also uses a **four-branch modification**, disclosed in the caption but labeled simply “IMU-HOI” in the image. The reader needs to know which version was used in each comparison.

## 3. Strengths

- **The two trajectory metrics answer different questions.** Table 1 and Eq. (20) distinguish world-position error from relative hand–object error. PAHOI illustrates the value: GlobalPose* slightly wins on Obj, 8.29 versus 8.41 cm, while losing clearly on HOI, 11.72 versus 6.89 cm. Reporting both is more informative than declaring a single winner.
- **The full-sequence experiments expose errors a short crop can conceal.** Table 4 is particularly useful: the old interaction module with the new object-side pipeline already reaches 27.35 cm mean Obj on the three long benchmarks, compared with 86.72 cm for IMU-HOI and 26.12 cm for the full method. This is evidence about which *part of the system* deserves further investigation.
- **The contact evaluation goes beyond frame accuracy.** On BEHAVE, Table 3 shows Seg-F1@50 rising from 16.6 to 37.3 and Event F1 from 13.3 to 30.8. The latter is still low, but the distinction between recognizing a sustained hold and finding its boundaries is important.
- **The separation of internal and published state is a good design decision.** Eqs. (14)–(16) make that distinction inspectable. Fig. 10's window-boundary echoes are also an unusually useful diagnostic: they reveal a consequence of storing and replaying past estimates that a single mean error would miss.

## 4. Major weaknesses

### W1. The tracked point, calibration, and initial state are not operationally defined.

**Where and why.** In §3.1, the sensor supplies \(R_O\) and world-frame free acceleration; in Eq. (5), the target is the **object center**. CVPR §3.4 instead calls its target the **object IMU position**. Those are different trajectories during rotation. For a rigid mount with world-frame center-to-sensor lever arm \(r\), \(a_S-a_C=\alpha\times r+\omega\times(\omega\times r)\). This matters particularly for the bat swing in Fig. 9(e). The paper does not say where the virtual sensor lies, how the real sensor axes are registered to the object, or whether a measured lever arm, an estimated one, or coincidence with the center is assumed. Similarly, Eq. (1) cancels a *common* world rotation, not independently drifting sensor headings. Gravity alignment alone does not give seven sensors a common yaw.

The initial state is also more than a choice of origin. Setting the initial pelvis position to zero is a gauge convention. Supplying the initial **object-to-pelvis displacement**, full pose, contact state, and metric joint, hand and object velocities supplies information that is not generally available from one IMU sample. The latter two groups of initializers are absent from CVPR Eq. (1).

**Resolution.** Give a raw-device-to-model measurement diagram and a test-time input inventory: tracked origin, sensor-to-body/object transforms, heading synchronization, gravity removal, floor and body-shape assumptions, and source of every term in \(\mathcal S_0\). State whether the pelvis acceleration is retained when forming pelvis-relative accelerations; if it is subtracted, rotating the difference alone does not recover world forearm acceleration. Compare benchmark initialization with a reproducible prescribed-rest calibration and an imperfect or moving start. Report the sensitivity to *relative* object position and velocity, not just a common translation of the scene.

### W2. The real-sensor experiment validates one stream, not the wearable system.

**Where and why.** Section 4.1.1 is clear that all six body streams are synthesized even in the real-object IMHD² test. This is a useful zero-shot **object-sensor substitution**. It does not test whether actual forearm and object attitudes agree, whether strap motion corrupts the hand anchors, or whether the quiescence detector survives the processing on seven real devices. The listed noise magnitudes are helpful, but not a measurement model: it matters whether perturbations are applied before or after rotation and gravity compensation. A \(1^\circ\) tilt error can introduce about \(0.17\ \mathrm{m/s^2}\) of apparent horizontal acceleration. Adding noise directly to gravity-free acceleration need not reproduce that coupling. The centered \(\pm4\)-frame synthesis also changes the bandwidth of the transition cues.

**Resolution.** Specify virtual mounting points, differentiation and resampling kernels, noise frames and temporal/cross-channel correlations. Document the real IMHD² alignment and any use of reference motion in preprocessing. Test the *same frozen model on the same IMHD² motions* with synthetic versus real object streams, reporting orientation error of the supplied rotation as well as contact, Obj and HOI. For claims about use as a wearable system, a modest synchronized seven-real-IMU trial with independent reference measurements and repeated mounting would be more persuasive than another synthetic benchmark. Without it, scope the deployment conclusion to the mixed real/synthetic test actually performed.

### W3. The contact labels and fusion weights have different probabilistic meanings.

**Where and why.** Eq. (2) is **correct** for the authors' definition \(c_s=1\Rightarrow m=1\). It is not a law of physical hand contact. A person can hold a box motionless, then move it without releasing or regrasping it; the label can switch twice while the physical grasp never changes. Conversely, proximity to a moving surface need not imply that the hand drives it. Section 4.1.1 gives neither the motion/proximity thresholds nor the temporal rules that determine these “ground-truth” transitions. These rules define both the training target and the set on which HOI is scored.

Eq. (7) introduces a *different* assumption. Let \(q_s=p_{s\mid m}\). The unheld-motion score \(p_m(1-q_L)(1-q_R)\) is the probability of moving with neither hand only under conditional independence of the hands. If \(p_m=1\) and exactly one hand is active, with either hand equally likely, the two marginals are both \(1/2\), yet true unheld probability is zero and the unnormalized score is \(1/4\). The four scores sum to \(1+p_mq_Lq_R\) before normalization; they are not masses of exclusive physical regimes. The downstream pair gate can still make this a useful **routing heuristic**. Nor does Eq. (8) guarantee suppression for a small *nonzero* prior: a sufficiently large learned logit can override it.

**Resolution.** Publish the label generator and audit a sample of static holds, passive motion, handoffs and bimanual contact against independent inspection. Consistently call the target *active contact on a moving object*. Distinguish calibrated event probabilities from normalized expert scores. Show observed versus predicted unheld/bimanual frequencies and reliability of \(p_m,p_s\); class-weighted BCE and subsequent trajectory fine-tuning do not establish calibration by themselves. Specify zero-probability handling for division and logs, including the GT-contact perturbation experiments.

### W4. Re-anchoring is not global observability, and perturbation decay is not tracking stability.

**Where and why.** Sections 3 and 4.4 conflate constraints on *relative* motion with measurements of absolute position. With an accurate world hand position and a known rigid offset, Eq. (5) supplies an object position. Here both are estimates. A common horizontal position error of hand and object leaves their grasp relation unchanged. Two hands constrain the **difference** of the two object-frame offsets; they do not determine the unknown midpoint-to-center offset. Eq. (13) blends a learned midpoint candidate rather than enforcing equality of two independently reconstructed grasp points. Likewise, relative forearm rotation is a useful cue, not a slip measurement: wrist articulation can change it with no slip, and translational slip can leave it unchanged. The assertion in §4.4.3 that Obj is *lower-bounded* by Root is not a mathematical bound: root, limb and offset errors add as vectors and can cancel. Even with GT root, DIP* without refinement still has 27.47 cm Obj error on IMHD² in Table 2.

There is a direct counterexample to the hard lock in §3.4.3: carry an object at constant nonzero velocity and constant orientation for the detector window. Its ideal free acceleration and rotational change are both zero, just as at rest. **As written, the lock overrides even a correctly moving hand anchor.** History can help distinguish the cases, but the stated override does not use that evidence. At genuine rest, a lock preserves the last position, including any error already present.

Fig. 10 measures return to an **unperturbed prediction**, not to ground truth. Even a biased, memoryless hand anchor can quickly erase an injected object offset. For fixed independent hand candidates and fixed weights, the immediate gain on a previous position offset is simply \(\tilde w_I+\tilde w_S\); in the actual network the experts, weights and initializers also depend on history. A small median response to one impulse is useful evidence of empirical forgetting, not a general contraction result. Fig. 8's 16.5–21.8 cm annotations are explicitly **mean 3D trajectory errors** on selected sequences, not endpoint loop-closure errors.

**Resolution.** State which constraints arrest *additional* drift, which can correct relative error, and which rely on a learned prior. Report false-lock frequency and missed displacement on smooth motion versus true rest; show absolute endpoint errors and error quantiles versus elapsed time on all long sequences. Extend the perturbation test to a persistent hand/root or attitude bias and score both return to baseline and error to truth. A formal stability theorem is unnecessary if the claims are made empirical.

### W5. The 0.33 s delay applies only after a retrospective startup.

**Where and why.** Algorithm 1 waits for samples 0–69 before publishing frames 0–59. At 30 Hz, frame 0 waits **2.30 s** before computation; frame 59 waits 0.33 s. Section 4.1.2 includes those startup outputs in the main metrics. They constitute roughly 37% and 32% of the scored frames of median-length OMOMO and PAHOI clips, respectively. The steady-state algorithm is streamable, but it is a fixed-lag estimator relative to the target frame, not a zero-lookahead filter. The reported 12.1 ms/frame on a 4080 SUPER is credible throughput evidence; in the stated receive-then-compute pipeline it adds to, rather than replaces, the 333 ms observation wait.

This distinction also affects the interpretation of “anticipation” (§3.3.2). A head at frame \(t\) can receive a pose feature that already contains the upcoming transition when it falls within the lookahead. Fig. 5's steepness and Event F1 with a ±10-frame tolerance do not measure how early a user receives a correct decision. The centered synthetic acceleration at \(t+D\) additionally depends on later reference poses. That is a property of the simulator, not necessarily an extra hardware delay, but the two time bases should not be conflated.

**Resolution.** Report startup, steady-state observation lag, computation, and last-frame policy separately. Give warm-up-excluded results on common timestamps for all methods, and specify what happens when \(T<W+D\). Verify that changing sensor samples after \(t+D\) cannot change the result for \(t\). Report event lag in acquisition time and a \(D=0\) or future-masked control if anticipatory information is claimed.

### W6. Critical training and recursive updates cannot be reproduced from the text.

**Where and why.** Two ambiguities change the algorithm, not just its implementation efficiency. In §3.3.2, a window may **start during a hold**, contain a release, then contain the onset of the next hold. Correct endpoints then have \(\bar t_{\rm start}>\bar t_{\rm end}\) and incur the proposed ordering penalty unless the window is specially masked. Eq. (4) has the probability-recursion interpretation of *state-conditional transition hazards*, whereas the endpoint heads are described as predicting unconditioned Gaussian-smoothed event heatmaps. It can be a useful consistency surrogate, but those interpretations are not interchangeable. In Eq. (19), at the first sliding step \(t_0=1\), the newest available difference operand is frame 0. **No positive shortened stride exists.** An initializer fallback is necessary.

I also could not reconstruct Eqs. (10)–(18) as an executable estimator. Missing items include the rest-detector window and thresholds, pair and hysteresis thresholds, exact position–velocity tracker prediction/update and gains, reach-quantile levels and update cutoff, feature smoothing supports, \(\beta,\tau,\Delta k\), hard-negative weights, and the loss reductions and coefficients behind Eq. (18). “2-layer LSTMs and GRUs of width 64–192” (§4.1.4) does not assign architectures or initializers to the heads.

**Resolution.** Provide a compact parameter/architecture table and one window-step pseudocode listing which states are recomputed, clamped to history, or advanced once. Include first/last-window rules, empty moving/contact masks, multi-event and censored windows, quantile updates without duplicate replay entries, and the training-time \(W\) versus inference-time \(W+D\) indexing. Either define conditional hazards and valid episode pairing or describe and test the auxiliary losses as surrogates.

### W7. The comparisons do not isolate what improved over IMU-HOI.

**Where and why.** Table 3 changes the interaction module as a bundle; it does not separate pose conditioning, the product factorization, new coupling features, or transition supervision. In Table 4 the object-side change also changes whether the human estimator is frozen or co-fine-tuned. Table 5's “w/o object-state mod.” removes feedback, rest locking, bimanual closure and hand filtering together; “w/o adaptive fusion” changes the head structure, gate **and loss**. These experiments support a system-level improvement but not the specific attribution to persistent feedback, slip sensing or bimanual closure made in §§4.3–4.4. Table 2 compares refinement to *no* residual head, not to a similarly trained human-only head. Moreover, its improvement cannot be a temporal “positive feedback loop” through the published skeleton (§4.2.2): §3.4.4 expressly excludes that path.

**Resolution.** First verify the published CVPR Eqs. (7)–(9) under both crop and full-rollout evaluation. On the same frozen pose, contact and velocity streams, compare the published object estimator, a simple contact-onset offset/hold/velocity tracker, and the new estimator with **only** explicit feedback removed. On one short and one long benchmark, remove the pose feature and transition supervision separately, and compare factorized versus direct contact outputs at matched inputs. A human-only residual control would establish whether object information, rather than extra supervised capacity, benefits the skeleton. Report paired sequence differences or seed variability; several purported module effects are sub-centimetre.

### W8. Test-set independence and unseen-domain generalization are unresolved.

**Where and why.** Section 4.1.1 specifies an 80/20 train/test sequence split. Section 4.1.4 says that, “under the two-way split,” fixed held-out windows determine stage handoffs and early stopping. It does **not** say whether those windows come from a further partition of the training sequences or from sequences later scored as test. Uniform treatment of baselines would not make the latter independent. On IMHD², withholding the real sensor stream does not withhold the evaluated motion or its labels if a synthetic rendering of that motion was used for selection. I cannot determine from the text that this occurred; I also cannot verify that it did not.

Table 6 trains on all five target domains and tests held-out sequences from those same domains. It demonstrates useful **multi-domain training**, not performance on an unseen dataset or unseen object family. Nor is transfer uniformly positive: BEHAVE HOI goes from 16.60 to 17.43 cm. Cross-subject neighbor selection in Fig. 4 does not itself establish a subject-disjoint split for training the encoder.

**Resolution.** Give split counts and identifiers at the original sequence, subject, and object levels, plus the exact pool used for every selection decision. If evaluated sequences were monitored, reselect on a training-only validation partition and verify the principal results on untouched sequences. For unseen-domain claims, hold out a dataset or object family during training and selection; otherwise describe Table 6 as pooled training and reserve “zero-shot” for the real object-sensor substitution.

## 5. Minor issues

- **Eq. (20):** Is \(\hat h_s\) the baseline hand from §3.2 or the refined, published hand? This matters because Eq. (16) deliberately changes object position to follow the latter. Specify it for every Table 2 row.
- **Section 4.1.2:** The norm of the second position difference includes real physical acceleration; a stationary output has perfect “Jit.” even on a fast swing. Report a reference-relative smoothness measure if claiming removal of jitter rather than attenuation of motion. Define MPJRE on relative rotations or report the geodesic rotation angle.
- **Fig. 6 and §4.3.4:** Boundary displacement and flicker are not matched for the number, sign, or location of corrupted frames. The plot demonstrates sensitivity to both; it does not establish that flicker is *intrinsically* more harmful.
- **Sections 4.4.4 and 4.5.2:** At \(k=59\), \(t_0=t_p\), so the position initializer can directly reread the injected sample. Eq. (19)'s newest velocity-difference operand is still \(t_p-1\). Identify the actual echo pathway. Also, Algorithm 1 moves the window start every published frame, not “every \(W\) frames.”
- **Figs. 2 and 9:** In Fig. 2's caption, \(t\), not the binary \(c_t\), belongs to the interval. In Fig. 9 put “IMU-HOI + static hold” in the legend itself. One failure of the **new** method would be more informative than a sixth failure of the comparator.

## 6. Questions for the authors

1. For real IMHD², what establishes sensor-to-object rotation, center offset, shared heading and time alignment? Does any step fit these using the scored reference trajectory rather than a separate calibration?
2. What generates IMU-HOI's object-motion probability for Table 3 and Fig. 5? CVPR describes hand marginals and a stationarity gate, not the separately supervised motion channel used here.
3. Are the Table 2 downstream weights transferred unchanged across hosts or retrained per host? What inputs or training differences make the velocity-integrating X* **object** trajectories differ when the object stream and initial position are the same?
4. What fraction of hard rest locks occurs while the reference center is moving, and what fraction of annotated “releases” occurs while the palm remains on the stationary object?
5. Were any final test motions, including synthetic renderings of real-object test motions, used for checkpoint, configuration, or stage selection?

## 7. Requested additional experiments and analyses

**Must-have for the principal claims**

1. Establish independent selection and a faithful CVPR baseline. Bridge crops to full rollouts on the same streams and use a common output mask; show startup and steady-state scores separately.
2. Supply the calibration, labeling and recursive-update specifications. Compare ideal initialization with a realizable startup and perform the paired synthetic/real object-stream test.
3. On representative short and long sets, isolate explicit object feedback and pose/transition conditioning. Report false locks during motion, contact-event lag, and endpoint/tail errors relative to truth—not solely mean trajectory error or recovery to another prediction.
4. To retain claims of real wearable deployment or unseen-domain generalization, provide a fully real seven-sensor check or a held-out-domain test, respectively. Narrowing those claims is an acceptable alternative; the initialized mixed-sensor benchmark is itself worthwhile.

**Nice-to-have**

- A reliability diagram for the joint hand regimes, stratified by bimanual support and passive object motion, and a matched joint-state gate alongside the product heuristic.
- Separate common-heading, differential-heading, off-center mounting and persistent root-bias perturbations. Measure bimanual FK disagreement and actual hand-to-surface error where evaluation geometry exists.
- Motion-to-output latency including device filtering and synchronization, ideally on a portable processor as well as the desktop GPU.

## 8. Scores and recommendation

| Criterion | Score |
|---|---:|
| Novelty | 3/5 |
| Technical soundness | 2/5 |
| Experimental evidence | 3/5 |
| Clarity | 3/5 |
| Significance | 4/5 |

**Recommendation: Major Revision.** There is a credible journal contribution in using the fused trajectory to condition subsequent grasp estimates, and the long-sequence improvements merit serious consideration. Acceptance depends on demonstrating that improvement against the actual conference recursion on independently evaluated data, and on distinguishing a useful learned relative anchor from an absolute position observation.

**Confidence: 4/5.** The equations, figures and numerical comparisons support the concerns above; what limits my confidence is that neither paper resolves how the real-sensor alignment, conference baseline and checkpoint-selection split were implemented.
