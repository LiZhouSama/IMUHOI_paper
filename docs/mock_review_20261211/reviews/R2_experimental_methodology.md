# Reviewer 2 (experimental methodology) — GPT gpt-6.2-astra, max effort

*Round 1, independent. Returned inline by the reviewer and saved verbatim by the organiser.*
*The reviewer viewed journal Figs. 1–10 as standalone images, all 16 rendered journal pages, and all 10 rendered CVPR pages.*

**Recommendation: Reject and Resubmit. Confidence: 4/5.**
**Scores:** Novelty 3/5 · Technical soundness 3/5 · Experimental evidence 2/5 · Clarity 3/5 · Significance 4/5.

## 1. Summary

**Problem.** Given six body IMUs, one object IMU, and a known initial human–object state, the paper seeks to reconstruct body motion, object translation, and active hand contact over uninterrupted manipulation sequences. Object orientation is supplied by the object IMU. The principal estimation problem is therefore translation without direct position observations.

**Method.** A frozen human motion estimator supplies hand anchors and whole-body kinematics. A second module estimates object motion and attributes active contact to each hand, with auxiliary supervision near state transitions. A third module fuses two hand hypotheses, a bimanual hypothesis, velocity propagation, and a static hold. Its internal trajectory conditions subsequent predictions; a separate readout refines human motion and shifts the published object estimate with the refined hands.

**Claims.** Relative to IMU-HOI, the authors claim more coherent contact segmentation, more stable minute-long trajectories, improved human motion, compatibility with external pose estimators, and lower errors across five benchmarks. The headline reductions of **66.9% in Obj and 69.5% in HOI are arithmetically correct** for the ratio of the five-dataset macro-means in Table 1. My objection is not to that calculation. It is that the independence of the test, the identity of the comparator, and the attribution of the improvement are not established well enough to interpret those percentages as a journal result.

## 2. Extension over the conference version

There is enough new material **in principle**. Conditioning contact on reconstructed body motion, feeding the fused object state into the hand-offset predictors and gate, introducing a bimanual midpoint candidate and explicit positional rest lock, and separating internal state from human–object output refinement are substantive changes. Systematic full-sequence quantitative evaluation also addresses a real limitation of the conference study: CVPR §4.1 evaluated the main IMHD² and BEHAVE comparisons on 5–10 s crops, despite showing some long examples in Figs. 4–5.

The distinction is **not** “stateless, unconstrained fusion” versus “closed-loop, prior-guided fusion.” CVPR Eq. (7) propagates the **previous fused position**; CVPR Eq. (8) already adds a log contact prior to learned gating logits, essentially the same gating operation as journal Eq. (8). CVPR §3.2 also gates velocities and contacts near stationarity, though this is not an explicit positional lock. Object-frame reach/direction prediction, hand-based FK, staged training, and a plug-in comparison were already present (CVPR §§3.4–3.5 and Table 4). The defensible distinction is **which predictors receive trajectory feedback, what prior and candidates they use, and what state survives publication**, not whether the predecessor has state, contact priors, or modularity at all.

The journal is entitled to compare methods under a harder protocol, but it must identify what it reproduced. With estimated root, CVPR Table 2 reports **20.90/25.74 cm** Obj/HOI on BEHAVE; the journal's IMU-HOI row gives **95.30/79.60**. Length could explain much of this, but even short-clip OMOMO changes from **11.31/17.44** to **17.17/14.64**. These are not contradictory scores under necessarily identical conditions. They are precisely why a reproduction on the old protocol and a bridge to the new one matter. The new material is substantial enough for review; the comparison as documented is not yet sufficient for acceptance.

## 3. Strengths

- Evaluating continuous trajectories rather than repeatedly supplying a fresh object position is the right stress test for this problem. Separating global object error from a translation-invariant hand–object error is also informative.
- Table 2's **frozen host, refinement disabled** condition is a useful control. For example, on BEHAVE the TIP plug-in reduces HOI from 134.08 to 17.02 cm while leaving host MPJPE and Root unchanged. That demonstrates a downstream tracking benefit without having to credit a better skeleton.
- The gain is not simply a best-cell effect. On all three longer benchmarks, Table 1 shows substantial reductions against the reported IMU-HOI row. The authors also disclose the PAHOI case where GlobalPose* has lower Obj.
- Fig. 10 asks a valuable question that an accuracy table cannot: does an injected position error persist differently during and outside contact? The answer is useful provided it is described as **sensitivity to a perturbation**, not recovery to ground truth.

## 4. Major weaknesses

### W1. The two-way split leaves the independence of model selection unresolved

Sections 4.1.1 and 4.1.4 specify an 80/20 sequence-level train/test split and say that *all stages and baselines* monitor fixed 60-frame “held-out windows” for handoffs and early stopping. Section 4.5.1 also selects joint-training handoffs by held-out loss. **Which recordings supplied those windows?** If they were carved exclusively from training recordings independently reserved for validation, the paper should say so. If they came from test recordings, the test targets participated in model selection. Equal treatment of methods does not make such a test independent. Using synthetic IMUs for monitoring on IMHD² would keep the real sensor readings unseen, but not the underlying test motions and labels.

No split counts, identifiers, or subject/object/session overlaps are given. Sequence-disjoint is not necessarily person-, object-, or parent-recording-disjoint; Fig. 4's “unseen-subject” language particularly needs this distinction. Moreover, loss on short windows need not rank checkpoints by uninterrupted tracking performance, especially if monitoring windows receive ground-truth initial states as training windows do in §3.5.1.

**Needed:** give a split manifest or reproducible assignment, cohort and overlap counts, the source and initialization of every monitoring set, and the checkpoint rule for each method. Select on training-side validation recordings, preferably with a rollout criterion for trajectory stages. If test sequences influenced selection, report the principal comparisons on an untouched grouped test or via nested grouped evaluation. This is the issue most likely to require regeneration rather than clarification.

### W2. Test-time information and publication latency are not matched transparently

Journal §3.1 assumes not only initial pose and global positions but also initial interaction state and pelvis-local sensor-joint, world-hand, and object velocities. The latter quantities and contact state are not listed in CVPR Eq. (1). Known position is a legitimate condition for inertial tracking; accurate moving-start velocities and hand attribution are additional information. Section 4.1.3 says all methods start from the same \(\mathcal S_0\), but does not identify which fields each actually consumes, whether velocities are finite-differenced from future ground truth, or what replaces them in use. DIP* additionally receives ground-truth root translation, not merely an initial root.

The 0.33 s delay is explicitly **steady-state** in parts of the paper, but not the delay of all scored frames. Algorithm 1 collects frames 0–69 before publishing frames 0–59: first output is available about **2.3 s** after frame 0. Those first 60 frames constitute roughly **37% and 32%** of the scored frames in median-length OMOMO and PAHOI clips, respectively. Section 4.1.2 specifies the \([0,T-D)\) mask for the two IMU-HOI methods, not for every external host. The synthetic acceleration at time \(t\) is itself constructed with a centered ±4-frame stencil. That is not four additional frames of hardware latency for a real IMU, but it matters when interpreting responses *before* a mocap-defined event.

**Needed:** provide a per-method test-input and timing table: initial versus continuously supplied ground truth, source of velocities, native lookahead, warm-up, padding for \(T<W+D\), timestamp alignment, and common scored frames. Separate warm-up from steady-state results and compute time from observation delay. Repeat a key comparison with estimated contact and practical velocity initialization, keeping initial global positions known. This would test the actual contribution without asking the method to solve unobservable absolute localization.

### W3. Baseline fidelity and strength are insufficient to price the journal advance

The four starred rows in Tables 1–2 are four pose backbones, **not four independent HOI trackers**. Their object estimates use learned velocity integration by construction. Beating those adapters on long sequences shows the value of anchoring, but the conference paper had already shown that. The regressor inputs, training losses, relationship to the host, and checkpoint provenance are not specified sufficiently to explain, for example, why IMHD² Obj spans **270.24–354.20 cm** for what reads like integration from the same object stream and initial position. “Released online implementations,” per-dataset training, and “off-the-shelf” frozen poses can coexist, but the paper must say which weights were released, retrained, frozen, or host-specific. Interface compatibility is not the same result as transferring one trained plug-in unchanged.

More importantly, which **IMU-HOI** is evaluated? The conference paper describes a three-branch prior-gated tracker. Fig. 9 explicitly uses a **four-branch static-hold** modification, labeled “IMU-HOI” in the artwork; no aggregate row for it is given. Table 3 assigns an M-F1 to the conference contact predictor, whereas CVPR §3.2 describes two hand marginals, a no-hand prior term, and a stationarity gate. How the motion output was obtained and how those outputs were mapped into the new fusion module matter.

**Needed:** identify the precise variants in Tables 1–5 and Figs. 3–10, including the implemented counterparts of CVPR Eqs. (7)–(8). Reproduce the published three-branch method on a compatible short protocol, then evaluate old and new on identical full streams. Give aggregate scores for the static-hold comparator. A particularly informative inexpensive baseline would use the **same predicted hands, velocities, and contacts**, store a hand-relative offset at predicted grasp onset, hold at rest, and propagate velocity otherwise. This is a stronger test of the learned state machinery than another pose backbone with dead reckoning.

### W4. The labels and metrics do not establish physical grasp fidelity

Section 3.3.1 defines hand contact to be zero whenever the object is stationary. The factorization in Eq. (2) is legitimate **for that target**. It does not follow that the estimator detects physical grasp and release: someone can hold a stationary load, touch an object before it moves, or remain near an object moving for another reason. Section 4.1.1 generates labels from kinematics and palm-to-surface proximity, but omits the translation, rotation, distance, smoothing, and duration rules. Proximity does not independently establish which hand *drives* motion. The distinction affects the labels for the auxiliary heads, every segmentation score, and the frames eligible for HOI. Mesh-free network inputs are credible; mesh-derived supervision is nevertheless required by the reported training procedure.

Eq. (20) evaluates a **palm-to-center vector on GT-active pairs**. Its shared-translation invariance is a strength, but it does not measure surface contact, penetration, slip, object orientation, or false grasps on negative frames. An incorrect object rotation about the correct center can leave Eq. (20) unchanged. Likewise, “Jit.” in §4.1.2 is the magnitude of estimated second differences: a wrongly frozen moving object scores zero. It cannot by itself establish reduced *switching jitter* in §4.4.1. MPJRE as defined is a component-wise axis-angle measure, not an invariant angular distance between rotations.

**Needed:** give the complete annotation and matching rules, class/event prevalence, and a checked sample of boundaries and ambiguous stationary or passive cases. Name the endpoint “active moving-object contact” throughout unless broader grasp claims are validated. Report a surface-distance or contact-slip measure on held-out data using meshes **only for evaluation**, an acceleration error relative to GT rather than just raw smoothness, and an SO(3) geodesic rotation error. Since object orientation is supplied, distinguish measured orientation accuracy from estimated 3D translation when claiming 6-DoF performance.

### W5. The ablations identify useful module bundles, not the claimed mechanisms

- **Pose prior, factorization, and anticipation — contribution 2.** Table 3 replaces the whole interaction estimator, changing pose input, inertial coupling features, hand/motion parameterization, temporal encoders, auxiliary supervision, and potentially the velocity input to downstream tracking. This supports the redesigned module, not the effect of any one change. Event F1 rises from 10.2 to 23.3 on IMHD² and 13.3 to 30.8 on BEHAVE: substantial improvements, but modest absolute event accuracy even at ±10 frames. Fig. 4 measures supervised state separability, not intent prediction. Fig. 5's pre-event rise within the lookahead band is not evidence of anticipation before the action is observable. Fig. 6 compares boundary shifts in **frames per event** to flicker in **percentage of frames**; different corruption budgets cannot identify flicker as the primary explanation for the natural tracking gain.
- **Object-state mechanisms — contributions 1 and 3.** In Table 4 the “Our object” change comes **with frozen human motion**, while the old object side retains the co-fine-tuning distinction. Table 1 shows why this matters: IMHD² Root changes from 65.84 to 21.57 cm between systems. Table 4's new interaction module reduces mean Obj by 30.80 cm with the old object side but only 1.23 cm with the new side. This shows a conditional benefit, not a demonstrated positive interaction or “genuine synergy.” In Table 5, “w/o adaptive fusion” changes the head sharing, gate, **and training loss**; “w/o object-state mod.” removes feedback, rest locking, bimanual closure, **and filtering**. Neither identifies feedback as the primary driver or isolates the rotational cue credited for Fig. 9(e).
- **Reciprocal refinement — contribution 3.** Table 2 does isolate enabling the readout, and its Obj reductions versus “w/o Ref.” are consistent. It does not isolate the information in the object from the extra capacity and human supervision of a residual head. In the single-hand, unit-weight case, Eq. (16) shifts object and hand by the same amount, so preservation of their relative vector follows algebraically. Section 4.2.2 calls this a “positive feedback loop,” whereas §3.4.4 explicitly excludes refined outputs from the upstream state. Human pose does not invariably improve: TransPose* on IMHD² goes from 4.47 to 4.58 cm MPJPE.

**Needed:** on a representative short and long dataset, keep the host, budget, and head capacity fixed; remove pose input, use direct contact logits, and disable transition supervision separately. For the object module, remove predictor feedback while retaining recursive propagation; compare learned versus fixed gate with the **same loss**; and separate static locking/filtering from bimanual or rotational cues in the regimes claimed to benefit. Compare refinement against a capacity-matched body-only head. A compact set of targeted controls is more valuable than a full factorial grid. Claims not tested by those controls should remain claims about the bundle.

### W6. Dataset means and selected examples are presented as drift bounds

Section 4.2.1's **21.41–32.07 cm** range consists of three dataset means, not bounds on minute-long tracking. Fig. 7 itself contains full-model sequence means of **32.8 and 33.7 cm**. Its cumulative mean also attenuates late failures. Section 4.4.2 says that the model “closes every long trajectory within 16.5–21.8 cm”; Fig. 8 labels those values **3D sequence-mean Obj**, not endpoint displacement or loop-closure error, on **one** example per dataset. Fig. 9 shows selected failures of the comparator that the proposed method corrects, not the frequency of those failures or representative failures of IMU-HOI++.

Fig. 10 measures distance to the **unperturbed internal prediction**, not to GT or to the published trajectory. A biased hand anchor can erase a perturbation rapidly and still be wrong. Similarly, the ordering of four different hosts on IMHD² in Table 2 does not prove an object error floor equal to Root. The global object error vector includes root error **plus** root-relative object error; the terms can reinforce or cancel. Even the GT-root DIP plug-in without refinement retains 27.47 cm Obj there.

**Needed:** show all-sequence, fixed-horizon instantaneous or binned errors, terminal errors, upper quantiles and counts still contributing at each horizon. Measure endpoint error if claiming loop closure. Decompose world and root-relative object error on the same outputs; retain Fig. 10 as a perturbation-response experiment. Report one or more failures of the proposed method, particularly slow nearly constant-velocity carries, where low acceleration and little rotation can mimic rest to the hard lock in §3.4.3.

### W7. Aggregation and uncertainty are inadequate for the smaller differences

Section 4.1.2 usefully says that sequence means are averaged, that HOI excludes clips without active contact, and that two-handed frames count both palms. Thus a clip with few active frames can receive the same final weight as a clip with hundreds. Event F1, in contrast, is pooled over hands and sequences. The paper gives neither the contributing counts nor enough detail about segment classes, matching, censored events, or empty denominators to reproduce Table 3. Table 7 imposes still different time cutoffs on short and long sequences, without reporting how many sequences and active pairs survive.

The only stated confidence intervals are for Figs. 5–6; Fig. 10's event IQR is not an interval on a method difference. Tables 1–7 give no paired uncertainty or training-seed variability. Matching the noise realization is good experimental design, but does not quantify either source of variability. The large BEHAVE gain and the **0.12 cm** PAHOI ranking, the **0.17 cm** joint-training mean HOI gain, and the **0.01 cm** short-set HOI difference at \(W=120\) in Table 7 should not be interpreted with equal confidence.

**Needed:** give denominators and both clip-macro and frame/contact-pair-weighted summaries for the main endpoints. Report paired intervals for prespecified contrasts, resampling independent subjects or source recordings where clips are clustered, and repeat the principal learned comparisons over training seeds. Show ties or inconclusive differences as such. It is not necessary to significance-test every cell.

### W8. Joint training and one real sensor channel do not establish unseen-domain generalization

Table 6 evaluates a joint model on datasets **all represented in training**. It shows that joint training lowers Obj in all five domains. It does not test transfer to a held-out dataset or establish that the interaction prior, rather than a better human estimator or simply more training data, accounts for the gain. “Avoids negative transfer” also needs qualification: MPJPE and MPJRE worsen on **four of five** datasets, Root worsens on three, and BEHAVE HOI rises from 16.60 to 17.43 cm, even as all macro-means improve.

The IMHD² experiment is useful zero-shot **synthetic-to-real object-channel transfer**. It is not zero-shot transfer to IMHD² motions as a domain, and no benchmark tests simultaneous real body and object IMUs. This matters for the unconstrained wearable-capture motivation. Moreover, CVPR §3.4 calls the tracked point the *object IMU position*, whereas journal §3.4.1 calls it the *object center*. For an off-center sensor on a swinging object, the corresponding accelerations can differ substantially.

**Needed:** describe the real sensor's mounting transform, tracked point, world alignment, synchronization, and any calibration data. Give a paired synthetic-versus-real object-channel result on the same IMHD² test motions with fixed weights. Either report a genuinely held-out domain or rename Table 6 as multi-domain **in-domain** evaluation. For a deployment claim, supply a synchronized real seven-IMU test with practical initialization, or explicitly limit the claim to the sensing conditions tested.

## 5. Minor issues and numerical checks

- **Table 1:** From the displayed rows I obtain Obj **59.406 → 19.648** and HOI **42.572 → 13.004** cm. The quoted percentage reductions are ratios of macro-means; the *mean of the five percentage reductions* would instead be **59.8% and 63.5%**. The stated PAHOI “70% worse” HOI and the rounded **15%–28%** Root margins against Table 1 runners-up also check out.
- **Tables 3–5:** The quoted BEHAVE/IMHD² downstream differences, Table 4's **68.5%/70.8%**, and Table 5's **+5.34 cm Obj, +4.37 cm HOI, and 3.6× Jit.** are consistent with the entries. Retain the counterexamples: improved contact segmentation slightly *worsens* OMOMO and HODome HOI in Table 3. HODome Seg/Event F1 improve from 33.6/24.0 to 45.4/35.1, not approximately twofold.
- **Figs. 4–6:** The 15-NN gains of **0.13–0.21** and the annotated release-slope ranges match the plots. Specify whether nearest neighbors were computed in original feature space or t-SNE space, how subjects were excluded from both representation training and the probe, and how events were weighted. In Fig. 6 the last markers appear near **18%** on the flipped-frame axis, not 20%; distinguish the requested corruption rate from the realized one. The 8–9 cm cost of a one-second boundary deletion on OMOMO also illustrates why flicker is not universally worse.
- **Figs. 2, 3 and 9:** Fig. 2's caption puts binary \(c_t\) in a time interval; it is \(t\) that lies there. In Fig. 3, variable auto-zoom helps display detached objects but prevents visual comparison of physical distances across columns; floor shadows are not a grounding metric. Put “IMU-HOI + static hold” in the Fig. 9 legend itself.
- **Reimplementation:** §§3.3–3.5 need actual values for the anticipation horizon, loss weights, gate temperature/prior strength, locking and hysteresis thresholds, filter gains, reach quantiles, and velocity-difference stride. Specify what happens in all-static or no-contact windows in Eqs. (3), (7), and (9), and the fallback in Eq. (19) when no backward difference exists. Section 4.5.2 says hidden states reset “every \(W\) frames”; Algorithm 1 instead reinitializes at **each sliding window**, advancing by one frame, with older information in the stored state.
- **Tables 6–7 and speed:** The joint macro-means and the reported IMHD² **12.9%** Obj reduction check out. Table 7 supports the stated \(W=60\) ordering but not a general backbone ranking independent of horizon or endpoint. From the rounded counts, parameter and compute increases are about **25.6% and 27.3%**. The reported 12.1 ms/frame is evidence of adequate steady-state throughput on the specified desktop GPU, not end-to-end latency of 12.1 ms or exactly 0.33 s.

## 6. Questions for the authors

1. Did any monitoring window share a source recording, motion target, or subject with final test data? Which metric selected each stage and each baseline checkpoint?
2. How were the first velocities and contact state obtained on moving starts? Which methods actually use them? For DIP plug-ins, is the supplied root held fixed even when refinement is enabled?
3. Does the Table 1 IMU-HOI row implement the published log-prior gate and previous-fused-position update? What generates its object-motion channel in Table 3? Are plug-in weights shared across hosts or fitted separately?
4. How are segments, hand identity, onset versus release, and one-to-one event matching handled? What fraction of contact-active clips or events disappears after common timestamp trimming?
5. How were Fig. 10's perturbation events selected, how many independent recordings do they represent, and how was an equivalent perturbation implemented in each comparator?

## 7. Requested additional experiments and analyses

**Must-have**

1. Establish an independent selection/test protocol and rerun the principal table if necessary. Publish cohort, initializer, delay, scoring-mask, and aggregation details alongside paired uncertainty.
2. Bridge CVPR and journal protocols; compare the published tracker, its static-hold extension, and IMU-HOI++ on common inputs. Include a common frozen-host comparison, reporting Root as well as Obj and HOI.
3. Run targeted, matched interaction, state-feedback, and refinement controls as in W5 on representative short and long benchmarks. Separate practical from privileged initialization.
4. Replace the drift-bound inference with population-level horizon and terminal-error summaries. Document and validate active-contact labels. Report the paired IMHD² sensor-channel comparison, and narrow the generalization claims unless a held-out domain is tested.

**Nice-to-have**

- A simultaneous real seven-IMU capture across multiple mounts and moving starts; this would be more informative for deployment than another synthetic benchmark.
- A past-only anticipation probe, or one with prediction horizons demonstrably beyond all lookahead, and a flicker-versus-boundary test matched by the number and type of corrupted frames.
- Position the method against adjacent wearable HOI work such as *Interaction Replica* and *ECHO*, discussed in CVPR §2.2, while distinguishing their observation and geometry assumptions. An unfair cross-modality leaderboard is not necessary.

## 8. Scores and recommendation

| Criterion | Score |
|---|---:|
| Novelty | 3/5 |
| Technical soundness | 3/5 |
| Experimental evidence | 2/5 |
| Clarity | 3/5 |
| Significance | 4/5 |

**Recommendation: Reject and Resubmit.** I find the improvement in contact-anchored tracking credible enough to justify a resubmission. I do not find an independently selected, faithfully matched estimate of its magnitude, or evidence isolating several of the mechanisms presented as the journal contribution. Resolving the first two points could change the principal comparison rather than merely its exposition.

**Confidence: 4/5.** The equations, tables, and conference paper permit a direct audit; the remaining uncertainty concerns the actual selection cohorts and baseline implementations, which the manuscript does not identify.
