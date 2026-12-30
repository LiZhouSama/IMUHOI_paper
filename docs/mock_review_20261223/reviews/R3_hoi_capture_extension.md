# Review: IMU-HOI++ (Reviewer 3)

## 1. Summary

The manuscript tracks full-body pose, root translation, object translation and hand-contact/object-motion states from six body IMUs and one object IMU. It uses no camera or mesh, a known initial state, and 0.33 s lookahead.

It extends the authors' CVPR 2026 IMU-HOI in three ways:
- **Interaction state:** contact is inferred after pose reconstruction, with transition supervision and motion-conditioned hand attribution.
- **Object state:** the fused position is fed back to the offset experts and the gate, with rest-hold and bimanual candidates.
- **Human refinement:** a residual readout corrects pose and root using the object.

Evaluation covers five datasets with full-sequence online inference. Mean object error falls from 26.84 to 19.28 cm and hand–object error from 23.12 to 13.00 cm. Further studies cover four plug-in hosts, unseen subjects and objects, joint training, and perturbation recovery.

## 2. Relation to the conference paper

**What is new.** Pose-first ordering, transition losses, an explicit object-motion channel, state feedback to experts and gate, rest-hold and bimanual candidates, the refinement readout, two datasets, and segment/event metrics. This is enough for a TPAMI extension in principle.

**Is the conference method described correctly?** Mostly. The problems are:
- **Omission.** Conference Sec. 3.2 has "a differentiable object-stationarity gate" that down-weights object velocity "and spurious contact logits when the object IMU indicates near-zero motion". The manuscript never mentions it, although it is the direct precursor of Eq. (2) and of rest-hold.
- **Wording.** "Feedback-free three-branch fusion" (p. 10) is too strong. Conference Eq. (7) already propagates the previous *fused* position. Page 4 states it correctly: the FK experts and gate lack feedback.

**Is the comparison fair?** Not yet; see W1.

**Literature.** I found no other published method with body IMUs plus one object IMU and no camera. The description of IMU4D matches its current arXiv version.

## 3. Strengths

- Full-sequence online evaluation with Seg-F1 and Event F1 exposes fragmentation that frame-wise F1 hides (IMHD² L-F1 89.9 vs. Seg 7.7 for IMU-HOI).
- Table 5 reports an unfavourable hybrid (38.82 vs. 34.31 cm) rather than hiding it. Table 2 likewise reports a loss on OMOMO.
- The perturbation study (Fig. 10) tests the state mechanism directly. A 20 cm offset contracts below r = 0.10 within 0.17 s in contact, and to 0.05–0.14 by 3 s after contact resumes.
- Table 3 separates host drift from local hand–object error, using four hosts, a "w/o Ref." row and a ground-truth-root host.
- Table 6 includes non-learned references driven by the same contact outputs. The full model beats both learned ablations in every cell.

## 4. Major weaknesses

### W1. The retrained IMU-HOI baseline is not the published method, and the differences favour IMU-HOI++

**Location:** Sec. 4.1.3 (p. 9); Tables 1, 4, 5; Sec. 4.4.4 and Fig. 10; conference Sec. 3.5 and supplementary Table 1.

**Evidence:**
- **No joint fine-tuning.** The baseline uses "the identical frozen Stage I human motion backbone". The published method ends with joint fine-tuning of its human and object stages, which a frozen backbone excludes. Its own supplement shows that removing this stage raises Obj by 16.4% (OMOMO), 11.7% (IMHD²) and 17.5% (BEHAVE). IMU-HOI++ keeps its own Stage IV.
- **No contact lookahead.** The baseline has "causal velocity/contact" RNNs. The IMU-HOI++ pose and object-motion encoders read 10 future frames. Event F1 tolerance is also ±10 frames.
- **Window resets.** The baseline's FK branches "read only the 59-frame-old window-start state", which produces the "echoes" in Fig. 10. The conference paper describes no such initializer; its FK heads take hand kinematics and object orientation. Page 10 confirms it processed clips "in a single pass".
- **Collapse on PAHOI.** The gate "collapses onto its open-loop inertial branch" (17.34 cm, worse than IMU-only at 15.76), although baseline contact F1 there is 93.2/94.1. Without PAHOI the mean reductions are 24.7% and 38.4%, not 28.2% and 43.8%.

**Problem:** The headline numbers mix new ideas with a weakened baseline. Table 2, which uses the released model, partly answers this. There the HOI gain holds, but OMOMO Obj is 3.4% *worse* (11.69 vs. 11.31). Table 2 is also a system-level comparison with a different human module.

**Why it matters:** The abstract's main claim is the improvement over IMU-HOI.

**Smallest fix (NEW):** Add one IMU-HOI row to Tables 1 and 4 with recurrent state carried across the sequence, its joint fine-tuning stage restored, and the same 10-frame contact lookahead. Explain or repair the PAHOI run.

**Confidence:** high on the differences; medium on their size.

### W2. The gains are not attributed to the mechanisms claimed as contributions

**Location:** Contributions 1–2 (p. 2); Tables 4–6; Fig. 4(a); Sec. 4.3.3.

**Evidence:**
- **Contribution 1 has no component ablation.** No experiment removes b_t, L_end/L_ant, the factorization in Eq. (2), or the lookahead. Table 4 compares two complete systems that differ in all four. Yet p. 13 says clean termination "stems directly from our pose-prior-guided interaction module".
- **Fig. 4(a) does not isolate it.** It compares raw kinematics with a feature trained on contact labels, so better class separation is expected.
- **Downstream effect is small.** In Table 5 the object module alone gives 93% of the HOI reduction (27.02→17.28, of 27.02→16.50). On HODome, Seg rises from 5.9 to 45.4 while HOI goes from 16.61 to 16.66.
- **Contribution 2 explains a minority of the gain.** Without Sec. 3.4.2 the model still reaches 21.41/15.31 cm, keeping 72% (Obj) and 77% (HOI) of the improvement over IMU-HOI. Without Sec. 3.4.1 it keeps 78% and 93%.

**Problem:** Most of the improvement survives removal of either named mechanism. The remainder may come from lookahead, training, or W1.

**Why it matters:** The journal contribution is these mechanisms, not only the final system.

**Smallest fix (NEW):** Ablate contribution 1 with four rows (no b_t; no L_end/L_ant; no Eq. (2) factorization; no lookahead), reporting Seg, Evt, Obj and HOI. Add one row removing Secs. 3.4.1 and 3.4.2 together.

**Confidence:** high.

### W3. Real-sensor evidence is thin, and the gain is smallest where it exists

**Location:** Abstract; Sec. 4.1.1; Tables 1, 3, 4 (IMHD²); Fig. 4 caption; Conclusion.

**Evidence:**
- Only IMHD² has a real object IMU, and its body IMUs "remain synthesized". No sequence uses a real 6+1 setup.
- On IMHD², Obj improves by 5.8% (33.68→31.71), or 2.5% before refinement (32.85). HOI does improve, by 28.4%.
- Object-motion F1, which gates Eqs. (2) and (6), is unchanged on real data: 70.1→70.2.
- IMHD² has "minimal non-contact" (Fig. 4), so it barely tests grasp–release switching.
- Orientation noise is a 1° offset plus 0.01°/√s random walk, about 0.08° after 60 s, and is called "realistic". GlobalPose [17] reports real IMU orientation errors of about 8.6° and 12.1° on TotalCapture, depending on calibration.
- Eq. (1) and the FK lever arm assume a shared heading between the forearm and object sensors.

**Problem:** The conclusion concedes that full real validation "remains essential", and the +1.12/+1.27 cm synthetic-to-real shift is useful. Still open are sensitivity to realistic relative heading error and whether 1.97 cm on IMHD² is reliable. Table 1 gives neither test-sequence counts nor intervals.

**Why it matters:** The motivation is wearable capture "in unconstrained environments".

**Smallest fix:**
- NEW: sweep relative heading offset and drift between object and forearm IMUs up to published real-sensor levels. A small real 6+1 recording would be far stronger.
- REPORT: test-sequence counts and paired bootstrap intervals for Table 1.

**Confidence:** high.

### W4. The evidence for interaction fidelity and long-horizon stability is selective

**Location:** Figs. 3, 7, 8, 9; Secs. 4.2.3, 4.4.2, 4.4.3; Sec. 4.1.1.

**Evidence:**
- **Unrepresentative windows.** Mean HOI on the minute-long datasets is 16.2–16.7 cm. Fig. 9 shows IMU-HOI++ windows at 2.5–6.9 cm. Fig. 8 shows BEHAVE and HODome at 8.9 and 13.9 cm Obj, against dataset means of 21.37 and 24.24. No selection rule is given.
- **No failures of the proposed method.** "Failure-Case Analysis" shows only IMU-HOI failures "resolved by IMU-HOI++".
- **Fig. 7 hides late error.** It plots a *cumulative mean*. Digitizing the curve gives an average error of about 70 cm for IMU-HOI++ over the last 3.7 s, about the same as IMU-HOI (68 cm). The pelvis-anchored renderings conceal this.
- **Altered ground truth.** Bodies are replaced by a "neutral zero-shape template" while objects keep their real size. This shifts the palms relative to the object, and both the HOI targets and the contact labels are computed on that body. The size of the shift is not reported.
- **Non-hand interaction.** The data include "sitting", but moving objects without palm contact fall into the "unheld" regime. Their share and error are not given.

**Problem:** "Coherent palm–object coupling" and suppressed long-horizon drift are shown on favourable windows.

**Why it matters:** Readers cannot judge typical quality for the named applications (ergonomics, robot learning).

**Smallest fix (REPORT):**
- Instantaneous Obj and HOI against elapsed time over all minute-long sequences.
- Median and worst-decile examples of IMU-HOI++.
- A per-regime table with frame shares.
- Palm-to-surface distance before and after shape normalization.

**Confidence:** high on selection and Fig. 7; medium on the impact of shape normalization.

### W5. "Object-aware" and "reciprocal" refinement is not demonstrated

**Location:** Contribution 3; Sec. 3.5, Eq. (12); Tables 3 and 7.

**Evidence:**
- On the authors' own backbone, pose changes by 0–0.07 cm. Mean HOI goes from 13.01 to 13.00 cm, and BEHAVE HOI worsens (16.57→16.61).
- Root improves by 20–21% on 6 s clips but only 2.5–6.2% on minute-long data.
- On unseen BEHAVE subjects, Root is *worse* than the unrefined IMU-HOI backbone (17.73 vs. 17.19). The text omits this and says "Similar gains hold".
- Pose gains are largest on the weakest host (DIP* on HODome, 7.82→6.28), as a generic second-pass corrector would also produce.
- The text says discrepancy "against a stationary … object exposes horizontal root slip". At rest p_m→0, so p_s and the hand weights vanish and ν_t ≈ 0. Eq. (12) then disables the correction.

**Problem:** No control shows that object information, rather than extra trained capacity, produces the gain.

**Why it matters:** This is one of three method contributions, and it underlies the abstract's root claim.

**Smallest fix:**
- NEW: retrain the refinement heads with object inputs removed, on the own backbone and one external host.
- TEXT: correct the stationary-object rationale, state the BEHAVE regression, and scope "lowest root translation error on every benchmark" to the sequence-level split.

**Confidence:** high.

### W6. The novelty boundary with the conference paper is not disclosed precisely

**Location:** Abstract; contribution 4 (p. 2); Secs. 3.3, 4.2.2, 4.5.2.

**Evidence:**
- The plug-in property is presented without saying that conference Table 4 already showed it for DIP, TransPose and GlobalPose, three of the four hosts here. The conference abstract already claims extension "from isolated humans to full human–object interaction".
- Merged-dataset training appeared in the conference supplement, though trained on train and test data together.
- The stationarity gate is omitted (Section 2).
- Table 3 compares each host only with velocity integration, not with the conference fusion on that host.

**Problem:** Readers will credit the extension with results already published.

**Why it matters:** TPAMI requires an explicit account of what an extension adds.

**Smallest fix:**
- TEXT: a short inherited / modified / new table covering method and experiments, including the stationarity gate.
- NEW: conference fusion on at least one external host in Table 3.

**Confidence:** high.

## 5. Minor issues

1. **p. 10:** Root is "13%–30% below the strongest external baseline". Table 1 gives 15.4%–29.6%.
2. **p. 10:** "unconstrained gating" contradicts p. 7, where the IMU-HOI gate is "biased by a contact prior".
3. **Table 4, IMHD²:** M-F1 of 70.2 is hard to reconcile with J-Acc 82.2, hand F1 of 90.6/96.1 and "minimal non-contact", if F1 is for the positive class. Define the averaging.
4. **Sec. 4.4.1:** "13.8–23.2 cm", "∼4 cm", "+8.5 and +24.6 cm" appear in no table (REPORT).
5. **Sec. 4.1.1:** Missing details are the contact and motion label thresholds, the virtual object-IMU position, and the frame alignment of the real IMHD² object IMU (REPORT).
6. **p. 13:** Posture awareness "eliminates false-positive chatter", yet Fig. 4(b) shows an IMU-HOI++ right-hand false positive at about 11.6–12.8 s.
7. **Sec. 4.3.3:** The text reports release slopes only. Fig. 5 onset slopes are 1.0× (OMOMO) and 0.9× (BEHAVE), which bears on "substantially improve boundary timing".
8. **p. 16:** "only a 2–3 cm" unseen-object gap. Unseen-O vs. Unseen-S is 1.99 cm Obj but 3.30 cm HOI.
9. **Table 7:** The held-out "categories" have close relatives in OMOMO (large box/small box, floor lamp/clothes stand). Leave-one-dataset-out testing would support "transferable" better.
10. **p. 16:** Joint training is "matching" on OMOMO and BEHAVE, but OMOMO Root rises 9.7% and BEHAVE HOI 4.8%.
11. **Abstract, p. 1:** "Over minutes of capture". Median test durations are at most 60.7 s.
12. **Table 5:** State whether the hybrids were retrained or only swapped at inference.
13. **Related work:** Add on-body calibration and magnetic robustness (Transformer IMU Calibrator, SIGGRAPH 2025; MagShield, ICCV 2025) and body-shape effects (Shape-aware Inertial Poser, SIGGRAPH Asia 2025). They bear on the shared-heading and zero-shape assumptions.
14. **Initial state:** Fig. 10(b) suggests tolerance to object-position error in S₀. Say so, and report one run with perturbed S₀.
15. **Title:** "IMU-HOI++" alone does not describe the problem.

## 6. Questions to the authors

1. Does the retrained IMU-HOI include the stationarity gate, contact calibration and any joint fine-tuning? Is the window-start FK initializer in the released code, or was it added for the sliding-window engine?
2. Is the PAHOI gate collapse reproducible across seeds, and what are the mean gate weights during confident contact?
3. How much of the Table 4 gain remains when IMU-HOI++ contact inference is strictly causal?
4. Without object inputs, how much of the root improvement in Table 3 remains?
5. On IMHD², how many test sequences and release events are there, and is the 1.97 cm Obj difference outside a paired 95% interval?

## 7. Scores

| Criterion | Score |
|---|---|
| Novelty | 3 |
| Technical soundness | 3 |
| Experimental evidence | 2 |
| Clarity | 3 |
| Significance | 3 |

**Recommendation: Major Revision.** The problem is worthwhile and the system probably improves on its predecessor. The size and cause of that improvement are not yet established.

**Confidence:** 4

## 8. Decisive points

**Most likely reason for rejection:** the headline gain is measured against a re-implemented IMU-HOI without its joint fine-tuning or contact lookahead, and no ablation ties the gain to the claimed mechanisms.

**Strongest reason to accept:** it is the most complete study so far of camera-free, mesh-free human–object tracking with one object IMU, with consistent hand–object gains on five datasets and under the original conference protocol.

## 9. Access statement

**Files opened**
- Manuscript: reading-order text of all 19 pages; all 8 table and 10 figure crops; page images 6, 7, 8, 9 and 14. I did not open the PDF itself or the `_layout` text files.
- Conference paper: full text of paper and supplement; page image 4.
- Python was used for arithmetic and to digitize Fig. 7, so those values are approximate. I created no files.

**Web searches (11, generic or about published work)**
- Sparse body and object IMU interaction capture
- Wearable inertial human–object reconstruction
- IMU4D
- Object-mounted IMU tracking with hand kinematics
- Sparse IMU capture with carried objects
- Body and object IMU datasets
- Long-horizon inertial translation drift
- Heading drift and magnetic disturbance
- Transformer IMU Calibrator
- OMOMO object list
- Contact-aided object tracking with rest updates

**Pages read**
- [IMU4D](https://arxiv.org/abs/2604.21926)
- [ECHO](https://arxiv.org/abs/2508.21556)
- [GlobalPose](https://arxiv.org/html/2505.05010) (source of the 8.6°/12.1° figures)
- [Shape-aware Inertial Poser](https://arxiv.org/abs/2510.17101)
- A third-party page for arXiv 2611.36562, which returned only a title

**Not read in full:** [MagShield](https://openaccess.thecvf.com/content/ICCV2025/papers/Shao_MagShield_Towards_Better_Robustness_in_Sparse_Inertial_Motion_Capture_Under_ICCV_2025_paper.pdf) (access refused) and [Transformer IMU Calibrator](https://github.com/zuocx1996/tic) are known to me only from search summaries. The I'M HOI PDF failed to load, so I could not check how the IMHD² object IMU was mounted.

No manuscript title, text, number or figure was sent to any external service.