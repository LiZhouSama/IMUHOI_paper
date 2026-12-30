# Review (Reviewer 2)

## 1. Summary

The manuscript tracks full-body pose, root translation, object translation and hand/object contact state from six body IMUs and one object IMU, with no object mesh and a known initial state. A frozen pose backbone feeds three modules:
- an interaction-state module that combines pose features with inertial cues and factorises hand contact through object motion;
- a recursive object-state module that fuses left-hand FK, right-hand FK, bimanual, inertial and rest-hold candidates;
- a one-way refinement of pose, root and published object position.

The claimed contributions are these three modules plus a five-dataset full-sequence online evaluation. The headline results are 28.2% lower object error and 43.8% lower hand–object error than the conference system IMU-HOI, the lowest root error on every benchmark, and attachment to four external pose estimators.

## 2. Relation to the conference paper

**What is new.** The pose-first ordering, the pose encoder with transition supervision, the motion-conditioned contact, the rest and bimanual candidates, the state feedback and the refinement heads are new. So are two datasets, the full-sequence evaluation and the unseen-subject/object splits. The amount of new material is enough for a TPAMI extension.

**Is [23] described correctly?** Mostly, with two omissions that favour the new method:
- [23] §3.2 contains "a differentiable object-stationarity gate" that down-weights object velocity and spurious contact logits when the object is still. The manuscript never mentions it. It attributes drift at rest to IMU-HOI, whose position "follows the integrated velocity whenever no hand is in contact" (p. 2).
- §3.4.1 presents Eq. (8) as going "beyond the per-expert offset supervision of IMU-HOI". But [23] §3.5 already lists "an HOI error term that directly supervises the hand–object relative pose" and a position loss on the object translation.

**Is the comparison fair?** Table 2 is a clearly labelled system-level comparison, and its IMU-HOI rows match Table 2 of [23] exactly. Table 1, the source of the headline numbers, is less convincing (W2).

## 3. Strengths

- Table 1 gives IMU-HOI the same frozen pose backbone, which removes the most obvious confound.
- Table 2 adds a comparison under the old protocol and reports the OMOMO Obj result that does not improve (11.69 vs 11.31 cm).
- The non-learned "Prior-Fused FK-Latch" reference (Table 6) and the perturbation test (Fig. 10) are informative and uncommon in this literature.
- HOI improves on all five datasets under Table 1 and on all three under Table 2.
- The arithmetic is largely reliable. The macro averages and nearly all percentages I recomputed agree with the text.

## 4. Major weaknesses

### W1. The pose-prior contribution is never isolated, and the contact comparison is confounded by lookahead

**Location:** contribution 1; §3.1; §4.1.3; §4.3; Table 4; Fig. 5.

**Evidence:**
- IMU-HOI is evaluated with "its causal velocity/contact" networks. In IMU-HOI++, "the first two modules read the full buffer [t − W + 1, t + D]", with D = 10.
- Event F1 accepts matches "within ±10 frames", which equals the extra lookahead.
- No experiment removes b_t, the endpoint loss, the anticipation loss or the factorisation of Eq. (2).

**Problem:**
- Table 4 changes pose input, future context, auxiliary losses, output structure and training schedule all at once.
- Fig. 4(a) only shows that a feature trained with contact labels separates contact classes better than its raw input.
- IMU-HOI on BEHAVE has frame F1 of about 78 but Seg of 7.8. This is fragmentation that a simple hysteresis or median filter within the same 10-frame delay might largely remove. No such control is given.
- Contribution 1 claims to "substantially improve boundary timing". Yet the hand-onset slope ratios in Fig. 5 are 1.0×, 0.9× and 1.4×, and the text discusses only the release slopes.
- With the new object module fixed, the new interaction module lowers mean Obj by 9.9% and HOI by 4.5% (Table 5: 28.61→25.77 and 17.28→16.50).

**Why it matters:** this is the first claimed contribution, and the evidence does not attribute the gain to whole-body pose.

**Smallest fix:**
- NEW: (a) IMU-HOI contact with matched lookahead, and with a D-frame filter on its stored probabilities; (b) IMU-HOI++ without b_t at equal lookahead; (c) IMU-HOI++ without the two transition losses. Report Table 4 metrics and Obj/HOI for each.

**Confidence:** high.

### W2. The headline improvement is measured against a re-hosted IMU-HOI that may be handicapped

**Location:** abstract; §4.1.3; Table 1; §4.4.4.

**Evidence:**
- IMU-HOI is retrained "under the same W = 60 schedule" and run "through the same (W, D) sliding-window engine". The old-protocol experiment uses "120-frame training windows".
- [23] describes its network as "a lightweight causal RNN that performs a single feed-forward pass per step".
- §4.4.4 reports that perturbations in IMU-HOI "re-enter the FK initializers once the sliding window crosses t_p", which produces echoes.
- On PAHOI, IMU-HOI (17.34 / 21.36 cm) is worse than plain IMU-only integration (15.76 / 20.18 cm, Table 6).

**Problem:**
- The echoes are created by re-initialising every window. A causal RNN streamed with a persistent hidden state would not have them.
- A baseline worse than its own inertial branch suggests a training or hosting failure. PAHOI supplies 24% of the summed Obj gain. Without it the reductions are 24.7% (Obj) and 38.4% (HOI).
- The manuscript does not say whether the stationarity gate of [23] is active. This bears directly on the rest-phase results and on Fig. 9(d).
- The introduction says IMU-HOI "degrades markedly" on long sequences. On IMHD² its errors are lower in Table 1 (33.68 / 22.64) than in Table 2 (43.97 / 43.39). Backbone and noise also differ, so neither table supports the statement.

**Why it matters:** 28.2% and 43.8% appear in the abstract, introduction and conclusion.

**Smallest fix:**
- NEW: one additional Table 1 row with IMU-HOI streamed statefully over full sequences, using its original training window and stationarity gate.
- TEXT: state which components of [23] were kept.

**Confidence:** medium-high. The protocol difference is certain; its size is unknown.

### W3. The ablations for object state and refinement bundle mechanisms and lack a control

**Location:** Table 6; §4.4.1; Table 3; §4.2.2; Table 7.

**Evidence:**
- "w/o state feedback & constraints" omits all of §3.4.2: the feedback vector z_t, the rest-hold candidate, the bimanual closure and apparently the temporal filter.
- That variant still reaches 21.41 cm mean Obj, against 26.84 for IMU-HOI and 19.28 for the full model. So 5.4 of the 7.6 cm gain remains without the "persistent state" mechanism.
- Refinement is only switched on or off.

**Problem:**
- The rise in pre-grasp static error "from < 1 cm to 13.8–23.2 cm" is what one expects from deleting the rest candidate. It says nothing about autoregressive feedback, the mechanism the paper emphasises.
- For refinement, any extra trained correction head might improve a weak host. The largest pose gain is on DIP* (7.82→6.28 cm). Without a head that lacks object inputs, "object-aware" is untested.
- On the authors' own backbone, refinement changes Pos by at most 0.07 cm and mean HOI from 13.01 to 13.00 cm.
- On BEHAVE Unseen-S, Root gets worse (17.19→17.73 cm). IMU-HOI uses the unrefined shared backbone, so refinement is the likely cause. The text reports only the Obj and HOI gains there.

**Why it matters:** contributions 2 and 3 rest on these tables.

**Smallest fix:**
- NEW: remove z_t, p̂^S and p̂^B one at a time; add a refinement head with object inputs zeroed.
- REPORT: a table of the regime-wise errors now quoted only in prose.
- TEXT: acknowledge the BEHAVE Root regression.

**Confidence:** high.

### W4. On the only real-sensor data the object gain is small, and the noise model does not support the realism claim

**Location:** abstract; §4.1.1; Tables 1, 4 and 5 (IMHD²).

**Evidence:**
- IMHD² Obj falls from 33.68 to 31.71 cm (5.8%), Root by 5.9%, and M-F1 moves from 70.1 to 70.2. HOI does improve, by 28.4%.
- In Table 5, each new module alone makes IMHD² Obj worse than IMU-HOI: 36.96 cm (+9.7%) with the new object module and 41.12 cm (+22.1%) with the new interaction module.
- The orientation random walk is 0.01°/√s, which accumulates to about 0.08° after 60 s.

**Problem:**
- §4.2.1 quotes the BEHAVE and HODome percentages and the small synthetic-to-real shift, but not the 5.8%.
- The simulated heading is nearly drift-free, yet the text says the noise terms "capture realistic mid-tier MEMS IMU drift over minute-long tracking", without a reference. Magnetic disturbance and soft-tissue motion are absent.
- All body IMU data are synthetic. §4.1.1 and the conclusion disclose this; the abstract does not.

**Why it matters:** the paper claims practical capture in everyday environments, and this is where evidence is thinnest.

**Smallest fix:**
- TEXT: state the 5.8% and the synthetic body IMUs where the transfer claim is made.
- REPORT: IMHD² results with synthetic object IMUs for IMU-HOI and IMU-HOI++.
- NEW: a small recording with seven real IMUs and reference positions. If that is impossible, a sweep over heading drift of several degrees per minute.

**Confidence:** high on the numbers; medium on how much real body IMUs would change the ranking.

### W5. Long-horizon stability has no aggregate evidence, and no main table carries uncertainty

**Location:** contribution 2 ("suppress long-horizon drift"); Figs. 7 and 8; Tables 1–8.

**Evidence:**
- Error over time is shown for one 47.3 s sequence. There the IMU-HOI++ cumulative mean is still rising at the end (30.4 cm). The BEHAVE panel of Fig. 8 shows only the "initial 8 s loop".
- The number of test sequences behind Table 1 is not given.
- Bootstrap intervals are provided for Figs. 5 and 6 only. No repeated training runs are mentioned.

**Problem:**
- Sequence means do not show whether error is bounded or growing, and a cumulative mean hides the current error.
- Several claims rest on small gaps: 32.12 vs 31.71 cm (Table 6, IMHD² Obj) and 16.71 vs 16.30 cm (BEHAVE Root). Statements such as "outperforms both variants on every benchmark and metric" need intervals.

**Why it matters:** minute-long stability is the stated motivation for the extension.

**Smallest fix:**
- REPORT: test-sequence counts, paired sequence-bootstrap intervals for the key differences, and Obj/HOI/Root by elapsed-time bin over all long sequences. Stored rollouts suffice.
- NEW: three training seeds for IMU-HOI and IMU-HOI++.

**Confidence:** high.

### W6. The generalisation evidence is weaker than stated

**Location:** §4.5.1; Table 7; §4.1.1.

**Evidence:**
- The HOI gain over IMU-HOI is 33.8% on Unseen-S (seen objects) and 14.4% on Unseen-O.
- Between those strata, HOI rises by 3.30 cm (+33%) for IMU-HOI++ but only 0.39 cm for IMU-HOI.
- All sequences use "a neutral zero-shape template".

**Problem:**
- The pattern is consistent with part of the HOI gain coming from object-specific offsets learned under object overlap. The headline numbers use exactly such overlapping splits. The strata also differ in subjects, so this is a suspicion, not a proof.
- Unseen objects are tested only on short OMOMO clips, never on a minute-long dataset.
- With one body shape for everybody, "unseen subject" tests new motion style but not new limb lengths. The manuscript does not say so.

**Why it matters:** mesh-free operation is attractive mainly for new objects and new users.

**Smallest fix:**
- NEW: an object-held-out split on BEHAVE or HODome.
- TEXT: report the 33.8% to 14.4% drop and define what Unseen-S covers.

**Confidence:** high on the numbers; medium on the interpretation.

## 5. Minor issues

1. §4.2.1: Root "13%–30% below the strongest external baseline". From Table 1 I obtain 15.4%–29.6%.
2. Abstract: "lowest root translation error on every benchmark" needs the conclusion's qualifier "among translation-estimating methods", since DIP* receives ground-truth root.
3. §3.6.2: frames 0–59 are emitted only after the 70-frame buffer fills, so frame 0 waits about 2.3 s. That is about 35% of a median OMOMO clip and 30% of a PAHOI clip. State whether these frames enter the averages, and qualify "fixed-latency" for these two datasets.
4. §4.1.3: external baselines follow their "official 30 fps online architecture". Published descriptions give TransPose 5 future frames at 60 Hz (about 83 ms). List lookahead and frame rate per method in Table 1.
5. Table 3 has no X* + IMU-HOI rows, although [23] (Table 4) reported that plug-in. The added value over the old plug-in is therefore unknown.
6. The modules "attach directly" (p. 2), but Stages II–IV are retrained for each host (§4.2.2). Say so in the abstract or introduction.
7. §4.3.4: premature truncation and flicker are said to cost "5.6–9.4 cm". In Fig. 6, a 30-frame early release on BEHAVE costs about 3.1 cm, less than a 30-frame late release (about 4.0 cm).
8. §4.4.1 blames "brief online misclassifications" for the poor hybrid (38.82 cm), yet Table 4 shows the new contacts are more accurate. A likelier cause is an interface mismatch: contact is zero for a held but motionless object, which sends IMU-HOI's three-branch prior to velocity integration. State whether the hybrids were retrained.
9. §4.2.1: pose "closely matches" GlobalPose*. MPJPE is 8%–12% higher on four datasets.
10. §2.3 promises "segment-level continuity". On long datasets Seg is 37–45% and Evt 23–35%. Give the absolute values next to the ratios.
11. §4.4.4: median r is "below 0.10 within 0.15–0.17 s", but the HODome curve in Fig. 10(a) returns to about 0.11 near 0.3 s.
12. Table 6: jitter is missing for IMU-HOI and ground truth.
13. Mean IMU-only Obj (192.5 cm) is about twice that of GlobalPose* (99.5 cm), although both integrate a learned velocity. Explain.
14. Not specified: the contact and motion label thresholds, the prediction threshold, the filter producing x_s(t), the terms of L_ref, training length, and where the object IMU sits.
15. §4.5.2: joint training is "matching" on OMOMO and BEHAVE, but OMOMO Root rises 9.7% and BEHAVE HOI 4.8%.
16. "Reciprocal" refinement is described in §3.5 as a "one-way output readout". Align the wording.

## 6. Questions to the authors

1. [23] outputs left/right contact and object velocity, not an object-motion probability. How were M-F1, J-Acc and the motion curves of Fig. 5 obtained for IMU-HOI? Was it trained on the same "active contact" labels?
2. How can IMHD² have M-F1 = 70.2 with L-F1 = 90.6, R-F1 = 96.1 and J-Acc = 82.2, when contact implies motion by definition? If pooled over frames, these values limit true object motion to at most about 39% of frames. Fig. 4 nevertheless reports "minimal non-contact" on IMHD². Is this an effect of averaging per sequence?
3. Was the stationarity gate of [23] active in the Table 1 baseline?
4. What are Obj and HOI with ground-truth contact? These runs exist for Fig. 6, but only increases are plotted. HOI stays near 16 cm on all long datasets whichever module is changed, so readers need to know the floor.
5. The published description of PA-HOI says its trackers contain IMUs. Are those streams unavailable, or could they provide a second real-sensor test?

## 7. Scores

| Criterion | Score |
|---|---|
| Novelty | 3 |
| Technical soundness | 3 |
| Experimental evidence | 2 |
| Clarity | 3 |
| Significance | 3 |

**Recommendation: Major Revision.** The system probably is better than its predecessor. The present experiments do not show which contribution is responsible, or that the headline margin survives a natively run baseline.

**Confidence:** 4.

## 8. One sentence each

**Most likely reason for rejection:** the claimed mechanisms are not isolated, and the headline margin depends on a re-hosted baseline with less future context, while evidence from real sensors is limited to one dataset with a 5.8% object gain.

**Strongest reason to accept:** hand–object error falls clearly on every dataset and under two different protocols, within a complete and practically relevant online system that few others have attempted.

## 9. Access statement

**Manuscript files opened:**
- extracted text of all 19 pages (reading order);
- page images 6–9;
- all ten figure crops and all eight table crops.

**Conference files opened:**
- the paper text except the later part of its reference list;
- the full supplementary text;
- page image 6.

I did not open the PDFs directly or the `_layout` text files. I created no files in the review directory.

**Web queries (three, all generic):**
1. TransPose online inference, future frames and latency.
2. The PA-HOI dataset and its inertial/optical capture.
3. HOI datasets with real body-worn and object-mounted IMUs.

I relied on search summaries, not the full papers.

Sources:
- [TransPose](https://arxiv.org/pdf/2105.04605)
- [D-BRANN](https://doi.org/10.3390/electronics15215112) (60 Hz figure for TransPose)
- [PA-HOI](https://arxiv.org/pdf/2508.06205)