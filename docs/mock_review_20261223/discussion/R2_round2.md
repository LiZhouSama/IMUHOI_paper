# Discussion statement, Reviewer 2

I did not reopen the files; this rests on my first reading and the verification note.

## A. Corrections to my own review

**Softened**
- **W2, echoes.** I wrote that a statefully streamed IMU-HOI "would not have them". That is plausible but not shown (X7).
- **W2, "original training window".** The 120-frame window is not documented in [23] (C10). The authors should state its source.
- **W4, Table 5 on IMHD².** "Each new module alone makes Obj worse" holds for the hybrids as run. Retraining and refinement status are unknown (N17), so it does not establish the modules' intrinsic value.
- **W4, seven-IMU recording.** Desirable, not a condition. §4.1.1 and the conclusion disclose the gap (P5).
- **W6, object-held-out split.** Scoping the claim in the text is enough.
- **Strengths and Section 8, "two protocols".** Equivalence of the Table 2 metrics with [23] is not shown (C6).

**Strengthened**
- **W1.** If the hybrids are unrefined, the interaction module contributes 1.94 cm Obj, not 2.84 (N17). I also missed that Stage IV trains the interaction module through the object loss, so §4.3.3 cannot exclude "downstream trajectory supervision".
- **W2.** I missed that the baseline lacks the joint human/object fine-tuning of [23] (C2). In the supplement of [23], omitting that stage raises Obj by 12–18%.
- **W3.** Without adaptive fusion, 78% (Obj) and 93% (HOI) of the gain remains (N5).
- **W5.** In Fig. 7, the instantaneous error over the last 10 s is 48.8 cm for IMU-HOI++ and 46.0 cm for IMU-HOI (N9). It is one sequence, but the only one offered.
- **Minor issue 14 becomes major.** The undefined x_s(t), label thresholds and training details (N16, N25) prevent reproduction.

**Withdrawn:** none.

## B. Other reviewers' major weaknesses

**Reviewer 1**
- **W1, W3:** agree. The Fig. 10 argument (N18) is correct, although §4.4.4 states a narrower purpose.
- **W2:** agree, except that disabling refinement in all Table 5 rows needs no retraining, because refinement is output-only (§3.5).
- **W4:** agree with changes. Reporting how orientation error enters gravity compensation comes first. The coupled test is needed only if the two were corrupted independently.
- **W5:** mathematically right, but a matter of wording (X4, X6). It should not weigh on the decision.
- **W6:** right on equivariance (N21), and a TEXT correction suffices. The human-only control is the substantive part.
- I disagree with "consistent, sizeable object … improvements": IMHD² Obj improves by 5.8%, or 2.5% before refinement.

**Reviewer 3**
- **W1:** agree, and it is stronger than my version. Table 2 and the common-host comparison (P1) show that a gain exists; its size against the full recipe of [23] is open.
- **W2:** agree, except for the row removing §§3.4.1 and 3.4.2 together, which adds little.
- **W3:** agree. A heading-error sweep is useful but not decisive.
- **W4:** agree with changes. The comparison with 16 cm is wrong for Fig. 9(a)–(c), which are OMOMO clips (X1). "Objects keep their real size" is not stated in the manuscript (X2). The points on Figs. 7 and 8 stand.
- **W5:** agree. The observation that ν_t vanishes at rest (Eq. 12) contradicts the stationary-object rationale in §3.5; I missed it.
- **W6:** agree, but TEXT is sufficient.

**Reviewer 4**
- **W1–W3, W5:** agree. An appendix is an acceptable place for most of this material.
- **W4:** agree with changes. Documentation is necessary but does not replace a run with the full recipe of [23].
- **W6:** agree, with one addition: temporal context must also be matched for IMU-HOI, whose contact network is causal (§4.1.3).
- The recorded object-IMU benchmark is not a strong reason to accept as far as Obj is concerned; its HOI gain (28.4%) is.

## C. Decisive issues

1. **The interaction gain is not attributed to pose or transition supervision, and lookahead is confounded.**
   - Change: on two long datasets, IMU-HOI++ without b_t, IMU-HOI++ without the transition losses, and IMU-HOI contact with matched 10-frame lookahead. Report Seg, Evt, Obj and HOI.
   - Tag: NEW. Acceptable without it: **no**.

2. **The headline baseline is not the full method of [23].**
   - Change: one full-sequence IMU-HOI row with joint fine-tuning and the stationarity gate, plus a description of its motion output, window initialisation and PAHOI behaviour.
   - Tag: NEW, with REPORT for the description. Acceptable without it: **no**.

3. **The estimator and protocol cannot be reproduced.**
   - Change: equations for x_s(t), the window-step and startup procedure, label and decision thresholds, F1 conventions, loss terms, training schedule, and the Table 5 configuration.
   - Tag: REPORT. Acceptable without it: **no**.

4. **Long-horizon stability and small differences lack population evidence.**
   - Change: instantaneous Obj, HOI and Root by elapsed-time bin over all long sequences, test-sequence counts, and paired bootstrap intervals. State the 5.8% IMHD² Obj gain in the text.
   - Tag: REPORT. Acceptable without it: **no**.

5. **State feedback and "object-aware" refinement are not isolated.**
   - Change: remove only z_t, and retrain the refinement without object inputs.
   - Tag: NEW. Acceptable without it: **yes**, but only if the claims are narrowed to the bundled mechanism and to a learned refinement whose object dependence is untested.

## D. What the authors should not do

- A full factorial ablation, or removing §§3.4.1 and 3.4.2 together.
- A new seven-IMU capture campaign for this revision, including the one I suggested.
- Measurements of rest displacement and closure residuals, if the constraints are described as soft.
- Leave-one-dataset-out training, or conference fusion on external hosts. Citing Table 4 of [23] is enough.
- Repeated seeds for every table. IMU-HOI and IMU-HOI++ would suffice, and even that is optional once intervals are given.
- A new title or a generic limitations section.

## E. Final scores

| Criterion | Score |
|---|---|
| Novelty | 3 |
| Technical soundness | 3 |
| Experimental evidence | 2 |
| Clarity | 2 (was 3, because of issue 3) |
| Significance | 3 |

**Recommendation: Major Revision. Confidence: 4.**

With only the TEXT and REPORT items, my recommendation would **not** become Minor Revision or Accept, because issues 1 and 2 need new runs. If those runs are added and the main gains hold, I would move to Minor Revision, with issue 5 settled by experiment or by narrower claims.