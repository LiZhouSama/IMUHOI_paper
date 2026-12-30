## A. Corrections to my own review

**Withdrawn**
- **Strength 3 (Fig. 10).** I said it "tests the state mechanism directly". It measures return to the unperturbed estimate, and a fixed-weight fusion would also contract (N18, Reviewer 1). It does not support Eq. (9).
- **W4, object size.** That objects "keep their real size" is my assumption, not a statement in Sec. 4.1.1 (X2). The point becomes a missing description.
- **W6, conference fusion on an external host.** P1 answers most of this on the shared host.

**Softened**
- **W1.** With identical unrefined poses, Obj still falls 24.1% and HOI 43.7% (P1), so refinement does not explain the gain. That stateful streaming would remove the echoes is plausible but unproven (X7). Missing lookahead and joint fine-tuning stand.
- **W2.** Single removals are not additive, so "explains a minority of the gain" was too strong. The mechanisms may be partly redundant.
- **W3.** The 8.6°/12.1° figures are body-sensor errors that depend on calibration, not object heading drift. M-F1 70.1→70.2 is weak evidence while the metric is undefined (N8, C7).
- **W4, Fig. 9.** The 16 cm comparison applies only to panel (e) (X1). Panels (a)–(c), at 2.5–6.9 cm, are still better than the OMOMO mean of 8.58 cm.
- **W4, Fig. 7.** My late-error reading agrees with N9, but IMU-HOI++ is clearly better over the first 24 s (20.9 vs. 34.6 cm).
- **W5.** "Similar gains hold" (Sec. 4.5.1) refers to Obj and HOI. The Root regression is an omission, not a false statement.

**Strengthened**
- **W2.** The Table 5 hybrids may be unrefined, which would cut the interaction module's Obj contribution from 2.84 to 1.94 cm (N17).
- **W6.** I missed that [23] Eq. (12) already supervises the hand–object relative pose (C8).
- **Missed entirely.** x_s(t) in Eqs. (11) and (13) is undefined, and IMU-HOI has no published motion probability behind its M-F1.

## B. Other reviewers' major weaknesses

**Reviewer 1**
- **W1:** agree; I should have raised it. Eq. (11) cannot be computed from the paper.
- **W2:** agree. Table 5 with refinement uniformly disabled is cheap and necessary.
- **W3:** agree on removing Eq. (9) alone. Separate rest and bimanual ablations are optional.
- **W4:** agree with changes. The authors should first report whether orientation error enters gravity removal (N19). A new test is needed only if it does not.
- **W5:** correct, but a wording matter (X4, X6). It should not weigh on the decision.
- **W6:** the equivariance objection is right (N21) and needs TEXT only. The decisive part is the human-only control.

**Reviewer 2**
- **W1:** agree. The D-frame filter on stored IMU-HOI probabilities is the most cost-effective control anyone proposed.
- **W2:** agree with changes. "Neither table supports" degradation is slightly too strong: BEHAVE Obj does rise from 20.90 to 33.73 cm, though confounded. The echo claim is unproven, as mine was.
- **W3:** agree. The static-phase result follows trivially from deleting the rest candidate.
- **W4:** agree, and it adds a point I missed: on IMHD² each new module alone makes Obj worse than IMU-HOI (36.96 and 41.12 vs. 33.68 cm).
- **W5:** agree on time-binned errors and intervals. Repeated seeds are desirable, not decisive.
- **W6:** the numbers are right, but the inference is weak. Strata differ in subjects, and IMU-HOI starts from a much higher error. TEXT suffices.

**Reviewer 4**
- **W1, W3, W5:** agree in substance, but these are one reporting problem and should count once. A supplement can carry most of it.
- **W2:** agree. Label rules determine all of Table 4.
- **W4:** agree. The unexplained difference between the green and orange curves in Fig. 5 (N23) supports it.
- **W6:** agree. Its restriction to one long benchmark is more proportionate than my request.

**Auditor:** E03 is not an error (X3) and A07 is taste (X5). Neither should weigh.

## C. Decisive issues

| # | Issue | Smallest change | Tag | Acceptable without? |
|---|---|---|---|---|
| 1 | No experiment isolates pose conditioning, transition losses, Eq. (9), or object input to refinement. | On one long benchmark, at equal lookahead: no b_t; no transition losses; no z_t; human-only refinement of equal capacity. | NEW | No |
| 2 | The headline margin uses an IMU-HOI without contact lookahead or its joint fine-tuning. | One IMU-HOI row with 10-frame contact lookahead, persistent recurrent state and joint fine-tuning; plus a D-frame filter on stored contact probabilities. | NEW | No |
| 3 | The estimator, the baseline's motion channel and the hybrids are not defined. | Define x_s(t), window replay and resets, IMU-HOI p_m, hybrid retraining and refinement, label thresholds and F1 conventions. | REPORT | No |
| 4 | Long-horizon stability and small differences lack aggregate evidence. | From stored rollouts: Obj/HOI/Root by elapsed time over all long sequences, test counts and paired bootstrap intervals. | REPORT | No |
| 5 | Scope and inheritance are not stated precisely. | State the 5.8% IMHD² Obj gain, synthetic body IMUs, 2.3 s start-up and BEHAVE Root regression; list what [23] already had (stationarity gate, plug-in, HOI loss). | TEXT | No |

I moved attribution ahead of the baseline because P1 and P2 make a real system-level gain likely, while contributions 1 and 3 have no isolating evidence.

## D. What the authors should not do

- Record a new seven-IMU dataset for this revision. It would be valuable, but scoped claims suffice. This includes my own suggestion.
- Run multiple seeds across all datasets and tables.
- Run a full factorial ablation, or all controls on all five datasets.
- Retrain object-held-out splits on BEHAVE or HODome.
- Add conference fusion to every external host.
- Expand the main text with full per-head architecture tables; use the supplement.
- Rebuild the method to enforce hard closure or rest constraints. Accurate wording is enough.

## E. Final scores

| Criterion | Score | Change |
|---|---|---|
| Novelty | 3 | – |
| Technical soundness | 3 | – |
| Experimental evidence | 2 | – |
| Clarity | 2 | from 3: Eq. (11) and the baseline motion channel are undefined |
| Significance | 3 | – |

**Recommendation: Major Revision. Confidence: 4.**

**With only the TEXT and REPORT items (3–5):** no, it would remain Major Revision. Those items would make the paper auditable, but would not show that the claimed mechanisms cause the gain or that the margin survives a fairly equipped baseline. With items 1 and 2 also done, I would move to Minor Revision even if the margins shrink, provided the claims follow the results.