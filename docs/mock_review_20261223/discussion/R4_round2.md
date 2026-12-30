## A. Corrections to my own review

I withdraw no major weakness, but make four changes.

1. **Strengthen W4 (comparator fairness).** The conference supplement, Table 1, shows that removing joint fine-tuning increases Obj on all three datasets. This makes the omission material, although it does not establish its effect under the new protocol. I would explicitly distinguish the matched-host result from a comparison against the complete published training recipe (p. 9, §4.1.3).
2. **Strengthen W6 (mechanism attribution).** I originally requested controls for pose conditioning, transition supervision and refinement. I now also require a feedback-only ablation: Table 6 removes all of §3.4.2 simultaneously, yet retains 72% of the Obj improvement. Fig. 10 cannot isolate Eq. (9).
3. **Strengthen W2 (measurement model).** The editor's gravity-leakage calculation makes the missing coupling between orientation error and free acceleration particularly consequential (p. 9, §4.1.1). I would request the actual synthesis equations, not merely noise distributions.
4. **Broaden minor issue 4.** Beyond the incorrect equivariance assertion, “instantaneously observable” (p. 8, §3.5) overstates what gravity and sparse measurements establish about height and articulation. Both require correction.

I retain my positive assessment of the common-host results and the substantial extension.

## B. Assessment of the other reviewers' major weaknesses

I share R1 W1–W4, R2 W1 and W3, and R3 W2 and W5 in substance, with the following qualifications and disagreements.

- **R1 W5–W6:** Correct mathematical objections, but the soft-versus-hard distinction is principally **TEXT**, not evidence of an invalid estimator. In Eq. (13), past corrections persist while new hand corrections disappear in a pure non-hand regime. The physical rationale needs revision, not necessarily a different architecture.
- **R1 W2; R2 W2; R3 W1:** The baseline concern is real. However, R2's assertion that stateful streaming *would* eliminate echoes is unsupported (§4.4.4). Also, Table 6's IMU-only reference uses the new interaction module's outputs; it is not established to be IMU-HOI's “own inertial branch.” PAHOI warrants explanation, not a presumption of failed training. Adding lookahead to the old contact network would itself change [23].
- **R2 W4; R3 W3:** I agree that the 5.8% IMHD² Obj improvement and synthetic body streams deserve prominence. I do not require seven-real-IMU capture for acceptance of a paper explicitly scoped to the demonstrated setting (§4.1.1; p. 17).
- **R2 W5; R3 W4:** The elapsed-time analysis is justified. Fig. 7's cumulative mean cannot establish lower late-sequence error. However, R3's comparison of Fig. 9(a–c) with approximately 16 cm long-dataset HOI is factually wrong: these are OMOMO examples (8.58 cm). Object size retention after shape normalization is unspecified, not established.
- **R2 W6:** Table 7 supports improvement under the particular holdouts, not generalization across arbitrary geometry or anthropometry. Narrowing that claim suffices; another split is desirable, not decisive.
- **R3 W6:** Agree on disclosure. I disagree that another plug-in comparison is essential: the manuscript already establishes compatibility, though not superiority to [23]'s plug-in on each host.

The auditor's principal reporting objections stand. IMHD²'s F1 combination deserves explanation, but §4.1.2's sequence averaging prevents declaring a pooled-count contradiction.

## C. Decisive issues, in order

| Issue | Smallest satisfactory change | Tag | Accept without? |
|---|---|---|---|
| 1. The estimator and training procedure cannot be reconstructed (§§3.4–3.6). | Define \(x_s\), filtering, recurrent initialization/replay, startup and termination, losses, masks, architectures and training schedule in pseudocode and compact tables. | REPORT | No |
| 2. The comparator and hybrids are incompletely defined (Tables 1–5). | Specify motion-channel conversion, calibration, stationarity gate, lookahead, retraining/refinement and original-metric conversion; explicitly label the frozen-host variant and give the existing unrefined comparison. | REPORT | No |
| 3. Labels and sensor inputs cannot be regenerated (§4.1). | Supply annotation, sensor synthesis and registration equations, initial-state sources, split generation, test counts and scoring conventions. | REPORT | No |
| 4. The effects attributed to the new mechanisms are not isolated (Tables 3–6). | On one long benchmark, independently remove pose features, transition losses and Eq. (9), and retrain a human-only refinement control, holding temporal context fixed. | NEW | No |
| 5. Lower whole-sequence error does not establish suppressed error growth (Fig. 7). | Compute paired early/late Obj, HOI and Root differences with sequence-bootstrap intervals across the long benchmarks; distinguish drift from average accuracy. | NEW | No, if retaining the drift claim |

## D. What the authors should not do

Do not prioritize a new sensor-capture campaign, exhaustive factorial ablations across five datasets, repeated training of every baseline, or additional external-host and leave-one-dataset-out experiments. Resolve the estimator, comparator and attribution questions first. A title change is editorial taste, not an acceptance criterion.

## E. Final scores and recommendation

**Novelty 4/5; technical soundness 3/5; experimental evidence 3/5; clarity 2/5; significance 4/5.**

**Major Revision. Confidence: 4/5.**

**TEXT and REPORT alone would not move me to Minor Revision or Accept.** The corrected reporting could establish a credible system-level improvement, but the targeted mechanism controls in C4 remain necessary for the scientific claims of this extension.