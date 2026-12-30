## A. Corrections to my own review

- **Soften W5 to a presentation issue.** The mixture is mathematically legitimate as a learned soft constraint. My counterexamples to guaranteed suppression and closure stand (p. 7, Eqs. (6)–(11)), but they do not invalidate the estimator. Likewise, “decoupled from human corrections” (p. 8) is correct for *new* corrections in a pure non-hand regime. My difference recursion clarifies the qualification; it is not evidence of malfunction.
- **Narrow W3 concerning Fig. 10.** Section 4.4.4 explicitly tests whether feedback “does not trap or amplify state shocks.” The experiment supports that narrower empirical claim. It still does not establish the incremental benefit of Eq. (9), or accuracy relative to truth.
- **Strengthen W2.** Fig. 5's nominally identical preliminary predictors give different BEHAVE hand-release slopes (−0.032 versus −0.025). This makes disclosure of hybrid training and interfaces indispensable. Conversely, the editor's common-host calculation (Tables 1 and 3: −24.1% Obj, −43.7% HOI without refinement) strengthens my confidence that the downstream improvement is genuine.
- **Strengthen W3 on drift, narrow the experimental request.** The editor's reconstruction from Fig. 7 gives 48.8 versus 46.0 cm over the last ten seconds despite the favorable cumulative mean. Aggregate elapsed-time results are essential; the component controls need not cover all three long datasets.
- **Strengthen my minor annotation issue to a reproducibility requirement.** Table 4's IMHD² motion and joint scores, together with Fig. 4's “minimal non-contact,” require explicit aggregation and empty-class conventions. They are not established numerical contradictions because p. 9 specifies sequence averaging.

## B. Assessment of the other reviewers' major weaknesses

I share R4's six major weaknesses, R2 W1/W3/W5 and R3 W2/W5 in substance. My qualifications elsewhere are:

- **R2 W2 / R3 W1 — agree with changes.** It is unsupported to assert that native streaming would eliminate echoes or that the baseline was necessarily weakened. Section 4.4.4 establishes behavior under this wrapper, not the counterfactual. Table 6's IMU-only reference is not established as IMU-HOI's *own* inertial branch. Moreover, adding future context to the published causal predictor would constitute a modified control, not restoration of [23].
- **R2 W4 / R3 W3 — agree with changes.** The synthetic-body limitation is explicit (pp. 9, 17). Heading sensitivity is important, but the cited orientation random walk alone cannot characterize total attitude error. I prioritize physically coupled tilt/gravity and relative-heading errors over a mandatory hardware campaign.
- **R2 W6 — downgrade.** Table 7 demonstrates useful within-dataset generalization, not invariance to object geometry or anthropometry. The latter claims should be scoped; an additional held-out long-dataset split is desirable, not decisive.
- **R3 W4 — partly factually wrong.** Fig. 9(a)–(c) are OMOMO examples, whose mean HOI is 8.58 cm, not approximately 16 cm. The assertion that objects retain their original size after shape normalization is undocumented (§4.1.1). The underlying questions about selection and geometry remain valid.
- **R3 W6 — agree on disclosure, not mandatory experiments.** CVPR Table 4 establishes prior plug-in capability. An explicit novelty comparison suffices unless superiority over the old plug-in is claimed.
- **Auditor:** I agree with the main findings subject to A. The Eq. (2)/(13) references are not erroneous, and “doubles” for 2.16× is acceptable. The title criticism is taste, not a decision criterion.

## C. Decisive issues, in order

| Issue | Smallest satisfactory change | Tag | Accept without? |
|---|---|---|---|
| 1. The estimator and training cannot be reconstructed (§§3.4–3.6). | Define \(x_s\), filtering, recurrent replay, startup/end handling, training lookahead, losses, masks and schedules. | REPORT | No |
| 2. The conference comparison and hybrid interfaces are ambiguous (Tables 1–5). | Document adapters, stationarity, calibration, initialization, refinement and metric conversions; add a full-sequence comparator retaining [23]'s joint fine-tuning and native recurrence. | REPORT / NEW | No |
| 3. The three mechanisms lack matched controls (Tables 3–6). | On one long benchmark, separately remove pose conditioning, transition supervision and Eq. (9), retaining temporal context; retrain a human-only refinement control. | NEW | No |
| 4. Long-horizon accuracy and evaluation definitions remain insufficient (Fig. 7; §4.1). | Give label algorithms, split counts, F1 conventions, regime shares, elapsed-time errors and paired sequence intervals from existing rollouts. | REPORT | No |
| 5. Sensor realism and geometric guarantees exceed the specification (§§3.5, 4.1.1). | Specify calibration, tracked point and gravity compensation; correct observability, equivariance and soft-constraint claims; provide a coupled-error sensitivity test if claiming realistic MEMS robustness. | TEXT / REPORT / conditional NEW | No for specification and corrections; yes for the test if the realism claim is removed. |

## D. What the authors should not do

Do not undertake a full factorial ablation, repeat every experiment across multiple seeds and hosts, collect a new seven-IMU dataset, or add leave-one-dataset-out evaluation as prerequisites. Targeted controls and analysis of existing trajectories would resolve more consequential uncertainties at substantially lower cost.

## E. Final scores and recommendation

**Novelty 4/5; technical soundness 3/5; experimental evidence 3/5; clarity 3/5; significance 4/5.**

**Major Revision — confidence 5/5.** I raise technical soundness by one point because the soft-constraint objections concern interpretation rather than demonstrated algorithmic defects.

**TEXT and REPORT alone would not move me to Minor Revision or Accept.** The matched mechanism controls and faithful conference-system comparison remain necessary.