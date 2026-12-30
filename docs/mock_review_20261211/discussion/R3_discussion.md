# Round 2 (reviewer discussion): R3, HOI capture and journal extension

Saved verbatim by the organiser from the reviewer's inline reply (fresh Claude instance, no project memory). Round-1 recommendation: Major Revision. The first attempt at this reply was cut off by a usage limit; this is the resumed run.

## Round 2 reply, Reviewer 3

### 1. ENDORSE (absent from my review; now acceptance-critical)

- **R1-W5 / R2-W2, retrospective start-up.** Verified: Alg. 1 publishes frames 0–59 from one pass over [0, 70) started from ground-truth S_0, up to 2.3 s late. For a median-length clip (Sec. 4.1.1) that is 37% of scored frames on OMOMO and 32% on PAHOI. My review had only the symptom (Table 7 steady-state Obj 14.16 cm against 9.94 cm in Table 1).
- **R2-W2, input and timing parity.** Every method is "initialized from S_0" (Sec. 4.1.3), which holds contact state and velocity initialisers, yet the text does not say what each consumes. The scoring mask is defined only for the two IMU-HOI methods (Sec. 4.1.2).
- **R1-W2, where noise enters.** Sec. 4.1.1 lists a 1° orientation offset and a 0.04 m/s² accelerometer bias separately. If noise is added after gravity removal, the 0.17 m/s² leakage of a 1° tilt never reaches the inertial candidate or the rest rule.
- **R2-W7, weighting and paired intervals.** Per-clip means are averaged (Sec. 4.1.2), so a clip with a few contact frames weighs as much as one with hundreds. The sequence bootstrap of Figs. 5–6 is absent from every table.

### 2. DISPUTE

- **R1-W3, calibration programme** (reliability diagrams): not required; see 4(c).
- **R1-W3 / R2-W4, label audit by independent inspection:** not required. The labels are a deterministic function of the reference capture (object kinematics and palm-to-surface proximity, Sec. 4.1.1). Publishing the rule, thresholds and event prevalence is enough.
- **R2-W1 as grounds for rejection:** overstated. A loss monitored on 60-frame windows (Sec. 4.1.4) cannot produce a fourfold reduction on minute-long rollouts (Table 1, BEHAVE Obj 95.30 to 21.41 cm); leakage threatens the sub-centimetre rows. The size of the gain over IMU-HOI does hinge on a faithful baseline (R2-W3, my W1), which is revision-sized work.

### 3. RETRACT

I maintain neither as written.

- **A2.** I withdraw "only makes sense if" in W4(b). The IMHD² sentence is also compatible with windows carved from training sequences. Mine remains the likelier reading ("two-way split"; "validation" never occurs; the cited CVPR split is train/test only), but it is a reading, not a finding.
- **W2(f).** Observation kept, inference withdrawn. The curve shows only that the experts do not follow a state displaced by 20 cm. A feedback-free expert gives the same curve (R1-W4: the offset decays by w̃_I + w̃_S per frame), and so does feedback used to correct. Fig. 10(a) is therefore neutral on what z_t contributes. What stands: Table 5 removes z_t only in a bundle.
- **W3.** "Necessary, not optional" is softened as in 4(a).

### 4. EDITOR'S QUESTIONS

**(a)** Not a condition: narrowing is acceptable if title, abstract and Introduction describe the evidence as simulated body IMUs, one real object IMU on one dataset and a ground-truth initial state, because to my knowledge no public benchmark offers seven real IMUs with reference HOI ground truth, while "continuous HOI capture in unconstrained environments" cannot rest on synthetic heading and noise.

**(b)** In order:
1. Item 6, restricted to independent model selection and split structure.
2. Item 1, a faithful conference baseline on crops and full sequences.
3. Item 2, single-factor ablations with seeds on one short and one long dataset.
4. Item 8, distributional and time-resolved errors, whose worst sequences also supply item 9's failure cases.

**(c)** Wording for Eq. (7), an unmeasured claim for Eq. (8); not a soundness defect.
- The manuscript itself calls π a "regime score vector ... normalized to unit sum".
- R1's algebra is right, but the double-counted two-handed case is the one the pair gate routes (Eqs. 12–13).
- Table 5's fixed-gate variant lies within 0.6–1.4 cm Obj of the full model, which bounds what an override is worth.
- Required: report β, τ and the zero clamp; delete "remain strongly suppressed" or measure it.

**(d)** In round 1 I located it by generic web search and read only its arXiv listing and abstract-level text, taking the identifier, title, first author and three facts as recorded then (body motion and handled objects from a few consumer wearable IMUs; no object-mounted sensor; evaluation including OMOMO); I did not read the full paper or check results, code or peer-review status, and re-checked nothing this round, so pass it on as a preprint to position against, not as a required baseline.

### 5. FINAL POSITION

**Major Revision, unchanged.** If test sequences were monitored and the tables cannot be regenerated in one cycle, I would not oppose R2's verdict.

1. Independent selection: monitoring windows from training sequences, split manifest with subject and object overlap, tables re-run if needed. [new training or new data]
2. Faithful IMU-HOI baseline on the same frozen human module, on CVPR crops and full sequences, plus an aggregate row for the four-branch variant. [new training or new data]
3. Single-factor controls with three seeds: feedback, pose feature, transition supervision, D = 0, object-blind refinement. [new training or new data]
4. Warm-up against steady-state scores, error against time on all sequences, tail errors, paired intervals, false-lock rate, failure cases of IMU-HOI++. [analysis of existing outputs]
5. Inference-only checks: hand-latched rule on the same predicted hands and contacts; synthetic against real object stream on the same IMHD² motions; perturbed S_0. [analysis of existing outputs]
6. Narrowed deployment, generalisation and drift-bound claims; accurate account of the CVPR method; label rule, calibration, per-method inputs, thresholds, first step of Eq. (19) (R1-W6, verified: t_0 = 1 leaves no valid stride); limitations section. [text-only]
