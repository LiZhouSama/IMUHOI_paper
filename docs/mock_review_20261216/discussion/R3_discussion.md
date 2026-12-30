<!-- Mock review, round 2 (discussion). Reviewer 3: HOI capture / journal extension. Model: Claude (claude-fable-5-2), general-purpose agent. Inputs: the other two first-round reports, discussion/inputs/common_questions.md and specific_R3.md. The run was interrupted once by a usage limit and resumed in the same context. Saved verbatim from the agent transcript, 2026-12-17. -->

# Reviewer 3: round 2 reply

I change my recommendation from Major Revision to **Reject and Resubmit** (reasons in Sections 3 and 6 and in R3-b). I retract four statements of my first report and soften two (Section 2). On R3-g: my context did contain a one-line summary of an earlier review round of this manuscript.

## 1. Other reports

**Reviewer 1**

| Weakness | Verdict | Reason |
|---|---|---|
| W1 conference comparison | Agree | Same as my W1. R1 adds a point I missed: Table 3 gives IMU-HOI a (p_L, p_R, p_m) predictor, while the conference Stage I has two hand logits and a stationarity gate, so that row is an author-built variant. |
| W2 sensing model | Agree | Gravity leakage and the lever arm are the right physical questions. I adopt R1's conditional form of the real-sensor request (R3-c). |
| W3 estimator not reimplementable | Agree | I under-ranked this (my W7). |
| W4 splits, selection, labels | Agree | R1's bound on IMHD² motion prevalence is right; my own reading of that anomaly was wrong (Section 2). |
| W5 pipeline versus mechanisms | Agree | Same finding as my W2 and R2-W4. |
| W6 start-up and latency | Agree | I missed it; it affects the short-clip tables (B5). |
| W7 refinement properties, Eq. (15) | Agree | The algebra makes "HOI preserved under refinement" a property of the readout on single-hand frames. I missed this. |
| W8 observability and stability wording | Partly | Correct, but it is wording plus one control. The manuscript itself says static offsets "remain unobservable" outside contact (Sec. 4.4.4). |
| W9 Eq. (6) as a heuristic | Partly | Correct, but a text fix; it does not move the decision. |

One reading to add to R1-W8. The perturbation is applied to the "internal object, tracker, and FK states" and still contracts below 0.10 within 0.15–0.17 s during contact. So during contact the position is re-derived from the hand and a freshly predicted offset; the state persists only at rest and in unheld motion. A tracker that forgets a 20 cm shift in five frames would equally forget a true offset that differs from its learned prior. That fits the host-invariant HOI of Table 2 and narrows what "persistent object-state estimation" can claim.

**Reviewer 2**

| Weakness | Verdict | Reason |
|---|---|---|
| W1 selection | Agree | I ranked it too low. R2's point that a window-level criterion need not rank rollout quality ties selection to baseline fidelity, and B1 is what such an effect would look like. Remaining difference: selection cannot create tens of centimetres against the non-learned rows, so it threatens the small effects and the baseline rows more than the direction of the result. |
| W2 predecessor fidelity | Agree | Same as my W1. |
| W3 labels and metrics | Agree | Both consistency questions are real. |
| W4 source of the gain | Agree | The sharpest formulation in the three reports: 28.75/19.56 cm without object-state modelling against 44.00/40.62 cm for the conference tracker with the same contacts. |
| W5 online protocol, sensing | Agree | The suffix-perturbation test is cheap and decisive. |
| W6 refinement | Agree | Same as my W5. |
| W7 uncertainty | Agree | B1 shows why it matters. |
| W8 specification, Table 5 rules | Agree | The rule definitions matter more after B2. |

**Wrong or overstated.** I found no wrong statement among those I re-checked. Three calibrations:
- **R2-W4** says the reader "cannot identify" the source of the unexplained gain. Part of it is identifiable: the row without object-state modelling still contains the adaptive-fusion package of Sec. 3.4.2 (static and bimanual candidates, four-way prior). The missing row is the one with both packages removed under the new training recipe.
- **R1-W8 and W9** are text-level and should not rank as major.
- **Significance 4** (both reviewers) scores the importance of the problem. I keep 3 for what is demonstrated: synthetic body IMUs, a given initial object state including velocities and contact, a 2.3 s start-up, and 15–17 cm hand–object error on the long sets.

Neither report sets the two BEHAVE splits side by side or compares the predecessor with the rule on the short clips (Section 3).

## 2. My own report

**Retract**
1. **IMHD² M-F1.** I inferred "about 54% moving frames" from a constant "moving" output scoring 70.2. That ignores J-Acc: 82.2% joint accuracy would require at least 82% moving frames for a constant output, and M-F1 would then be at least 82. R1's and R2's bounds are the correct ones. The numbers are incompatible with ordinary positive-class F1 and point to an aggregation convention.
2. **Q8, "2–3×".** The ratios are 1.6×, 2.2× and 2.7×; the editor's correction is right.
3. **"Per-hand experts" as new.** The conference Sec. 3.4 already has a recurrent head "for each hand". Only independent parameters might be new, and the conference does not say whether its heads share them.
4. **Must-have #3 in unconditional form** (R3-c).

**Soften**

5. **"Looks handicapped by the new protocol" and "a property of this wrapper".** The differences are established; the causal attribution is mine (R3-a).
6. **W4, "the dominant error term is the offset, not root drift".** This holds for HOI: 15.2–17.1 cm on the long sets across hosts whose Root runs from ground truth to 54.5 cm, with one outlier at 20.4. It does not hold for Obj, which follows host Root in the same table (IMHD²: 25.73 cm with ground-truth root, 63.36 cm at Root 54.54). "Unobservable" is also too strong (R3-d).

**Strengthen**

7. **W1 (baseline):** by B1, by the short-clip comparison in Section 3, and by R1's p_m point.
8. **W5 (refinement):** by R1-W7, and because on the authors' own backbone the Obj change equals the Root change dataset by dataset (−1.40/−1.40, −1.14/−1.33, −0.36/−0.41, −1.19/−1.32, −1.35/−1.33 cm). The measured effect is a root shift of about 1.2 cm that Eq. (12) passes on to the object.
9. **Selection** moves into my top three.
10. **Start-up versus steady-state reporting** is new to my list.

## 3. B1–B5

**B1. Correct, and the most material of the five.**
- Baseline (frozen HP) on BEHAVE: 86.75/75.21 cm at Root 16.71 on the main split, 38.21/34.33 cm at Root 17.19 on the cross-subject split, a factor of 2.27/2.19.
- IMU-HOI++ moves only +18%/+24% between the same two splits.
- The BEHAVE main split supplies 46% of the absolute five-dataset Obj gain over the frozen-HP row and 41% of the HOI gain. The dataset on which the baseline is least stable carries almost half of the headline.
- As an illustration only (the test sets differ), substituting the cross-subject values changes the five-dataset reduction from 59.3%/68.6% to 46.8%/58.6%.
- The manuscript gives no way to tell which number is representative: no medians, no seeds, no durations for the 56 clips. Candidate causes are a few catastrophic sequences, run-to-run variance, or the checkpoint effect of R2-W1.

**B2. Correct on the means, with two qualifications that pull in opposite directions.**
- **Long sets, like for like.** The equal means hide heterogeneity. With the same contacts the conference tracker beats the rule on IMHD² (−33%/−40%) and HODome (−16%/−35%) and is far worse on BEHAVE (+59%/+56%).
- **Short clips.** On PAHOI, old and new contacts are of nearly equal quality (L/R-F1 91.7/93.5 against 92.1/92.6), and the new tracker performs the same with either (8.29 against 8.43 cm). Yet the learned predecessor is at 19.70/22.15 cm against 8.92/9.92 cm for the rule, on clips with a median of 6.6 s where long-horizon drift cannot be the cause.
- On OMOMO it is 17.53 against 12.63 cm, and against 11.31 cm published. This is weaker support, since the contacts differ more there.
- A learned FK-plus-inertial fusion that loses by a factor of two to an offset latch on six-second clips is not a credible upper reference.

**Which row for the headline.** Neither predecessor row of Table 1 as it stands.
- Until the bridge exists, the defensible denominators are the rows that do not use the proposed object-state module.
- Against the rule the macro reduction is 38.1%/57.5%, which is the manuscript's own sentence in Sec. 4.4.1.
- Against the best such row per dataset (rule on OMOMO, BEHAVE, PAHOI; hybrid on IMHD², HODome) it is 26.1%/45.8%:

| | OMOMO | IMHD² | BEHAVE | HODome | PAHOI |
|---|---|---|---|---|---|
| Obj reduction | 16% | 21% | 46% | 17% | 5% |
| HOI reduction | 30% | 46% | 62% | 30% | 30% |

- The Obj headline is therefore identified only to within a factor of two (26% to 59%). A HOI reduction of at least 30% holds on every dataset against every reference.
- After the bridge, the headline should use the validated predecessor (native recipe, seeds, medians), shown next to the rule.

**B3. Correct** (my own ranking gives the same 5/2/7/7/1). It is material for contribution 1, not for the decision.
- The HOI spread across the four contact variants is at most 1.7 cm on every dataset.
- On the five-dataset means the object-tracker swap alone recovers 94% of the Obj gain and 98.5% of the HOI gain over the frozen-HP predecessor. R2's 93.0%/98.1% on the long sets extends to all five.
- The interaction module's demonstrated effect is on segment and event metrics on BEHAVE and HODome. Downstream it is worth 1.73 cm Obj and 0.42 cm HOI on the mean, without seeds.

**B4. Numbers correct, comparison mixed.**
- The +57% compares the unseen-object stratum of the isolated split with the main split, which has a different training set and different clips.
- The manuscript's "2–3 cm" is Unseen-O against Unseen-S within the isolated split: +1.99 cm Obj (+16%) and +3.30 cm HOI (+33%). It understates only the HOI figure.
- The predecessor loses less on unseen objects (+1.60/+2.02 cm), so the HOI advantage of IMU-HOI++ shrinks from 38.5% on seen objects to 27.4% on unseen ones.
- Moderately material: this is the only test of the mesh-free claim, on three held-out categories. "Scale gap" is an unsupported attribution, as R2 notes.

**B5. Correct.**
- Sec. 3.6.2 and Algorithm 1 give the start-up behaviour. Eq. (5) sets the static candidate to the previous internal state, which is the given p_O(0) until the object first moves.
- Material for reading the short-clip numbers and the "online" claim; less so for comparisons inside the manuscript, since all methods run in the same engine.
- The fix is a re-analysis: steady-state frames only, and frames after first contact.

## 4. Novelty accounting

**New in the journal version**, as far as the two texts show:
- interaction state inferred after the pose, from a yaw-aligned whole-body encoding plus forearm–object coupling cues;
- a supervised object-motion state with the factorization of Eq. (2), replacing two hand logits and a velocity-level stationarity gate;
- transition endpoint and anticipation heads (never ablated);
- a fixed lag of ten frames for the pose and interaction modules;
- an explicit rest-hold candidate and a bimanual candidate with a pair gate, under the four-way prior of Eq. (6);
- feedback of the previous fused state into the hand experts and the gate (Eq. 9), relative-rotation descriptors, reach history, and a temporal filter (undefined);
- the refinement head with a separate published readout;
- frozen pose backbone, scheduled sampling, Stage IV, and the windowed engine;
- the evaluation: two more datasets, full-length sequences, a sensor-noise model, segment and event metrics, module swaps, rule baselines, sensitivity and perturbation analyses, strict hold-out splits, and a unified checkpoint.

**Not new, or not shown to be new:** recursion on the fused position, the form of the gate, per-hand recurrent heads, stationarity awareness, an HOI term in the loss, the pose module, and the plug-in idea.

**Sufficiency.** In volume, comfortably yes. In substance, each new element has a well-known relative: zero-velocity updates, regime-switching mixtures, boundary heads from action segmentation, fixed-lag smoothing as in DIP. The extension is therefore carried by its empirical claim that the combination turns a short-clip method into one that works over a minute. If the experimental issues resolve in the authors' favour, that suffices for TPAMI. If they resolve as Outcome Y, it suffices only with a different framing (5b).

**Ranking by strength of evidence**
1. **Persistent object-state estimation.** Table 4 (the object swap alone gives −57.0%/−69.6% on the long sets), Table 5, Figs. 7, 8, 10. Strong in magnitude, weak in attribution (R2-W4), and exposed to the baseline question.
2. **Interaction-state inference.** Clear on Seg and Evt (+15.8/+14.4 points on the mean, with the lookahead confound of R3-a); small and dataset-dependent downstream (B3).
3. **Object-aware refinement.** A root shift of about 1.2 cm on the authors' backbone, no object-blind control, HOI unchanged by construction, and harmful for TransPose* on IMHD².

## 5. Decision calibration

**(a) From Reject and Resubmit to Major Revision.** I need to be able to judge whether the central result stands. Four deliverables:
1. `[new training]` Protocol bridge on OMOMO and BEHAVE (IMHD² if possible):
   - the published configuration under the conference protocol, reproducing conference Table 2 within a stated tolerance;
   - the same model under the journal protocol, once with its published training window and a continuous recurrent state, once in the journal engine;
   - three seeds;
   - one extra row: the conference tracker plus a rest-hold branch.
2. `[re-analysis of existing outputs]` For Tables 1, 4, 5 and 6:
   - per-sequence medians, 90th percentiles and paired bootstrap intervals;
   - an explanation of the two BEHAVE baseline numbers;
   - start-up versus steady state, and before versus after first contact;
   - HOI with the evaluated hand stated.
3. `[text]` Selection and tuning history for every row, split manifests, the construction of the IMU-HOI contact variant with p_m, and executable definitions of the Table 5 rules.
4. `[text]` The headline restated per dataset against the validated reference with the rule alongside, and a corrected account of the conference method.

From Major to Minor I would additionally need single-factor ablations with seeds and the object-blind refinement control (`[new training]`), the locked evaluation of 5(c) (`[new training]`), and the complete estimator specification (`[text]`).

**(b) Outcome X.** Yes, it remains a TPAMI-level extension, provided attribution and selection are settled.
- Acceptable headline: "Under the conference protocol, IMU-HOI++ matches IMU-HOI in object position error on OMOMO and lowers it by a% and b% on IMHD² and BEHAVE, and lowers hand–object error by c% to d% on all three; in full-sequence online evaluation the reductions against the same model are e% to f% across five datasets."
- Both protocols, per-dataset values or ranges, and no pooled percentage unless the per-dataset values agree.

**Outcome Y.** Conditionally yes, and as a different paper.
- The finding becomes that the predecessor's long-sequence failure is largely a missing rest hypothesis. That is a zero-velocity-update idea worth a paragraph, not a contribution bullet.
- The remaining third must be attributed to state feedback, adaptive fusion and interaction inference by single-factor evidence, and must hold with seeds under the locked evaluation.
- The HOI reduction would become the main evidence, because a rest-hold acts mainly outside contact and HOI is measured inside it.
- Acceptable headline: "Adding a rest-hold hypothesis to the conference tracker removes about half of its object error on minute-long sequences; IMU-HOI++ lowers the remaining error by a further x% and the hand–object error by y%."
- The two-thirds figure may appear only as the gap to the conference tracker as published, in the same sentence as the decomposition.
- If the remaining third cannot be attributed, I would not consider it TPAMI-level.

**(c) The statement is necessary and not sufficient.**
- It removes checkpoint selection for the proposed method. It concedes design-level adaptation to the test sets.
- It says nothing about the baselines, whose rows were not developed for months against the same results. That asymmetry is the baseline-fidelity issue again.
- With the statement I would accept the large effects against the non-learned references. I would not accept the sub-centimetre and few-point differences that currently carry contribution 1, contribution 3 and Table 7.
- I do not require newly captured data. I require one locked evaluation (`[new training]`): the recipe frozen as it is, pre-declared fresh partitions of the same datasets (new sequence-level splits or k-fold), last checkpoint, at least three seeds, headline rows and decisive ablations retrained, and the baselines under the same rule.
- The authors should also say whether the hold-out splits of Table 6 were evaluated once or iteratively. If once, Table 6 is already part of the answer.
- A dataset never used during development would be stronger; that is nice-to-have.

## 6. Final position

| Novelty | Soundness | Evidence | Clarity | Significance |
|---|---|---|---|---|
| 3 | 3 | 2 | 3 | 3 |

Soundness sits at the low end of 3. It becomes 2 if Eq. (15) turns out to be evaluated with the unrefined hand, or if the start-up frames see more than ten future frames.

**Recommendation: Reject and Resubmit** (changed from Major Revision). **Confidence: 4.**

**Top five author actions**
1. `[new training]` + `[text]` Protocol bridge and validated predecessor, with the headline restated per dataset against it and against the rule.
2. `[text]` + `[new training]` Selection disclosure, the same selection rule for baselines, and one locked evaluation with the frozen recipe and seeds.
3. `[new training]` Attribution, with seeds, on one short and one long dataset:
   - a controlled progression from the conference tracker to the full one (rest hold, bimanual candidate, state feedback, learned gate with identical experts, temporal filter);
   - single-factor interaction ablations (pose, coupling, transition heads, zero lookahead).
4. `[re-analysis of existing outputs]` Re-derive every table: steady-state and post-contact strata, published-hand HOI and HOI over physical contact, error against elapsed time over the full test sets, medians and paired intervals, failure cases of IMU-HOI++, and the oracle rows of R3-d. The oracle rows need new inference runs but no training.
5. `[text]` Rewrite claims and specification:
   - the account of the conference method;
   - the complete estimator (x_s(t), filter, losses, rules);
   - the sensing model, and real-sensor claims narrowed or supported by a recording;
   - refinement presented as a root-localization correction unless an object-blind control (`[new training]`) supports more.

## R3-a. W1(b): established versus conjectured

**Window length**
- Established: the journal trains IMU-HOI "under the same W=60 schedule" (Sec. 4.1.3). The conference states "we randomly crop IMHD² and BEHAVE into 5–10 s windows during training and evaluation". So a 2 s against 5–10 s training window on those two datasets, and crops against full sequences at evaluation, are textual facts. I found no stated training window for OMOMO.
- Inference: that the shorter window weakens the predecessor.
- Settles it: one row per original dataset with IMU-HOI trained at its published window and evaluated under the journal protocol.

**Windowed re-initialisation**
- Established: IMU-HOI runs "through the same (W,D) sliding-window engine", in which recurrent modules "re-initialize strictly from stored internal history". The manuscript itself places the echo where "the sliding window crosses t_p at k=59 frames and re-initializes from stored states".
- Inference: that the published model ran with a continuous recurrent state (it is described as "a lightweight causal RNN" on untrimmed sequences) and would behave better that way.
- "A property of this wrapper" was too strong. The echo belongs to this model in this engine; IMU-HOI++ in the same engine stays at r ≤ 0.07.
- Settles it: a sentence on how the published model carried its state at inference, plus Fig. 10(a) and the BEHAVE row for IMU-HOI in continuous-state mode.

**Lookahead asymmetry**
- Established: the new interaction module reads ten future frames (Secs. 3.1, 3.3). IMU-HOI is run with "causal contact" RNNs. The Event-F1 tolerance equals the lookahead.
- Inference: that this explains a material share of the Seg/Evt gain.
- The tables bound it. "w/o pose & coupling" gains +6.6 Seg and +8.7 Evt over IMU-HOI's contacts, so lookahead can account for at most 42% and 60% of the +15.8/+14.4, if that row keeps the lookahead.
- Lookahead is a legitimate design choice; the issue is attribution and its latency cost.
- Settles it: a zero-lookahead row of the full module, and a sentence saying which Table 3 rows see future frames.

**BEHAVE 62.68/67.62 cm**
- Established: the numbers themselves, and that with the same contacts and backbone the rule gives 39.48/43.40 cm and FK-Latch Only 44.90/48.94 cm.
- Established: the same hybrid beats the rule on IMHD² and HODome, and the all-conference model reaches 38.21/34.33 cm on the other BEHAVE split.
- Near-deduction: a hand–object error of 67.6 cm during active contact means the output is not hand-anchored during contact.
- Inference: the cause (gate collapse, one bad run, or a few sequences), and that it is an artefact and not inherent.
- Settles it: per-sequence median and 90th percentile of that row, the mean weight on the FK branches during ground-truth contact, and three seeds on both BEHAVE splits.

## R3-b. Same evidence score, different recommendation

My Major Revision rested on a magnitude judgment and an unstated process assumption. I keep the first and withdraw the second.

- **Magnitude.** The direction is not in doubt, and one quantitative form survives every denominator in the manuscript: hand–object error at least 30% below the best reference on each of five datasets, and Obj below the best non-proposed row everywhere (by 5% to 46%). I still hold this. It is why I recommend resubmission and not rejection.
- **Process.** I assumed the bridge would rescale the headline without changing its interpretation. Three things in the manuscript, which I did not weigh, say otherwise:
  - B1. My own stated condition for Reject and Resubmit was a fair baseline giving a gain far below Table 1. The second BEHAVE split is already such a number, on the dataset that carries nearly half the headline.
  - The short-clip comparison with the rule, which says the predecessor rows are not competitive even where drift is not at issue.
  - Three measurement issues that touch every principal table: start-up frames, the hand in Eq. (15), and selection.

The central number, two of three contribution claims and all main tables may therefore change. That is R1's and R2's argument, and it is right.

## R3-c. Real sensors

Not a hard condition. Narrowing suffices, if it is real narrowing:
- abstract, introduction and conclusion claim what was shown (synthetic body IMUs, a real object IMU on one dataset);
- the paired synthetic/real IMHD² table is printed;
- sensitivity to relative heading error, mounting and lever-arm offset, and synchronization is reported;
- the real-stream processing is documented.

A recording with seven real IMUs remains the way to raise significance above 3.

## R3-d. The error budget

No single row separates all three terms. The most diagnostic single row is an **oracle onset offset**: at each ground-truth contact onset, replace the expert output by the true object-frame offset and hold it for the segment, with everything else as in the full system. This is inference only.

**Why this row.** For a single-hand frame the published hand–object vector does not contain the hand error at all. HOI under this oracle therefore measures how much the true offset changes within a segment, plus timing and gate errors. The drop from the current HOI is the share due to predicting the onset offset. The row also tests the quasi-rigid model of Eq. (4) under the paper's contact labels.

**What I expect**
- **Onset-offset oracle:** a residual of a few centimetres on OMOMO and PAHOI, and a larger one on the long sets, where pushing, dragging, rolling and proximity-defined contact make the offset non-constant. If the residual there stays above about 10 cm, the limit is the rigid-grasp model. Then my W4 wording and the manuscript's offset explanation are both wrong.
- **Ground-truth interaction state:** HOI changes by 1–2 cm at most (Table 3 already shows HOI flat across contact predictors of very different quality), with a larger effect on Obj on the long sets.
- **Ground-truth body:** single-hand HOI unchanged, and Obj falling to about the HOI level on BEHAVE (the ground-truth-root row already gives 16.27 against 15.66 cm). Obj should stay above HOI on IMHD² (25.73 against 17.13 cm), where unheld motion contributes.

**Why "unobservable" was too strong.** With a known p_O(0) and a rest hold, the first-grasp offset is observable up to the hand error at onset. The latch rules implement exactly that and still reach 37–50 cm HOI on the long sets. Without their definitions I cannot say whether that reflects accumulated state error, the frame in which the offset is held, or non-rigid contact.

## R3-e. Zero-shape template

Not material to the decision by itself, because all methods share the data. It is resolved by a statement plus one statistic. The statement must say:
- which body parameters are zeroed, and whether pose and root translation are kept or rescaled;
- how the floor is handled;
- whether object trajectories stay in the capture world or are re-targeted;
- in which world the ground truth for Obj, HOI and Root and the contact labels are computed, and from which palm point and surface.

The statistic: over test contact frames, the distribution of hand displacement between the subject-shape and zero-shape bodies, and the fraction of contact labels that flip. It becomes material only if that displacement is comparable to the reported HOI on the short-clip sets (7–9 cm). In that case evaluation on subject-shape bodies becomes must-have.

## R3-f. HOI over physical contact

Must-have as a reported number, because it is a re-analysis of existing outputs. I do not expect it to change the decision. It would reveal:
- the share of physical-contact frames excluded by m_t = 0, per dataset;
- hand–object consistency during stationary holds and around pick and place, where the static candidate fixes the object while the estimated hand drifts with the root. A viewer sees this as a floating or penetrating hand. It is also where an object-aware refinement should help if it works;
- whether the ranking changes, since IMU-HOI++ cannot anchor to a hand when the object is still, by construction.

## R3-g. Access statement

**Categories of project information present in my context** (all loaded automatically, none requested by me):
1. A project instruction file: purpose of the repository, commands, architecture, configuration and dataset layout, constants, and language and writing-style preferences.
2. An index of the user's persistent project notes, about seventy one-line entries. By category:
   - outcomes of past experiments, some with numbers;
   - bug diagnoses and fixes;
   - evaluation and training protocol decisions;
   - baseline-comparison campaigns;
   - ablation and attribution studies;
   - the status of the paper's tables, figures and text, including headline figures of earlier drafts;
   - tooling notes.
3. A git status snapshot: branch, names of modified and untracked files and folders, five commit subjects, and the git user name.
4. Environment and tooling metadata.
5. After two context compactions, summaries of my own earlier work on this review.

**Earlier review: yes.** One index line concerns an earlier internal mock review round of this manuscript. It states that round's three recommendations, names its top fixes at headline level, and adds a remark with one number on how one baseline row was trained relative to the conference recipe. That round's folder is also visible by name in the git snapshot. I opened neither.

**Dependence.**
- No sentence of either report cites or needs that information. Each finding is derived from a table, equation or quotation of the packet or the conference paper, and the editor's Section A reproduced them.
- Statements that rest on my knowledge of the literature and the public datasets, not on the packet, are: the lookahead conventions of DIP and TransPose, real-IMU evaluation practice in sparse-IMU capture, the absence of a public set with raw body and object IMUs, near-duplicate object categories in OMOMO, the related-work analogies, and venue norms.

**What I cannot certify is absence of influence.**
- The fix topics of that index line coincide with my W1, my W2 and the selection item of my W7. Its remark coincides in topic with the window-length element of W1(b).
- Other index lines touch the baseline's long-sequence behaviour, model selection, and what limits hand–object error (my W4).
- The information was in view while I read the packet. It may have steered what I looked for first and how I ordered the weaknesses, and the earlier recommendations may have anchored my first-round one.
- "Not used" in my access statement is therefore too strong. The accurate statement is: present, not consulted, not cited, influence on attention not excludable.
- If the editor wants a signal free of that doubt, discount my ordering of weaknesses, the window-length hypothesis, and my first-round recommendation. The numerical findings stand on the tables.

**Two caveats.** I did not re-open my first-round report in this round, so this audit is made from my notes and the editor's quotations. I do not know what was in the other reviewers' contexts, so their agreement is not evidence of my independence.

## Final scores and files opened

Novelty 3, soundness 3, evidence 2, clarity 3, significance 3. **Reject and Resubmit.** Confidence 4.

**Round-2 files, read in full in the prescribed order:**
- /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/reviews/R1_inertial_state_estimation.md
- /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/reviews/R2_experimental_methodology.md
- /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/discussion/inputs/common_questions.md
- /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/discussion/inputs/specific_R3.md

After the interruption I re-read the two input sheets in full, and Sections 4–8 of both reports, to check specific claims.

**Packet files re-opened to check claims:**
- /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/paper/tex/experiments.tex (Tables 2, 3, 5, 6 and Secs. 4.1.2–4.1.4, 4.4.1, 4.4.4, 4.5.1)
- /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/paper/tex/method.tex (Secs. 3.4–3.5, 3.6.2, Algorithm 1)
- /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/paper/tex/Introduction.tex (keyword search only)
- /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/docs/mock_review_20261216/packet/prior_cvpr/IMUHOI-CVPR2026.txt (keyword search only)

Nothing else was opened: no code, no project records, no other folder, and neither my own first-round report file nor my session transcript. I issued no web query in this round and created or modified no file. Arithmetic was done in memory.
