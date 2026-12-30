# Round 2 — discussion among reviewers (handling editor's sheet)

You have submitted your first-round report on the IMU-HOI++ manuscript. The other two first-round reports are in
this folder's parent (`../../reviews/`); the exact files you may read are named in the message that sent you here.
The rules of round 1 still hold: judge only from the paper packet and the conference paper; no code, no project
records, no other files of this repository.

## A. Editor's verification of the first-round reports

I recomputed every number quoted in the three reports from the manuscript tables and checked every equation
reference and every quotation of the conference paper. Outcome:

- All table arithmetic quoted by the reviewers reproduces (macro means, relative reductions, the Table 4 factorial
  means, the Table 2 refinement gains, the Table 7 per-dataset signs, the start-up fractions, the leak factors).
- The algebra in R1-W7 (published minus internal trajectory obeys
  `Δp_t = Σ_s w̃_s Δh_s + (w̃_I + w̃_S) Δp_{t-1}`, so with a pure single-hand weight the published hand-relative
  offset equals the internal one) and in R1-W9 (the unnormalised scores of Eq. (6) sum to `1 + p_m p_{L|m} p_{R|m}`)
  is correct.
- The conference-paper statements are quoted correctly: Eq. (1) lists `S_0 = (pose_0, p_root(0), R_O(0), p_O(0))`
  with no velocities or contact state; Sec. 3.2 has the "differentiable object-stationarity gate"; Eq. (7) chains the
  IMU branch on the previous *fused* position; Eq. (8) reads `softmax((z + β log π)/τ)`, so the journal's Eq. (7)
  is the same form with β = τ (as R3 states); Sec. 3.4 says "for each hand s, a lightweight recurrent head"; the gate
  LSTM "observes object IMU features"; Sec. 3.5 describes the Stage II+III co-fine-tuning as one "which slightly
  adjusts human pose and root translation to better support object translation"; the experiments section calls the network "a
  lightweight causal RNN"; the 5–10 s crops, the untrimmed BEHAVE examples and the "≈ 120 s" sequence are as quoted.
- R3's statement that the two texts share no 10-word sequence holds under my own normalisation as well (0 shared
  10-grams; the 3 shared 8-grams are formula fragments).
- One imprecision in R3-Q8: the ratio between `IMU-only` (Table 5) and GlobalPose* (Table 1) Obj on the long sets is
  1.6x / 2.2x / 2.7x (IMHD² / BEHAVE / HODome), not uniformly 2–3x.
- Page 5: Eq. (3) does overflow the left column and overprints the right column.
- Fig. 4(b): the IMU-HOI++ timeline does contain a false right-hand interval at about 11.5–13 s and a right-hand
  interval at about 41.5–42.5 s where the ground truth is two-handed.
- Fig. 5: hand-contact onset slope ratios are 1.0x / 0.9x / 1.4x (OMOMO / BEHAVE / HODome); release 1.2x / 1.9x / 2.2x.
- Fig. 7(a): 32.8 cm is the final value of the cumulative mean; the curve rises from about 13 cm at 20 s.

## B. Additional observations from the editor's own reading (not, or only partly, in the reports)

Please treat these as claims to be checked against the paper, not as established facts.

**B1. The same baseline on the same dataset, two splits.** `IMU-HOI (frozen HP)` on BEHAVE is 86.75 / 75.21 cm
Obj / HOI on the 80/20 main split (Table 1) and 38.21 / 34.33 cm on the cross-subject split (Table 6), with nearly
the same Root (16.71 vs 17.19 cm). IMU-HOI++ moves from 21.37 / 16.61 to 25.19 / 20.56. The relative reduction on
BEHAVE is therefore 75.4% / 77.9% on one split and 34.1% / 40.1% on the other. The nominally harder split halves
the baseline's error.

**B2. A non-learned rule against the learned predecessor.** In Table 5, `Offset-Latch + Rest-Hold + IMU` (same frozen
backbone, the *new* interaction outputs) has five-dataset means 31.13 / 30.58 cm, against 47.41 / 41.44 cm for the
learned `IMU-HOI (frozen HP)` of Table 1; the rule is better on Obj and on HOI in four of five datasets (all but
IMHD²). On the three long datasets the rule gives 44.70 / 43.56 cm, and `Our interaction + IMU-HOI object`
(Table 4) gives 44.00 / 40.62 cm: given the same contacts, the conference object tracker as retrained here is no
better than a latch rule.

**B3. How uniformly contribution 1 holds.** In Table 3 the full model is best on 5 / 2 / 7 / 7 / 1 of the eight
metrics on OMOMO / IMHD² / BEHAVE / HODome / PAHOI. On PAHOI both ablations beat the full model on Seg and Evt; on
IMHD² `w/o factorization` is better on six of eight metrics including Obj and HOI. On OMOMO the three alternative
rows differ from the full model by 0.15–0.36 cm Obj; on PAHOI the row with IMU-HOI contact is 0.14 cm *better* in
Obj than the full model. No seeds are reported.

**B4. Unseen objects.** IMU-HOI++ on OMOMO: main split 10.63 / 8.58 cm; Unseen-S 12.19 / 10.14; Unseen-O 14.18 /
13.44. Relative to the main split, HOI on unseen objects is +57% (Obj +33%). The text reads "only a 2–3 cm
mesh-free scale gap relative to seen-object clips".

**B5. What enters the short-clip averages.** By Algorithm 1 the first 60 frames are emitted from the initial 70-frame
buffer (about 35% / 30% of the median OMOMO / PAHOI clip). Independently, until the first grasp the static
candidate holds the given `p_O(0)`.

## C. Questions to every reviewer

1. **Other reports.** For each major weakness of the other two reviewers: agree / partly / disagree, one line of
   reasoning each. Say explicitly where you think another reviewer is wrong or overstates.
2. **Your own report.** Anything you now retract, soften or strengthen?
3. **B1–B5.** For each: is it correct as read from the paper, and is it material to the decision? For B1 and B2 in
   particular: what do they imply about which baseline row the headline should be computed against?
4. **Novelty accounting.** Given what the conference paper already contains (recursion on the fused position,
   log-prior gating, per-hand recurrent heads, a stationarity gate in Stage I, the plug-in table), list what you
   regard as genuinely new in the journal version, and say whether it would suffice for a TPAMI extension if the
   experimental issues were resolved. Rank the three technical contributions (interaction-state inference,
   persistent object-state estimation, object-aware refinement) by strength of the evidence the paper gives for each.
5. **Decision calibration.**
   (a) What is the smallest set of deliverables that would move you one category up (Reject&Resubmit → Major
       Revision, or Major → Minor)? Tag each deliverable `[text]`, `[re-analysis of existing outputs]`, or
       `[new training]`.
   (b) Two hypothetical outcomes of the protocol bridge that reviewers asked for. Outcome X: under the conference
       protocol, on the three original datasets, the new method is about on par with the published IMU-HOI on OMOMO
       Obj, clearly better on HOI on all three, and clearly better on Obj on the two long datasets. Outcome Y: a
       conference-style tracker extended only with a static-hold branch (everything else as published) removes about
       half of the baseline's error on the long benchmarks under the journal protocol, so that the headline reduction
       falls from about two thirds to about one third. For each outcome: does the paper remain a TPAMI-level
       extension, and what headline sentence would you accept?
   (c) If the authors state that every module of the proposed method uses the last checkpoint of a fixed schedule
       (no checkpoint selection), while architecture and hyper-parameters were developed over months with the test
       results visible, is the evaluation acceptable with that statement, or do you still require new data?
6. **Final position.** Updated scores (novelty, soundness, evidence, clarity, significance; 1–5), recommendation,
   confidence, and your top five author actions in priority order with the tags of 5(a).

Reply inline in English (no file creation), using the headings 1–6, then the reviewer-specific questions from the
message. Be concrete and brief where you simply agree.
