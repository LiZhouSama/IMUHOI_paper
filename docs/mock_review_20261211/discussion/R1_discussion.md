# Round 2 (reviewer discussion): R1, inertial motion capture and state estimation

Saved verbatim by the organiser from the reviewer's inline reply (GPT astra, max effort). Round-1 recommendation: Major Revision.

### 1. ENDORSE

- **R3-W1(c):** OMOMO's IMU-HOI Obj error changes from 11.31 to 17.17 cm although its clips are short in both papers. Removing crops on the long datasets cannot explain this; OMOMO belongs in the baseline reproduction check.
- **R3-W3(g):** Audit palm-to-surface distances before and after zero-shape retargeting. Changing the skeleton may change the contact labels used to evaluate it.
- **R3-W6(d):** Compare against a simple duration or hysteresis filter on the conference contact predictions at matched delay. Table 3 does not distinguish better hand attribution from removal of brief switches.
- **R2-W7:** Report active-pair and contributing-clip counts. Equal-weight clip HOI and pooled contact-pair HOI answer different questions.

### 2. DISPUTE

**R3-W1(b):** Fig. 9 establishes that the static-hold comparator exists, not that it is stronger in aggregate or was deliberately withheld. Panel (f) illustrates a failure introduced by static gating. Report both the published and modified comparators.

**R3-W4(a):** A sequence-level split (§4.1.1) establishes neither overlap nor disjointness by subject or object. Request the identifiers rather than assume overlap.

### 3. RETRACT

I soften **R1-W3**: §3.4.2 already calls the entries of Eq. (7) *scores*. I would not require a calibration experiment if the authors describe the product as a routing heuristic rather than a calibrated probability of unheld motion. The active-contact label definition still needs verification.

### 4. EDITOR'S QUESTIONS

**(a)** No: an initialized tracking benchmark with synthetic body streams and a real object-channel test can merit TPAMI publication if the authors limit their deployment claims to those conditions.

**(b)** I agree with the individual comparison, not the attribution. Removing the state bundle costs **5.34/73.89 = 7.2%** of the BEHAVE gap. The three penalties sum to **9.12 cm, or 12.3%**, not under 10%; more importantly, they are not additive. In Table 4 the interaction swap saves **27.51 cm** with the old object pipeline but **2.42 cm** with the new one. There is no identifiable "remaining 90%."

My leading hypothesis is that the ablated journal variants still anchor to the hands or hold position more effectively instead of accumulating velocity error across windows. The changed prior, velocity initialization and frozen skeleton are candidates; a shared root translation error alone cannot explain the **63 cm HOI gap** because Eq. (20) cancels it. Fig. 10(a) shows low **net sensitivity to one injected displacement**, not low utility of feedback: a predictor can use the previous position precisely to correct its error. Remove Eq. (10) alone while retaining recursive propagation.

**(c)** There is a consistent reading, but one common interpretation is numerically impossible. p_s ≤ p_m does not order the channels' F1 scores. If Table 3 reports pooled moving-positive F1 on the same frames as 82.2% joint accuracy, the motion error fraction E = FP + FN ≤ 0.178. F1 of 0.702 implies TP = 1.18E, approximately, so moving prevalence is **at most 38.8%**, not almost all frames. But a two-class macro-F1 could average 0.970 for motion and 0.434 for rest, and Fig. 4 is not a full-test prevalence table. Publish confusion counts, thresholds and averaging rules before calling this an error.

**(d)** **Unresolved.** §4.1.4 does not identify the source recordings of the monitored windows. Withholding real sensor readings does not establish that the corresponding motions were withheld.

### 5. FINAL POSITION

**Major Revision.** Ranked changes:

1. **[analysis of existing outputs]** Audit selection-window provenance against test recordings. If they overlap, the current headline needs independent re-evaluation.
2. **[new training or new data]** Reproduce published IMU-HOI on crops and full rollouts; compare both trackers on untouched data with matched pose, timing and initialization, including the static-hold comparator.
3. **[new training or new data]** Isolate predictor feedback, pose/transition supervision and object-aware refinement with matched controls, including the contact smoother.
4. **[text-only]** Specify calibration, tracked point, label generation, filter/replay updates and startup; narrow observability, deployment and generalization claims.
5. **[new training or new data]** Build a paired IMHD² real/synthetic object-input test with fixed weights and practical versus privileged initialization.
6. **[analysis of existing outputs]** Report contact confusion counts, retargeting checks, false locks on moving objects, and terminal and upper-tail trajectory errors after warm-up.
