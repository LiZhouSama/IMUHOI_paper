# Round 2 (reviewer discussion): R2, experimental methodology

Saved verbatim by the organiser from the reviewer's inline reply (GPT astra, max effort). Round-1 recommendation: Reject and Resubmit.

## 1. ENDORSE

- **R1-W3:** Eq. (7)'s unheld-motion term is a joint probability only under conditional independence of the hands; the normalized weights should be described as routing scores, not calibrated probabilities of mutually exclusive regimes.
- **R1-W6:** A window beginning mid-grasp can contain a release followed by a new onset. The ordering loss in §3.3.2 penalizes that correct sequence unless the authors specify an episode-pairing or masking rule.
- **R3-W3(g):** The zero-shape template in §4.1.1 makes it necessary to identify which hands generated the proximity labels and verify that body retargeting preserved hand–object geometry. Distortion is a concern, not an established error.
- **R3-W6(d):** A latency-matched hysteresis or minimum-duration filter on the conference contact scores is the simplest control for whether Table 3's segmentation gain requires the new pose representation.

## 2. DISPUTE

**R3-W1(b):** The four-branch comparator should be tabulated, but it is not *known* to be stronger: Fig. 9(f) shows its added static branch freezing a moving mop. Report it alongside, not instead of, the faithful published baseline.

**R3-W4(a,b):** A sequence-level split permits subject/object overlap; it does not prove overlap. Likewise, §4.1.4 makes test-set monitoring plausible, not established. The remedy is disclosure and independent verification, not a presumption of leakage.

## 3. RETRACT

I soften R2-W4: I would not require mesh-based contact distances or geodesic body-rotation errors for acceptance if the authors restrict their conclusions to translation and active palm-to-center vector error. Surface evidence becomes necessary if they retain the claim of firm physical attachment.

## 4. EDITOR'S QUESTIONS

**(a)** A fully real seven-IMU capture is not mandatory: initialized tracking with synthetic body streams and one real object stream is a worthwhile result, provided it is not presented as validation of the complete wearable system.

**(b)** No to both causal readings. On BEHAVE, removing the persistence bundle costs **5.34/73.89 = 7.2%** of the full Obj gap. The three separate removal costs sum to **5.34 + 1.36 + 2.42 = 9.12 cm (12.3%)**, not under 10%; more importantly, each is measured against the full model, so their sum is not a causal decomposition. There is no identifiable "remaining 90%." My leading hypothesis is better use of hand anchors rather than drifting velocity during rollout, through changes in routing, training and initialization, aided by the frozen human tracker. Root drift alone is unconvincing: with the old interaction module, the new object-side pipeline already cuts translation-invariant HOI from **79.60 to 18.24 cm** (Table 4). Fig. 10(a) shows rejection of an injected offset, not that feedback is unused: feedback can *cause* rapid correction. Disable Eq. (10) while preserving recursive propagation and the same hand inputs.

**(c)** A real diagnostic, not a demonstrated inconsistency. If both scores pool identical frames, Joint Acc = 82.2% bounds the motion mistake fraction e ≤ 0.178. Positive-class M-F1 = 0.702 then implies TP/T = 1.178e, so true motion prevalence is at most **38.8%**, incompatible with near-universal active contact on those frames. But binary **macro-F1** can average excellent moving-class F1 with poor rare-rest F1; Fig. 4 is not a prevalence census. Request class counts, thresholds, averaging convention and confusion matrices.

**(d)** A written commitment would not change my vote. I would move to Major Revision once an auditable split and a completed conference-protocol bridge show that a meaningful full-sequence advantage survives. If scored motions influenced selection, that requires untouched confirmation, not merely reselecting checkpoints and rescoring the same motions.

## 5. FINAL POSITION

**Reject and Resubmit.** Ranked changes:

1. [new training or new data] Establish independent training-side selection and obtain untouched confirmation if the original test informed selection.
2. [new training or new data] Bridge published crops to full rollouts; compare three- and four-branch baselines on matched hosts, initializers and timestamps.
3. [new training or new data] Isolate pose conditioning, transition supervision, explicit feedback and object-aware refinement against matched controls, with repeated seeds.
4. [analysis of existing outputs] Report paired uncertainty, class confusion counts, and all-sequence terminal and upper-tail errors by regime.
5. [new training or new data] Test paired synthetic/real object streams on identical IMHD² motions with fixed weights and practical initialization.
6. [text-only] Document calibration, retargeting, labels, routing and startup latency; limit deployment and generalization claims to the conditions tested.
