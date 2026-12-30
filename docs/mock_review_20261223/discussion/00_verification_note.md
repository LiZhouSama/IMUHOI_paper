# Verification note by the handling editor

All numbers below were recomputed from the PDF. No weight is implied by the order.

## 1. Checked and correct (numbers)

- N1. Headline: mean Obj 26.84 -> 19.28 cm (-28.2%), mean HOI 23.12 -> 13.00 cm (-43.8%).
- N2. Reduction against IMU-HOI per dataset (OMOMO, IMHD2, BEHAVE, HODome, PAHOI): Obj 23.7 / 5.8 / 36.6 / 31.7 / 51.4%; HOI 34.9 / 28.4 / 42.4 / 43.7 / 67.6%; Root 21.3 / 5.9 / 2.5 / 6.2 / 19.7%. Without PAHOI the mean reductions are 24.7% (Obj) and 38.4% (HOI).
- N3. Root against the strongest external baseline of Table 1: 28.0 / 29.6 / 21.8 / 15.4 / 18.5% lower. The text says "13%-30%".
- N4. Table 5 (three long datasets): the new object module alone delivers 67% of the mean Obj gain and 93% of the mean HOI gain. The new interaction module with the old object module is worse than IMU-HOI (+13.2% Obj, +31.4% HOI). With the new object module fixed, the new interaction module lowers mean Obj by 9.9% and HOI by 4.5%; on HODome it changes Obj by -0.35 cm and HOI by +0.05 cm.
- N5. Table 6: without Sec. 3.4.2 the system keeps 72% (Obj) and 77% (HOI) of its mean gain over IMU-HOI; with a single shared FK predictor and no learned gate it keeps 78% and 93%. On IMHD2 the removal of Sec. 3.4.2 costs 0.41 cm Obj.
- N6. Refinement on the authors' own backbone: Pos changes by 0 to -0.07 cm, Root by -0.41 to -1.40 cm, mean HOI by -0.01 cm.
- N7. IMU-HOI on IMHD2 has a lower error under the full-sequence protocol (Table 1: 33.68 / 22.64 cm) than under the short-clip protocol (Table 2: 43.97 / 43.39 cm); on BEHAVE it is the other way round (33.73 / 28.84 against 20.90 / 25.74 cm). Backbone and noise differ between the two tables.
- N8. IMHD2: with J-Acc = 82.2 and M-F1 = 70.2, pooled frame counting would limit true object motion to at most 39% of the frames, although contact implies motion by definition, hand F1 is 90.6 / 96.1 and Fig. 4 speaks of "minimal non-contact". Sec. 4.1.2 averages per clip and does not define F1 for clips without positive frames.
- N9. Fig. 7 shows a cumulative mean. The instantaneous error recovered from the vector curves is, for IMU-HOI++ and IMU-HOI: 20.9 and 34.6 cm over the first 24 s; 48.8 and 46.0 cm over the last 10 s; 62.5 and 61.2 cm over the last 5 s. This is one 47.3 s sequence, the only one with error over time.
- N10. Fig. 6, BEHAVE: releasing 30 frames early costs about 3.1 cm, releasing 30 frames late about 4.0 cm. The text gives "5.6-9.4 cm" for truncation and flicker and does not separate the datasets.
- N11. Fig. 5: the ratios for the hand-contact onset slopes are 1.0x, 0.9x and 1.4x; the text of Sec. 4.3.3 reports only release slopes.
- N12. Table 7: on BEHAVE Unseen-S, Root rises from 17.19 (IMU-HOI) to 17.73 cm; the text does not mention it. The step from Unseen-S to Unseen-O is +1.99 cm Obj and +3.30 cm HOI for IMU-HOI++, +1.09 and +0.39 cm for IMU-HOI.
- N13. Table 8: Pos and Ang improve on average only because of IMHD2. OMOMO Root rises 9.7%, BEHAVE HOI 4.8%.
- N14. Fig. 4(b) still shows a right-hand false positive of IMU-HOI++ at about 11.6-12.8 s; Sec. 4.3.2 says chatter is "eliminated".
- N15. Numbers that occur only in prose, without a table: static-phase Obj (< 1 -> 13.8-23.2 cm), bimanual HOI (+ about 4 cm), IMHD2 regimes (+8.5 / +24.6 cm), synthetic object IMU (+1.12 / +1.27 cm).
- N16. The words "seed", "epoch" and "standard deviation" do not occur. The number of test sequences behind Table 1, a validation split or model-selection rule, the label thresholds and the filter that produces x_s(t) are not given.

- N17. Table 5: the full row (25.77 / 16.50 cm) is the refined system. Without refinement (Table 3) the same mean is 26.67 / 16.51 cm. The manuscript does not say whether the two hybrid rows include refinement or whether the swapped modules were retrained. If the hybrids are unrefined, the interaction module contributes 1.94 cm Obj instead of 2.84 cm.
- N18. Fig. 10 measures the return to the unperturbed estimate, not to the truth. A fusion with fixed weights and no feedback input contracts an injected offset by the factor (inertial weight + rest weight) per frame, so the contraction by itself does not show a benefit of Eq. (9). The stated purpose in Sec. 4.4.4 is narrower: to verify that feedback "does not trap or amplify state shocks".
- N19. A 1 degree tilt error leaks 0.17 m/s2 of gravity into the horizontal acceleration, four times the stated 0.04 m/s2 bias. The manuscript does not say whether the orientation error enters the gravity compensation of the synthesized acceleration.
- N20. The scores of Eq. (6) sum to 1 + p_m p_L|m p_R|m before the stated normalization. With the stated temperature of 5, a prior of 0.001 can be overcome by a logit advantage of 35; no bound or mask is stated.
- N21. "Directly regressing planar position offsets breaks SE(2) equivariance" (Sec. 3.5) is not true in general: an offset regressed in the heading frame and rotated back is equivariant.
- N22. The first output appears 2.3 s after the first sample; Sec. 3.6.2 discloses the start-up buffer, the abstract speaks only of a fixed 0.33 s lookahead. The start-up frames are 35% of a median OMOMO clip.

- N23. Fig. 5: "IMU-HOI++ w/ IMU-HOI contact" and "IMU-HOI" show different contact and motion curves (for example BEHAVE hand-offset slope -0.032 against -0.025, OMOMO motion-onset slope +0.162 against +0.126), although both are said to use the same preliminary predictor. The manuscript does not explain the difference.
- N24. Sec. 4.1.3 says the external baselines follow their "official 30 fps online architecture". The published papers of TransPose and GlobalPose describe 60 fps operation; TransPose uses five future frames (83 ms) and DIP five future frames (85 ms). The lookahead of each compared method is not listed.
- N25. Training uses 60-frame windows, inference a 70-frame buffer with 10 future frames. The manuscript does not say how training supplies the future frames and the 15-frame anticipation targets at the window end.

### Facts in favour of the manuscript

- P1. With identical, unrefined human motion (Table 3, "w/o Ref." row, against IMU-HOI in Table 1) the interaction and object modules alone lower mean Obj by 24.1% and mean HOI by 43.7%. HOI falls by at least 28% on every dataset, Obj by 13.7 / 2.5 / 35.6 / 28.4 / 43.6%. The manuscript does not state this comparison.
- P2. HOI improves on all five datasets under the new protocol and on all three under the protocol of [23]. The IMU-HOI rows of Table 2 match Table 2 of [23] exactly.
- P3. The full model is better than both learned ablations of Table 6 in every cell, and better than every method except GlobalPose* on PAHOI Obj in Table 1.
- P4. Apart from the range in N3, all percentages and means that were recomputed agree with the text, except for last-digit rounding.
- P5. The conclusion states that full validation with seven real IMUs is outstanding, and Sec. 4.1.1 states that all body streams are synthetic.

## 2. Checked and correct (statements about the conference paper [23])

- C1. [23] Sec. 3.2 contains "a differentiable object-stationarity gate" acting on object velocity and contact logits. The manuscript never mentions it.
- C2. [23] ends with joint fine-tuning of its human and object stages. Its supplement (Table 1) gives Obj 13.17 / 49.10 / 24.56 cm without it against 11.31 / 43.97 / 20.90 cm with it. The Table 1 baseline of the manuscript has a frozen human backbone; the manuscript does not say that a stage of [23] is therefore missing.
- C3. [23] Table 4 already attaches its fusion to DIP*, TransPose* and GlobalPose* on three datasets. The manuscript does not say so.
- C4. [23] Eq. (7) integrates from the previous fused position and Eq. (8) multiplies the gate by a contact prior. The manuscript is correct on this in Secs. 2 and 3.4.1 but writes "feedback-free three-branch fusion" and "unconstrained gating" in Sec. 4.2.1.
- C5. [23] Sec. 3.2 feeds its contact network IMU signals "together with intermediate motion cues"; Sec. 3.1 of the manuscript says "raw inertial signals alone".
- C6. The supplement of [23] defines Obj on object mesh centers and HOI on "contact-hand joints". Table 2 of the manuscript claims the same metric definitions, while its method tracks the object IMU position and Eq. (16) counts both palms. The conversion is not described.
- C7. [23] publishes no object-motion probability. The manuscript does not say how M-F1, J-Acc and the motion curves of Fig. 5 were obtained for IMU-HOI.
- C8. [23] Eq. (12) already lists an HOI term that "directly supervises the hand-object relative pose". Sec. 3.4.1 of the manuscript contrasts its Eq. (8) only with "the per-expert offset supervision of IMU-HOI".
- C9. [23] shows one numerical error-over-time example of about 120 s (its Fig. 5) next to the short-clip tables. The introduction of the manuscript says it "was evaluated quantitatively on clips of 5 to 10 s".
- C10. The Gaussian white noise and the 120-frame windows that the manuscript ascribes to the protocol of [23] are not documented in [23] or its supplement.

## 3. Corrections to statements in the reviews

- X1. Reviewer 3, W4: three of the five panels of Fig. 9 are from OMOMO, where the mean HOI of IMU-HOI++ is 8.58 cm; only panel (e) comes from a long dataset with a reported HOI. The comparison with 16 cm does not apply to panels (a)-(c).
- X2. Reviewer 3, W4: that objects "keep their real size" is not stated in the manuscript. The manuscript does not describe how object and palm are kept consistent after the change of body shape. The point is a missing description.
- X3. Auditor, E03: in Sec. 3.6.2 "via (2)" refers to the contact triplet and "via (13)" to the object position. This is not an error.
- X4. Auditor, D06 and D10: the equations define soft constraints, as the auditor says; this is a question of wording, not an error of the method.
- X5. Auditor, A07: a ratio of 2.16 is fairly described by "doubles".
- X6. Reviewer 1, W5: the recursion for the difference between published and internal position is correct. The sentence in Sec. 3.5 ("decoupled from human corrections") holds for new corrections in a pure non-hand regime; this is a matter of wording.
- X7. Reviewers 2 and 3: that a statefully streamed IMU-HOI would show no window echoes is plausible, but the paper gives no evidence either way.
