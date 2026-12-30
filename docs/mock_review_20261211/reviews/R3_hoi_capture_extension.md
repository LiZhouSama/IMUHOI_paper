# Review R3: "IMU-HOI++" (journal extension of IMU-HOI, CVPR 2026; target venue IEEE TPAMI)

**Reviewer 3.** Area: human-object interaction (HOI) capture and human motion modelling, vision-based and wearable. Reviewed as a journal extension of a conference paper.

**Material inspected.** `Introduction.tex`, `method.tex`, `experiments.tex` and `main.tex` in full; all 16 manuscript pages as images (110 dpi); all 10 figures as standalone images at the packet's resolution, without further magnification; all 7 tables and Algorithm 1; the CVPR paper (full text and page images). No code, supplementary material or video was available. Every number and quotation below was checked against the LaTeX sources or the conference text. As instructed, I do not review the unwritten abstract, related work, conclusion and bibliography; Section 2.6 lists what they must contain.

**Conventions.** Section, equation, table and figure numbers follow the compiled manuscript. "CVPR" is the conference paper. "The manuscript does not say" marks missing information. "Contradicted by" marks statements that the manuscript's own numbers or figures do not support. Values read off a plot carry "≈". Facts about datasets and prior work that I state from my own knowledge carry "to my knowledge".

**Assumptions** (the manuscript is silent or ambiguous on each).

- A1. "IMU-HOI" in Tables 1 and 4 and in Figs. 3, 4, 5, 7, 8 and 10 is the published three-branch method, retrained on the new data, with its human module co-fine-tuned. The "four-branch static-hold IMU-HOI" of Fig. 9 is a different variant.
- A2. The "held-out windows" used for early stopping and stage switching (Sec. 4.1.4) are taken from the test split.
- A3. In Table 2 the interaction-state and object-state modules are retrained for each external pose estimator.
- A4. The hand anchor ĥ_s is the wrist joint of the 22-joint body, although the text also says "palm".

---

## 1. Summary

**Problem.** Online, camera-free estimation of (i) full-body human motion (SMPL pose and root translation), (ii) the translation of one rigid object and (iii) a three-channel interaction state (left hand, right hand, object moving), from six body-worn IMUs and one object-mounted IMU. No object mesh is used at inference. The system starts from a known initial state S_0 that contains the body pose, the root and object positions, the object orientation, the interaction state and several velocities (Sec. 3.1). The object orientation is the object-IMU reading itself.

**Method.** A three-module cascade is re-run for every frame on a sliding buffer of W = 60 past and D = 10 future frames at 30 fps. (1) A frozen human module in the style of DynaIP and TransPose gives baseline pose, root translation and hand anchors. (2) An interaction-state module combines IMU-regressed hand and object velocities with a yaw-aligned pose feature b_t built from five body groups. It outputs an object-motion probability p_m and a conditional hand probability, whose product is the hand-contact probability p_s (Eq. 2). Two training-only heads on b_t (transition endpoints and anticipation) regularise the feature. (3) An object-state module builds five position candidates (left and right hand FK with a learned object-frame offset, a bimanual midpoint candidate, inertial propagation, static hold; Eq. 6). It weights them with a softmax of learned logits biased by a contact-derived prior (Eqs. 7 and 8), adds a pair gate for two-handed holds, a rule-based rest lock and a constant-gain filter, and feeds the previous internal object state back into the predictors (Eq. 10). A residual head then refines human pose and root; its output is published but never fed back (Eqs. 15 and 16). Training has four stages with scheduled sampling.

**Claimed contributions.** (1) The pose-first, closed-loop online cascade, mesh-free and pluggable into other sparse-IMU pose estimators. (2) Pose-prior-guided interaction-state inference (pose feature, factorization, transition supervision). (3) Closed-loop object-state estimation with object-aware human refinement. (4) Evaluation on five benchmarks under a full-sequence causal online protocol, with 66.9% and 69.5% lower macro-mean Obj and HOI error than IMU-HOI, plus ablations, representation analyses and "multi-dataset generalization studies".

---

## 2. Extension over the conference version

### 2.1 What is carried over and what is new

| Element | CVPR | This manuscript | Status |
|---|---|---|---|
| Task and sensor setup (6 body IMUs, 1 object IMU, known S_0) | Sec. 3.1, Eq. 1 | Sec. 3.1 | Carried over. S_0 now also holds the interaction state and velocity initialisers. |
| Human module (part-based pose, two-branch root translation) | Sec. 3.3 | Sec. 3.2 | Carried over. Frozen now; co-fine-tuned with the object module at CVPR. |
| Quasi-rigid contact model; hand-to-object offset as unit direction times reach, in the object frame | Eqs. 4-6 | Eq. 5; Eq. 6, row 1 | Carried over. Eq. 5 cites CVPR. |
| Inertial candidate chained on the previous fused position | Eq. 7 | Eq. 6, row 3 | Carried over, not attributed. |
| Gate: softmax of (logits + β log prior)/τ | Eq. 8 | Eq. 8 | Same formula, not attributed. The prior grows from three to four entries. |
| Hand-object error term in the object loss; light smoothing of FK outputs | Secs. 3.4-3.5, Eq. 12 | Eq. 9; filter of Sec. 3.4.3 | Present in some form at CVPR; presented here without reference to it. |
| Suppression of object velocity and contact at rest | "object-stationarity gate", Sec. 3.2 | motion probability p_m (Eq. 2), static candidate, rest lock | Reformulated and extended. |
| "X*" baselines and plug-in study | Secs. 4.1 and 4.3, Table 4 | Sec. 4.1.3, Table 2 | Carried over, enlarged. |
| Cumulative-error plot with keyframes A-D | Fig. 5 | Fig. 7 | Same design. |
| Overview artwork (body with IMUs, backpack, output meshes) | Fig. 2 | Fig. 1(a) | Reused. |
| Module order | contact, then pose, then object | pose, then interaction, then object | New. |
| Pose feature b_t, motion-conditioned factorization, transition heads | none | Sec. 3.3 | New. |
| Static and bimanual candidates, state feedback, rotational descriptors, reach quantiles, rest lock | none | Secs. 3.4.1-3.4.3 | New. |
| Refinement head; separation of internal and published state | joint fine-tuning of Stages II and III | Sec. 3.4.4 | New. |
| Sliding-window online inference with fixed lag; full-sequence evaluation | causal RNN, evaluated on 5-10 s crops of the long datasets | Secs. 3.5.2 and 4.1 | New. |
| HODome and PA-HOI; segment and event contact metrics; analyses of Secs. 4.3-4.5 | none | Sec. 4 | New. |

### 2.2 Audit of the four listed contributions

| # | Claim in the Introduction | Clearly delimited? | Evidence offered | Verdict |
|---|---|---|---|---|
| 1 | Restructured pose-first, closed-loop online cascade; 0.33 s lookahead; "mesh-free in both training and inference"; "remains stable across minute-long multi-regime interactions"; plugs into existing pose backbones | No. It is contributions 2 and 3 restated at system level, plus the plug-in property already claimed at CVPR. | Tables 1 and 2; Figs. 7 and 8 | Real as a system. "Stable" holds relative to the baselines, not in absolute terms (W5). "Mesh-free in training" is overstated (W3(h)). No experiment isolates the pose-first order from the other changes (W2). |
| 2 | Pose-prior-guided interaction-state inference: pose dynamics, factorization, training-only transition supervision, giving "accurate, temporally coherent contact segmentation" | As a module, yes. Its three ingredients are not separated. | Table 3; Figs. 4-6 | The module as a whole improves segment and event F1 on all five datasets. None of the three ingredients is ablated. "Accurate" is not supported on long sequences. The downstream effect is at most 0.38 cm Obj on three of five datasets. |
| 3 | Closed-loop object-state estimation with object-aware refinement: state feedback, rotational slip cues, prior-guided fusion with bimanual closure and rest locking; suppresses drift and improves human pose and root | Partly. The gate, the FK parameterisation and the chained inertial candidate come from CVPR. | Tables 2, 4, 5; Figs. 7-10 | The largest measured effect, but confounded with the change of human module (W1). Ablated only as two bundles. Rotational cues are never ablated. Refinement changes the authors' own MPJPE by at most 0.07 cm. |
| 4 | Five benchmarks under a unified full-sequence causal protocol; 66.9% and 69.5% reductions; ablations, representation analyses, "multi-dataset generalization studies" | It is an evaluation, not a method contribution. | Sec. 4 | The protocol and the two added datasets are real additions. The headline is measured against a confounded baseline (W1). Generalisation is not studied (W4). |

### 2.3 Is the new material substantial enough?

In volume, yes. Sections 3.3 to 3.5 and essentially all of Section 4 are new, and the evaluation protocol is harder than the conference one. In kind, the picture is weaker. The setting, the contact model, the FK parameterisation and the gate are the conference ones. The additions are many moderate-size components, and the manuscript validates them only as bundles (W2). An extension of this type is acceptable for TPAMI when the new evidence is solid. The evidence is where the manuscript falls short (W1 to W7).

### 2.4 Is the overlap disclosed accurately?

Only in part. The Introduction cites the conference paper and states that the article "substantially extends our preliminary work". Several statements about the conference method are inaccurate, and several changes are not disclosed.

1. **"Stateless" and "open-loop".** IMU-HOI is called "stateless" four times (Secs. 4.2.1, 4.2.3, 4.4.2, 4.4.4). The conference paper calls its own design "closed-loop" (CVPR Introduction) and chains its IMU branch on the previous fused position (CVPR Eq. 7). The perturbation study of Sec. 4.4.4 presupposes a state: in Fig. 10(a) IMU-HOI carries an injected offset for seconds (median r ≈ 0.75 after 1 s on BEHAVE), and the subsection that calls it "stateless" also says that it "decays slowly". The accurate statement is the narrower one in the Introduction: the FK offsets of IMU-HOI are regressed "without feedback from previously estimated object positions".
2. **"Unconstrained fusion gate".** The Introduction (paragraph 5) says that IMU-HOI's "unconstrained fusion gate tends to over-weight smoother velocity integration". Sec. 3.4.2 presents "a learned gate constrained by a contact-derived physical prior" as the remedy. CVPR Eq. 8 is the same prior-biased softmax. What is new is the four-entry prior with p_m and a static candidate. No gate-weight statistics of IMU-HOI are shown to support the diagnosis.
3. **"Lacks explicit static locking after release"** (Introduction). True for the candidate set. The conference paper nevertheless describes an "object-stationarity gate" that down-weights the object velocity when the object IMU indicates near-zero motion (CVPR Sec. 3.2). The manuscript does not mention it and does not say whether it is active in the re-evaluated baseline.
4. **Plug-in modularity** is listed inside contribution 1. It was part of the third contribution of the CVPR paper.
5. **The research question** in the Introduction (paragraph 2) is the one the conference paper posed and answered. The journal's own question is narrower: how to make the approach work online over minute-long, multi-regime sequences.
6. **Every re-evaluated number differs from the conference tables**, without explanation (W1).
7. **The conference head ablation** (FK only, IMU only, Fusion; CVPR Table 3) has no counterpart in the new protocol (W2, W6).
8. **The conference limitations paragraph** (quasi-rigid, single-contact abstraction; sliding; deformables) has no counterpart, although the abstraction is unchanged (W8).

### 2.5 Is the comparison against the conference method fair?

Not as presented. The IMU-HOI row differs from IMU-HOI++ in its human module (co-fine-tuned against frozen), in the absence of a static candidate that the authors have themselves added for Fig. 9, possibly in lookahead, and in a training recipe designed for 5-10 s crops. The 66.9% and 69.5% headline figures are measured against this row. Details are in W1.

### 2.6 What the unwritten parts must contain

- **Abstract.** State the operating conditions next to the numbers: synthesized body IMUs, a known initial state, a single rigid object, a 0.33 s output lag, per-dataset training.
- **Related work.** (a) Sparse inertial mocap, including physics-based methods and the hybrids that remove position unobservability (UWB ranging, egocentric SLAM). (b) Wearable and egocentric HOI capture: Interaction Replica, ECHO and the 2026 preprint IMU4D. The conference paper named the first two as its closest relatives; the journal Introduction cites neither. (c) Vision-based and hybrid HOI capture and tracking (BEHAVE, InterCap, CHORE, VisTracker, I'm HOI, HOI-M3), with their accuracy level. (d) Contact-switched kinematic-inertial estimation in legged robotics, zero-velocity updates, learned inertial odometry. (e) Boundary-aware temporal segmentation (MS-TCN, BCN, ASRF).
- **Conclusion.** A real limitations paragraph (W8).

---

## 3. Strengths

- **S1. A harder protocol than the conference paper, applied to the authors' own method.** Full sequences, one initialisation, fixed-lag causal inference, minute-long data (Sec. 4.1.1). The conference evaluation cropped the long datasets into 5-10 s windows. The authors report that their conference method collapses under the new protocol (Table 1) instead of keeping the older, flattering numbers.
- **S2. The motion-conditioned factorization is a clean idea** (Eq. 2). Each factor is tied to the stream that observes it, the constraint p_s ≤ p_m is physically meaningful, and the same triplet is re-used as the fusion prior (Eq. 7).
- **S3. Separating the internal recursive state from the published output** (Eqs. 14 and 16, end of Sec. 3.4.4) is a sound design decision, and it is explained.
- **S4. Two analyses that this literature usually lacks.** Downstream sensitivity to contact errors (Fig. 6) and recovery from state perturbations (Fig. 10) are the right questions to ask of a recursive estimator. Both are aggregated over test sets and shown with dispersion bands.
- **S5. Contact is evaluated beyond frame-level F1.** Segment F1 at 0.5 IoU and event F1 (Sec. 4.1.2, Table 3) expose fragmentation that frame F1 hides.
- **S6. Breadth of the plug-in study.** Four external pose estimators on five datasets, each with a without-refinement control (Table 2).
- **S7. Candour in several places.** The text states that better contact does not improve tracking on three of five datasets (Sec. 4.3.1), reports the PAHOI Obj loss to GlobalPose* (Sec. 4.2.1), bolds competitor cells, and includes a negative result on Mamba-2 (Table 7).
- **S8. A sim-to-real test of the object stream.** The real object-IMU recordings of IMHD² are used at test time without retraining (Sec. 4.1.1).
- **S9. Numerical consistency.** I recomputed every macro mean and percentage quoted in Secs. 4.2.1, 4.4.1 and 4.5.1 from Tables 1, 4, 5 and 6. All are correct, and Tables 1 to 6 agree with each other on shared cells.
- **S10. The Method is specified at equation level**, and Algorithm 1 makes the online procedure explicit. The parameter and FLOP breakdown per module is useful (Sec. 4.5.3).

---

## 4. Major weaknesses

### W1. The comparison with the conference method is confounded, and the conference results are not reconciled

**What and where.**

(a) *The human module differs.* Sec. 3.2 says that IMU-HOI "co-fine-tunes its human pose estimator with downstream object losses", while IMU-HOI++ keeps the module frozen. By the two papers' descriptions the two human modules share one design. Their root errors (cm):

| Root error | OMOMO | IMHD² | BEHAVE | HODome | PAHOI |
|---|---|---|---|---|---|
| IMU-HOI (Table 1) | 7.17 | 65.84 | 26.67 | 39.31 | 6.23 |
| Frozen module alone ("IMU-HOI++ w/o Ref.", Table 2) | 6.56 | 22.42 | 16.71 | 21.35 | 6.75 |

A held object sits at hand position plus offset, so IMU-HOI's Obj error inherits this root error. On IMHD² the root error alone (65.84 cm) is most of its Obj error (83.42 cm). The manuscript acknowledges the effect twice: IMU-HOI "suffers degraded long-horizon root tracking" (Sec. 4.2.1), and in Table 4 the row "Our interaction + IMU-HOI object" still contains "co-fine-tuned human drift" while the row "IMU-HOI interaction + Our object" comes "with frozen human motion" (Sec. 4.4.1). The "decisive leap" credited there to the closed-loop object module therefore includes the effect of replacing a degraded human module. The two modules agree on short clips and differ by a factor of 1.6 to 3 on long sequences. The conference paper describes the joint fine-tuning as "short" and as one that "slightly adjusts human pose and root translation" (CVPR Sec. 3.5). A tripled root error on long sequences therefore looks like a mismatch between the conference training recipe and the new protocol, more than a property of the conference design. The manuscript does not investigate.

(b) *A stronger IMU-HOI exists and is withheld from the tables.* Fig. 9 and Sec. 4.4.3 compare against a "four-branch static-hold IMU-HOI", introduced "to factor out trivial rest drift". This variant is defined nowhere and appears in no table. The authors therefore know that part of IMU-HOI's long-sequence error is trivial to remove, have built the fix, and report the headline against the unfixed version. Whether the conference "object-stationarity gate" is active in the baseline is also not stated (Section 2.4, item 3).

(c) *The conference numbers are not reproduced, and the conference conclusion is reversed.* On OMOMO the clips are short in both papers, yet:

| OMOMO | CVPR Table 2 (Obj / HOI / Trans) | This manuscript, Table 1 (Obj / HOI / Root) |
|---|---|---|
| TransPose* | 32.09 / 40.43 / 19.36 | 26.24 / 33.15 / 15.28 |
| GlobalPose* | 39.31 / 40.35 / 10.80 | 18.91 / 20.51 / 7.17 |
| IMU-HOI | 11.31 / 17.44 / 11.07 | 17.17 / 14.64 / 7.17 |
| IMU-HOI++ | n/a | 11.46 / 8.58 / 5.94 |

IMU-HOI's Obj error is 52% higher than in the conference paper, while GlobalPose*'s is halved. In the conference paper, IMU-HOI reduced OMOMO Obj relative to GlobalPose* by 64.0% with ground-truth root (CVPR Sec. 4.2) and by 71% with estimated root (39.31 to 11.31, CVPR Table 2). In the manuscript the same pair differs by 9% (18.91 against 17.17). On BEHAVE and PAHOI, IMU-HOI is now worse in Obj than plain velocity integration (95.30 against 83.90; 19.71 against 8.29). The new method's OMOMO Obj error (11.46) is at the level the conference paper reported for IMU-HOI (11.31) and for its IMU-only head (11.52, CVPR Table 3).

On long sequences, the conference paper states that on untrimmed BEHAVE sequences "IMU-HOI remains stable for the entire sequence" (CVPR Sec. 4.2). CVPR Fig. 5, titled "HOI Error over time (The Longest Sequence)", plots a cumulative error over about 120 s in which the Fusion curve stays below roughly half a metre while the IMU-only curve exceeds 3 m (my reading of the plot). The manuscript now reports 95.30 cm Obj and 79.60 cm HOI for the same method on the same dataset.

The manuscript mentions none of these differences. It does not say what changed: noise model, IMU synthesis, body template, metric definition, online windowing, retraining, or a bug fix. For orientation, IMU-HOI++ on full BEHAVE sequences (21.41 cm) is at the level the conference paper reported for IMU-HOI on 5-10 s crops (20.90 cm). If the two protocols were otherwise comparable, this would be a clear statement of progress. Without a reconciliation it cannot be used.

(d) *Lookahead.* Sec. 3.1 gives the first two modules D = 10 future frames. Sec. 4.1.2 says that "IMU-HOI and IMU-HOI++ are evaluated over causally published frames [0, T−D), excluding the final D lookahead frames", and Fig. 5 draws the lookahead band behind all curves. This suggests a shared buffer but does not state it. The conference heads are causal. The manuscript does not say whether IMU-HOI is retrained with lookahead, nor what lookahead the "*" baselines use.

(e) *How IMU-HOI is run online is not described.* Sec. 4.4.4 refers to "window-start initializers" of IMU-HOI. The conference method was trained and tested on crops initialised from ground truth. The manuscript does not say how its windows are initialised during a minute-long rollout, nor whether its training was adapted to that regime in the way Sec. 3.5.1 adapts IMU-HOI++ (scheduled sampling, velocity perturbation, simulated reach history).

(f) *The "IMU-HOI contact" control.* The conference contact head outputs (p_L, p_R, 1 − max(p_L, p_R)) (CVPR Eq. 3). It has no object-motion channel. Table 3 reports M-F1 and three-channel Joint Acc for "w/ IMU-HOI contact", and the four-entry prior of Eq. 7 needs p_m. The manuscript does not say where p_m comes from in this control.

**Why it matters.** The headline claim of the journal version, and of contribution 4, is the reduction relative to IMU-HOI. A reader cannot tell how much of it comes from the proposed mechanisms and how much from a baseline that carries a worse root tracker, lacks a known trivial fix, and was designed for another protocol. A journal extension that silently overturns the conference paper's own comparisons also raises a question of record: which of the two sets of numbers should the community cite?

**What would resolve it.**

1. A reconciliation table for OMOMO and BEHAVE: conference numbers, current numbers, and a list of what changed.
2. IMU-HOI rows in Tables 1 and 4 for: (i) as published; (ii) with the same frozen human module; (iii) plus the static candidate (the Fig. 9 variant); (iv) plus the same lookahead and the same training curriculum. The headline should be quoted against the strongest of these.
3. Both methods under the conference protocol (5-10 s crops), to show continuity.
4. A precise description of how IMU-HOI and the "*" baselines are trained and run online (window initialisation, lookahead, retraining per dataset).

### W2. The ablations do not isolate the claimed components and do not account for the headline gain

**What and where.**

(a) *No single-factor ablation of contribution 2.* Contribution 2 names three ingredients: pose dynamics, the factorization, and the transition supervision. Sec. 4.3.1 is titled "Ablation of Pose Priors and Contact Factorization", but Table 3 has two rows per dataset: the whole new module, and the whole conference contact head. These differ in pose feature, factorization, four auxiliary losses, coupling cues, loss weighting, architecture and possibly lookahead. The sentence "Incorporating whole-body pose priors and motion-conditioned factorization lifts Joint Acc across all five benchmarks" attributes the gain to two ingredients that were never removed. The transition supervision (Fig. 2, half a page of Sec. 3.3.2, four loss terms) is never ablated.

(b) *Bundle-only ablation of contribution 3.* Table 5 removes two bundles. "w/o adaptive fusion" changes three things at once (shared FK head, fixed gate, no fused-HOI loss). "w/o object-state mod." removes four (feedback, rest locking, bimanual closure, hand filtering). The rotational descriptors (Eq. 11), the reach quantiles Λ, the velocity initialiser (Eq. 19), the pair gate, the internal/published split and the curriculum are never ablated. The fused-HOI loss (Eq. 9) has the same form as the HOI metric (Eq. 20). The HOI gain of "adaptive fusion" may therefore be the effect of training on the metric, and the table cannot separate the two.

(c) *The ablated bundles explain a small part of the gap to IMU-HOI.*

| Obj (cm) | IMU-HOI | w/o object-state mod. | w/o adaptive fusion | w/ IMU-HOI contact | Full |
|---|---|---|---|---|---|
| OMOMO | 17.17 | 12.64 | 12.26 | 11.53 | 11.46 |
| BEHAVE | 95.30 | 26.75 | 22.77 | 23.83 | 21.41 |
| HODome | 81.43 | 27.96 | 25.53 | 25.27 | 24.89 |

On BEHAVE, the variant without feedback, rest locking, bimanual closure and hand filtering is at 26.75 cm. It already has 93% of the reduction from 95.30 to 21.41 cm; the corresponding figure on HODome is 95%. The three bundles are worth 5.34, 1.36 and 2.42 cm on BEHAVE, out of a gap of 73.89 cm. The paper's narrative is that closed-loop state feedback makes long horizons work (Introduction, Secs. 3.4 and 4.4.1). Its own ablation says that almost all of the gain over the conference method comes from factors that are not isolated: the frozen human module, the static candidate and four-entry prior (presumably retained in this variant), the training curriculum, the lookahead, and whatever else differs.

(d) *Effect sizes of the three contributions are small where measured.* The new contact module changes downstream Obj by at most 0.38 cm on OMOMO, HODome and PAHOI, and makes HOI worse on OMOMO (8.28 to 8.58) and HODome (16.60 to 16.68) (Table 3). The refinement changes MPJPE of the authors' own pipeline by 0.00 to 0.07 cm and root error by 0.5 to 1.6 cm (Table 2, last two rows). No object-blind refinement control exists, so the gain cannot be attributed to the object cue; a residual head trained in-domain may improve an external pose estimator without seeing the object at all.

(e) *"Genuine synergy" is contradicted by Table 4.* Swapping in the new interaction module lowers macro Obj by 30.80 cm when the object module is IMU-HOI's (86.72 to 55.92), and by 1.23 cm when it is the new one (27.35 to 26.12). The two changes are strongly sub-additive, which is the opposite of synergy. The attribution also depends on the dataset. On HODome the interaction swap alone recovers 91% of the total Obj gain (81.43 to 29.92, with the full system at 24.89), and the object swap alone recovers 99% (to 25.27). The two redesigns are there alternative remedies for the same failure. On BEHAVE the interaction swap alone recovers 37%.

(f) *The measured loop gain is low during contact.* In Fig. 10(a) a 20 cm shift of the internal object state is forgotten within about five frames (median r below 0.10 within 0.15-0.17 s). This is good for stability. It also means that, during contact, the FK experts depend only weakly on the fed-back position: had they preserved "spatial continuity" with the previous fused state (Sec. 3.4.3), the shift would persist. Together with the bundle ablation, this leaves open what the feedback vector z_t (Eq. 10) contributes.

(g) *No oracle rows and no variance.* Fig. 6 uses ground-truth contact as input, so the Obj and HOI errors with oracle contact exist, but they are not reported. The word "seed" does not occur in the manuscript. Differences of 0.02 to 0.4 cm are interpreted throughout. One example is TransPose on IMHD² in Table 2, where 37.76 against 37.74 cm counts towards "lowering Obj across every host–dataset configuration".

**Why it matters.** Contributions 2 and 3 are stated as lists of mechanisms. For TPAMI, each named mechanism needs evidence that it does something, and the sum has to explain the headline. At present neither holds.

**What would resolve it.**

1. Single-factor ablations with at least three training seeds on OMOMO, BEHAVE and HODome. Interaction module: no pose feature; no factorization; no endpoint heads; no anticipation head; no coupling cues; D in {0, 5, 10}. Object module: no feedback z_t; no rotational descriptor; no rest lock; no bimanual candidate; no filter; no Λ; prior only (g = 0); gate only (β = 0); no fused-HOI loss alone. Refinement: the same head without object inputs.
2. The conference-style head ablation under the new protocol: FK only, inertial only (integration of the method's own v̂_O), static only.
3. An error budget from oracle substitutions: ground-truth contact, ground-truth hand anchors, ground-truth root, ground-truth object velocity.

### W3. No real-sensor validation: synthesized body IMUs, an optimistic noise model, a ground-truth initial state and a template body shape

**What and where.**

(a) *All body IMUs are synthesized, on every benchmark* (Sec. 4.1.1). The only real signal in the paper is the object IMU of IMHD². The sparse-IMU literature that the paper builds on (DIP, TransPose, PIP, TIP, PNP, GlobalPose) evaluates on real recordings (DIP-IMU, TotalCapture) and usually shows a live system. Neither the conference paper nor this extension contains a real seven-IMU capture.

(b) *The noise model is optimistic for orientation.* Orientation noise is a 1° offset, a 0.01°/√s random walk and 0.1° white noise (Sec. 4.1.1). The random walk amounts to less than 0.1° over a minute. Real sparse-IMU errors are dominated by sensor-to-segment calibration, soft-tissue motion and heading drift, which are several degrees and vary over time. The method leans on exactly the quantity that is most fragile in practice. Eq. 1 calls the forearm-object relative orientation B_s "directly observable from wearable sensors, invariant to global scene rotation and root drift". That holds only if the two IMUs share a heading reference. Magnetometer-free IMUs drift independently in yaw, and magnetometers are disturbed near the metal objects being manipulated (chairs, suitcases, monitors). None of this is modelled or discussed.

(c) *Acceleration synthesis removes what real accelerometers see at contact.* Accelerations are "±4-frame smoothed second-order finite differences". The ±4-frame stencil is the smoothing that TransPose introduced for 60 fps data, to my knowledge. At 30 fps it spans ±0.13 s, twice as long. Pick-up and put-down impacts disappear. The stencil is also centred: each synthesized sample depends on ground-truth positions several frames ahead, which a real sensor stream does not offer. Conclusions about contact-event timing (Sec. 4.3.3) may not transfer.

(d) *The object IMU is not specified as a physical sensor.* The manuscript does not say where on the object the IMU sits, whether the synthesized acceleration is that of the object origin, or how a lever arm is handled. The CVPR paper defines p_O as "the object IMU position"; this manuscript tracks the "object center", which it does not define. For the real IMHD² signals, the manuscript does not say how raw data become "world-frame free acceleration", nor which orientation serves as R_O.

(e) *The sim-to-real gap of the object stream is not measured.* Sec. 4.1.4 says that monitoring on IMHD² "uses synthesized streams", so the authors can run the same test sequences with a synthesized object IMU. That comparison is the direct measurement, and it is not reported. IMHD² has by far the lowest M-F1 (70.2% against 92 to 98% elsewhere, Table 3), but the table does not let a reader decide whether the real sensor, the label distribution or the metric definition is responsible (see Q16).

(f) *The initial state is ground truth and is never perturbed.* S_0 contains the object position, the binary interaction state and "first-window velocity initializers" (Sec. 3.1). The manuscript does not say how a user would obtain p_O(0) without a camera. Sec. 4.4.3 states that position offsets "remain unobservable from IMUs until palm contact resumes". An error in p_O(0) therefore persists at least until the first grasp. Fig. 10 does not answer the question: it injects a mid-sequence shock and measures convergence to the unperturbed rollout, not error against ground truth.

(g) *All subjects are replaced by a "neutral zero-shape template"* (Sec. 4.1.1). In human-only inertial mocap this is harmless. In HOI it is not: the object trajectory is the real one, while the hand trajectory is that of a mean-shape skeleton. For a subject whose limbs differ from the template, the "ground-truth" hand-object offset is wrong by centimetres and is no longer constant during a rigid grasp, which violates Eq. 5 in the ground truth itself. The contact labels from "palm-to-surface proximity" and the HOI metric (Eq. 20) depend on these hands. The manuscript does not discuss it.

(h) *"Mesh-free in both training and inference"* (contribution 1) is overstated. Sec. 4.1.1 itself says that the contact labels are generated from "palm-to-surface proximity", for which "object meshes serve solely for this offline annotation". Meshes are thus needed to produce the training supervision for any new object. "Mesh-free at inference; mesh-derived labels for training" is the accurate statement.

(i) *"6-DoF object trajectories"* (Introduction). The three rotational degrees of freedom are the IMU reading (Sec. 3.1). No rotation error is reported anywhere, including on the real IMHD² stream.

**Why it matters.** The Introduction motivates the work as "continuous HOI capture in unconstrained environments". Every number in the paper is obtained under conditions that no deployment has: near-perfect bone orientations, a shared heading, a known object position at t = 0, a mean-shape body. For a capture paper in TPAMI I consider real-sensor evidence necessary, not optional.

**What would resolve it.**

1. A real capture, even a small one: seven real IMUs, an optical or multi-view reference, a dozen sequences of a minute each, with the calibration procedure for S_0 described. If PA-HOI releases raw inertial streams (see Q19), that is an obvious candidate.
2. IMHD² test results with synthesized and with real object IMU, side by side, plus the object rotation error.
3. Robustness sweeps on synthesized data: orientation error of 3 to 10°, relative heading drift of 1 to 5°/min between body and object IMUs, an object-IMU lever arm of 10 to 30 cm, accelerations synthesized with a short causal stencil.
4. Initial-state sensitivity: perturb p_O(0) by 5, 10 and 20 cm, the object heading by 5 to 10°, the initial contact state and the velocities; report Obj and HOI against ground truth.
5. An account of the template-shape issue: how hand-object geometry is preserved, and results with subject-specific bone lengths.

### W4. Generalisation is asserted but not tested

**What and where.**

(a) *Sequence-level splits.* "All five benchmarks adopt an 80/20 sequence-level train/test split" (Sec. 4.1.1). Test subjects and test objects are then seen in training. OMOMO's original split is subject-disjoint (15 training and 2 test subjects, to my knowledge), and BEHAVE ships an official split; neither appears to be used. For a mesh-free method this matters more than usual. The hand-to-centre offset (û_s, ℓ_s) is not observable from IMUs and depends on where each object is held. Fig. 10(b) shows that after a grasp the estimate converges to the same value regardless of a 20 cm shift of the object before the grasp. The in-grasp offset is therefore regressed from learned priors and stored statistics, not inferred from where the object was. That is compatible with object-specific memorisation, and the split cannot rule it out.

(b) *Model selection appears to use the test split* (assumption A2). Sec. 4.1.4: "Under the two-way split of [CVPR], all stages and compared baselines uniformly monitor fixed 60-frame held-out windows for stage handoffs and early stopping. On IMHD², monitoring uses synthesized streams so real object-IMU recordings remain strictly unseen." The second sentence only makes sense if the monitored windows are test sequences. Sec. 4.5.1 likewise selects "handoffs by macro-mean held-out loss". The manuscript does not say explicitly which data are held out, and the word "validation" does not occur. If my reading is right, four training stages and all early-stopping decisions are tuned on the test set, and every sub-centimetre difference in Tables 2, 3, 5 and 6 is within selection noise.

(c) *The "generalization" section is in-domain joint training.* Sec. 4.5.1 opens with "To evaluate the cross-dataset generalization of IMU-HOI++" and then trains on all five datasets and tests on the same five. Its conclusion, "This confirms that IMU-HOI++ learns transferable interaction priors rather than dataset-specific heuristics", does not follow. Table 6 points to a simpler reading. The gains sit where root error drops (IMHD² −3.89 cm, HODome −2.75 cm), which is the human module seeing more motion data. The interaction-specific metric barely moves (macro HOI 13.00 to 12.83) and gets worse on OMOMO (+0.22) and BEHAVE (+0.83), which the text calls "minor local trade-offs".

(d) *"Zero-shot"* on IMHD² (Secs. 4.1.1, 4.2.1, 4.3.1, 4.5.1). The model is trained on the IMHD² training split with a synthesized object stream. Only the object signal is transferred from simulation to a real sensor. "Zero-shot" suggests more.

(e) *"Unseen-subject" in Sec. 4.3.2.* The 15-NN probe may be cross-subject, but under a sequence-level split the encoder that produces b_t has presumably seen the test subjects in training.

**Why it matters.** Contribution 4 claims "multi-dataset generalization studies". The practical value of a mesh-free system rests on new users and new objects. The manuscript gives no evidence for either.

**What would resolve it.** Subject-disjoint and object-disjoint splits (at least on OMOMO and BEHAVE); leave-one-dataset-out results for the joint model; a validation split carved from the training data for all selection, stated explicitly; "zero-shot" replaced by an exact description.

### W5. Claims exceed the measured accuracy, and several statements are contradicted by the manuscript's own tables and figures

**What and where.**

| Statement | Location | Evidence in the manuscript |
|---|---|---|
| "closed-loop anchoring eliminates object-side drift down to the host root floor" | Sec. 4.2.2 | Contradicted by Table 2. With ground-truth root (DIP* rows), Obj is still 11.35 / 26.18 / 16.20 / 25.02 / 9.09 cm. On IMHD², a ground-truth root lowers Obj only from 32.07 to 26.18 cm (with a weaker pose estimator). In the authors' own pipeline Obj exceeds Root on every dataset (21.41 against 16.19 on BEHAVE). The object-relative error dominates. |
| "IMU-HOI++ maintains firm palm attachment, consistent hand–object relative geometry, and grounded floor shadows across every regime" | Sec. 4.2.3 | HOI is 16.27 / 16.60 / 16.68 cm on the three minute-long benchmarks (Table 1). A 16 cm error on a hand-to-centre vector of a few tens of centimetres is not firm attachment. Fig. 3 shows one regime (two-handed holds). |
| "accurate, temporally coherent contact segmentation" | Contribution 2 | Segment F1 at 0.5 IoU is 40.5 / 37.3 / 45.4 and event F1 is 23.3 / 30.8 / 35.1 on the long benchmarks (Table 3). In Fig. 5 the mean hand-contact probability at the true onset frame is ≈ 0.4-0.5, the pre-onset floor is ≈ 0.11-0.17, and on BEHAVE the mean is ≈ 0.76 one second after onset and ≈ 0.79 one second before release. |
| Onset "rises cleanly across the 10-frame lookahead band" | Sec. 4.3.3 | The onset factors printed in Fig. 5 are 1.0x (OMOMO), 0.9x (BEHAVE) and 1.4x (HODome). Onset is no sharper than IMU-HOI on OMOMO and slower on BEHAVE. The text reports factors for release only (1.2x to 2.2x, which the figure supports). |
| "keeps minute-long errors tightly bounded at 21.41–32.07 cm Obj" | Sec. 4.2.1 | These are sequence means, not bounds. In Fig. 7(a) the cumulative mean of IMU-HOI++ is still rising at the end; it goes from ≈ 18 cm at 38 s to 32.8 cm at 63.7 s, which implies an average instantaneous error of about 55 cm over the last 25 s. Table 7 shows growth at dataset level, if its W = 60 LSTM row is the model of Table 1: frames after 4 s on the short-clip sets average 14.16 cm Obj against a full-clip macro mean of 9.94 cm, and Root grows likewise (8.27 against 5.57 cm). No error-against-time curve per dataset is given. |
| "demonstrating genuine synergy" | Sec. 4.4.1 | Contradicted by Table 4 (W2(e)). |
| "the primary driver of long-horizon tracking stability" | Sec. 4.4.1 | The bundle is worth 5.34 cm of a 73.89 cm gap on BEHAVE (W2(c)). |
| "reliably closes every long trajectory within 16.5–21.8 cm" | Sec. 4.4.2 | Three selected sequences (Fig. 8). The numbers are sequence-mean 3D errors, not loop-closure errors. |
| "rapidly re-anchors the object" | Sec. 4.4.4 | In Fig. 10(b), BEHAVE, the median residual is ≈ 0.3 one second after contact and 0.14 after three seconds, with an upper quartile of ≈ 0.35. |
| "comfortably real-time" | Sec. 4.5.3 | 12.1 ms per frame on a desktop RTX 4080 SUPER with CUDA Graph replay. The algorithmic lag is 0.33 s, four times the lookahead of DIP and TransPose (five future frames at 60 fps, about 83 ms) and far above PIP's reported 16 ms latency. No CPU or mobile timing. |
| "local hand–object fidelity becomes largely host-invariant", one of "two fundamental structural properties" | Sec. 4.2.2 | HOI sits in a band of 15.2-17.3 (IMHD²), 15.6-17.0 (BEHAVE) and 16.6-20.4 cm (HODome) for all five pose sources, including ground-truth root. A second reading is that HOI has hit a floor set by the unobservable grasp offset, which better pose cannot lower. The manuscript does not consider it. |
| Refinement "systematically" improves pose, "lowering Obj across every host–dataset configuration while preserving local grasp alignment" | Sec. 4.2.2 | MPJPE gets worse for TransPose on IMHD² (4.47 to 4.58). Two of the Obj differences are 0.02 and 0.04 cm, with no variance estimate. HOI changes by at most 0.15 cm in all 25 cells. For single-hand contact this follows from Eq. 16, which shifts the object with the refined hand (see minor issue 4). |
| "This confirms that IMU-HOI++ learns transferable interaction priors rather than dataset-specific heuristics" | Sec. 4.5.1 | Not tested (W4(c)). |

Related gaps in what is measured:

- **No measure of physical plausibility.** Penetration, hand-surface distance on contact frames and floor penetration can be computed at evaluation time with the dataset meshes that the authors already use for labels and renders.
- **No object rotation error** (W3(i)).
- **Only means.** The qualitative figures suggest heavy tails. In Fig. 8 the IMHD² example has 17.3 cm for IMU-HOI++ against a dataset mean of 32.07 cm; the same sequence gives IMU-HOI 25.6 cm against 83.42 cm and GlobalPose* 55.1 cm against 270.24 cm. A few catastrophic sequences seem to carry the means. Medians, percentiles and failure rates are needed.
- **No breakdown** by regime (rest, one hand, two hands, unheld), by object, or by time since initialisation. Sec. 4.4.3 is titled "Interaction Modes and Failure-Case Analysis" and contains no per-mode numbers.
- **"Contact" is redefined.** c_s is "active manipulative contact ... on a moving object" and is zero whenever the object is static (Sec. 3.3.1). A hand resting on a table or holding a box still counts as no contact. This is a legitimate modelling choice, but L-F1 and R-F1 are then not contact F1 in the sense used by the HOI literature, and the label thresholds are not given.

**Why it matters.** The absolute level matters for positioning. Multi-view capture, which produced the ground truth of these datasets, is accurate to within a few centimetres and resolves surface contact; monocular trackers on BEHAVE report object errors of several centimetres after alignment, to my knowledge. This system, under idealised sensing, gives object centres within 20 to 30 cm and hand-object offsets within 7 to 17 cm, with segment F1 below 50% on long sequences. That is coarse interaction tracking. It may still be useful, but the applications named in the Introduction (robot learning from demonstration, ergonomic assessment) need a statement of what accuracy they require. Overstated wording will not survive a TPAMI review and distracts from what the system does achieve.

**What would resolve it.** Rewrite every statement in the table to what the numbers support. Add distributional statistics, time-resolved curves per dataset, the regime and object breakdowns, mesh-based plausibility metrics and rotation error. State the accuracy level in the abstract and position it against vision-based and hybrid capture.

### W6. Baselines are uncontrolled and weak; trivial, classical and smoothing references are missing

**What and where.**

(a) *The "*" baselines are not a controlled reference.* Each pairs a pose estimator with "a learned object-velocity regressor integrated from p_O(0)" (Sec. 4.1.3). The conference paper describes the construction as each backbone "augmented with an object-IMU branch and an object-velocity head". The object IMU input is the same for all four, yet Obj on 5.7 s OMOMO clips ranges from 18.91 cm (GlobalPose*) to 66.63 cm (DIP*, which even has ground-truth root). The spread must come from how the object head is attached to each backbone and trained with it, which the manuscript does not describe. It does not reflect the limits of inertial integration. On IMHD² the four baselines have 270 to 354 cm of error in a room-sized volume. The statement that "velocity-integrating baselines accumulate meter-scale drift on minute-long sequences" (Sec. 4.2.1) is a statement about these heads. On PAHOI, the best of them beats the full system in Obj (8.29 against 8.41), and plugging the new modules into GlobalPose or TransPose makes PAHOI Obj worse than the baseline of the same backbone (9.03 against 8.29; 16.46 without refinement against 11.84; Table 2). The text restricts its claim to "HOI and long-horizon Obj errors on every host family" and does not mention these cells.

(b) *No trivial references.* What is the error of (i) leaving the object at p_O(0); (ii) attaching the object rigidly to the pelvis with its initial offset; (iii) attaching it to the hand with the offset latched at grasp onset, switched by the predicted contact, with no learning? In Table 5 the variant with a "fixed closed-form gate" is within 0.6 to 1.4 cm Obj of the full model, which suggests that simple rules carry most of the result.

(c) *No classical estimator.* The problem is contact-switched kinematic-inertial fusion with zero-velocity updates. A Kalman or complementary filter that integrates object acceleration, applies a zero-velocity update at rest, and uses the hand position as a pseudo-measurement when contact probability is high is the natural non-learned reference. It would use the same contact and pose inputs.

(d) *No smoothing baseline for contact.* The central contact finding is that the conference predictor's outputs "fracture mid-grasp" (Sec. 4.3.1; 89 switches against 12 in Fig. 4(b); segment F1 in Table 3). Over-segmentation of frame-wise classifiers is a known problem with standard remedies. The manuscript does not test whether hysteresis, a minimum-duration filter or an HMM on IMU-HOI's probabilities closes the gap. The object module itself applies hysteresis to contact (Sec. 3.4.3).

(e) *No reference to camera-based or hybrid accuracy.* I'm HOI on IMHD², or a vision-based tracker on BEHAVE, would show the reader what removing the camera costs.

**Why it matters.** With only weak competitors and a confounded conference baseline (W1), the tables cannot show that the learned machinery is needed. A reader from inertial navigation or robotics will ask for the filter in (c) first.

**What would resolve it.** One backbone-independent object inertial-odometry baseline; the three trivial references; one contact-aided filter; a post-filtered IMU-HOI contact baseline evaluated with segment F1, event F1 and switches per minute; a camera-based reference for context.

### W7. The qualitative evidence is selective, and several figures do not show what the text says

**What and where.** The table gives my verdict per figure; the evidence follows.

| Fig. | Readable at print size? | Shows what the text says? | Cases representative? |
|---|---|---|---|
| 1 Overview | Yes, dense | Yes | n/a |
| 2 Transition supervision | Yes | Yes; it is a schematic | n/a |
| 3 Qualitative comparison | Yes, but scale differs per cell | Partly: "every regime" is claimed, one regime is shown | No stated rule; two-handed windows only |
| 4 Pose encoding and timeline | Yes | (a) partly; (b) for that sequence | (b) one sequence, above dataset-level accuracy |
| 5 Event-aligned curves | No: annotations of about 5 pt | Release yes; onset no | Dataset-level |
| 6 Contact sensitivity | Yes | Yes | Dataset-level |
| 7 Drift curves | Curves yes; meshes ≈ 7 mm high | Partly: cumulative means; meshes show another quantity | Two sequences, both harder than average for the method |
| 8 Top-down trajectories | Yes | "closes every long trajectory" rests on three sequences | One sequence per dataset; below the dataset mean in four of five |
| 9 "Failure modes" | Contact spheres ≈ 1 mm | No: no failure of IMU-HOI++; undefined baseline | Six selected windows, four from OMOMO |
| 10 Perturbation recovery | Small (0.81 column width) | Contraction yes; "rapidly re-anchors" overstated | Dataset-level |

- **Fig. 3.** All five rows are "2–3 s two-handed windows", the one regime for which a dedicated candidate was added. The selection rule and the position of each window in its sequence are not given. Sec. 4.2.3 calls them "representative" without support. There are no per-cell errors. The text itself mentions "wide auto-zoom framing": cells are rendered at different scales (TIP* on HODome is tiny), so they cannot be compared visually.
- **Fig. 4(a).** It compares a feature trained with contact labels to raw input. A supervised feature separating its own classes better than raw input is expected and says nothing about what the pose prior adds to the inertial cues. The text says b_t forms "clean cross-subject clusters" and concedes "partial overlap" on BEHAVE and HODome. In those two panels the four classes are largely mixed, with balanced accuracies of 0.64 and 0.58.
- **Fig. 4(b).** One BEHAVE sequence with 91.1% four-state accuracy and 12 switches against 8 true transitions. No dataset-level value of this accuracy or of the switch count is given. The nearest dataset-level number, Joint Acc on BEHAVE, is 80.5% (Table 3).
- **Fig. 5.** In the object-motion rows on BEHAVE and HODome, the mean p_m is ≈ 0.45-0.6 just before a motion onset and ≈ 0.5-0.6 after a motion offset. The detector is weakly discriminative around events, which the text does not discuss. In the same rows the dashed ground-truth mean is not a step: it is ≈ 0.5-0.75 one second before an onset. The caption does not explain this. The likely reason is that other motion segments fall inside the ±1 s window. If so, half or more of the motion onsets follow a previous motion segment by less than a second, and the labels contain many sub-second rests (Q12). The hand-contact rows show clean ground-truth steps, so some event selection was applied there; it is not described.
- **Fig. 7.** The two sequences are harder than average for IMU-HOI++ (32.8 and 33.7 cm against a BEHAVE mean of 21.41 cm), which is to the authors' credit. The curves are cumulative means, which are smooth by construction and hide instantaneous growth (W5). The meshes are pelvis-anchored, so they do not show the root error that makes up much of the plotted Obj. In (a) the ball looks "stably cradled" in interval D while the implied instantaneous Obj error there is about half a metre. In (b), "Our interaction + IMU-HOI object" ends near 76 cm, above IMU-HOI at ≈ 64 cm. The new interaction module makes that pipeline worse on this sequence, and the text passes over it.
- **Fig. 8.** One sequence per benchmark, no selection rule. For IMU-HOI++ the displayed error is below the dataset mean in four of five rows (17.3 against 32.07; 16.5 against 21.41; 21.8 against 24.89; 7.0 against 8.41). A top-down view hides vertical error.
- **Fig. 9 ("failure-case analysis").** It contains no failure of IMU-HOI++. All six panels are failures of a baseline, and the baseline is the undefined four-branch variant, labelled "IMU-HOI" like the three-branch method elsewhere. Panel (f), titled "Static-gate freeze", is a failure of the static branch that the authors added to that variant; the published method has none. Four of six cases are from OMOMO, in windows of 1.3 to 2.0 s. Panels (a)-(c) and (e) are pelvis-anchored, (d) and (f) use a window-start world frame. The manuscript does not say in which frame the printed window errors are computed; "Obj <0.1 cm" in (d) is a global error only if the table had not moved since t = 0. The two failure classes are defined by green and red contact spheres that are about 1 mm in print.
- **Fig. 10.** The residual r is measured against the unperturbed rollout, not against ground truth. It shows contraction, not accuracy. Panel (a) is the easy case, since hand FK candidates do not need the previous position. Panel (b) is the relevant one for deployment, and there recovery waits for the next grasp and then takes seconds (W5).
- **Fig. 6.** Clear and useful. The perturbation levels are not related to the error statistics of either contact predictor, so "aligning closely" (Sec. 4.3.1) is qualitative. The text quotes "20% flipped frames"; the last data point is at about 18%.
- **Figs. 1 and 2.** Readable. Fig. 1 is dense but well organised. In Fig. 2 the "Physical state & IMU" trace is a stylised curve, not data; the caption should say so.

**Why it matters.** Qualitative evidence carries much of the weight in HOI papers. Here every visual comparison is one that the method wins, none has a stated selection rule, and the one figure announced as failure analysis shows only a baseline failing.

**What would resolve it.** State a selection rule and follow it (for example the sequences at the 25th, 50th and 75th percentile of Obj for IMU-HOI++). Use a fixed camera and print per-cell errors. Show unimanual, regrasp and late-sequence windows. Replace cumulative means with instantaneous error, pooled over each test set, with percentile bands. Add world-frame renders. Give dataset-level switch counts. Add a real failure gallery (W8). Use the same IMU-HOI everywhere, or name the variant and tabulate it.

### W8. Limitations and failure cases of IMU-HOI++ are essentially not reported

**What and where.** The whole treatment of limitations is one sentence at the end of Sec. 4.4.3, naming root drift and unobservable offsets during unheld motion. The word "limitation" does not occur in the manuscript. The conference paper had a limitations paragraph; the journal version has less. The first of the two stated limits is not the dominant one (with ground-truth root, Obj remains 9 to 26 cm; W5). Restrictions that follow from the method but are not stated:

1. One rigid object, instrumented in advance, with known identity and known initial position.
2. Contact is modelled for the two hands only. Sec. 4.1.1 lists sitting among the interactions of the long datasets, and BEHAVE contains objects carried on the body or moved with the feet (to my knowledge: a backpack worn on the back, a yoga ball). In the regime prior of Eq. 7 such frames fall under the inertial entry (object moving, no hand in contact), which is pure velocity propagation.
3. The rest lock is a threshold rule on object rotation and acceleration (Sec. 3.4.3). An accelerometer cannot tell rest from constant velocity. A suitcase rolled smoothly, or any wheeled or sliding object, is the obvious failure case. Fig. 9(f) shows a static branch freezing a moving mop in the baseline. The same risk exists for the proposed rule and is not examined.
4. The quasi-rigid grasp. Regrasping at another point, sliding, hand-over, articulated objects (OMOMO's mop and vacuum are two-part objects, to my knowledge) and deformable objects.
5. No wrist or finger sensing. The hand anchor follows from the forearm IMU alone. Small hand-held objects, for which wrist articulation dominates, are outside the scope; the five datasets contain medium and large objects.
6. Root drift is transferred to the object at each regrasp, where it stays after release. A resting object is better localised than a walking human, yet the system re-anchors the object to the human and uses the object only weakly to correct the root (root gains of 3 to 5% on the long datasets, Table 2).
7. Horizons beyond about one minute are untested. The longest median durations are 47 to 61 s.
8. The conditions listed under W3 and W4: synthesized IMUs, shared heading, template shape, per-dataset training with seen objects, mesh-derived labels, 0.33 s lag, a desktop GPU.

**Why it matters.** TPAMI readers will try to use or extend the system. The limits above decide whether it applies to their case. A paper that reports only the failures of its predecessor gives no basis for that judgement.

**What would resolve it.** A limitations section covering the points above. A failure gallery of IMU-HOI++ taken from the worst decile of test sequences per dataset, with causes. Separate numbers for non-hand interactions and for wheeled objects.

### W9. Novelty and positioning: an accumulation of components with unacknowledged precedents, and a contribution list that is not cleanly delimited

**What and where.**

(a) *Relative to the conference paper.* The contact model, the offset parameterisation, the chained inertial candidate and the gate are carried over (Section 2.1). The additions are individually modest: a pose feature as extra input, a product of two probabilities, two auxiliary heads, two more candidates, the previous estimate as an extra network input, a threshold rule, a constant-gain filter, a residual refinement head. The manuscript uses "closed-loop" 43 times. In estimation, the term means that a measurement corrects the state. Here no position measurement exists; the "loop" is autoregressive conditioning on the previous estimate, and its measured gain during contact is low (W2(f)). The term should be defined once and used with care, all the more since the conference paper applied it to the earlier design.

(b) *Relative to the literature.* The mechanisms have close precedents that the manuscript does not cite or discuss:

- Contact-switched fusion of limb kinematics with inertial propagation is the core of legged-robot state estimation (Bloesch et al., RSS 2012; Hartley et al., IJRR 2020). The "regime-dependent observability" framing of Sec. 3 belongs to that tradition, but no observability statement is formalised.
- The rest lock is a zero-velocity update, standard in inertial navigation since foot-mounted pedestrian tracking (Foxlin, 2005).
- The object-velocity encoder is learned inertial odometry (IONet, RoNIN, TLIO).
- Boundary heads and consistency between boundaries and frame labels are established in action segmentation as remedies for over-segmentation (MS-TCN's smoothing loss; BCN; ASRF). Only the metric is cited.
- Inferring contact and object motion from body motion alone is the subject of Interaction Replica (IMU suit plus head camera, contact predicted from pose), ECHO (head and wrist tracking to body, object and contact) and the 2026 preprint IMU4D (wearable IMUs to body motion and handled objects, without an object sensor; I checked the latter only at the level of its arXiv text). Contribution 2 should be positioned against these.
- UWB ranging between sensors (Ultra Inertial Poser) and egocentric SLAM (EgoLocate) make exactly the quantities observable that this paper declares unobservable. The choice of a purely inertial design should be argued against adding one such cue.

(c) *The contribution list* is audited in Section 2.2. Two technical contributions remain, each a bundle.

**Why it matters.** TPAMI asks for a clear statement of what is new in kind. As written, a reader cannot separate the new idea from the engineering needed to pass a harder protocol. My own reading is that the most transferable ideas are the factorization with its re-use as a fusion prior, and the internal/published state split. They are currently buried among a dozen mechanisms of unknown individual value.

**What would resolve it.** A related-work section covering (b). A contribution list reduced to what the ablations of W2 support. An explicit list of what is retained from the conference version. A defined, sparing use of "closed-loop".

### W10. Clarity and reproducibility: an overloaded Method, unspecified hyperparameters, terminology drift between Method and Experiments, and promotional prose in the Experiments

**What and where.**

(a) *Where a reader gets lost.*

- **Sec. 3.4.3** packs four mechanisms into one subsection. The paragraph "Quiescent rest locking and contact filtering" introduces two rules and nine symbols (Δτ_s, τ_rot, τ_acc, τ_on, τ_off, α_f, β_f, x_s, ẋ_s) in a single sentence, with no values and no equation for the tracker.
- **Eqs. 12 and 13.** Five-way weights are folded back into four effective weights and modified hand candidates. The purpose of the fold only becomes clear at Eq. 16.
- **Two object trajectories.** The internal p̂^cl (Eq. 14) and the published p̂_O (Eq. 16) are both recursive, with the same weights. Which one is stored, fed back, supervised and evaluated has to be collected from four places. The losses of Sec. 3.5.1 are described for the closed-loop trajectory; the manuscript does not say whether the published trajectory, the one that is evaluated, receives any loss.
- **Sec. 3.5.2.** Every published frame re-runs the first two modules over 70 frames and "replays" a stored prefix in the third. The reason for not carrying hidden states forward is never given. The "59-frame echo" of Fig. 10 is explained in Sec. 4.4.4 by one sentence built around "the stored, unrewritten perturbed frame t_p".
- **Sec. 3.3.1** calls the conditional encoder "causal" and then gives it cues "aggregated over local windows within the D-frame lookahead".
- **Introduction, paragraphs 4 and 5,** introduce six coined terms before any definition ("motion-conditioned hand attribution", "contact-derived physical prior", "adaptive expert fusion", "decoupled per-hand FK experts", "bimanual geometric closure", "quiescent rest locking"). Paragraph 6 uses "published outputs" and "internal closed-loop state" before either is explained.
- **"Stage"** means a module in the "three-stage" cascade (Sec. 3.1), a training phase in "Stage I-IV" (Sec. 3.5.1), and a module in a different order in the conference paper. "Stages III–IV" in Table 3 is ambiguous on first reading.

(b) *Reproducibility.* There is no supplementary material, and none of the following has a value: λ_mar, the class weights w_{s,t}, λ_aux, Δk, the width of the Gaussian boundary targets, β and τ (only "β = τ" near initialisation is mentioned), τ_bi, τ_rot, τ_acc, Δτ_s, τ_on, τ_off, α_f, β_f, Δτ_v, the quantile levels in Λ, the threshold for "confident contact frames", the scheduled-sampling schedule, the size of the velocity perturbation in Stage II, the thresholds that define m_t and c_{s,t}, batch size and training length. The losses L_vel, L_traj, L_exp, L_biman and L_ref are described in words, without formulas or weights. No dataset statistics are given (sequences, frames, subjects, objects, class balance, train and test counts), although Sec. 4.5.1 says that dataset sizes "span over an order of magnitude". Code release is not mentioned.

(c) *Terminology drift between Method and Experiments.*

- The pose estimator is the "human motion module" in Sec. 3 and the "host", "backbone" or "human branch" in Sec. 4. "Host" occurs 13 times in Sec. 4 and never in Sec. 3. In Sec. 4.5.3 "host-side" means the CPU.
- "Persistent object-state modeling" (Sec. 3.4.3) becomes "object-state mod." (Table 5), "persistent state feedback" (Sec. 4.4.1) and "closed-loop state modeling" (Sec. 4.5.3).
- "Rest locking", "static anchor", "static gate" and "static-hold" are used for neighbouring things.
- Transitions are "start/end" in Sec. 3.3.2, "onset/offset" in Fig. 5 and "onset/release" in the text.
- "Joint Acc" (text), "J-Acc" (Table 3) and the "four-state accuracy" of Fig. 4(b) are two different measures under three names.
- "Handoff" is a training-stage switch in Secs. 4.1.4 and 4.5.1 and an object hand-over in Sec. 4.4.3.
- "Obj" in tables is "Obj Err" on the axes of Figs. 6 and 7. Table 2 writes "IMUHOI++".
- Mechanisms described in the Method are never evaluated (Λ, the rotational descriptors, the pair gate, the transition heads, Eq. 19). Things evaluated in the Experiments are never introduced (the four-branch IMU-HOI, the "steady-state" subsets of Table 7).

(d) *Undefined terms.* "Four-branch static-hold IMU-HOI"; "two-way split"; "stage handoffs"; "sensor bus"; "active channels" (in L_ord); "steady-state" (Table 7); "multi-scale object rotational/translational intensity summaries"; "CUDA Graph replay"; "auto-zoom framing".

(e) *Style of Sec. 4.* Most paragraphs end with an evaluative synthesis: "decisive leap", "genuine synergy", "fundamental structural properties", "strongly self-stabilizing", "cleanly prevents", "comfortably real-time". "Cleanly" occurs six times in Sec. 4. Neutral or negative results are worded away: HOI getting worse with the new contact module becomes "operate near saturation and shift by at most 0.38 cm"; the onset slopes are not mentioned; the PAHOI plug-in regressions are not mentioned. This register makes a careful reader distrust statements that are in fact supported.

**Why it matters.** The Method cannot be re-implemented from the manuscript, and the Experiments cannot be read without constant cross-checking against the tables.

**What would resolve it.** A hyperparameter table and loss definitions in an appendix. A dataset statistics table. A table of state variables (who writes, who reads, which is supervised, which is evaluated). One name per concept, with the same names in both sections. Sec. 3.4.3 split into short paragraphs with equations for the rest lock and the filter. The Experiments rewritten in a descriptive register, with negative findings stated as such.

---

## 5. Minor issues

**Notation**

1. Symbol collisions: β (Eq. 8), β_s(t) (Eq. 11) and β_f (filter gain); τ (temperature), τ_bi, τ_rot, τ_acc, τ_on, τ_off (thresholds), Δτ_s, Δτ_v (strides) and τ as the time index in Sec. 4.4.2; w_t and w̃_t (fusion), w_{s,t} (loss weights, Eq. 3) and w_i (sampling, Sec. 4.5.1); x_t (context vector) and x_s(t) (filtered position); B_s(t) (rotation), superscript B (bimanual) and b_t (pose feature); â_t (anticipation) and a_O (acceleration); d_s (grasp offset) and d (perturbation, Sec. 4.4.4); r_t (root) and r(k) (residual); p for probabilities and for positions; the tilde marks folded quantities in Sec. 3.4.3 and the perturbed rollout in Sec. 4.4.4. The label of Eq. 14 in the source is `eq:published`, although the equation defines the internal state.
2. Eq. 7 "recovers" p̄_s = clip(p_s / p_m, 0, 1), which by Eq. 2 equals the conditional probability that the network already outputs. Say why the conditional is not passed directly, and what happens as p_m tends to 0.
3. Eq. 7 assumes that left and right contact are independent given motion, and gives two-handed mass to both hand entries. Worth one sentence.
4. Eq. 20 uses ĥ_s, which in Sec. 3 denotes the baseline anchor, while the published object is aligned to the refined anchor ĥ^ref_s. State which hands enter the metric. If refined hands are used, HOI is invariant to refinement during single-hand contact by construction of Eq. 16, and "while preserving local grasp alignment" (Sec. 4.2.2) is not an empirical finding.
5. L_ord = ReLU(t̄_start − t̄_end): a window that starts in contact and contains a release followed by a new onset has its end before its start. State how "active channels" handles this and windows with several events.
6. Sec. 3.1 calls c_0 a "binary interaction state". Is it the triplet (L, R, m)?
7. Sec. 3.4.4 sits under "Closed-Loop Object-State Estimation" although it refines the human.
8. Sec. 4.5.2 says inference "resets hidden states every W frames". By Sec. 3.5.2 states are re-initialised at the window start for every published frame.

**Metrics**

9. MPJRE is "the mean absolute axis-angle component error". This is not a geodesic rotation error, depends on the parameterisation, and matches neither the conference "Ang Err" nor the literature (SIP error, global angular error). Report standard metrics.
10. MPJPE over 22 joints does not isolate the hand anchors, which are what matters for HOI. Report hand-anchor error, root-relative and global.
11. Jitter is in mm/frame², the conference used mm/s³ on joints, and no ground-truth value is given. For scale: 3.4 to 3.8 mm/frame² at 30 fps is about 3.1 to 3.4 m/s², as large as the accelerations of a carried object. Without the ground-truth value a reader cannot tell how much of it is estimation jitter.
12. Segment F1 and event F1 are "pooled across hands and test sequences". State whether the object-motion channel is included, the matching rule, and why pooling is used here while other metrics are per-sequence means.
13. M-F1 on IMHD² needs an explanation (Q16).

**Tables**

14. Table 1: GlobalPose* and IMU-HOI have the identical OMOMO root error of 7.17 cm. Please verify.
15. Table 2: twenty numeric columns at script size with 1 pt column separation. Split it, or show differences to the baseline of each backbone.
16. Tables 3 and 4: column separation below 1 pt. On page 13 the row label "Our interaction + IMU-HOI object" touches the first number.
17. Table 7: the caption is cryptic ("steady-state cm on short (t ≥ 120) and minute-long (t ≥ 480) sets"). The table mixes a window-length study with a backbone study, has no seeds, and shows no trend for LSTM across W (28.30, 27.95, 29.19 cm Obj on the long sets). Consider moving it to an appendix and using the space for a lookahead ablation.
18. Sec. 4.5.3: 25% more parameters and 27% more FLOPs, but 12.1 ms against 6.2 ms wall-clock. State whether IMU-HOI is timed with the same CUDA Graph setup, and where the extra time goes.

**Figures and layout**

19. Fig. 1(a) labels the object "no mesh" next to a rendered mesh. The caption explains it; a marker-style glyph would avoid the confusion.
20. Fig. 5: explain the non-step ground-truth mean in the object-motion rows and the event selection. State whether IMU-HOI has the lookahead that the gray band suggests.
21. Fig. 9: give the frame of the printed errors and enlarge the contact spheres.
22. Figs. 5, 7 and 10 are set at column width or below, with annotation fonts of about 5 pt by my estimate.
23. Float placement: Table 1 precedes the setup section that defines its metrics and baselines; Fig. 4 is placed in Sec. 4.2 and discussed in Sec. 4.3.2; page 13 holds three figures, two tables and a few lines of running text; Fig. 1 is cited in the Introduction and printed on page 4.

**Text**

24. "Zero-shot" (four occurrences) should be "sim-to-real transfer of the object-IMU stream".
25. Sec. 4.3.4 quotes "20% flipped frames"; the last data point of Fig. 6 is at about 18%.
26. Sec. 4.2.1 says the system "remains closely competitive" in MPJPE with backbones "such as GlobalPose*". GlobalPose* is better on four of five datasets (Table 2: 2.46 / 4.85 / 3.24 / 3.17 / 1.81 against 2.70 / 4.24 / 3.56 / 3.55 / 1.96). Say so.
27. Template leftovers to remove: index terms, the related-work sentence, the "Manuscript received" line.
28. For the future bibliography: the conference paper cites arXiv:2205.02830 twice under two titles (its references 7 and 8); it appears to be the same work (Interaction Replica).

---

## 6. Questions for the authors

- **Q1.** What changed between the conference evaluation and this one on OMOMO, where clips are short in both? Please list every change.
- **Q2.** Is IMU-HOI in Tables 1 and 4 the published three-branch model? With co-fine-tuned human module? With the object-stationarity gate? With or without the 10-frame lookahead? How is it initialised at each window, and was its training adapted to the online protocol?
- **Q3.** What exactly is the "four-branch static-hold IMU-HOI", and what are its Table 1 numbers?
- **Q4.** In "w/ IMU-HOI contact", where does p_m come from? Stages III-IV are retrained "identically": is the conference predictor fine-tuned in Stage IV, and against which targets?
- **Q5.** Where do the "held-out windows" of Sec. 4.1.4 come from? Is any test sequence used for early stopping or stage switching? Selection monitors 60-frame windows: is the full-sequence online error ever used for model selection? On which data were the thresholds of the rule-based parts (rest lock, hysteresis, filter gains) tuned?
- **Q6.** Are DIP, TIP, TransPose and GlobalPose retrained per dataset, or are released weights used? At 30 fps? With which lookahead? How is the object-velocity head attached to each backbone?
- **Q7.** In Table 2, are your modules retrained for each pose estimator? What happens if modules trained on your human module are applied unchanged to another one?
- **Q8.** How would a user obtain S_0, in particular p_O(0) and the velocity initialisers, without a camera?
- **Q9.** Where is the object IMU assumed to be mounted in the synthesis? On IMHD², how are the raw signals converted to world-frame free acceleration, which orientation is used as R_O, and how is a common heading with the body IMUs established? Is the IMHD² ground-truth object orientation independent of the object IMU?
- **Q10.** Is the hand anchor the wrist joint or a palm point? If a palm point, how is the unobserved wrist rotation handled?
- **Q11.** With the zero-shape template, how are the hand-object distance and the floor contact preserved for subjects of different size? Are contact labels computed with the subject's own shape?
- **Q12.** What thresholds define m_t and c_{s,t}? How many segments per minute do the labels contain per dataset, and what is the minimum segment length? Fig. 5 suggests many sub-second rests in the motion labels: are these real pauses or threshold flicker? On BEHAVE's 30 fps registrations, how much of it comes from registration noise?
- **Q13.** Is the rest lock active during training? What are its thresholds, how often does it fire on the real IMHD² stream, and what is its false-lock rate on smoothly rolled objects (suitcase, skateboard)?
- **Q14.** Fig. 10(a) shows that a 20 cm shift of the internal state is forgotten within about five frames during contact. What does the feedback vector z_t contribute in contact? Does the FK expert reduce there to a regression from its hidden state, B_s and Λ?
- **Q15.** Sec. 3.5.1 trains on "W-frame windows initialized from ground-truth window-start states", with noise on the initial velocities and on Λ. Is the window-start object position ever perturbed in training? At test time it carries 20 to 30 cm of error.
- **Q16.** How is M-F1 computed? Fig. 4 states that non-contact is minimal on IMHD², so m = 1 on almost all frames there. A positive-class F1 of 70% would then mean that motion is detected on about half of the frames, which is incompatible with hand F1 above 90% under p_s ≤ p_m. Is F1 macro-averaged over the two classes, or averaged per sequence? The two contact predictors of Table 3 also obtain nearly the same M-F1 on IMHD² (70.0 and 70.2), which suggests a property of the metric or labels.
- **Q17.** Why re-run a 70-frame window for every frame instead of carrying recurrent states forward?
- **Q18.** What is Δk relative to D = 10? If Δk ≤ D, the anticipation head detects events inside the lookahead buffer.
- **Q19.** As far as I can tell from its public description, PA-HOI was captured with a hybrid optical-inertial system, with inertial sensing on the subjects and possibly on the objects. Are raw inertial streams available? The manuscript says only IMHD² has real object-IMU recordings.
- **Q20.** The noise model is "fixed per-sequence". Is the realisation also fixed across training epochs? What is the variance of the test results across noise seeds?
- **Q21.** For rotationally symmetric objects such as the BEHAVE yoga ball (Fig. 7(a)), what does the ground-truth orientation represent, and what would a real IMU on a rolling ball measure?
- **Q22.** OMOMO's mop and vacuum are articulated, to my knowledge. Which part carries the IMU and defines p_O (Fig. 9(f))?
- **Q23.** Were the per-hand FK heads of the conference model shared or separate? Sec. 3.4.2 presents decoupled experts as new, and Table 5 ablates a "shared FK head".
- **Q24.** How were the windows and sequences of Figs. 3, 4(b), 7, 8 and 9 selected?
- **Q25.** Does the published trajectory of Eq. 16 receive any training loss?
- **Q26.** Will code, trained models and the preprocessing (IMU synthesis, labels, splits) be released?

---

## 7. Requested additional experiments and analyses

### Must-have

1. **A fair conference baseline** (W1): IMU-HOI as published, with the frozen human module, with the static candidate, and with matched lookahead and curriculum, in Tables 1 and 4; both methods under the conference protocol; a reconciliation of conference and current numbers.
2. **Single-factor ablations with at least three seeds** (W2) for the interaction module, the object module and the refinement (object-blind control), including a lookahead ablation D in {0, 5, 10}.
3. **Head ablation and oracle error budget** (W2): FK only, inertial only, static only; ground-truth contact, hand anchors, root and object velocity.
4. **Real-sensor evidence** (W3): a small real seven-IMU capture with reference; IMHD² with synthesized against real object IMU; object rotation error.
5. **Robustness to sensing and initialisation** (W3): orientation error, relative heading drift, object-IMU lever arm, causal acceleration synthesis; perturbed S_0, evaluated against ground truth.
6. **Generalisation** (W4): subject-disjoint and object-disjoint splits; leave-one-dataset-out with the joint model; a validation split for all model selection.
7. **Reference baselines** (W6): static object; pelvis-attached; hand-latched rule; contact-aided filter with zero-velocity updates; one backbone-independent object inertial-odometry baseline; hysteresis or HMM smoothing of IMU-HOI's contact.
8. **Distributional and time-resolved reporting** (W5): medians and percentiles; instantaneous error against time since initialisation, pooled per dataset; breakdown by regime and by object; switches per minute at dataset level.
9. **Failure cases of IMU-HOI++ and a stated selection rule for all qualitative figures** (W7, W8).
10. **Dataset statistics, label definitions, hyperparameters and loss definitions** (W10).

### Nice-to-have

1. Mesh-based plausibility metrics at evaluation time (penetration, hand-surface distance on contact frames, floor penetration).
2. A camera-based or hybrid reference on IMHD² or BEHAVE, to show the cost of removing the camera.
3. Hand-anchor error per pose estimator; standard pose metrics; the human module on DIP-IMU or TotalCapture.
4. Streaming inference that carries hidden states, against the sliding-window replay; CPU and laptop timing.
5. Reliability diagrams for p_m and p_s, since they act as fusion priors.
6. An analysis of the information flow at regrasp: how much root drift enters the object estimate, and whether a resting object can serve as a landmark for the root.
7. Separate results for non-hand interactions (sitting, body-carried objects) and wheeled objects.
8. Horizons of several minutes on new real data.
9. A short formal statement of what is observable in each regime, to back the framing of Sec. 3.

---

## 8. Scores, recommendation, confidence

| Criterion | Score (1-5) | Comment |
|---|---|---|
| Novelty | 3 | New relative to the conference paper in pipeline order, factorization and state handling. Each component has close precedents, and the setting is the conference one. |
| Technical soundness | 3 | The design is coherent and specified at equation level. Open points: rule-based parts, L_ord, the "closed-loop" and "stateless" framing, the reference used in the perturbation study, training windows that always start from ground truth. |
| Experimental evidence | 2 | Large in volume. Confounded conference baseline, bundle-only ablations that do not explain the headline, no seeds, synthesized body IMUs only, no test of generalisation, apparent test-set model selection, weak baselines. |
| Clarity | 3 | The Method is complete but overloaded and not reproducible without a supplement. The Experiments are promotional, and terminology drifts between the two sections. |
| Significance | 3 | A relevant and under-explored setting. Significance for HOI capture depends on real-sensor validation and on results for unseen subjects and objects, both absent. |

**Recommendation: Major Revision.**

The core is worth publishing in a journal: an online inertial HOI pipeline that survives minute-long sequences, with a clean interaction-state formulation. I could not support acceptance without (i) a fair and reconciled comparison with the conference method (W1), (ii) ablations that isolate the named mechanisms and explain the headline (W2), (iii) real-sensor evidence and sensitivity to the initial state (W3), (iv) subject- and object-disjoint evaluation with proper model selection (W4), and (v) claims rewritten to the measured accuracy, with limitations and failure cases (W5, W7, W8). If the authors cannot provide (i) to (iv) within a revision cycle, the appropriate outcome is reject and resubmit.

**Confidence: 4.** I know the HOI capture and sparse-inertial literature and checked every number quoted in the text against the tables. My confidence is limited by the absence of code and supplementary material, by details of dataset splits and contents that I state from memory (marked "to my knowledge"), and by figure inspection at the packet's resolution only.

---

### Literature referred to in this review (beyond the manuscript's citation keys)

- Guzov et al., "Interaction Replica: Tracking Human-Object Interaction and Scene Changes From Human Motion", 3DV 2024 (arXiv:2205.02830).
- Petrov et al., "ECHO: Ego-Centric modeling of Human-Object interactions", arXiv:2508.21556.
- Hsu et al., "IMU4D: 4D Human-Object Understanding from Wearable IMUs", arXiv:2604.21926 (preprint).
- Armani et al., "Ultra Inertial Poser", SIGGRAPH 2024. Yi et al., "EgoLocate", ACM TOG 2023.
- Bloesch et al., "State Estimation for Legged Robots: Consistent Fusion of Leg Kinematics and IMU", RSS 2012. Hartley et al., "Contact-Aided Invariant Extended Kalman Filtering for Robot State Estimation", IJRR 2020.
- Foxlin, "Pedestrian Tracking with Shoe-Mounted Inertial Sensors", IEEE CG&A 2005.
- Chen et al., "IONet", AAAI 2018. Herath et al., "RoNIN", ICRA 2020. Liu et al., "TLIO", RA-L 2020.
- Farha and Gall, "MS-TCN", CVPR 2019. Wang et al., "Boundary-Aware Cascade Networks", ECCV 2020. Ishikawa et al., "Alleviating Over-segmentation Errors by Detecting Action Boundaries" (ASRF), WACV 2021.
- Xie et al., "CHORE", ECCV 2022, and "Visibility Aware Human-Object Interaction Tracking from Single RGB Camera", CVPR 2023.
- Real-IMU evaluation sets used in sparse inertial mocap: DIP-IMU (Huang et al., 2018), TotalCapture (Trumble et al., 2017).
