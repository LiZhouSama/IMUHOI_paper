# Reviewer-specific questions — R1 (inertial sensing / state estimation)

R1-a. **Real sensors.** Your must-have #2 asks for an all-real seven-IMU evaluation "if retaining practical
wearable-capture claims"; R2 lists it as nice-to-have. Is it a hard condition for acceptance, or is narrowing the
claims to the tested conditions (synthetic body streams, known initial state, one instrumented rigid object,
0.33 s delay, per-dataset training) sufficient? If narrowing suffices, which sentences of the Introduction must
change?

R1-b. **W7, the HOI column of Table 2.** Given your recursion for `Δp_t`, is the statement "refinement ... while
preserving hand–object alignment" (Sec. 4.2.2) an experimental finding at all? What measurement would make the
"reciprocal" claim of contribution 3 non-vacuous (for example hand error against ground-truth hands, HOI on
two-handed frames only, internal versus published error)?

R1-c. **W8, Fig. 10.** If contraction under contact already follows from `w̃_I + w̃_S < 1`, does Fig. 10(a) carry
information about the autoregressive feedback of Eq. (9) at all? State the single control you would accept as
decisive, and what outcome would count for and against the feedback.

R1-d. **W2, lever arm.** For the four synthetic-object-IMU datasets the tracked point and the synthesis point can be
made identical by construction. Is the reference-point concern then confined to IMHD² with its real object IMU, and
to the conversion of that stream into world-frame free acceleration? Which two or three sentences in Sec. 4.1.1
would settle it?

R1-e. **Soundness score.** You gave soundness 2, R2 gave 3. Which specific items keep it at 2, and which of them are
repaired by text alone (definitions, restricted claims) as opposed to new experiments?

R1-f. **Positioning against contact-aided inertial estimation.** In two or three sentences: what should the paper
claim relative to contact-aided filtering (Bloesch et al., Hartley et al.) and zero-velocity updates, and what must
it stop claiming?
