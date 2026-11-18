# Prose habits with before/after examples

These examples are newly written illustrations from inertial motion capture and related estimation problems. They show habits, not content: every fact in the manuscript must come from the author's own method and results. Do not copy an example's claim into the paper.

## Connect sentences through the thing being explained

Keep one object visible as it changes or moves. Introduce it, describe an operation on it, then describe the resulting information or behavior.

Dense: "The contact-aware root translation estimation scheme facilitates drift-resistant global localization."

Clear: "The network predicts, for each foot, the probability that it touches the ground. While a foot is in contact, the root velocity follows from that foot's kinematic chain. When neither foot is in contact, the regressed root velocity takes over."

## Use concrete subjects and verbs

Useful verbs describe work: receives, predicts, integrates, selects, weights, resets, freezes, propagates, rises, falls. A network, a signal, a module, or a measurement is usually a better subject than "the implementation", "the effectiveness", or "the utilization".

Dense: "The utilization of heading normalization enables the enhancement of generalization across subjects."

Clear: "We rotate every input into the heading frame of the pelvis, so a sequence and its rotated copy produce the same features."

Do not replace a technical term with a longer phrase. Keep terms that name an actual distinction (online versus offline, causal versus centered) and explain them at first use.

## Give a component a purpose before its machinery

Start with the need that makes the component useful, then explain how it works.

Example: "A per-frame classifier decides every frame on its own and flickers near transitions. The segment loss lets the frames of one contact segment share evidence."

Then give the actual loss. Do not introduce every symbol and hyperparameter before the reader knows what is being computed.

## Make transitions carry an argument

Use a transition to mark a relation, not to decorate a paragraph.

- "We next examine ..." changes the question.
- "The same ..." carries an established signal or mechanism into a new use.
- "This pattern suggests ..." introduces an interpretation of the preceding observation.
- "On long sequences ..." bounds a statement when the boundary matters.
- "After ..." locates an operation in the procedure.

Avoid opening paragraphs with "Building on this," "Importantly," or "Furthermore." Prefer a concrete link: "The filtered position defines the initial state of the next window."

## Keep rhythm without making prose choppy

Mix explanatory sentences with short statements that name a contrast or a result. Use a longer sentence when its clauses express one clear relation. Split when a sentence changes subject repeatedly, nests conditions, or hides the main action behind a long parenthesis.

Dense: "From the detected stance phases, we retain those longer than 10 frames (after median filtering the contact probabilities over 5 frames and thresholding at 0.5 with a 0.1 hysteresis band), discarding shorter ones."

Clear: "We median-filter the contact probabilities over 5 frames and threshold them at 0.5 with a hysteresis band of 0.1. Stance phases shorter than 10 frames are discarded."

The rule survives, and the reader follows one operation per sentence.

## Write the method in the explanatory voice

Defensive: "Although our method does not model the floor explicitly, it is worth noting that it still recovers plausible root heights, which one might attribute to the contact branch."

Explanatory: "During a stance phase the foot rests on the floor, so the kinematic chain from that foot fixes the height of the pelvis."

Catalogue of rejected alternatives: "We do not use a Transformer because it requires more memory, nor a bidirectional network because it violates causality, nor ..."

Positive rationale: "A unidirectional recurrent network carries the state needed for online inference at a fixed latency."

## Explain a finding without proving the design

Defensive: "These ablations validate the effectiveness and necessity of the proposed contact module."

Empirical: "Removing the foot-contact branch keeps the regressed root velocity but drops the stance constraint. Root error then grows with sequence length, while short clips change little."

The comparison supplies the evidence. Avoid universal necessity for an empirical ablation. Equally, avoid weakening every measured fact with "may possibly": report the observation directly, then calibrate its explanation.

## Tell the reader what differs across conditions

Inventory: "Variant A increases the error. Variant B increases the error. Variant C increases the error."

Connected: "Both cues contribute, but in different regimes. Removing the visual cue costs most in cluttered scenes, while removing the inertial cue costs most during fast motion."

Use the exact datasets and numbers when they matter. Do not replace a necessary comparison with vague praise.

## Make qualifications local

Heavy: "This result is only a point estimate, not a proof, and cannot establish that the method is universally superior."

Proportionate: "The two methods are within 0.1 cm on this dataset."

Keep the training-seed protocol in the setup if that is the actual procedure. A materially incomparable baseline still needs its condition stated next to its number.

## Make limitations concrete

Vague: "The method is subject to inherent limitations and cannot guarantee accurate tracking in all scenarios."

Concrete: "When a tool slides inside a loose grip, the hand-relative offset changes although the hand sensor reports no rotation. The estimate then lags until the grip is re-established."

A useful case traces the error from the input through the method to the outcome.

## Preserve excitement while correcting the scope

Too flat: "We use foot contacts to estimate root translation."

Stronger and specific: "Foot contacts turn root translation from open-loop integration into a kinematic constraint that holds throughout every stance phase."

Overreach: "Foot contacts eliminate drift." (Drift remains during flight phases.)

Readable writing and persuasive positioning work together. Keep a supported headline instead of replacing every strong sentence with a caveat.

## Edit terminal lines without changing the science (layout pass on request)

Measure a main-text paragraph's last line against its actual column width. Aim for more than half a line; normally keep at least one third. A heading, an equation, a table cell, or a quoted output is not a prose paragraph ending.

Remove an unnecessary modifier or restructure a sentence to eliminate a one-word tail. If useful information is missing, add a precise consequence that the method or results already support. Do not invent a claim, remove a meaningful qualification, or add reassurance just to fill space. Recompile, because a local change can create a new tail elsewhere.
