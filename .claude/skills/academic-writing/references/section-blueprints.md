# Section blueprints (TPAMI)

Use each section's job to decide what to write. These are patterns, not paragraph counts. When the author supplies TPAMI reference papers, compare against them ([reference-papers.md](reference-papers.md)).

## Title: the idea readers should remember

Name the object of study and the distinctive contribution. Choose one principal emphasis instead of stacking novelty, efficiency, robustness, and generality. Every technical word must earn its place. A method name followed by a descriptive subtitle is common in TPAMI. A journal extension usually keeps the conference method name with a version mark (for example "++") so that readers connect the two. Preserve the author's chosen title and method name.

## Abstract: a small complete story

Open with the problem and make its obstacle concrete. Introduce the paper's answer early enough that background does not dominate. Explain the essential mechanism in words; the IEEE template asks for no math, special symbols, or citations in the abstract. Give the evidence that supports the central promise, with a few decisive numbers and what they are compared against. For a journal extension, say in one sentence what this version adds. End on what the method enables, not on a vague promise of broad impact.

## Introduction: let the idea follow from the problem

Connect the work to the larger problem, then move to a difficulty the reader can picture. Explain what current approaches achieve and where the relevant difficulty remains. Name the missing capability, then the insight, then how the method acts on it. A concrete scenario (a person lifts a box, carries it across the room, and sets it down) can make the difficulty visible; use it only if it illustrates the mechanism.

Preview the main results after the mechanism is understandable. The contribution list states what the paper adds (a formulation, a mechanism, a training or inference procedure, an evaluation), each with its strongest supported number. Do not count a routine implementation component as a scientific contribution.

For a journal extension, cite the preliminary version and state what this article adds: new or redesigned components, new analyses, new datasets, new baselines. The contribution list makes the delta from the conference paper explicit without disparaging the preliminary version. Rewrite rather than paste passages from the conference paper.

## Preliminaries and problem formulation: define the task boundary

Define what the system receives (sensors, rates, coordinate frames), what it outputs, what it may assume at initialization, and how success is measured. Define the body model and kinematic conventions used later (for example SMPL joints, forward kinematics, the rotation representation). Define only notation that is used later. Distinguish training supervision from test-time input, and offline operation from online (causal, fixed-lag) operation.

A separate Preliminaries section suits notation that is reused across the paper. Otherwise fold it into the first subsection of the Method. Do not add generic tutorials to make the paper look more formal.

## Method: purpose, operation, consequence

Give an overview the reader can hold in mind, then follow the actual path of information. Introduce each component by its role, then its input, its operation and equations, and where its output goes. Relate each loss to the quantity it supervises. Order the parts by their dependencies and by the argument: when the opening states design observations, the parts that act on them follow directly, and an inherited module sits where its output is first consumed. Explain each new mechanism with short derivations from its own definitions (a bound, a limiting case, what a mask or a detached target does). State behavior-defining architecture (causal or bidirectional, what each network reads) where each network first appears, and move only sizes and optimizer settings to Implementation Details. Say which outputs are training-only signals and which reach the next module. End a subsection on its last substantive statement rather than a summary sentence.

Keep the algorithm faithful. "The first valid segment" differs from "all segments"; a causal filter differs from a centered one. Simpler prose must not erase such distinctions. Ordinary settings belong in Implementation Details or the appendix unless they define the method.

## Experimental setup: make the comparison interpretable

State once: datasets and splits, preprocessing, metrics (exact definitions, units, and the frames they cover), compared methods and how each was obtained (retrained under the paper's protocol, official code, or reported numbers), the evaluation protocol, and the principal training budget. Readers should know what the model sees at test time, which checkpoint is scored, and what each metric measures. Exact optimizer settings and full configurations belong in Implementation Details or the appendix.

## Results: organize by what the reader learns

Begin each subsection with its question or principal observation. Explain the comparison briefly if it is new. Give the few values needed to see the pattern, then interpret the result within its scope.

Useful distinctions include where gains are largest, which component responds to an intervention, how error evolves with sequence length, whether accuracy and smoothness improve together, and where a gain does not extend. Do not narrate every row. State a small disadvantage plainly alongside the overall pattern.

For an ablation, say what information or operation the variant removes and what stays fixed, and group variants by the mechanism they probe. If an intervention improves one metric and worsens another, explain which question each metric answers. Do not force all evidence into a unanimous success story.

## Analysis and discussion: explain behavior

Answer a question that the aggregate results leave open. A case, a diagnostic, a subgroup (interaction modes, sequence lengths, datasets), or a curve should illuminate an actual behavior. Show how an error arises and what it affects. Separate the observation from a plausible mechanism when no intervention isolates it. Do not turn the discussion into an anticipated rebuttal.

## Related work: locate the contribution

Group prior work by problem, signal, or mechanism (for example inertial human pose estimation, human-object interaction capture, contact estimation). Explain what each group enables and where the present method sits. Name the closest predecessor and what is reused or changed. Complementary methods need not be described as deficient.

Use a comparison table when several works share important comparison dimensions (sensors, outputs, online operation, required object models). Do not invent gaps or claim exhaustive coverage from a few citations. Keep citation provenance intact during stylistic revision.

## Limitations and conclusion: close the argument

State limitations that affect interpretation, each with its consequence: an assumption that fails, a regime the study does not cover, a failure that remains. The conclusion reconnects the motivating difficulty to the mechanism and the evidence; it does not copy the abstract or list every score again. A next direction follows from an observed boundary. Do not enlarge a narrow result into a universal design law.

## Appendix and supplementary material: precise and navigable

Organize by purpose: data and preprocessing, implementation and training details, complete results, then targeted diagnostics and cases. Short openings explain why a table or protocol is there. Keep symbols and metric names identical to the main text. Avoid development logs, repeated disclaimers, and hypothetical failure catalogues. Do not invent reproduction details or promise an unauthorized code release.

Acknowledgments, ethics statements, and data or code availability statements follow the venue and the facts.
