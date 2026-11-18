---
name: academic-writing
description: Draft and revise prose for a TPAMI-style journal paper (title, abstract, introduction and contribution list, related work, experiments and result narration, discussion, conclusion, appendix, captions) in a mechanism-first, evidence-calibrated voice under IEEE Computer Society conventions, including the journal extension of a conference paper. Use whenever writing or revising manuscript text, including the Method section.
---

# Journal paper writing (TPAMI)

Write a paper that lets a reader understand a problem, follow the mechanism that addresses it, and learn from the evidence. The target is an IEEE TPAMI regular paper: an archival article for researchers who will reimplement the method, extend it, and compare against it. The author's preferences in CLAUDE.md ("Method Writing Preferences") apply together with this skill; where they differ, CLAUDE.md wins.

## Start with the requested job

For a local edit, read the passage and its immediate dependencies (notation, cited equations, tables, figures), then edit it. For a substantial rewrite, first identify the central problem, the mechanism, and the evidence already available in the manuscript and the experiment records. For experiment planning, keep an untested proposal separate from a completed result. A writing task does not authorize new training, new evaluation runs, or a paper-wide audit.

Load references as needed:

- [Section blueprints](references/section-blueprints.md): the job of each section, including the journal extension of a conference paper.
- [Prose and examples](references/writing-examples.md): sentence connections, verbs, terminology, paragraph rhythm, with before/after examples.
- [Experiment design and narration](references/experiment-design.md): comparisons that answer the paper's questions, and the protocol facts readers need.
- [Figures, tables, and layout](references/figure-table-review.md): visuals that carry a claim, IEEE conventions, the compiled page.
- [Reference papers](references/reference-papers.md): how to learn conventions from TPAMI papers the author supplies, and from the preliminary conference version.

For a full-section rewrite, read the blueprint and the prose examples first. For result narration, also read the experiment-design reference.

## Voice

- Explanatory and mechanism-first: state what the method does, how it works, and why the mechanism follows from the problem formulation.
- No reviewer-response voice. Do not anticipate hypothetical objections or re-justify routine choices. Avoid "Although our method does not ...", "It is worth noting that ...", and "One might argue that ..." unless the qualification changes the scientific interpretation.
- Explain substantive design rationale positively, through assumptions, dependencies, and mechanisms, not through a catalogue of rejected alternatives.
- Make direct, technically precise claims supported by the formulation, a derivation, or evidence. Do not replace necessary uncertainty with unjustified certainty.
- In the abstract, the introduction, and the contribution list, state strengths assertively and with concrete numbers. Do not write hedges such as "approximately", "further", "may", or "to some extent" into those claims. Every claim must still hold for the evidence at hand. Put risks and caveats in the reply to the author, not in the manuscript.

## Build the paper around a problem the reader can see

Find the concrete difficulty that the paper resolves: an estimate that looks plausible frame by frame while drifting over minutes, a cue that is decisive in one regime and useless in another, a component that matters far more than its size suggests. State the actual difficulty of this paper rather than borrowing one.

Let the narrative follow what the work teaches: observed difficulty, insight, mechanism, evidence, implication. This is a reasoning order, not a fixed outline. A diagnostic may precede the method when it motivates the design; the main comparison may come first when the design is already easy to understand.

Write to reveal what the reader learns rather than to repeatedly justify the design. Report what changed and what the comparison shows. Avoid recurring conclusions such as "validates the effectiveness and necessity of our framework." Reserve proof language for formal results.

## Make the contribution worth caring about

Connect the work to the larger problem it serves when the mechanism and experiments make that connection concrete. Preserve a memorable title, a sharp problem statement, and a clear account of why the contribution matters. The paper must not shrink into an implementation summary.

Separate unsupported claims from strong presentation. Remove an unsupported mechanism or narrow the claim to what the method actually does, instead of weakening the whole story. State supported gains directly. Keep a material qualification once, where it changes interpretation, rather than repeating limitations in the title, the abstract, and every paragraph of the introduction.

Respect the author's positioning, title, and method name. For a journal extension, the introduction names the preliminary conference version and the contribution list states what the journal version adds (see the section blueprints).

## Make mechanisms easy to follow

Introduce a component through its purpose, then the information it receives, the operation it performs, and where its output goes. Keep a concrete object moving through successive sentences: an IMU reading becomes a feature, a feature becomes a probability, a probability becomes a fusion weight.

Use stable nouns and active verbs. Prefer "the network predicts a contact probability" to "contact probability prediction is performed." Repeat an important noun when it makes the connection clearer. Split a sentence when it asks the reader to track several logical relations at once, not merely because it is long.

Name the few distinctions that organize the paper. Introduce notation at the operation it describes, keep symbols stable across sections, and interpret consequential equations in words. Do not turn an empirical observation into a theorem or add equations that only rename prose.

## Let the evidence determine the claim

Separate the observed behavior, the proposed explanation, and the intervention actually tested. An ablation supports the tested comparison; it does not establish universal necessity. A probe that decodes information from features does not show that the system acts on it. A training target is not a demonstrated capability. A latency measured for the whole pipeline is not the speedup of one module.

Keep each central comparison recognizable: data, split, protocol (online or offline, sequence length, initial state, sensor noise), metric, checkpoint rule, and the variable that changes. Distinguish baselines retrained under the paper's protocol from numbers copied from their papers, and cross-dataset transfer from in-domain training. State a material qualification once, where it changes interpretation.

Preserve numerical results, formulas, procedures, sample sizes, citations, and established terminology during a prose edit. Do not invent experiments, seeds, metrics, hyperparameters, released artifacts, or causal evidence. Preserve a meaningful exception even if a smoother sentence could hide it. If a derivation suggests that a definition or claim in the author's material is only approximate or inconsistent, report it to the author in the reply instead of rewriting the definition in the manuscript.

## Give the main text and the appendix different jobs

The main text carries the argument and the evidence needed to follow it. The appendix or supplementary material holds exact settings, complete results, reproducible metric definitions, and a few informative diagnostics or cases. It should withstand close reading without becoming a catalogue of imagined objections.

Keep details that explain the method, change the interpretation of a central result, or enable reproduction. Keep operational history, debugging chronology, and internal audit records out of the paper unless they matter scientifically. Do not drop a substantive limitation just to sound confident.

## Finish at the paper's actual size

Preserve the author's tone: familiar words, straightforward syntax, ordinary punctuation, no contractions, and no stylistic dash or semicolon chains. Prefer concrete declarative headings. Use a contribution list when it helps scanning; question headings are optional. Follow the manuscript's existing LaTeX source formatting and cross-reference style.

After substantive LaTeX edits, check that every `\label`, `\ref`, `\eqref`, and `\cite` resolves and that the source compiles (`latexmk -pdf` and `pdflatex` are available locally; the bibliography and figure files may live only on Overleaf, so undefined citations or missing images in a local build are expected and should be reported, not "fixed"). When the author asks for layout polish and a compiled PDF is available, remove one- or two-word paragraph endings by natural compression, never by padding, spacing hacks, or a smaller font.

Review revised passages together with their captions and the data behind their claims. Report what changed, what was checked, and any unresolved issue. Do not manufacture follow-up experiments from a style review. Keep privately supplied reference PDFs local and out of version control.
