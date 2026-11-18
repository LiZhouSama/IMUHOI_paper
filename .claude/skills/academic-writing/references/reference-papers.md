# Learning from reference papers

The author's standing instruction: follow the conventions of strong, closely related TPAMI papers supplied as references, without copying their wording.

## When reference papers are supplied

Keep the PDFs local and out of version control. For each paper, note in a scratch file (never in the manuscript):

- The section architecture of the Method and the Experiments, and the granularity of subsections.
- Where notation is introduced, how dense it is, and how equations are numbered and referenced.
- How losses, training stages, and inference are presented: inline, in a separate subsection, or in an algorithm box.
- How ablations and analyses are grouped: by component, by question, or by data regime.
- How the paper relates itself to its own conference version, if it is an extension.
- The role of each figure: teaser, pipeline, qualitative comparison, analysis plot.

Synthesize the conventions that several papers share and note where they differ. A convention used by a single paper is an option, not a rule. Learn structure and explanatory habits; never reuse wording, scientific claims, or domain vocabulary that does not fit this paper. A reference's confident interpretation is not evidence for the current manuscript, and its dense or defensive passages are not models to imitate.

## When none are supplied

Follow the section blueprints. Ask the author for reference papers only when a structural choice depends on venue convention, for example whether to separate Preliminaries from the Method.

## The preliminary conference paper

For a journal extension, the conference paper is the reference for what is inherited. In this project the source of the preliminary IMU-HOI paper lives outside the repository (as of 2026-11: `../../paper_work/IMUHOI-CVPR/`, section files under `sec/`). Read it to state precisely what the journal version keeps and what it changes. Do not paste its prose, and do not repeat its claims without checking them against the current results.
