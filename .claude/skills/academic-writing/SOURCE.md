# Source

Adapted on 2026-11-17 from `academic-writing/` in https://github.com/shichengf/ClaudeSkill
(commit 66986123515a9b2147b59f18059b66886d8952b5). The upstream repository has no LICENSE file: keep this
adaptation for personal use and do not publish it in a public repository.

Changes for this project's TPAMI paper:
- Removed the CorVer-specific requirements (retained title "Beyond Math and Code", reward-cost bottleneck,
  corpus-grounded process supervision, timing comparisons) and the CorVer transfer examples.
- Removed the author's four-paper reference corpus (Planner Matters, CD-LAM, StructAgent, RSIAgent):
  references/reference-corpus.md and references/exrsi-prose-guide.md dropped; replaced by
  references/reference-papers.md (how to learn from TPAMI papers the author supplies; the preliminary IMU-HOI paper).
- Dropped agents/openai.yaml (Codex UI metadata, unused by Claude Code).
- Merged the CLAUDE.md Method Writing Preferences and the author's "assertive contributions, caveats in chat" rule.
- Section blueprints rewritten for TPAMI and the journal extension of a conference paper; examples rewritten for
  inertial motion capture / HOI; experiment-design adds the protocol facts mocap comparisons need; IEEE caption
  conventions and uniform panel annotation added; author-specific layout rules (one source line per paragraph,
  mandatory tail-line pass) made optional.

## Blind evaluation (2026-11-17) and resulting changes

Eight drafts of the same VC Method subsection (no skill / academic-writing / method-writing / both, two each), two blind
judges; record in `docs/skill_eval_20261117/` of the IMUHOI repository. With this skill alone, both drafts ranked 1st and
2nd for both judges (overall 9/10 vs 8.5 without a skill). Changes after the test (small, not re-tested): removed the
instruction to load method-writing for Method sections (the combination ranked last; method-writing was deleted on 2026-11-17 at the author's request); added the rule to report, not
rewrite, a definition that a derivation shows to be approximate; added the judges' Method lessons to the Method blueprint
(argument-aware ordering, short derivations, behavior-defining architecture where first used, training-only outputs named,
no closing summary sentence).
