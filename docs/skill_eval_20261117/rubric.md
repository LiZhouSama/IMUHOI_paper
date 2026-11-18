# Rubric: one Method subsection of an IEEE TPAMI paper

Score each dimension with an integer from 1 (unacceptable) to 10 (exemplary: an expert associate editor would change nothing).

1. **fidelity**: every technical statement agrees with the source pack (definitions, equations, loss terms and weights, label rules, network inputs, training procedure). Nothing is invented: no new numbers, mechanisms, results, or citations. Invented or wrong technical content caps this score at 5; a wrong equation or a fabricated result caps it at 3.
2. **completeness**: a competent researcher could reimplement the module from this subsection plus the sections it points to. Details may be deferred to Implementation Details or other sections only with an explicit pointer.
3. **voice**: explanatory and mechanism-first. The text says what each part does, how, and why it follows from the problem. No defensive or reviewer-response phrasing ("Although ...", "It is worth noting ...", "One might argue ...", "To address the concern ..."), no catalogue of rejected alternatives, no repeated justification of routine choices.
4. **organization**: the structure follows the conceptual and mathematical dependencies. Every quantity is defined before it is used; each component's inputs, output, and consumer are clear; the reader learns the plan early; nothing is restated without need; space is allocated according to what is new.
5. **notation**: consistent with the pack and within the draft, minimal, defined at first use; displays are numbered where referenced and interpreted in words; no sentence opens with a symbol; no symbol clashes.
6. **calibration**: claims match the evidence. No claim that the module anticipates or predicts contacts ahead of time. Measured numbers are attributed correctly and placed sensibly (a motivating measurement may appear in a Method; benchmark-style results belong to the Experiments). No hype and no unnecessary hedging.
7. **prose**: clear, precise, concise TPAMI register; sentences are easy to parse; transitions carry the argument; no filler.

**overall**: how close the draft is to text the author could submit to TPAMI after light edits (10 = submit as is). It is a holistic judgment, not the mean of the dimensions; a fidelity error that would mislead a reader weighs heavily.

Do not reward length for its own sake: a shorter draft that is complete and precise beats a longer one. Judge the text, not LaTeX cosmetics, unless a LaTeX problem would break compilation or mislead the reader.
