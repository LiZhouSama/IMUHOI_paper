# Reviewer-specific questions — R2 (experimental methodology)

R2-a. **W4, the path from the old tracker to the new one.** You note that `Our interaction + IMU-HOI object` gives
44.00 / 40.62 cm on the three long benchmarks while the new tracker *without* object-state modelling already gives
28.75 / 19.56 cm. List the concrete differences that remain between those two systems according to the manuscript
(for example the static candidate, per-hand experts, the bimanual candidate, losses, window-start velocity
initialisation, Stage IV), and give the minimum progressive table (rows A → B → C ...) you would accept as
"accounting for the gain". How many rows, on which datasets, with how many seeds?

R2-b. **W1, what counts as independent.** Which of the following would you accept as primary evidence, and why:
(i) the current tables plus a statement that all modules use the last checkpoint of a fixed schedule; (ii) the
unseen-subject / unseen-object splits of Table 6 promoted to the main comparison, with a validation subset carved
from training subjects; (iii) a new locked split of every dataset. Is (ii) sufficient?

R2-c. **W7, uncertainty with the information available.** The manuscript gives no test-set sizes. What is the
minimum uncertainty reporting you require for Table 1 and for the sub-centimetre differences of Tables 2, 3, 5, 7
respectively (paired sequence bootstrap of the difference, training seeds, both)? Would you accept seeds on two
datasets only (one short, one long)?

R2-d. **Points raised only by R1.** R1-W2 (measurement model, gravity leakage, lever arm, heading reference),
R1-W8 (observability language; what Fig. 10 can and cannot show), R1-W9 (Eq. (6) assumes conditional independence
of the two hands). For each: material to the decision, or a text fix?

R2-e. **Soundness score.** You gave soundness 3, R1 gave 2. After reading R1-W3, W7, W8, W9, do you keep 3?

R2-f. **The IMHD² motion-F1 question** (your W3, R1-W4). Which single additional sentence or table in the
manuscript would resolve it, and if the explanation were that the per-channel F1 is averaged only over sequences
whose ground-truth channel contains both classes, would you accept the metric as reported or require a change?
