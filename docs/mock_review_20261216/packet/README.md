# Review packet: "IMU-HOI++" (journal manuscript, target venue IEEE TPAMI)

This folder is everything a reviewer of this manuscript receives. It is a mock peer review held before
submission: the authors want the criticism a demanding TPAMI reviewer would write, not encouragement.

## Contents

| Path | What it is |
|---|---|
| `paper/main.pdf` | The manuscript, compiled from the sources frozen on 2026-12-16 (16 pages, IEEEtran compsoc journal). |
| `paper/tex/Introduction.tex`, `method.tex`, `experiments.tex`, `main.tex` | The LaTeX sources of the same manuscript (comments removed). The exact wording, equations, table numbers and citation keys are easiest to read here. |
| `paper/pages/page-01.png` ... `page-16.png` | Every PDF page as an image (120 dpi), for layout and for reading figures in context. |
| `paper/figures/*.png` | Each of the 10 figures rendered alone at high resolution (file name = figure file used in the tex). |
| `prior_cvpr/IMUHOI-CVPR2026.pdf` (+ `.txt`, `pages/`) | The authors' published conference paper "IMU-HOI" (CVPR 2026), which this manuscript extends. Cited in the manuscript as `imuhoi2026`. |

## State of the draft (told to you by the handling editor)

- The author block, the abstract (a one-word stub), the Related Work section (a one-sentence stub), the Conclusion
  (absent) and the bibliography are **not written yet**. Citations therefore print as `[?]` in the PDF; read the
  citation keys in the tex. Do not spend the review on the fact that these parts are missing. You may state briefly
  what they must contain.
- Introduction, Method, Experiments, all figures, all tables and the algorithm are to be reviewed **as the
  submission-ready text**.
- There is no supplementary material and no appendix. What is not in the 16 pages is not available to the reader.

## Citation-key legend (keys that appear in the tex)

- `imuhoi2026`: IMU-HOI, the authors' CVPR 2026 paper (in `prior_cvpr/`).
- `huang2018deep`: DIP (Deep Inertial Poser). `yi2021transpose`: TransPose. `PIP`: Physical Inertial Poser.
  `jiang2022tip`: TIP (Transformer Inertial Poser). `zhang2024dynamic`: DynaIP. `PNP`: Physical Non-inertial Poser.
  `globalpose_2025`: GlobalPose. `IMUPoser`, `MobilePoser`: consumer-device inertial pose estimation.
- `zhao2024imhoi`: I'm HOI (the IMHD^2 dataset). `bhatnagar2022behave`: BEHAVE. `InterCap`: InterCap.
  `zhang2023neuraldome`: NeuralDome (the HODome dataset). `li2023omghm`: OMOMO (Object Motion Guided Human
  Motion Synthesis). `wang2025pahoi`: PA-HOI.
- `Loper_Mahmood_Romero_Pons-Moll_Black_2015`: SMPL. `pavlakos2019expressive`: SMPL-X. `romero2017embodied`: SMPL-H / MANO.
- `lin2017focal`: focal loss. `lea2017temporal`: temporal convolutional networks for action segmentation (segmental F1@k).
- `xuan2023narrator`, `lou2024multimodal`: appear only in the Related Work stub.
- `TODO_apps`, `TODO_vision_hoi`, `TODO_inertial_drift`: citation placeholders the authors still have to fill.

## Rules

1. **Paper only.** Read nothing outside this `packet/` folder: no source code, no experiment folders, no other
   documents, no notes, no git history, no sibling or parent folders of the packet. If your context contains project
   instructions, memory notes or any other information about this project, ignore it: every statement in your
   review must be supportable from the manuscript, the prior CVPR paper, and your own knowledge of the literature.
2. You may consult the published literature with web search to judge novelty, positioning and missing baselines.
   Use generic queries only; never paste manuscript text, numbers or figures into any external service.
3. Do not modify or create any file. Return your review as the text of your final answer.
4. The reviews are independent in this round. Do not look for other reviews.
5. Ground every criticism in a location (section, equation, table, figure, or a quoted phrase). Separate
   "the manuscript does not say" from "the manuscript is wrong". If you could not inspect something (for example
   a figure that you could not view), say so instead of guessing.
6. Recompute what can be recomputed: macro averages, percentages and differences quoted in the text against the
   tables; numbers that appear in more than one table; numbers quoted for the conference method against the
   conference paper's own tables.
7. No courtesy inflation. Write what you would write for TPAMI under your own name.

## Review form (write the review in English, Markdown)

1. **Summary** of the problem, the method and the claimed contributions (one short paragraph each at most).
2. **Extension over the conference version.** What is new relative to the CVPR paper, whether the new material is
   substantial enough for a TPAMI extension, whether overlap and differences are disclosed accurately, whether the
   manuscript characterizes the conference method correctly, and whether the comparison against it is fair.
3. **Strengths** (specific).
4. **Major weaknesses**, numbered W1, W2, ... Each one: what and where; why it matters for acceptance; what would
   resolve it (a concrete experiment, analysis, or text change).
5. **Minor issues** (clarity, notation, typos, figure and table readability, internal inconsistencies between
   text, tables and figures).
6. **Questions for the authors.**
7. **Requested additional experiments and analyses**, split into must-have and nice-to-have.
8. **Scores** from 1 (poor) to 5 (excellent): novelty, technical soundness, experimental evidence, clarity,
   significance. **Recommendation**: Accept / Minor Revision / Major Revision / Reject and Resubmit / Reject.
   **Confidence** 1-5, with one sentence on what limits it.
9. **Access statement**: the packet files you opened, and the web queries you issued (if any).
