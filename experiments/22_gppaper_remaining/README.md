# Experiment 22: All Remaining `GP-Paper` Paper Models & Dual-Noise All-5 Joint Unified Generalization

## Overview

Campaign 22 (`22_gppaper_remaining`, output root `outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/`) retrains from scratch (`seed=42`) and evaluates online (`eval_batch_online.py`, `window=W, lookahead=10, noise_seed=42`) **100% of all remaining paper models (`73 / 73` jobs)** not covered by Campaign 21 (`21_gppaper_maintable`), plus replaces single-source cross-dataset generalization with the **All-5 Joint Unified Dataset** experiment under **both** `Noitom` and `GP-Paper` 7-IMU physical sensor noise:

1. **Group 0 — All-5 Joint Unified Generalization (`6` jobs = `10` stages + `20` online evals)**:
   - Merges `{OMOMO, IMHD, BEHAVE, HODome, PAHOI}` training splits via runtime `sitecustomize.py` hook (`IMUHOI_UNIFIED_BALANCED=1`): temperature-balanced sequence sampling $w_i \propto 1/\sqrt{N_{d(i)}}$ and unweighted 5-dataset macro-mean validation selection (`1/5` per benchmark).
   - Trains both `IMU-HOI++` (`hp -> vc_v5 -> ot_v2 + joint`) and `IMU-HOI` (`hp -> vc_imuhoi -> ot_imuhoi3b + joint`) under **both** `Noitom` (`IMUHOI_NOISE_MODEL=noitom`) and `GP-Paper` (`IMUHOI_NOISE_MODEL=gp_paper`), evaluating online on all 5 test sets.
2. **Group 1 — Module A: `GP-Paper` Module Swaps, OT Component Ablations, Contact Panel & Long-Horizon Drift (`21` jobs)**:
   - Retrains `imuhoivc` (`IMU-HOI VC + Our OT`), `ourvc_imuhoiot` (`Our VC + IMU-HOI OT`), `wo_fusion` (`w/o adaptive expert fusion`), and `wo_state` (`w/o object-state modelling`) across all 5 benchmarks (`20` OT+Joint runs), plus exports per-frame contact probabilities (`probs/*.pt`) and per-frame error traces (`frames.npz`) across `IMU-HOI++`, `IMU-HOI VC + Our OT`, and `IMU-HOI` for `Table 4`, `Table 4b`, and `Table S1`.
3. **Group 2 — Module B: `GP-Paper` Plug-in Human-Pose Backbones (`20` jobs)**:
   - Caches external online human-pose predictions from Campaign 21 `GP-Paper` host checkpoints (`DIP*`, `TIP*`, `TransPose*`, `GlobalPose*`) across all 5 benchmarks and trains our `VC (v5) + OT (v2) + Joint` plug-in stages (`4 × 5 = 20` pipelines).
4. **Group 3 — Module C: `GP-Paper` Temporal Backbone × Window Length (`26` jobs = `78` stages + `52` online evals)**:
   - Full 3-stage (`HP + VC + OT + Joint`) retraining of matched-parameter `LSTM` vs `Mamba-2` cores across $W \in \{60, 120, 240\}$ on `{BEHAVE, HODome, IMHD}` and $W \in \{60, 120\}$ on `{OMOMO, PAHOI}` (`final` + `best` online evaluations with `frames.npz`, paired 10,000-resample sequence bootstrap 95% CIs, and $W_{\max} - W_{60}$ interaction tests).

## Local Checkpoint & Output Layout

All `73 / 73` jobs and `3,508` `.pt` files (`18.372 GiB`) are verified on local disk under `outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/`:

- `unified/{noitom,gp_paper}/{hp,vc_ours,ot_full,vc_imuhoi,ot_imuhoi3b}/` — All-5 Joint Unified model weights (`best*.pt`, `final*.pt`, `config.yaml`)
- `evals/unified/{noitom,gp_paper}/{full,imuhoi}/<ds>/{eval.json,records.json}` — 20 unified online test evaluations
- `abla/<ds>/{imuhoivc,ourvc_imuhoiot,wo_fusion,wo_state}/` — 20 `GP-Paper` OT & module-swap ablation checkpoints
- `evals/abla/<variant>/<ds>/{eval.json,records.json,frames.npz}` & `evals/probs/{full,imuhoivc}/<ds>/probs/*.pt` — Module A evaluations, probability dumps, and drift traces (`evals/main/imuhoi/<ds>/frames.npz` for `IMU-HOI` baseline drift)
- `plugin/train/<ds>/{dip18,tip,transpose,globalpose}/{vc,ot}/` & `evals/plugin/<ds>/<method>/eval_final.json` — 20 `GP-Paper` Plug-in checkpoints and online evaluations
- `ctx/<ds>_{lstm,mamba2}_w<W>/{hp,vc,ot}/` & `evals/ctx/<ds>_{lstm,mamba2}_w<W>/eval_<ds>_{final,best}{,_records.json,_frames.npz}` — 26 `GP-Paper` temporal backbone × context window pipelines (`78` stage directories)
- `summary/campaign22_summary.md` & `summary/campaign22_summary.json` — Live/final verified tables and machine-readable metrics

## Reproduction & Verification Commands (WSL `SAGE` CPU-Only)

```bash
# Strict 73/73 checkpoint & evaluation audit + regenerate summary tables (CPU-only, < 3s with cache)
CUDA_VISIBLE_DEVICES='' /home/l/anaconda3/envs/SAGE/bin/python \
    experiments/22_gppaper_remaining/audit_and_summarize22.py
```
