# Experiment 21: Full Main-Table Retraining & Online Evaluation Under `GP-Paper` 7-IMU Noise

This directory contains the self-contained orchestration, non-invasive startup hook, Colab/WSL hybrid execution scripts, and aggregation utilities for retraining and evaluating the complete **6-row × 5-dataset (`30` cells / `55` jobs)** IMUHOI++ Main Table from scratch under the physical 7-IMU noise model of **GlobalPose / PNP** (`GP-Paper`, Yi et al., SIGGRAPH Asia 2024 / SIGGRAPH 2025).

## 1. Noise Model & Reproducibility Protocol

- **Startup Hook (`pyhook/sitecustomize.py`)**: Activated whenever `IMUHOI_NOISE_MODEL=gp_paper` is set and `experiments/21_gppaper_maintable/pyhook` precedes the workspace on `PYTHONPATH`. It patches both `dataset.dataset_IMUHOI` (used by `IMU-HOI` and `IMU-HOI++`) and `Comparisons.common.dataset` (used by `DIP*`, `TIP*`, `TransPose*`, `GlobalPose*`) so every sequence's 6 human IMUs + 1 object IMU are synthesized through `process.gp_imu_noise.synthesize_7imu_gp_noise(..., mode="gp_paper")` with deterministic per-sequence seeding (`seed=42` + `canonical_sequence_noise_key(seq_file)`).
- **Physical `GP-Paper` Corruptions**:
  - Sensor mounting slide: initial offset $\mathbb{E}[\|\delta \mathbf{p}_0\|]=10^{-2}\text{ m}$ + random walk $10^{-3}\text{ m}/\sqrt{\text{s}}$;
  - Mounting rotation random walk: $10^{-2}\text{ rad}/\sqrt{\text{s}}$;
  - Raw 60 fps accelerometer ($0.05\text{ m/s}^2$ white + $10^{-4}\text{ m/s}^2/\sqrt{\text{s}}$ bias walk) and gyroscope ($5\times 10^{-3}\text{ rad/s}$ white + $10^{-5}\text{ rad/s}/\sqrt{\text{s}}$ bias walk) integrated on $\mathrm{SO}(3)$;
  - Static calibration perturbations on $\mathbf{R}_{BS}$ ($0.1\text{ rad}\approx 5.73^\circ$) and $\mathbf{R}_{IW}$ ($0.01\text{ rad}$), yielding $5.9^\circ\text{--}6.6^\circ$ mean orientation error and $0.47\text{--}1.49\text{ m/s}^2$ effective horizontal acceleration RMS via gravity leakage.
- **Datasets (`5`)**: `OMOMO`, `IMHD` (`imhdfix` synthesized object-IMU corpus), `BEHAVE`, `HODome`, `PAHOI` (canonical skeleton `IMUHOI++cano`, protocol v3 `paper` schedules for all baselines).
- **Campaign Output Root**: `outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204/`
  - `train/<dataset>/{hp,vc_ours,ot_full,vc_imuhoi,ot_imuhoi3b}/` — trained checkpoints & configs
  - `evals/main/{imuhoi,full}/<dataset>/{eval.json,records.json}` — batch-online evaluations (`window=60`, `lookahead=10`, `seed=42`)
  - `comparisons/<dataset>/{dip18,tip,transpose,globalpose}/` — trained comparison baselines (`selected.pt`) and online evaluations (`eval_<ds>_test_online.json`, plus `_gtroot.json` for `dip18`)
  - `summary/{maintable_comparison.md,maintable_comparison.json}` — verified `30/30` summary tables

## 2. Key Scripts

- `pyhook/sitecustomize.py`: Non-invasive `GP-Paper` 7-IMU noise injection hook for training and evaluation.
- `generate_campaign.py`: Generates relocated local/Colab configs and per-lane job manifests (`jobs_local.json`, `jobs_c1.json`, `jobs_c2.json`, `jobs_c3.json`, `jobs_all.json`).
- `run_stage.py`: Wrapper for RNN training and `eval_batch_online.py` with automatic checkpoint glob resolution and crash-safe `--resume_dir` recovery.
- `run_comparison_chain.sh`: Wrapper for `Comparisons.train_comparison` (`--resume last.pt` aware) + `Comparisons.eval_comparison`.
- `campaign_runner.py`: Unified single-slot (`local`) and multi-slot (`c1|c2|c3`) job queue runner.
- `colab_xfer.py` & `deploy_colab_lane.py`: Chunked REST uploader/downloader with automatic JWT token refresh and remote runtime bootstrapper.
- `keepalive_and_sync.py`: Periodic Colab kernel heartbeat, incremental `.done`/`.json` sync, final checkpoint archiver, and automatic `colab stop` daemon.
- `summarize_maintable.py`: Strict `30/30` aggregator comparing Published Noitom vs. Retrained `GP-Paper`.

## 3. Reproduction Commands

Regenerate the `30/30` Main-Table comparison markdown and JSON from existing evaluation outputs:

```bash
/home/l/anaconda3/envs/SAGE/bin/python experiments/21_gppaper_maintable/summarize_maintable.py
```

Verify the `GP-Paper` startup hook bit-identity across `dataset_IMUHOI` and `Comparisons`:

```bash
/home/l/anaconda3/envs/SAGE/bin/python experiments/21_gppaper_maintable/verify_hook.py
```

## 4. Summary of Retrained `GP-Paper` 5-Dataset Means (`30/30` Cells)

| Method | `Obj Err (cm)` | `HOI Err (cm)` | `Obj Jit (mm/f²)` | `Ang (deg)` | `Pos (cm)` | `Root (cm)` | `Hum Jit (mm/f²)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DIP*` | 140.71 | 145.45 | 3.27 | 5.96 | 6.91 | -- | 5.25 |
| `TIP*` | 152.76 | 153.56 | 2.35 | 5.17 | 5.78 | 31.94 | 7.46 |
| `TransPose*` | 126.40 | 134.80 | 2.57 | 5.46 | 5.36 | 30.99 | 8.20 |
| `GlobalPose*` | 86.91 | 87.32 | 2.90 | **4.93** | **3.86** | 27.31 | 3.57 |
| `IMU-HOI` | 65.35 | 33.41 | 5.29 | 5.90 | 5.02 | 40.90 | **2.60** |
| **`IMU-HOI++`** | **23.04** | **13.78** | 5.28 | 5.80 | 4.99 | **17.27** | 2.74 |
