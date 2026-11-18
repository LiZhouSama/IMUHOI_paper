# IMU-HOI++ — training and online inference as executed (verified specification)

Scope: the final paper pipeline `v2c_lg_static_biclose`, OMOMO, training seed 42, run root
`outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42/` (below: `RUN/`).
Verified on 2026-11-17 against the working tree, the run's configs / logs, and the epoch fields stored in the
checkpoints (read on CPU with `torch.load`). Paths are relative to the repository root.

Code-version note. The working tree differs from HEAD `ded4b44` by uncommitted edits. The ones touching this
pipeline (`train/rnn/train_object_trans.py`, `model/rnn/imuhoi_model.py`, `model/rnn/object_trans.py`,
`model/rnn/object_trans_v2.py`, `eval_batch_online.py`) add opt-in switches or diagnostics with unchanged defaults
(`checkpoint_selection_hoi_fused` default true, `ot_train_oracle_contact` default false, `state_injection` default
None), or are the OT features used by this run (`object_trans_v2.py` mtime 2026-11-10 22:36 < run start 2026-11-11
09:06). The HP checkpoint was trained on 2026-09-07 with code that is not in git (closest commits `634e130`
2026-09-02 and `38c0a50` 2026-09-14); see §7.

---------------------------------------------------------------------------------------------------------------

## 0. Provenance of the deployed checkpoints

| Module | Checkpoint used at evaluation | Epoch (from the .pt) | How it was chosen |
|---|---|---|---|
| HP | `outputs/IMUHOI++/RNN_cano/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt` | 295 of 0–299 (`final.pt` = 299) | lowest test-window loss, evaluated every 5 epochs |
| VC (start of joint stage) | `outputs/IMUHOI++/RNN_cano/vc_v5_20260930/omomo_v5ar/velocity_contact_v5_09301324_omomo_vc_v5ar_20260930/best.pt` | 135 (`vc_stage: joint`); velocity sub-nets restored from the velocity-stage best at epoch 110 (log `vc_v5_20260930/omomo_v5ar.log`, last "新的最佳velocity阶段损失" after epoch 110) | lowest "unified" test loss; run went to epoch 299 |
| OT (start of joint stage) | `RUN/v2c_lg_static_biclose/object_trans_v2_11110906_.../best.pt` | 120 (`final.pt` = 160, `stopped_early_at: 160`, unused) | lowest OT selection score on test windows |
| VC + OT (deployed) | `.../final_velocity_contact.pt`, `.../final_object_trans.pt` | joint epoch 59 (`stopped_early_at: 59`; `best_*` = epoch 29) | **final** = the epoch at which joint early stopping fired |

Sources: `RUN/experiment_manifest.json` (`stages.*.status: reused`, `reused_checkpoints`), `RUN/orchestrator.log`
(training command and the two eval commands), `scripts/ot_combo/launch_local.sh:13` (OMOMO HP/VC reuse) and
`:29-36` (`--skip_hp/--skip_vc` plus `--set` overrides), `scripts/run_behave_full_pipeline_trust.py:876-878, 901-903`
(reuse), `:999-1016` (best and final evaluation; `final_*` VC/OT, HP falls back to the reused `best.pt`).

Reference numbers of this run (`RUN/summary.md`, `metrics_final` in the manifest), final checkpoints:
published object 12.58 cm, HOI 9.31 cm, object jitter 4.44, MPJPE 2.99 cm, root 5.95 cm, hand-contact F1
0.955 / 0.958; the internal fused object trajectory (before evaluator re-fusion, §4.8) has 13.02 cm
(`obj_trans_err_fusion_raw`).

Only Stage 3 (OT) and Stage 4 (joint VC+OT) were executed in this run; Stages 1–2 are the reused runs above.

---------------------------------------------------------------------------------------------------------------

## 1. Training pipeline

### 1.1 Overview

| | Stage 1: HP | Stage 2: VC (`v5`, "v5ar") | Stage 3: OT (`v2`, three heads, learned gate) | Stage 4: joint VC+OT |
|---|---|---|---|---|
| Run date | 2026-09-07 | 2026-09-30 | 2026-11-11 09:06–10:34 | 2026-11-11 10:34–11:12 |
| Trainable | HP | velocity group, then contact+endpoint groups | OT | OT + **all** VC parameters (1 575 582, incl. velocity regressors) |
| Frozen | — | HP (eval mode) | HP, VC (eval mode, no grad) | HP (eval mode, no grad) |
| Upstream inputs | — | HP outputs, GT/pred scheduled in contact stage | HP+VC outputs, GT/pred scheduled | same, schedule restarts at joint epoch 0 |
| HP output smoothing | off | **off** (key absent → 0) | on (h=7, order 2) | on |
| Budget / actual | 300 / 300 epochs | 300 / 300 | 300 / early-stopped at 160 | 100 / early-stopped at 59 |
| LR | 2e-3, ×0.2 at 100, 200 | grouped LambdaLR (§1.5) | 2e-3, ×0.2 at 100 (only decay reached) | 2e-4, ×0.2 every 10 epochs |
| Batch | 200 windows, 1 per sequence | 800, 4N draws with replacement | 800, 4N draws | 800, 4N draws |
| Grad clipping | none | 1.0 | 1.0 | 1.0 |
| Early stopping | none | none (trainer ignores keys) | patience 40, min 140 | patience 30, min 30 |
| Eval cadence | every 5 epochs | every 5 | every 5 | every epoch |
| Checkpoint used | best (295) | best (135) | best (120) as joint start | **final (59)** |

### 1.2 Data windows and sampling (all stages)

* Window length $W_{\text{train}}=60$ frames (2 s) for training and validation (`train.window`, `test.window`;
  `train/rnn/train_utils.py:316-318`).
* Training windows: start index uniform in $\{1,\dots,T-60\}$, redrawn at every access (`dataset/dataset_IMUHOI.py:638-640`);
  sequences need $T\ge 61$ (`:474`). Frame 0 is never a window start.
* Stages 2–4: `RandomSampler(replacement=True, num_samples=4N)` with batch 800 and `drop_last=True`
  (`train/rnn/train_utils.py:360-380`; keys `batch_size: 800`, `windows_per_sequence: 4`). OMOMO: $N=4699$ valid
  training sequences (4705 files) → 18 796 windows, 23 optimizer steps per epoch (training logs). "Four windows per
  sequence" holds only in expectation (per-sequence counts are Binomial$(4N,1/N)$).
* Stage 1 (HP run config has `batch_size: 200` and no `windows_per_sequence`): plain shuffle, one window per sequence
  per epoch, 23 steps/epoch (`n_iter` 6900 = 300×23 in `final.pt`).
* Validation = the OMOMO **test** split (`processed_split_data_OMOMO_full/test`, 1173 sequences), one deterministic
  window per sequence starting at $1+\lfloor (T-61)/2\rfloor$ (`deterministic_test_windows: true`;
  `dataset/dataset_IMUHOI.py:641-642`; `train/rnn/train_utils.py:389-413`). The same split is the reported test set
  (`utils/dataset_config.py:47-54`; `datasets.omomo` has no `full_sequence_test_path`).
* Window-initial state is always ground truth at window frame 0 (`utils/utils.py:505-538`): HP pose initializer
  $p_{\text{init}}$ (10 reduced joints, root-relative 6D, from `ori_root_reduced[:,0]`), HP velocity initializer
  $v_{\text{init}}$ (`sensor_vel_root[:,0]`), root translation `trans[:,0]`, wrist velocities `sensor_vel_glb[:,0,[4,5]]`
  (joints 20/21), object velocity `obj_vel[:,0]`, object position `obj_trans[:,0]`, contact labels
  `[lhand, rhand, obj_contact][:,0]`.

### 1.3 Optimization settings shared by all stages

* AdamW, weight decay $10^{-4}$ (`train/rnn/train_utils.py:456-458`; `train/rnn/train_object_trans.py:395-397`;
  `train/rnn/train_velocity_contact.py:215-220`; key `weight_decay`).
* bf16 autocast, no GradScaler (`amp_enabled: true`, `amp_dtype: bfloat16`; `train/rnn/train_utils.py:80-94, 706-708`).
  FK, SG smoothing and rotation conversions run in fp32 (`model/rnn/human_pose.py:340, 508, 538`). Evaluation runs
  in fp32 (no autocast in `eval_batch_online.py` / `model/rnn/imuhoi_model.py`).
* Gradient-norm clipping 1.0 (`gradient_clip`) only in the VC trainer (`train/rnn/train_velocity_contact.py:651-658`)
  and the OT/joint trainer (`train/rnn/train_object_trans.py:909-918`). The HP trainer (`BaseTrainer.train_epoch`,
  `train/rnn/train_utils.py:792-843`) has no clipping.
* Seed 42 for model init, sampling and all training-time random draws; cuDNN deterministic
  (`utils/utils.py:28-36`; `--seed 42` in `RUN/orchestrator.log`).

### 1.4 Stage 1 — HumanPose (HP)

* Trainer: `train/rnn/train_human_pose.py` → `BaseTrainer`. HP output smoothing is forced off during HP training
  (`train/rnn/train_human_pose.py:90-94`; the 09-07 run predates smoothing anyway).
* Losses (names; weights from `loss_weights`): `vel_root` (1), `pose_reduced` (10), `root_vel_local` (1), `root_vel` (1),
  `root_trans` (1), `hand_pos` (wrist positions, 1), `contact` (foot-contact BCE, 1)
  (`train/rnn/loss/human_pose_loss.py:100-157`).
* LR: MultiStepLR, milestones `[100, 200, 300, …]`, `gamma: 0.2` → $2\times10^{-3}$ (epochs 0–99), $4\times10^{-4}$
  (100–199), $8\times10^{-5}$ (200–299) (`train/rnn/train_utils.py:459-463`).
* Model selection: unweighted MSE `pose_reduced + root_trans` on the test windows (`TEST_LOSS_KEYS`,
  `train/rnn/loss/human_pose_loss.py:27, 194-204`; `train/rnn/train_utils.py:903-923`). Best at epoch 295.
* No early stopping (no keys in the HP run config; the 09-07 trainer had none — memory
  `behave-full-pipeline-schedule-scaling`).

### 1.5 Stage 2 — VelocityContact (VC v5ar)

* Trainer `VelocityContactTrainer` (`train/rnn/train_velocity_contact.py`), frozen HP in eval mode
  (`:404-407`). HP outputs were **not** smoothed (the VC run config has no `human_pose_smoothing_half_width`; the module
  default is 0, `model/rnn/human_pose.py:74`).
* Two stages (`vc_staged_training: true`; v5 has no endpoint-only tail, log line "VC两阶段学习…velocity=[0,120),
  joint=[120,300)"):
  * Velocity stage, epochs 0–119: only `hand_vel_net`/`obj_vel_net` trainable (`:80-87, 439-465`); losses
    `obj_vel`, `hand_vel` (`:311-312`); LR $2\times10^{-3}$, ×0.2 at epoch 100 (`vc_velocity_lr_milestones: [100]`,
    `:156-161`). The velocity-stage test loss selects a parameter snapshot (`:802-811`), restored at epoch 120 and
    then frozen (`:762-775`) — here the epoch-110 snapshot.
  * Contact stage, epochs 120–299: contact + endpoint groups trainable, velocity group frozen and in eval mode
    (`:439-457`); losses `obj_move`, `hand_contact_cond`, `hand_contact_marginal`, (`hand_contact_direct`, inactive for
    the full model), `contact_endpoint`, `contact_endpoint_order`, `endpoint_contact_consistency`,
    `contact_anticipation` (`:313-325`). LR (LambdaLR, `:115-178`): contact group
    $2\times10^{-3}\cdot0.2^{|\{m\in\{30,50,70\}:\,e-120\ge m\}|}$, endpoint group with $\{30,50\}$
    (`vc_contact_lr_milestones`, `vc_endpoint_joint_lr_milestones`, `vc_group_lr_gamma: 0.2`).
  * In the contact stage the HP outputs fed to VC are scheduled between GT and prediction with
    $p=\mathrm{clip}((e-120)/30,0,1)$ (`:467-470, 569-595`; see §2).
* Initializer perturbation active in both stages (VC in train mode): with probability 0.5 per window the object- and
  wrist-velocity initializers get $\mathcal N(0,0.2^2 I)$ m/s noise, contact-init flip probability 0
  (`model/rnn/velocity_contact_v5.py:193-196, 225-240, 382-384`; keys `v5_init_noise_prob: 0.5`,
  `v5_obj_vel_init_noise_std: 0.2`, `v5_hand_vel_init_noise_std: 0.2`, `v5_contact_init_flip_prob: 0.0`).
* Model selection (contact stage only): weighted sum of `TEST_LOSS_KEYS` = {`obj_vel`, `obj_move`,
  `hand_contact_cond`, `hand_contact_marginal`, `hand_contact_direct`, `contact_endpoint`,
  `endpoint_contact_consistency`} on test windows with predicted HP inputs
  (`train/rnn/loss/velocity_contact_loss.py:56-64`; `train/rnn/train_velocity_contact.py:739-744, 812-830`).
* No early stopping: `VelocityContactTrainer.train` (`:747-893`) never calls `should_stop_early`, although the config
  carries `early_stopping_patience_epochs: 40`, `early_stopping_min_epochs: 220`; the log runs to epoch 299.

### 1.6 Stage 3 — ObjectTrans (OT)

* Command: `train/rnn/train_object_trans.py --cfg RUN/v2c_lg_static_biclose/config.yaml --joint_train
  --velocity_contact_arch v5 --object_trans_arch v2 --hp_ckpt <HP best> --vc_ckpt <VC best> --simulate_imu_noise
  --seed 42 --epochs 300` (`RUN/orchestrator.log`).
* Freezing: HP and VC `requires_grad=False`, both in eval mode, HP under `no_grad` (`train/rnn/train_object_trans.py:290-302,
  677-687, 716-718`). VC therefore applies no initializer perturbation and no dropout in this stage.
* HP outputs consumed by VC/OT are SG-smoothed (`human_pose_smoothing_half_width: 7`,
  `human_pose_smoothing_polyorder: 2` in the run config; `model/rnn/human_pose.py:635-641, 737`).
* Losses and weights (`loss_weights` merged with `object_trans_arch_loss_weights.v2`,
  `train/rnn/loss/object_trans_loss.py:12-41`): `obj_trans` 5, `lhand/rhand_obj_direction` 1, `lhand/rhand_lb` 10,
  `lhand/rhand_lb_cons` 1, `hoi_error_l/r` 10, `hoi_fused_l/r` 10, `bimanual_hoi` 5, `bimanual_prior` 1,
  `obj_vel_cons` 0.01, `refine_pose` 100, `refine_root_trans` 10; `gate_weak` 0, `*_bone_cons` 0,
  `*_bone_acc_smooth` 0. (Definitions are covered elsewhere.)
* LR: MultiStepLR `[100, 200, …]`, γ 0.2, base $2\times10^{-3}$ (`:395-400`); only the epoch-100 decay is reached.
* Model selection: weighted sum of `MODEL_SELECTION_KEYS` = `obj_trans`, `l/r_obj_direction`, `l/r_lb`,
  `l/r_lb_cons`, `l/r_bone_cons` (weight 0), `hoi_error_l/r`, `hoi_fused_l/r` on the test windows
  (`train/rnn/loss/object_trans_loss.py:132-146, 597-613`; `train/rnn/train_object_trans.py:1028-1032`).
* Early stopping: `early_stopping_patience_epochs: 40`, `early_stopping_min_epochs: 140` (= first milestone + patience,
  `scripts/run_behave_full_pipeline_trust.py:757-762`), rule $e\ge e_{\min}\wedge e-e_{\text{best}}\ge P$
  (`train/rnn/train_utils.py:639-653`; `train/rnn/train_object_trans.py:1141-1147`). Log: "Early stopping at epoch
  160: no test-metric improvement since epoch 120".

### 1.7 Stage 4 — joint VC + OT

* Launched automatically after Stage 3 (`--joint_train`; `train/rnn/train_object_trans.py:1559-1560`,
  `_run_auto_joint_train` `:1290-1360`).
* Initialization: OT from the Stage-3 **best.pt** (epoch 120) (`:1321-1322`; `joint_train_auto_started_from` in
  `joint_train_config.yaml`); VC = the loaded VC `best.pt` (epoch 135), unchanged by Stage 3.
* Trainable: OT and all VC parameters, HP frozen (`_joint_trainable_modules`, `:209-215, 290-302`); one AdamW with two
  parameter groups, both at $\eta_0=0.1\times2\times10^{-3}=2\times10^{-4}$ (`:1310`, `:366-380`; log "ObjectTrans …
  lr=0.0002", "VelocityContact可训练参数数量: 1575582, lr=0.0002"). The velocity regressors frozen in Stage 2 are
  trainable again.
* LR schedule: MultiStepLR with `joint_train_milestones: [10,20,…,100]` and the shared `gamma: 0.2` (`:1295-1299`):
  $$\eta(e)=2\times10^{-4}\cdot 0.2^{\lfloor e/10\rfloor},\qquad e=0,\dots,99,$$
  i.e. $2\!\times\!10^{-4}$, $4\!\times\!10^{-5}$, $8\!\times\!10^{-6}$, $1.6\!\times\!10^{-6}$, $3.2\!\times\!10^{-7}$,
  $6.4\!\times\!10^{-8}$ for epochs 0–9, …, 50–59.
* Loss: $\mathcal L_{\text{VC}}$ with all keys (`VelocityContactLoss`, no active-key restriction:
  `train/rnn/train_object_trans.py:449-462, 880-882`; `train/rnn/loss/velocity_contact_loss.py:43-54, 502-505`) plus the
  full OT loss of §1.6 (`:903-907`).
* VC runs in train mode (`:681-682`): dropout and the v5 initializer perturbation (p 0.5, σ 0.2 m/s) are active.
* Scheduled sampling of upstream inputs restarts at joint epoch 0 (§2).
* Selection score: weighted `hoi_error_l + hoi_error_r + obj_trans + hoi_fused_l + hoi_fused_r` on test windows
  (`:223-245, 1013-1027`; `joint_checkpoint_selection_keys` in `joint_train_config.yaml`), evaluated every epoch
  (`joint_train_eval_interval: 1`).
* Early stopping: `joint_train_early_stopping_patience_epochs: 30`, `…_min_epochs: 30` (`:1303-1306`). Log: "Early
  stopping at epoch 59: no test-metric improvement since epoch 29". `final_*` = epoch 59 is the paper checkpoint.

### 1.8 Checkpoint rule, summarized

The deployed chain is HP@295 (best) → VC@135 (best) and OT@120 (best) as starting points → joint fine-tuning stopped
at epoch 59 (final). Every selection and every early-stopping decision reads the OMOMO test split, which is also the
reported test set. "Final checkpoints" therefore applies to the joint stage only, and "final" is itself the epoch
chosen by test-split early stopping.

### 1.9 Schedule scaling for datasets other than OMOMO

`scripts/run_behave_full_pipeline_trust.py:554-578`: steps per epoch
$S_d=\lfloor N_d\cdot k/B\rfloor$ ($k$ = `windows_per_sequence`, $B$ = `batch_size`), scale $s=S_{\text{OMOMO}}/S_d$
(`--schedule_scale auto`). Multiplied by $s$ (rounded): `epochs`, `joint_train_epochs`, `input_mix_end_epoch`,
`eval_interval`, `joint_train_eval_interval`, `vc_velocity_stage_epochs`, `vc_joint_stage_epochs`, and all milestone
lists (`:478-502`). Early stopping (`:757-790`): patience $\mathrm{round}(40s)$; HP/OT min epochs = first milestone +
patience; VC min = velocity+joint stage length + patience (ignored by the VC trainer); joint patience = joint min =
$\mathrm{round}(30s)$. lr and γ are unchanged. Values from the five `ot_combo_20261110/local/<ds>/v2c_lg_static_biclose_s42/experiment_manifest.json`:

| Dataset | train seqs | steps/epoch | $s$ | OT epochs / first milestone | joint epochs / milestones | `input_mix_end_epoch` | patience (OT / joint) |
|---|---|---|---|---|---|---|---|
| OMOMO | 4705 | 23 | 1 | 300 / 100 | 100 / every 10 | 30 | 40 / 30 |
| BEHAVE | 1536 | 7 | 3.2857 | 986 / 329 | 329 / every 33 | 99 | 131 / 99 |
| HODome | 1130 | 5 | 4.6 | 1380 / 460 | 460 / every 46 | 138 | 184 / 138 |
| PAHOI | 447 | 2 | 11.5 | 3450 / 1150 | 1150 / every 115 | 345 | 460 / 345 |
| IMHD | 329 | 1 | 23 | 6900 / 2300 | 2300 / every 230 | 690 | 920 / 690 |

HP/VC for the other datasets are reused best.pt files of earlier runs (`scripts/ot_combo/launch_local.sh:14-15`):
BEHAVE HP `behave_full_trust_20260911`, BEHAVE VC `vc_v5_20260930/behave_v5ar` (no HP smoothing);
IMHD/PAHOI/HODome HP and VC from `remaining3_v5ar_vs_imuhoi3b_20261010/<ds>/proposed/` (VC configs have
`human_pose_smoothing_half_width: 7`). All OT/joint configs use smoothing 7 and `online_obj_vel_init_diff_frames: 3`.

---------------------------------------------------------------------------------------------------------------

## 2. Upstream-input schedule (scheduled sampling) for OT training

**Schedule.** `prediction_mix_probability` (`train/rnn/scheduled_inputs.py:17-24`):
$$p(e)=\mathrm{clip}\!\left(\frac{e-e_s}{e_e-e_s},0,1\right),\qquad e_s=\texttt{input\_mix\_start\_epoch}=0,\;
e_e=\texttt{input\_mix\_end\_epoch}=30 .$$
(Code default 100 applies only when the key is missing; the key has been 30 in `configs/IMUHOI_train_rnn.yaml` since at
least commit `634e130`.) In Stage 3, $e$ is the OT epoch, so inputs are fully predicted from epoch 30 on.

**Restart in the joint stage.** The joint trainer is built from a deep copy of the config that keeps
`input_mix_start_epoch: 0`, `input_mix_end_epoch: 30` (`train/rnn/train_object_trans.py:1296-1310`;
`joint_train_config.yaml`) and counts its epochs from 0 (`:1077`, `:871-873`), so $p$ ramps again from 0 at joint
epoch 0 to 1 at joint epoch 30. TensorBoard (`train/ot_loss`, per-epoch means) is consistent with this: 1.67 at the
end of Stage 3, 1.43 at joint epoch 0 and 1.37 at epoch 2 (GT-dominated inputs), then rising steadily to ≈1.73 at joint
epoch 30 and flat afterwards. Combined with the
LR schedule of §1.7, the joint stage's effective updates (epochs 0–19, $\eta\ge4\times10^{-5}$) happen with
$p\le 0.63$.

**Shared draw.** One Bernoulli$(p)$ mask per window, drawn on the first mixed key and reused for every other input
(`train/rnn/scheduled_inputs.py:27-44, 67-96`; `train/rnn/train_object_trans.py:689-766`):
$$\tilde x_b = m_b\,\hat x_b + (1-m_b)\,x_b^{\mathrm{GT}},\qquad m_b\sim\mathrm{Bernoulli}(p(e)) .$$

**Mixed inputs.**
* HP → VC: `p_pred` (reduced pose 6D), `pred_full_pose_6d`, `pred_joints_local`, `pred_joints_global`,
  `pred_hand_glb_pos` (wrists), `pred_palm_glb_pos`, `root_vel_pred`, `root_trans_pred` (`:697-712`). GT versions
  from the batch (`build_gt_human_pose_outputs`, `train/rnn/scheduled_inputs.py:127-198`).
* HP/VC → OT, same mask: palm positions, contact probabilities (GT = binary labels `[lhand, rhand, obj_contact]`;
  predicted = VC `[p_L, p_R, p_m]`), object velocity (GT = central difference; predicted = VC), reduced pose, root
  translation (`train/rnn/train_object_trans.py:720-766`; `train/rnn/scheduled_inputs.py:274-300`).
* VC runs on the mixed HP dictionary, so in GT-masked windows VC (and, in the joint stage, its loss) sees GT body
  inputs (`:716-718`).

**Not mixed.** IMU signals (always the noisy dataset stream), the GT window-initial state (§1.2) including the OT
`contact_init` (GT labels at frame 0, `:815`), the object initializer (GT object position at window frame 0;
`object_trans_init_noise_std: 0.0` disables the optional perturbation, `:648-673, 803-808`), and the segment-length
statistics.

**Validation.** Always fully predicted upstream inputs (`training=False` branch, `:691, 720, 767-772`), GT window
initial state.

**Segment-length statistics in training** (`train/rnn/scheduled_inputs.py:201-271`; `:790-801`): per window a random
causal prefix length in $\{0,\dots,60\}$, per-hand quantiles $(0.1,0.5,0.9)$ of GT palm–object distances on GT contact
frames inside the prefix (≥ `lb_stats_min_frames: 10`), plus $\mathcal N(0,0.02^2)$ noise (`lb_stats_noise_std`),
per-hand dropout 0.3 (`lb_stats_drop_prob`); missing hands fall back to the window-initial geometry
(`model/rnn/object_trans.py:1041-1069`). Validation passes none (cold start).

**Closed-loop state during training: no teacher forcing.** Each 60-frame window is one free-running closed-loop
rollout from the GT state:
* initial scan state: previous position $=\mathbf p_O^{\mathrm{GT}}(s)$, previous delta 0, previous gate = one-hot on
  the static branch (`model/rnn/object_trans.py:1285-1299`); FK α–β filter position $=\mathbf p_O^{\mathrm{GT}}(s)$
  for both hands, velocity 0, inactive (`model/rnn/object_trans_v2.py:102-108`);
* LSTM initial states from the init MLP of `prediction_init` = object-frame direction and length from each palm at
  frame 0 to the initial object position, `contact_init`, segment-length quantiles, forearm–object rotation init
  (`model/rnn/object_trans.py:1006-1017`; `model/rnn/base.py` `RNNWithInit.initial_state`);
* each step feeds back its own fused position, displacement and gate weights, without `detach`, so gradients flow
  through the whole recursion (`model/rnn/object_trans.py:1596-1604`; `model/rnn/object_trans_v2.py:175-177`);
* no known prefix is passed (`train/rnn/train_object_trans.py:839-845`); rollout-aligned history training is off
  (`ot_history_training_window` absent → 0, `:824-837`); rest-state perturbation off
  (`object_trans_rest_perturb_std` absent → 0, `:604-623`).

---------------------------------------------------------------------------------------------------------------

## 3. IMU input simulation and noise

### 3.1 Synthetic IMU signals (preprocessing)

Computed once per full sequence in preprocessing (`process/preprocess.py:205-283`, OMOMO always synthesizes the human
IMU from the canonical joints, `:2111-2127`; no real IMU in any OMOMO file — checked on two test files) with
`dataset/dataset_IMUHOI.py:36-53, 72-81` and `utils/utils.py:194-232`.

* Sensor sites (`configs/__init__.py:16-17`): accelerations at joint positions $\{0,7,8,15,20,21\}$ (pelvis, ankles,
  head, wrists); orientations of joints $\{0,4,5,15,18,19\}$ (pelvis, knees→lower-leg segment, head, elbows→forearm
  segment).
* Acceleration (TransPose-style smoothed second difference, $f=30$ Hz, $n=4$):
  $$\mathbf a_j(t)=\frac{f^2}{n^2}\big(\mathbf p_j(t-n)+\mathbf p_j(t+n)-2\mathbf p_j(t)\big),\quad n\le t\le T-n-1,$$
  plain second difference ($n=1$) at $t\in\{1,2,3\}$ and $\{T-4,\dots,T-2\}$, zero at $t\in\{0,T-1\}$. Free
  acceleration (no gravity), world frame.
* Human IMU features (root-relative, DynaIP style):
  $$\tilde{\mathbf a}_0=R_0^\top\mathbf a_0,\quad \tilde{\mathbf a}_j=R_0^\top(\mathbf a_j-\mathbf a_0),\qquad
  \tilde R_0=R_0,\quad \tilde R_j=R_0^\top R_j\quad(j=1..5),$$
  each sensor 9-D = 3-D acceleration + 6-D rotation (first two rows of the matrix,
  `utils/rotation_conversions.py:27-31`).
* Object IMU: $\mathbf a_O$ = the same smoothed second difference of the object position (OMOMO: mesh-centred
  `obj_com_pos`), world frame; orientation $R_O$ = GT object rotation, world frame (6D).
* GT velocities used as initializers and targets: central differences (`utils/utils.py:194-202`).

### 3.2 Noise model ("Noitom-style", feature space)

`process/imu_noise.py:13-33` (`NOITOM_IMU_NOISE_CFG`; the file states it is applied after acceleration smoothing and
root-frame feature construction, i.e. to the features of §3.1, not to raw sensor readings). For sensor $j$ and frame
$t$, $\Delta t=1/30$ s (`:65-151`):
$$\hat{\mathbf a}_j(t)=M_j\Big[\big(\tilde{\mathbf a}_j(t)+\mathbf b_j+\textstyle\sum_{\tau\le t}\boldsymbol\xi_j(\tau)\big)\odot(\mathbf 1+\mathbf k_j)\Big]+\mathbf n_j(t),$$
$\mathbf b_j\sim\mathcal N(0,0.04^2 I)$ m/s², $\boldsymbol\xi_j(\tau)\sim\mathcal N(0,(0.005\sqrt{\Delta t})^2 I)$,
$\mathbf k_j\sim\mathcal N(0,0.005^2 I)$, $M_j=\mathrm{Exp}(\boldsymbol\mu_j)$ with
$\boldsymbol\mu_j\sim\mathcal N(0,(0.3^\circ)^2 I)$, $\mathbf n_j(t)\sim\mathcal N(0,0.06^2 I)$ m/s².
Orientation (`:154-222`, right-multiplied, i.e. in the sensor frame; orientation misalignment 0):
$$\hat R_j(t)=\tilde R_j(t)\,\mathrm{Exp}\Big(\boldsymbol\beta_j+\textstyle\sum_{\tau\le t}\boldsymbol\zeta_j(\tau)+\boldsymbol\nu_j(t)\Big),$$
$\boldsymbol\beta_j\sim\mathcal N(0,(1^\circ)^2 I)$, $\boldsymbol\zeta_j(\tau)\sim\mathcal N(0,(0.01^\circ\sqrt{\Delta t})^2 I)$,
$\boldsymbol\nu_j(t)\sim\mathcal N(0,(0.1^\circ)^2 I)$. Spikes, clipping, drift, drop and hold are all 0. $\mathrm{Exp}$ is
the axis-angle exponential map.

Measured on four OMOMO test sequences (CPU re-draw with the stored seeds, this check): acceleration error RMS
0.070–0.084 m/s² per axis; orientation error median 0.6–2.1°, max 3.6°, dominated by the per-sequence static bias.

### 3.3 Realization and seeds

* Applied once per full sequence at dataset preload, for training, validation and test alike
  (`dataset/dataset_IMUHOI.py:494, 532-591`; `simulate_imu_noise: true`, `simulate_imu_noise_seed: 42`; orchestrator
  passes `--simulate_imu_noise` to training and `--simulate_imu_noise --simulate_imu_noise_seed 42` to evaluation,
  `scripts/run_behave_full_pipeline_trust.py:703-706`).
* Seed: $\sigma=\big(42+\mathrm{LE64}(\mathrm{BLAKE2b}_{64}(k))\big)\bmod(2^{63}-1)$ with
  $k=$ `sequence_noise_key(path)` = the file's real path in the reference checkout
  `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI`, re-rooted from `/process/` on other machines
  (`utils/utils.py:275-305`, commit `f1bb5b3`). Human IMU generator seed $\sigma$, object IMU seed $\sigma+1$, CPU
  `torch.Generator` (`dataset/dataset_IMUHOI.py:575-580`; `utils/utils.py:308-314`).
* Consequences: each training sequence keeps one noise realization in every epoch (datasets are built once,
  `train/rnn/train_utils.py:320-330`); validation windows and the online test use the identical realization of each
  test sequence (same seed, same path, same full-sequence draw).
* Gaussian keys inactive: `imu_acc_noise_std 0.2`, `imu_rot_noise_std 0.005`, `obj_imu_*` act only through
  `_add_split_imu_noise`, which skips samples flagged `imu_noise_applied` (`utils/utils.py:249-272, 403-439`;
  flag set at `dataset/dataset_IMUHOI.py:591, 728, 956`). Evaluation calls `build_model_input_dict(..., add_noise=False)`
  (`eval_batch_online.py:364`), and `--eval_imu_noise` (split-Gaussian per sequence,
  `utils/utils.py:337-383`) is not passed.
* Edge cases: noise is applied only inside the `has_object` branch (`dataset/dataset_IMUHOI.py:478-494`), so an
  object-free sequence would get the Gaussian training noise and no test noise; a per-file `imu_noise_params` would
  override the config (`:545-550`). Neither occurs in the two OMOMO files inspected (`has_object True`, no
  `imu_noise_params`); not checked exhaustively.

---------------------------------------------------------------------------------------------------------------

## 4. Online inference protocol (as implemented)

### 4.1 Parameters of the paper evaluation

`eval_batch_online.py --simulate_imu_noise --simulate_imu_noise_seed 42 --seed 42 --online_batch_size 48`
(`RUN/orchestrator.log`; log `eval_omomo_final.log`):
* window $W=60$ (`test.window`, `model/rnn/online.py:58-71`), lookahead $L=10$ (`test.online_lookahead`; CLI default 10,
  `eval_batch_online.py:570-575`);
* `online_chunk` = 16 (CLI default, `eval_batch_online.py:560-569`; log "Online chunk: 16"): HP and VC forwards of 16
  consecutive target windows run as one batch, since all their initializers predate the chunk
  (`model/rnn/imuhoi_model.py:986-1100, 1183`); the published-frame finalization and the OT step stay sequential. This
  is logically identical to one window per frame (stub test `test/test_rnn_online_chunked_windows.py`; memory
  reports ≤0.005 cm differences from cuDNN batch numerics — not re-measured for this model);
* 48 sequences per padded batch, sorted by length; sequences longer than $W+L$ are repeat-padded and cropped
  per sequence, shorter ones grouped by exact length (`eval_batch_online.py:318-363`);
* OT refine head on (`enable_ot_refine: true`, `:822-829`); fp32 inference.

### 4.2 Initial state $\mathcal S_0$ (frame 0, ground truth)

`build_model_input_dict(raw_batch, config, device, add_noise=False)` on the full sequence (`eval_batch_online.py:364`;
`utils/utils.py:505-538`):

| Module | Initializer | Value |
|---|---|---|
| HP | `p_init` | GT root-relative orientations of the 10 reduced joints at frame 0 |
| HP | `v_init` | GT sensor velocities in the root frame at frame 0 |
| HP | `trans_init` | GT root translation at frame 0 |
| VC | `hand_vel_glb_init`, `obj_vel_init` | GT wrist (joints 20/21) and object velocities at frame 0 |
| VC, OT | `contact_init` | GT `[lhand, rhand, obj_contact]` at frame 0; the hand labels are 0 at frame 0 in every full sequence (label artifact; checked on two OMOMO test files; `--contact_init_frame` default 0, `eval_batch_online.py:368-376, 636-641`) |
| OT | `obj_trans_init` | GT object position (centre) at frame 0 |

The object orientation is not part of $\mathcal S_0$: OT reads $R_O(t)$ from the (noisy) object IMU at every frame
(`model/rnn/object_trans.py:782-783`). There is no previous foot position in the warm-up (`prev_foot_pos` absent).

### 4.3 Warm-up block

One forward pass of HP→VC→OT over frames $[0,W+L)=[0,70)$ initialized with $\mathcal S_0$; frames $[0,W)$ are
published together (`model/rnn/imuhoi_model.py:1142-1171`). Inside it OT runs its closed loop from the GT object
position without any known prefix and with cold-start segment statistics (`IMUHOIModel.forward`,
`:564-673`; `_predict_lb_prior` returns None). Sequences with $T\le W+L$ are handled entirely by this pass
(publish $T-L$ frames).

### 4.4 Per-frame window and re-initialization

For each target $t=W,\dots,T-L-1$: window $[t_0,\,t+L]$, $t_0=t-W+1$, 70 frames, target at local index 59
(`model/rnn/imuhoi_model.py:1008-1029`). Initializers are refreshed from the published history by
`update_data_inits_from_history(index=t_0-1, contact_index=t_0, trans_index=t_0, obj_vel_diff_frames=3,
hp_init_smoothing=HP.smooth_history_init)` on the stage-1 (unrefined) history (`model/rnn/online.py:403-483`;
`model/rnn/imuhoi_model.py:1013-1022, 746-754`):

| Initializer | Source (published history) | Code |
|---|---|---|
| HP `p_init` | SG-smoothed $\hat p(t_0-1)$ over published frames $[t_0-8,\,t_0+6]$, re-projected to SO(3) | `online.py:443-447`; `human_pose.py:520-541` |
| HP `v_init` | SG-smoothed $\hat v(t_0-1)$ over $[t_0-8,\,t_0+6]$ | `online.py:437-441` |
| HP `trans_init` | published root translation at $t_0$ | `online.py:449-452` |
| HP `prev_foot_pos` | published root-relative ankle positions (FK joints 7/8) at $t_0-1$ | `online.py:454-456`; `human_pose.py:681-682` |
| VC `hand_vel_glb_init` | VC's own published wrist velocity at $t_0-1$ | `online.py:458-460` |
| VC `obj_vel_init` | backward difference of the published object trajectory, Eq. (V) | `online.py:388-400, 462-470` |
| VC/OT `contact_init` | published VC probabilities $[p_L,p_R,p_m]$ at $t_0$ | `online.py:472-477` |
| OT object initializer | published object position $\hat{\mathbf p}_O(t_0)$ (first prefix frame) | `imuhoi_model.py:1230-1235` |

$$\mathbf v_O^{\text{init}}=\frac{\hat{\mathbf p}_O(t_0-1)-\hat{\mathbf p}_O(t_0-1-n)}{n\,\Delta t},\qquad n=\min(3,\,t_0-1),\tag{V}$$
($n=3$ for $t\ge63$; for $t=60$ the VC's own published velocity at frame 0 is kept). $\hat{\mathbf p}_O$ is the
model's internal fused trajectory (`pred_obj_trans`).

All recurrent states (HP posers and root RNNs, VC velocity/contact/boundary RNNs, OT heads) restart in every window from
their init MLPs (`RNNWithInit.initial_state`, `model/rnn/base.py`) or from zero; no hidden state is carried across
windows. In training the same initializers are GT values *at* window frame 0; online, the pose/velocity initializers
come from frame $t_0-1$ ("predecessor-frame semantics", `model/rnn/online.py:414-417`).

**Inputs assembled per window.**
* HP runs on the raw (noisy) IMU window (`imuhoi_model.py:1043-1046`). The published HP frame is finalized
  sequentially: root $\hat{\mathbf r}(t)=\hat{\mathbf r}(t-1)+\hat{\mathbf v}_r(t)/30$ with the window's smoothed root
  velocity at index 59, then the per-frame floor clamp (lowest ankle $\ge0.03$ m) (`model/rnn/human_pose.py:795-824,
  391-446`, `floor_height = 0.03` at `:179`). The root is thus dead-reckoned from the published root, anchored at the
  GT root of frame 0.
* VC's HP context = published stage-1 HP frames $[t_0,t-1]$ + finalized frame $t$ + the window's own HP output for
  $(t,t+L]$ (`imuhoi_model.py:1065-1093`).
* OT's contact and object-velocity inputs = published VC outputs on $[t_0,t-1]$ + the current window's VC output on
  $[t,t+L]$ (`imuhoi_model.py:1204-1215`); palms, reduced pose and root from the HP context (`:1254-1264`).

### 4.5 OT: teacher-forced prefix and persistent state

* Known prefix $[t_0,t-1]$ (59 frames): published fused positions, published gate weights, and the published FK
  α–β filter state (position, velocity, active flag per hand: `SEGMENT_STATE_OUTPUT_KEYS`,
  `model/rnn/object_trans_v2.py:40`) are forced on every prefix frame (`model/rnn/object_trans.py:1574-1588`;
  `model/rnn/object_trans_v2.py:109-119, 163-168`; `imuhoi_model.py:1244-1253, 1267-1268`).
* Fast path: the prefix is advanced by one batched LSTM call whose feedback inputs are built from the published
  positions/weights, then frame $t$ is one predictor step; lookahead frames are not scanned
  (`fast_known_prefix`, `scan_end=60`; `model/rnn/known_prefix_scan.py:63-147`;
  `model/rnn/object_trans_v2.py:121-147`; `imuhoi_model.py:1237-1243`).
* Persistence across windows: the FK filter evolves continuously (state at $t-1$ restored, then one α–β step:
  hysteresis on, $p\ge0.7$, off below 0.3, α = 0.35, β = 0.05; `model/rnn/object_trans_v2.py:153-168`); the OT LSTM
  states are recomputed from the published prefix in every window; segment-length statistics are recomputed each
  frame from the full published history (palm–object distance on frames with $p_s>0.25$, ≥10 frames, up to 2048
  frames by uniform striding; `imuhoi_model.py:1226-1229, 250-274`; `model/rnn/object_trans.py:1073-1147`;
  `lb_stats_contact_threshold: 0.25`); the IMU static gate is stateless and causal over $[t-5,t]$
  (`model/rnn/object_trans.py:338-374`).

### 4.6 HP output smoothing

Centred Savitzky–Golay filter, half-width $h=7$, order 2 (`human_pose_smoothing_half_width: 7`,
`human_pose_smoothing_polyorder: 2`; `model/rnn/human_pose.py:66-75, 470-511`). Coefficients for the centre sample:
$$\hat x(t)=\sum_{k=-7}^{7}c_k\,x(t+k),\qquad c_k=\frac{501-15k^2}{3315}$$
(computed from the code's `pinv` design; $c_0=0.151$, $c_{\pm7}=-0.071$, white-noise gain 0.39). Applied as one fp32
$[T,T]$ matrix per window; at window edges the support shrinks symmetrically to $\min(h,t,T-1-t)$, so the first and
last frame are unsmoothed (`:478-495`). Smoothed quantities: the predicted reduced pose (6D, re-projected to SO(3)),
the sensor orientations used for FK and for the root frame (the network inputs stay raw), and the fused root velocity
before integration (`:513-518, 635-641, 737`); online also the HP initializers taken from history (§4.4). At the
published index 59 of a 70-frame window the full 15-tap kernel uses frames $t-7\ldots t+7$, inside the lookahead, so the
filter adds no latency. The same smoothing is active in OT and joint training, not in HP training (§1.4) and not in
the OMOMO VC training (§1.5).

### 4.7 What is published per frame

* Body: the OT refine head's reduced pose and root translation replace the HP values in the published stream
  (`_promote_refined_human_outputs`, `model/rnn/imuhoi_model.py:418-455`); FK joints and full-pose rotations of the
  refined pose are derived once after the loop with the smoothed sensor orientations (`:461-553, 1296-1302`). The
  stage-1 HP values are kept as `stage1_*` and are the only body values later windows read (`:725-754`).
* Contacts and velocities: VC outputs of the current window at $t$ (`imuhoi_model.py:1286-1290`).
* Object: the internal fused position (`pred_obj_trans`, fed back to OT, to Eq. (V) and to the segment statistics),
  plus candidates and gate weights. The reported object trajectory is a causal re-fusion in the evaluator: FK
  candidates shifted by the refine head's palm correction, IMU/static candidates re-integrated from the re-fused
  previous position, same per-frame weights (`eval_IMUHOI.py:291-351, 826-835`):
  $$\mathbf p^{\text{pub}}(t)=w_L(\mathbf x_L(t)+\Delta\mathbf h_L(t))+w_R(\mathbf x_R(t)+\Delta\mathbf h_R(t))
  +w_I\big(\mathbf p^{\text{pub}}(t-1)+\mathbf d_I(t)\big)+w_S\,\mathbf p^{\text{pub}}(t-1),$$
  $\Delta\mathbf h_s$ = refined − stage-1 palm, $\mathbf d_I$ = the IMU-branch displacement. Object error and HOI
  error use $\mathbf p^{\text{pub}}$ and the refined palms (`:903-949`); object jitter uses the internal fused
  trajectory (`:913-924`).
* Metrics cover published frames $[0,T-L)$ (`eval_batch_online.py:411-421`; `eval_IMUHOI.py:612-627`); the last $L$
  frames are never published ("strict tail", `model/rnn/online.py:79-86`).

### 4.8 Latency

Frame $t\ge W$ is emitted once IMU sample $t+L$ is available: algorithmic latency $L/30=0.33$ s. The warm-up block
(frames 0–59) is emitted at once after sample 69 (latency 2.30 s for frame 0, 0.33 s for frame 59). Compute time was
not measured for this model (memory `online-eval-speed-profile` reports ≈17 ms/frame single stream for the
predecessor `v2_armrot_biclose`).

### 4.9 Look-ahead use inside the window

Every published value depends on inputs up to $t+L$ only, but not causally within that span: VC object-motion BiLSTM
(`model/rnn/velocity_contact_v5.py:173-181`), VC boundary BiGRU (`v4_boundary_bidirectional: true`), HP foot-contact
BiLSTM `tran_b1` (`model/rnn/human_pose.py:137-144`), VC coupling averages over $[t-20,t+10]$
(`velocity_contact_v5.py:73-74, 116-127`), SG smoothing ($\pm7$), and the synthetic acceleration itself ($\pm4$ frames).
Training windows are 60 frames with no future context at their last frame, online windows 70 frames with the target at
index 59.

---------------------------------------------------------------------------------------------------------------

## 5. Data canonicalization relevant to the method

* Body model: one neutral, zero-β template per family; source gender and β are never read (`process/preprocess.py:1874-1877,
  172-190`; keys `canonical_body_model_gender: neutral`, `canonical_betas: zero`, `canonical_skeleton_version: 1`,
  `require_canonical_skeleton: true`, enforced at load in `dataset/dataset_IMUHOI.py:427-445`). OMOMO and PAHOI:
  SMPL-X neutral (`datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz`); BEHAVE, IMHD, HODome: SMPL-H neutral
  (`datasets.<ds>.body_model_type`). The HP FK uses each family's zero-β rest joints
  (`model/rnn/human_pose.py:279-325`).
* Pose: root orientation + 21 body joints (OMOMO `pose_body`, 63-D); hand articulation is not used; local rotations of
  joints 22/23 are identity (`process/preprocess.py:1941-1949`).
* Joint set: SMPL-24 = native joints 0–21 + two palm anchors at indices 22/23 = the native middle-finger MCP
  (`middle1`) joint, SMPL-X 28/43, SMPL-H 25/40 (`utils/human_pose.py:16-42, 163-199`;
  `process/preprocess.py:1954-1960`). For OMOMO this reproduces the dataset's own `rest_offsets[22:24]` within 0.09 mm
  (comment at `:1955-1957`).
* Predicted palms: the model sets the local rotations of joints {7, 8, 10, 11, 20, 21, 22, 23} to identity
  (`configs/__init__.py:20`; `model/rnn/human_pose.py:227-239`), so
  $\hat{\mathbf h}_s=\hat{\mathbf p}_{\text{wrist},s}+\hat R_{\text{forearm},s}\,\mathbf o_s$ with the rest-pose
  wrist→middle1 offset $\mathbf o_s$: the palm is rigid with the forearm IMU segment (wrist flexion not modelled),
  whereas the GT palm includes the GT wrist rotation.
* World frame: OMOMO (z-up) is rotated to y-up by $R_x=\begin{psmallmatrix}1&0&0\\0&0&1\\0&-1&0\end{psmallmatrix}$
  applied to the root orientation, the root translation about the rest pelvis $J_0$
  ($\mathbf t'=(\mathbf t+J_0)R_x^\top-J_0$), and the object pose (`process/preprocess.py:1908-1924, 1998-2002`).
  Each sequence is then shifted vertically so that the minimum height of foot joints {7, 8, 10, 11} is 0
  (`scripts/rebuild_objmove_corpus.py:143-169`, `canonical_floor_alignment: min_foot_joint_y_zero`; verified
  min = 0.0 on two files). The HP floor clamp uses $y=0.03$ m for the ankles (`model/rnn/human_pose.py:165-180`).
* Object position: OMOMO `obj_com_pos` (mesh-centred), not the object-frame origin (`process/preprocess.py:1986-1995`).
* Frame rate 30 Hz (`configs/__init__.py:15`): OMOMO native; HODome 60→30 by integer stride
  (`process/preprocess_HODOME.py:100-113`); IMHD `[::2]` (`process/preprocess_IMHD.py:610-613`); BEHAVE and PAHOI
  not re-checked.
* Splits (OMOMO): `process/IMUHOI++cano/processed_split_data_OMOMO_full/{train,test}`, 4705 / 1173 files; the test
  split doubles as the validation split (§1.8).

---------------------------------------------------------------------------------------------------------------

## 6. Discrepancies with `docs/method_ot_vc_vs_imuhoi_20261008.md` §3.4 (and related lines)

1. **IMU noise** (impl. details, line 274: "acceleration σ = 0.2 m/s²; orientation σ = 0.005 per 6-D component"):
   wrong. Training and testing use the per-sequence Noitom-style feature-space model of §3.2–3.3 (bias, bias random
   walk, scale, misalignment, white noise; one fixed realization per sequence, identical for validation and test);
   the Gaussian keys are inactive. The Appendix-D item 7 statement (σ = 0.005, "five times the Noitom-style model")
   is wrong for the same reason.
2. **Scheduled-sampling horizon** (line 272: "over the first 100 epochs"; Appendix A: `input_mix_end_epoch: 99`):
   the ramp ends at epoch 30 (`input_mix_end_epoch: 30`; scaled by $s$ on other datasets).
3. **Schedule restart in the joint stage**: not mentioned. Upstream inputs restart from GT at joint epoch 0 and are
   fully predicted only from joint epoch 30, when the joint LR has already decayed to $1.6\times10^{-6}$.
4. **VC training inputs** ("VC is trained on the frozen HP outputs"): in the VC contact stage the HP outputs are mixed
   with GT on the same 30-epoch ramp (relative to epoch 120); and the OMOMO/BEHAVE VC was trained on unsmoothed HP
   outputs, while OT and joint training (and inference) use smoothed ones.
5. **HP smoothing scope**: the draft presents it as inference-only. It is also active in OT and joint training, and
   it smooths the HP recurrent initializers taken from history; support shrinks at window edges.
6. **Joint stage**: the "one tenth of the learning rate" is correct (2e-4) but it decays ×0.2 every 10 epochs; all VC
   parameters including the velocity regressors are unfrozen; the joint stage starts from the OT-stage best.pt and
   stops by test-split early stopping (patience 30) at epoch 59.
7. **Checkpoints / selection**: not described in the draft. HP and VC are best-on-test checkpoints (epochs 295, 135),
   OT starts from its best (120); only the joint stage is "final". All selection and early stopping use the reported
   test split (Appendix-D item 1 still applies).
8. **Batch / clipping / epochs** ("All modules … gradient clipping at 1.0 … batches of 800 windows, sampling four
   windows per sequence"): HP used batch 200 with one window per sequence and no gradient clipping and no early
   stopping; VC has group-wise LambdaLR schedules and no early stopping; OT stopped at 160 with a single LR decay;
   "four windows per sequence" is sampling with replacement (expectation 4).
9. **OT architecture in the implementation paragraph** ("the grasp predictor is a two-layer LSTM with 192 units"):
   the final OT (`object_trans_three_heads: true`, `object_trans_v2_fusion: learned`) has two independent 2-layer
   192-unit FK LSTMs and a 1-layer 64-unit gate LSTM (`model/rnn/ot_ablation.py:77-116`;
   `object_trans_gate_hidden_dim: 64`, `object_trans_gate_num_layers: 1`). The draft describes `v2_armrot_biclose`.
10. **Online initializers**: "the recurrent states of HP and VC are re-initialized from the published stream" is true,
    with specifics the draft omits: HP pose/velocity initializers from frame $t_0-1$ (smoothed), root from $t_0$; VC
    wrist-velocity initializer is VC's own previous output (only the object velocity uses Eq. (V)); VC/OT contact
    initializer = published probabilities at $t_0$; the HP root of the published frame is dead-reckoned from the
    published root, not from the window.
11. **$\mathcal S_0$**: in code it is the GT frame-0 state listed in §4.2 (pose, sensor/wrist/object velocities, root
    and object position, contact labels with hands = 0); object orientation is never part of it.
12. **Publication**: the draft says only that frame $t$ is published. The published body is the refine head's output
    (inputs detached, not fed back — consistent with §3.3.5), and the reported object trajectory is the evaluator's
    causal re-fusion with refined palms (12.58 vs 13.02 cm internal, OMOMO final), while object jitter is measured on the
    internal trajectory.
13. **"All models run causally"**: outputs depend on inputs up to $t+L$ only, but several sub-networks and features are
    non-causal inside the lookahead (§4.9).
14. **Evaluation batching**: the paper numbers use `online_chunk 16` (equivalent up to batch numerics), not one window
    per frame.
15. Correct as written: $L=10$, $W=60$, warm-up of $W$ frames from one pass over $W+L$, window $[t-W+1,t+L]$, OT
    teacher-forced on $[t_0,t-1]$ including the FK filter state, only frame $t$ published, Eq. (V), SG $h=7$/order 2
    zero-lag inside the lookahead, HP→VC→OT→joint VC+OT order with HP frozen, single shared draw per window, OT
    windows of 60 frames from the GT state, initializer perturbation active in the joint stage, AdamW
    2e-3/1e-4, bf16, γ = 0.2.

---------------------------------------------------------------------------------------------------------------

## 7. Unresolved uncertainties and open issues

1. The HP checkpoint (2026-09-07) was trained with code between commits `634e130` and `38c0a50`; e.g. the HP floor
   clamp is 0.07 m at `634e130` and 0.03 m at `38c0a50`/now (`model/rnn/human_pose.py:179`). Which value the HP
   training used is not recoverable from git; inference uses 0.03 m.
2. Model selection and early stopping on the test split at every stage (§1.8); the "final" checkpoint is defined by
   test-split early stopping.
3. Whether the joint-stage restart of scheduled sampling is intended: most of the effective joint fine-tuning sees
   GT-heavy upstream inputs (§2).
4. VC smoothing exposure differs across datasets: OMOMO/BEHAVE VC trained on unsmoothed HP, IMHD/PAHOI/HODome VC on
   smoothed HP; all OT/joint stages and inference use smoothing.
5. The noise model acts in feature space (root-relative human features, world-frame object features), not on raw
   sensor signals; its per-sequence realization is fixed, so training sees one noise draw per sequence.
6. Object-free sequences would receive Gaussian training noise and no test noise (§3.3); not exhaustively checked that
   no such sequence exists in the five corpora.
7. One-frame initializer offset between training (state at window frame 0) and online (pose/velocity state at
   $t_0-1$), and the 60-vs-70-frame window mismatch (§4.4, §4.9).
8. The reported object trajectory (re-fusion in `eval_IMUHOI.py`) is computed outside the model's online loop; it is
   causal and could run online, but the deployed model's own published state is the internal one.
9. `online_chunk 16` vs 1 equivalence relies on the stub test and earlier measurements, not on a re-run of this model.
10. The IMU-HOI comparison numbers quoted in §3.4 (root error 6.6 → 10.9 cm on OMOMO, 16.7 → 28–30 cm on BEHAVE) were
    not re-verified here.
