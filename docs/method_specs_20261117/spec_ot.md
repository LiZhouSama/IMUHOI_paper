# Object-translation module (OT) of IMUHOI++ — exact specification of the final variant `v2c_lg_static_biclose`

All paths are relative to the repository root `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI`. `file:a-b` gives line numbers in the
current working tree (2026-11-17). Config keys refer to the saved run config
`outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml`
(identical to the run-folder `config.yaml` apart from bookkeeping keys; `joint_train_config.yaml` only changes the schedule, see §8.6).

---

## 0. Provenance, scope, and how this was verified

* **Run.** `RUN = .../v2c_lg_static_biclose/object_trans_v2_11110906_omomo_ot_v2c_lg_static_biclose_combo_omomo_v2c_lg_static_biclose_s42`.
  Command (orchestrator.log, 2026-11-11 09:06): `train/rnn/train_object_trans.py ... --joint_train --velocity_contact_arch v5 --object_trans_arch v2 --hp_ckpt <HP best> --vc_ckpt <VC-v5ar best> --seed 42 --simulate_imu_noise`.
* **Module class.** `object_trans_arch: v2` → `V2ObjectTransModule` (`model/rnn/object_trans_v2.py:13`), which subclasses the "current" `ObjectTransModule` (`model/rnn/object_trans.py:34`) and reuses its per-frame scan `_predict_step` (`object_trans.py:1362-1674`), overriding `_decode_prediction_output`, `_closure_weights5`, `_predictor_hidden`, `_init_scan_state` and wrapping `_predict_step` (`object_trans_v2.py:82-202`).
* **Ablation flag code** stored in the checkpoint: `_ot_ablation_code = 210` = learned fusion (2) + three heads (16) + custom gate size (64) + biclose FK context (128) (`model/rnn/ot_ablation.py:50-53`). `object_trans_arch_version = 2` (`object_trans_v2.py:21`).
* **Checkpoints.** OT stage `best.pt` = epoch 120 (selection score 2.4491; early stop at 160). Joint stage `best_object_trans.pt`/`best_velocity_contact.pt` = joint epoch 29 (2.3408); `final_object_trans.pt`/`final_velocity_contact.pt` = joint epoch 59 (early-stopping end point). The paper tables use the **final** joint checkpoints (`experiments/09_ot_combination_search/README.md` §7 "口径：final 检查点"; `docs/latex.tex:651,1080` comments). The final pipeline therefore also uses the **jointly fine-tuned VC** (`final_velocity_contact.pt`) and the original HP (`omomo_cano_20260907/hp/.../best.pt`).
* **Parameter count** (instantiated on CPU from `joint_train_config.yaml`, strict load of `final_object_trans.pt` succeeds): L-FK head 985,924; R-FK head 985,924; gate head 53,508 (sum `object_trans_head` 2,025,356); `bimanual_closure` 80,204; `feedback_embed` 6,512; `refine_head` 282,943; **total 2,395,015** (matches "ObjectTrans参数量: 2395015" in `object_trans_joint_train.log`).
* **Numerical sanity check** (CPU, random inputs, final weights; script `scratchpad/method/check_ot_forward.py`): (i) published `pred_obj_trans` = Σ effective weights × [filtered L, filtered R, inertial, static] candidates; (ii) effective weights = $[\omega_L+\eta/2,\ \omega_R+\eta/2,\ \omega_I,\ \omega_S]$; (iii) 4-way weights = $\mathrm{softmax}((g+5\log\pi)/5)=\pi e^{g/5}/\Sigma$; (iv) $\omega=[(1-\eta)w,\ \eta]$ on non-static frames; (v) $\eta=0$ whenever $\min(p_L,p_R)<0.2$; (vi) filter hysteresis enters at $\ge0.7$, leaves at $<0.3$; (vii) static frames give $w=[0,0,0,1]$. All hold.
* **Code-version caveat.** No code snapshot was saved with the run. Files on the OT forward path (`object_trans.py`, `object_trans_v2.py`, `ot_ablation.py`, `bimanual_closure.py`, `known_prefix_scan.py`, `utils/object_fusion.py`, `eval_IMUHOI.py`) were last modified before the run start (≤ 2026-11-10 22:36). `train/rnn/loss/object_trans_loss.py`, `train/rnn/train_object_trans.py` (2026-11-11 22:23) and `model/rnn/imuhoi_model.py` (2026-11-16) were edited afterwards; their uncommitted diffs are additive and inactive under this config (`selection_exclude` empty, `ot_train_oracle_contact` unset, `state_injection=None`).

### Notation

$t$ frame, $\Delta t=1/30$ s (`configs/__init__.py:15`); $s\in\{L,R\}$ hand; $t_0$ first frame of the current window. $R_O(t)$ object-IMU orientation (world), $\mathbf a_O(t)$ object-IMU free acceleration (world). $R_P(t)$ pelvis (root) IMU orientation (world). $R^{\mathrm{rel}}_{F,s}$, $\mathbf a^{\mathrm{rel}}_{F,s}$ forearm IMU orientation/acceleration as stored (root-relative, root frame). $\hat{\mathbf h}_s$ palm position from HP, $\hat{\mathbf r}$ HP root translation, $\hat\theta$ HP reduced pose (10 joints × 6D). VC outputs: $\hat{\mathbf v}_O$ object velocity (world, m/s), $p_L,p_R$ hand-contact probabilities, $p_m$ object-motion probability. $\hat{\mathbf p}_O(t)$ OT state ("published" fused object position), $\mathbf p_O$ ground truth. $\mathrm{6D}(\cdot)$ = pytorch3d `matrix_to_rotation_6d`. $\mathrm{sg}(\cdot)$ = stop-gradient.

---

## 1. Inputs of OT at frame $t$

Call site, offline/training: `IMUHOIModel.forward` → `object_trans_module(hoi_hand_positions, vc_out["pred_hand_contact_prob"], obj_trans_init, obj_imu, human_imu, obj_vel_input=vc_out["pred_obj_vel"], contact_init, has_object_mask, human_pose_input=hp_out["p_pred"], root_trans_input=hp_out["root_trans_pred"], lb_prior_quantiles, enable_refine)` (`model/rnn/imuhoi_model.py:641-655`); training: `train_object_trans.py:811-845`; online: `imuhoi_model.py:1254-1271`.

| Quantity | Source / frame / units | Code |
|---|---|---|
| Palm positions $\hat{\mathbf h}_L,\hat{\mathbf h}_R$ | HP `pred_palm_glb_pos` = SMPL-24 joints 22/23 of the HP forward kinematics (canonical neutral skeleton, zero betas; palm = middle-finger MCP, `utils/human_pose.py:16-28,163-174`) + HP root translation; world frame, m. OT (not the IMU-HOI OT) uses palms, not wrists. With `human_pose_smoothing_half_width: 7`, HP's pose and FK sensor orientations are centred Savitzky–Golay smoothed (order 2) inside every window, in training and inference (`model/rnn/human_pose.py:497-541,636-641`). | `imuhoi_model.py:353-377` |
| Object IMU $[\mathbf a_O,\ \mathrm{6D}(R_O)]$ (9) | world-frame free acceleration (synthesised, smoothed 2nd difference) and world orientation; dataset-level IMU noise (`simulate_imu_noise: true`). | `dataset/dataset_IMUHOI.py:72-80`; `object_trans.py:763,782-783` |
| Forearm IMUs (9 each) | `human_imu[:, :, 4]`, `[:, :, 5]` ("LeftForeArm", "RightForeArm"). Acceleration $R_P^\top(\mathbf a_F-\mathbf a_P)$ (root frame, relative to the pelvis acceleration); orientation $R_P^\top R_F$ (root-relative 6D). Slot 0 holds the world pelvis orientation. | `dataset_IMUHOI.py:36-52`; `object_trans.py:785-788` |
| VC object velocity $\hat{\mathbf v}_O$ | `pred_obj_vel`, world frame, m/s (VC-v5 `obj_vel_net`). | `velocity_contact_v5.py:390`; `object_trans.py:775-780` |
| Contact $(p_L,p_R,p_m)$ | `pred_hand_contact_prob[..., :3]`; VC-v5 outputs $p_s=p_m\,p_{s\mid m}$ (marginal) and $p_m=P(\text{object moving})$. | `velocity_contact_v5.py:440,452,464`; `object_trans.py:765-773` |
| HP root $\hat{\mathbf r}$, reduced pose $\hat\theta$ | used only by the bimanual-closure features ($\hat{\mathbf r}$) and the refine head ($\hat{\mathbf r},\hat\theta$); the OT predictor never reads body pose beyond palms and forearm IMUs. | `object_trans.py:842-848,591-648` |
| Window initial object position $\mathbf p_{\mathrm{init}}$ | training: GT object at window frame 0 (`utils/utils.py:510`), no noise (`object_trans_init_noise_std: 0.0`, `train_object_trans.py:648-673`); online: published $\hat{\mathbf p}_O(t_0)$ (`imuhoi_model.py:1230-1235`). | |
| Initial contact $\mathbf c_{\mathrm{init}}$ | training: GT binary labels $[c_L,c_R,c_{\mathrm{obj}}]$ at window frame 0 for every sample, independent of the input-mixing draw (`utils/utils.py:533-538`, `train_object_trans.py:815`); online: published VC probabilities at $t_0$ (`online.py:472-477`). | |
| Segment-length statistics $\Lambda$ | §3.4. | |

**Per-frame predictor input** $\mathbf x_t\in\mathbb R^{86}$ (`object_trans.py:98-100,466-494,822-833`):

$$
\mathbf x_t=\big[\mathbf a_O,\ \mathrm{6D}(R_O),\ \mathrm{aa}\big(R_O(t)^\top R_O(t-1)\big),\ \hat{\mathbf v}_O,\ p_L,p_R,p_m,\ \hat{\mathbf h}_L,\ \mathrm{IMU}_{F,L},\ \hat{\mathbf h}_R,\ \mathrm{IMU}_{F,R},\ \boldsymbol\beta_L,\ \boldsymbol\beta_R,\ \Lambda\big]
$$

with sizes 3+6+3+3+3+3+9+3+9+19+19+6. The rotation increment is the axis angle of $R_O(t)^\top R_O(t-1)$, zero at $t_0$ (`object_trans.py:534-556,784`). No feature normalisation or heading canonicalisation is applied to $\mathbf x_t$; positions are absolute world coordinates in metres. The only normalisation layers are the LayerNorms inside the feedback MLP and the bimanual-closure networks.

---

## 2. Candidates

### 2.1 Kinematic (FK) candidates, one per hand

Each FK head outputs $\mathbf o_s(t)\in\mathbb R^4$ (`object_trans.py:1470-1478`):

$$
\hat{\mathbf u}_s=\frac{\mathbf o_{s,0:3}}{\max(\lVert\mathbf o_{s,0:3}\rVert,10^{-8})},\qquad
\hat\ell_s=\mathrm{softplus}(o_{s,3})+10^{-4},\qquad
\hat{\mathbf p}^{\mathrm{FK},s}(t)=\hat{\mathbf h}_s(t)+R_O(t)\,\hat{\mathbf u}_s(t)\,\hat\ell_s(t).
$$

$\hat{\mathbf u}_s$ is the palm→object-centre unit direction in the **object frame**, $\hat\ell_s$ the reach length (m). `LENGTH_EPS = 1e-4` (`object_trans.py:46,318-320`). The bias of $o_{s,3}$ is initialised to $\mathrm{softplus}^{-1}(0.4-10^{-4})=-0.710$ (`object_trans_length_init: 0.4`; `ot_ablation.py:101-103`, `object_trans_v2.py:62-64`).

### 2.2 Inertial-integration candidate (`object_trans.py:359-364,1480-1481`)

$$\hat{\mathbf p}^{\mathrm I}(t)=\hat{\mathbf p}_O(t-1)+\hat{\mathbf v}_O(t)\,\Delta t .$$

(`object_trans_nocontact_lock_vertical` is off.) At $t_0$, $\hat{\mathbf p}_O(t_0-1):=\mathbf p_{\mathrm{init}}$ (`object_trans.py:1290`).

### 2.3 Static candidate (`object_trans.py:1482`)

$$\hat{\mathbf p}^{\mathrm S}(t)=\hat{\mathbf p}_O(t-1).$$

### 2.4 Bimanual-closure candidate (`model/rnn/bimanual_closure.py`; `object_trans_bimanual_closure: true`)

Built once per window from inputs only (`object_trans.py:842-848`), never from the published object:

* **Features** $\mathbf f_t\in\mathbb R^{43}$ (`bimanual_closure.py:64-89`), all with $R_O(t)$ the object-IMU orientation:
  $\mathbf d_t=R_O^\top(\hat{\mathbf h}_R-\hat{\mathbf h}_L)$ (3), $\lVert\mathbf d_t\rVert$ (1), $\mathbf d_t-\mathbf d_{t-1}$ (3; 0 at $t_0$), $R_O^\top(\hat{\mathbf h}_s-\hat{\mathbf r})$ for both hands (6), $\mathrm{6D}(R_O)$ (6), $\mathrm{6D}(B_L),\mathrm{6D}(B_R)$ (12) with $B_s=R_O^\top R_P R^{\mathrm{rel}}_{F,s}$, $R_O^\top\mathbf a_O$ (3), $R_O^\top R_P\,\mathbf a^{\mathrm{rel}}_{F,s}$ for both forearms (6), $(p_L,p_R,p_m)$ (3).
* **Encoder** (`bimanual_closure.py:41-43,91-105`): $\mathbf e_t=\mathrm{GELU}(W_e\,\mathrm{LN}(\mathbf f_t)+\mathbf b_e)\in\mathbb R^{96}$; $\mathbf s^{\mathrm{clo}}_t=\mathrm{GRU}_{96}(\mathbf e_{t_0:t})$, zero initial state at every window start (unidirectional, so causal); $\hat{\mathbf c}_t=W_c\mathbf s^{\mathrm{clo}}_t+\mathbf b_c\in\mathbb R^3$ = object centre relative to the palm midpoint, **object frame**.
* **Candidate**: $\hat{\mathbf m}_t=\tfrac12(\hat{\mathbf h}_L+\hat{\mathbf h}_R)$, $\ \hat{\mathbf p}^{\mathrm B}(t)=\hat{\mathbf m}_t+R_O(t)\,\hat{\mathbf c}_t$ (`bimanual_closure.py:103-104`). Hidden size from `bimanual_closure_hidden_dim` (default 96, not in config).
* **Consistency signals** $\boldsymbol\xi_t\in\mathbb R^9$ (`bimanual_closure.py:107-116`; arguments detached at `object_trans.py:1529-1531`):
  $\mathbf r_t=R_O^\top\big(\mathrm{sg}\,\hat{\mathbf p}^{\mathrm{FK},L}-\mathrm{sg}\,\hat{\mathbf p}^{\mathrm{FK},R}\big)$, $\lVert\mathbf r_t\rVert$, $\boldsymbol\delta_t=R_O^\top\big(\mathrm{sg}\,\hat{\mathbf p}_O(t-1)-\hat{\mathbf m}_t\big)-\mathrm{sg}\,\hat{\mathbf c}_t$, $\lVert\boldsymbol\delta_t\rVert$, $\min(p_L,p_R)$. The FK candidates here are the raw (pre-folding, pre-filter) ones.
* **Pair gate** (`bimanual_closure.py:46-53,118-123`; `object_trans.py:1532-1534`; `object_trans_v2.py:82-92`):
  $$\eta_t=\begin{cases}\sigma\big(h_\psi[\bar{\mathbf s}^{\mathrm{FK}}_t,\ \mathbf s^{\mathrm{clo}}_t,\ \boldsymbol\xi_t]\big) & \min(p_L,p_R)\ge 0.2\\ 0 & \text{otherwise (logit }-10^4)\end{cases},\qquad \bar{\mathbf s}^{\mathrm{FK}}_t=\tfrac12\big(\mathbf s^{L}_t+\mathbf s^{R}_t\big),$$
  where $\mathbf s^{s}_t$ is the **top-layer LSTM hidden state of the FK head of hand $s$** after frame $t$ (not detached). This is what `object_trans_biclose_fk_context: true` changes: without it the three-head model would feed the 64-d gate-head state, which does not match the 192-d input of $h_\psi$ (`ot_ablation.py:30-38`). $h_\psi$: LN(297) → Linear(297, 64) → GELU → Linear(64, 1), last layer weight 0 and bias $-2$ at init (`bimanual_closure_gate_bias` default), threshold `bimanual_closure_min_contact` = 0.2 (default).

---

## 3. Expert heads, closed-loop state, initialisation

### 3.1 Three independent recurrent heads (`object_trans_three_heads: true`; `ot_ablation.py:77-135`; `object_trans_v2.py:73-80`)

| Head | Network | Output |
|---|---|---|
| L-FK expert | `RNNWithInit(86→4)`: Linear(86,192)–ReLU–Dropout(0.2) → 2-layer LSTM(192), inter-layer dropout 0.2 → Linear(192,4) | $\mathbf o_L$ |
| R-FK expert | same, separate weights and state | $\mathbf o_R$ |
| Gate | `RNNWithInit(86→4)`: Linear(86,64)–ReLU–Dropout(0.2) → 1-layer LSTM(64) → Linear(64,4) (`object_trans_gate_hidden_dim: 64`, `object_trans_gate_num_layers: 1`) | gate logits $\mathbf g_t\in\mathbb R^4$ |

(`model/rnn/base.py:11-47,69-92`; sizes from `object_trans_hidden_dim: 192`, `object_trans_num_layers: 2`, `object_trans_dropout: 0.2`.) **All three heads read the same full input** $\tilde{\mathbf x}_t=\mathbf x_t+g_\phi(\mathbf z_t)$ (both hands' palms and forearm features included) and are stepped one frame at a time (`ThreePredictionHeads.step`, `ot_ablation.py:126-132`; `object_trans.py:1418-1419`). They share no parameters and no recurrent state; cross-hand coupling arises only through the shared inputs, the fused feedback, and the pair gate. The head output is $[\mathbf o_L,\mathbf o_R,\mathbf g_t]$ (12) (`object_trans_v2.py:187-190`). The base class's shared 12-output predictor (`object_trans.py:104-115`) is constructed and then discarded.

### 3.2 Closed-loop state feedback (`object_trans_state_feedback: true`, `object_trans_feedback_source` default `published`)

$$
\mathbf z_t=\Big[R_O(t)^\top\big(\hat{\mathbf p}_O(t-1)-\hat{\mathbf h}_L(t)\big),\ R_O(t)^\top\big(\hat{\mathbf p}_O(t-1)-\hat{\mathbf h}_R(t)\big),\ R_O(t)^\top\big(\hat{\mathbf p}_O(t-1)-\hat{\mathbf p}_O(t-2)\big),\ \tilde{\mathbf w}(t-1)\Big]\in\mathbb R^{13}
$$

(`object_trans.py:1322-1344`). All vectors are expressed in the **current** object frame $R_O(t)$; $\tilde{\mathbf w}(t-1)$ are the previous frame's *effective* four-way weights (after the static gate, with the pair weight folded in, §4.4) (`object_trans.py:1584-1601`). $g_\phi$: LN(13) → Linear(13, 64) → GELU → Linear(64, 86), output layer zero-initialised (exact no-op at init) (`object_trans.py:181-192`, `object_trans_feedback_hidden_dim: 64`). The same $g_\phi(\mathbf z_t)$ is added to the input of all three heads (`object_trans.py:1401-1416`).

* **Window start:** $\hat{\mathbf p}_O(t_0-1):=\mathbf p_{\mathrm{init}}$, displacement $:=\mathbf 0$, $\tilde{\mathbf w}(t_0-1):=\mathbf e_S=[0,0,0,1]$ (`object_trans.py:1285-1299`). In training $\mathbf p_{\mathrm{init}}$ is the GT position at $t_0$ itself, online the published $\hat{\mathbf p}_O(t_0)$ itself (§10), so the first window frame always "sees" the object at its own frame.
* **Training:** the state is the model's own fused output of the previous frame, **not detached**; gradients flow through the closed loop (feedback, inertial/static candidates, filter) over the whole 60-frame window. No teacher forcing of the state during training (`feedback_control=None`: `object_trans_rest_perturb_std` unset → `train_object_trans.py:604-622`; `ot_history_training_window` unset → `train_object_trans.py:824-845`).
* **Online:** on the 59 teacher-forced prefix frames of each window, $\hat{\mathbf p}_O$ and $\tilde{\mathbf w}$ are the published values (`model/rnn/known_prefix_scan.py:63-132`; `object_trans.py:1574-1588`).

### 3.3 Forearm–object relative rotation (`object_trans_forearm_obj_rotation: true`)

$B_s(t)=R_O(t)^\top R_P(t)\,R^{\mathrm{rel}}_{F,s}(t)$ (forearm brought back to the world frame with the pelvis IMU; `object_trans.py:421-436`). Per hand (`object_trans.py:438-464`):

$$\boldsymbol\beta_s(t)=\Big[\mathrm{6D}(B_s(t)),\ \mathrm{6D}\big(B_s(t-1)^\top B_s(t)\big),\ \mathrm{6D}\big(B_s(t_0)^\top B_s(t)\big),\ \angle\big(B_s(t_0)^\top B_s(t)\big)\Big]\in\mathbb R^{19},$$

angle via $\mathrm{atan2}(\lVert\text{axial}\rVert,\ (\mathrm{tr}-1)/2)$; the increment is the identity at $t_0$. It enters (i) $\mathbf x_t$ for all three heads (38 dims), (ii) the initial-state vector as $\mathrm{6D}(B_L(t_0)),\mathrm{6D}(B_R(t_0))$ (12), and (iii) independently, the closure features (§2.4). Raw (noisy, unsmoothed) IMU orientations are used.

### 3.4 Segment-length statistics $\Lambda$ (`object_trans_lb_stats: true`, `enable_ot_lb_prior: false`)

$\Lambda\in\mathbb R^{2\times3}$: per hand the 10/50/90 % quantiles of the palm–object distance on contact frames. Processed by `_prepare_lb_prior_quantiles` (`object_trans.py:1041-1069`): non-finite hands fall back to the window-initial length $\hat\ell_s(t_0)$ for all three quantiles, values clamped $\ge0$, made monotone by `cummax`. Broadcast to every frame of $\mathbf x_t$ (`object_trans.py:816-818`) and also part of the init vector.

* **Online/test** (`imuhoi_model.py:235-274,1226-1229`; `object_trans.py:1071-1147`): over the whole published history before the target frame (uniform stride if > 2048 frames, `tail_frames=0`): $\lVert\hat{\mathbf p}_O(\tau)-\hat{\mathbf h}^{\mathrm{stage1}}_s(\tau)\rVert$ on frames with $p_s(\tau)>0.25$ (`lb_stats_contact_threshold: 0.25`); hands with < 10 such frames (`lb_stats_min_frames: 10`) → NaN → fallback. The warmup block and any offline pass use $\Lambda=$ fallback (no history).
* **Training** (`train_object_trans.py:790-801`; `train/rnn/scheduled_inputs.py:201-271`): simulated from GT: draw $k\sim\mathcal U\{0,\dots,60\}$ per window, quantiles of GT lengths on GT contact frames in the first $k$ frames **of the training window** (≥ 10 frames), + $\mathcal N(0,0.02^2)$ noise, each hand dropped with prob. 0.3 (→ fallback). Taken from GT regardless of the input-mixing draw. Because $\Lambda$ is broadcast to all frames, frames $t<k$ see statistics that include their own window-future GT lengths. Validation (checkpoint selection) passes `None` → fallback.

No other grasp-state features are active: `object_trans_grasp_latent`, `object_trans_state_trust`, `object_trans_bigrasp` are false (`model/rnn/grasp_state.py` unused), feedback source is `published` (not `anchor`).

### 3.5 Hidden-state initialisation

Init vector $\mathbf q_{t_0}\in\mathbb R^{29}$ (`object_trans.py:1006-1017`):
$[\hat{\mathbf u}_L(t_0),\ \hat\ell_L(t_0),\ \hat{\mathbf u}_R(t_0),\ \hat\ell_R(t_0),\ \mathbf c_{\mathrm{init}},\ \Lambda,\ \mathrm{6D}(B_L(t_0)),\ \mathrm{6D}(B_R(t_0))]$, with the observed window-initial geometry, computed for both hands regardless of contact (`object_trans.py:563-569,795-796`):
$$\hat\ell_s(t_0)=\lVert\mathbf p_{\mathrm{init}}-\hat{\mathbf h}_s(t_0)\rVert,\qquad \hat{\mathbf u}_s(t_0)=R_O(t_0)^\top\frac{\mathbf p_{\mathrm{init}}-\hat{\mathbf h}_s(t_0)}{\max(\hat\ell_s(t_0),10^{-8})}.$$
Each head has its own init MLP $\mathbf q\mapsto(\mathbf h_0,\mathbf c_0)$: Linear(29,H)–ReLU–Linear(H,H·n)–ReLU–Linear(H·n, 2·n·H) with $(H,n)=(192,2)$ for the FK heads and $(64,1)$ for the gate (`base.py:69-92`, `ot_ablation.py:115-116`). The closure GRU and the refine LSTM start from zero. Online, all of these are re-initialised at every window start $t_0=t-59$, so the recurrent memory spans one 60-frame window; information older than that is carried only by the published object state, the published weights, the published filter state and $\Lambda$.

---

## 4. Learned gate and fusion weights

### 4.1 Closed-form contact prior (`utils/object_fusion.py:7-29`)

With all probabilities clipped to $[0,1]$ and $\bar p_s=\mathrm{clip}\big(p_s/\max(p_m,10^{-6}),0,1\big)$:
$$\boldsymbol\pi_t=\frac{\big[p_L,\ p_R,\ p_m(1-\bar p_L)(1-\bar p_R),\ 1-p_m\big]}{\max(\Sigma,10^{-6})}\quad(\text{order }[\mathrm{FK}_L,\mathrm{FK}_R,\mathrm I,\mathrm S]).$$

### 4.2 Prior-guided learned four-way gate (`object_trans_v2_fusion: learned`; `object_trans_v2.py:184-202`)

$$\mathbf w_t=\mathrm{softmax}\!\Big(\frac{\mathbf g_t+\beta\log\max(\boldsymbol\pi_t,10^{-6})}{\tau}\Big),\qquad \beta=\tau=5\ (\texttt{gating\_prior\_beta},\ \texttt{gating\_temperature}),$$
i.e. $w_{t,k}\propto\max(\pi_{t,k},10^{-6})\,e^{g_{t,k}/5}$: the gate multiplicatively re-weights the closed-form prior, the prior acts as a near-hard support (a candidate with $\pi\approx0$ needs $\Delta g\approx5\cdot13.8$ to be revived), and with $\mathbf g\approx0$ at initialisation $\mathbf w\approx\boldsymbol\pi$. The gate head has no special bias init. It receives **no direct supervision** (`gate_weak: 0.0`, §8.1); it is trained only through the losses on the fused output. `gating_smoothing_*`, `object_trans_v3_*` keys are not read by this path.

### 4.3 Static override (§6), then pair weight and five-way fusion

1. $\mathbf w_t\leftarrow\mathbf e_S$ if the IMU static flag $S_t$ is set (`object_trans.py:366-374,1426`).
2. $\boldsymbol\omega_t=\big[(1-\eta_t)\,\mathbf w_t,\ \eta_t\big]$ (order $[L,R,I,S,B]$) — the v2 override `_closure_weights5` (`object_trans_v2.py:94-97`); the pair gate is a separate sigmoid, **not** part of the softmax (the base-class 5-way softmax at `object_trans.py:1349-1352` is unused; the comment "v2 has no trainable four-way gate" there is stale but the arithmetic is as stated).
3. $\boldsymbol\omega_t\leftarrow[0,0,0,1,0]$ if $S_t$ (`object_trans.py:1536-1541`), so the pair weight is also zero on static frames.

### 4.4 Folding into four effective branches (`bimanual_closure.py:125-143`; `object_trans.py:1549-1558`; `object_trans_v2.py:99-100`)

$$\tilde w_s=\omega_s+\tfrac12\omega_B,\quad \tilde w_I=\omega_I,\quad \tilde w_S=\omega_S;\qquad
\tilde{\mathbf p}^{\mathrm{FK},s}=\begin{cases}\dfrac{\omega_s\,\hat{\mathbf p}^{\mathrm{FK},s}+\tfrac12\omega_B\,\hat{\mathbf p}^{\mathrm B}}{\omega_s+\tfrac12\omega_B}, & \omega_s+\tfrac12\omega_B>10^{-8}\\[4pt] \hat{\mathbf p}^{\mathrm{FK},s}, & \text{otherwise.}\end{cases}$$
Before filtering, $\sum_s\tilde w_s\tilde{\mathbf p}^{\mathrm{FK},s}+\tilde w_I\hat{\mathbf p}^{\mathrm I}+\tilde w_S\hat{\mathbf p}^{\mathrm S}$ equals the five-way fusion exactly. $\tilde{\mathbf w}$ is what is fed back, published (`gating_weights`), given to the refine head, and replayed by the evaluator; `gating_weights_5` and `bimanual_weight` are diagnostics.

---

## 5. FK α–β tracking filter (`object_trans_v2.py:30-40,102-182`; `v2_fk_filter_alpha: 0.35`, `v2_fk_filter_beta: 0.05`)

Applied per hand to the **effective** candidate $\tilde{\mathbf p}^{\mathrm{FK},s}$, after the weights of frame $t$ are fixed and before the final fusion; it runs on every frame (also static-gated ones, where its output gets zero weight), in training and inference, and is differentiable.

* Segmentation by hysteresis on VC's $p_s$: $a_s(t)=\big[a_s(t-1)\wedge p_s(t)\ge0.3\big]\vee\big[\neg a_s(t-1)\wedge p_s(t)\ge0.7\big]$; tracking only when $k_s(t)=a_s(t)\wedge a_s(t-1)$ (thresholds hard-coded, `object_trans_v2.py:154-157`).
* With state $(\mathbf x_s,\dot{\mathbf x}_s)$:
$$\bar{\mathbf x}_s=\mathbf x_s(t-1)+\Delta t\,\dot{\mathbf x}_s(t-1),\quad \mathbf e_s=\tilde{\mathbf p}^{\mathrm{FK},s}(t)-\bar{\mathbf x}_s,\quad
\begin{cases}\mathbf x_s(t)=\bar{\mathbf x}_s+\alpha\,\mathbf e_s,\ \ \dot{\mathbf x}_s(t)=\dot{\mathbf x}_s(t-1)+\dfrac{\beta_f}{\Delta t}\mathbf e_s & k_s(t)\\[4pt] \mathbf x_s(t)=\tilde{\mathbf p}^{\mathrm{FK},s}(t),\ \ \dot{\mathbf x}_s(t)=\mathbf 0 & \text{otherwise}\end{cases}$$
  with $\alpha=0.35$, $\beta_f=0.05$ (note: a different $\beta$ from the gate's $\beta=5$). Reset to the raw candidate with zero velocity at the onset frame and outside segments.
* Initial state in a window without published state: $\mathbf x_s=\mathbf p_{\mathrm{init}}$, $\dot{\mathbf x}_s=\mathbf 0$, $a_s=0$ (`object_trans_v2.py:104-108`). Hence every training window restarts the filter.
* **Online persistence:** $(\mathbf x_s,\dot{\mathbf x}_s,a_s)$ are published per frame as segment-state keys `v2_fk_filter_pos/vel/active` (`object_trans_v2.py:40,176-179`), handed back as `known_segment_state_prefix` (`imuhoi_model.py:1244-1253`), overwrite the filter on teacher-forced frames (`object_trans_v2.py:163-168`), and the batched prefix sets the state to the last published one (`object_trans_v2.py:134-147`). The filter therefore runs continuously along the stream.
* `pred_lhand_obj_trans`/`pred_rhand_obj_trans` in the outputs are the **filtered effective** candidates $\mathbf x_s$ (`object_trans_v2.py:178`); `pred_*_obj_direction`/`pred_*_lb` remain the raw head outputs $\hat{\mathbf u}_s,\hat\ell_s$.

---

## 6. IMU-certified static gate (`object_trans_static_gate: imu`; `object_trans.py:322-357`)

$$S_t=\Big[\angle\big(R_O(t)^\top R_O(\max(t-5,t_0))\big)<0.6^\circ\Big]\ \wedge\ \Big[\max_{\tau\in[t-5,\,t]}\lVert\mathbf a_O(\tau)\rVert<0.35\ \mathrm{m/s^2}\Big]$$

(`object_trans_static_gate_imu_window: 5`, `..._imu_angle_deg: 0.6`, `..._imu_acc: 0.35`; `pmove` threshold unused in `imu` mode). The rotation is compared over 5 frames, the acceleration maximum is over 6 frames; at the window start the reference index is clamped and the acceleration is padded with the first frame (truncated test in the first 5 frames of every training window and of the warmup block; online the target frame always has the full test). Uses the measured object IMU only. It overrides the four-way weights and the five-way weights to the static candidate ($\hat{\mathbf p}_O(t)=\hat{\mathbf p}_O(t-1)$, $\eta_t=0$), and the fed-back $\tilde{\mathbf w}=\mathbf e_S$. The claimed 0.995 precision / ≈0.55 recall comes from code comments (`object_trans.py:250-255,343`) and was not re-measured here.

---

## 7. Published estimate, refine head, evaluator re-fusion

### 7.1 Per-frame order of operations (training and inference)

```
z_t      = feedback(p̂(t-1), p̂(t-2), w̃(t-1), ĥ_L(t), ĥ_R(t), R_O(t))          # 3.2
[o_L,o_R,g] = heads(x_t + g_φ(z_t))                                          # 3.1
w        = softmax((g + 5 log π_t)/5);  if S_t: w = e_S                      # 4.2, 6
p_FK,s   = ĥ_s + R_O û_s ℓ̂_s;  p_I = p̂(t-1) + v̂_O Δt;  p_S = p̂(t-1)          # 2
η        = pair_gate(...) (0 unless min(p_L,p_R) ≥ 0.2);  ω = [(1-η)w, η];  if S_t: ω = e_S
w̃, p̃_FK,s = fold(ω, p_FK, p_B)                                              # 4.4
x_s      = alpha_beta(p̃_FK,s, p_s)                                           # 5
p̂(t)     = w̃_L x_L + w̃_R x_R + w̃_I p_I + w̃_S p_S                            # 7.2
```
(`object_trans.py:1362-1674` + `object_trans_v2.py:149-182`.) The base class's five-way `fused_model_pos` (`object_trans.py:1542-1548`) is overwritten by the v2 wrapper.

### 7.2 OT state ("raw" published position)

$$\hat{\mathbf p}_O(t)=\tilde w_L\,\mathbf x_L(t)+\tilde w_R\,\mathbf x_R(t)+\tilde w_I\big(\hat{\mathbf p}_O(t-1)+\hat{\mathbf v}_O(t)\Delta t\big)+\tilde w_S\,\hat{\mathbf p}_O(t-1)$$
(`object_trans_v2.py:169-176`). This value is stored as `pred_obj_trans`, fed back, used for $\Lambda$, and is what the training losses see. Also emitted: `pred_obj_vel_from_posdiff` $=(\hat{\mathbf p}_O(t)-\hat{\mathbf p}_O(t-1))/\Delta t$, zero at the first window frame (`object_trans_v2.py:180`).

### 7.3 Refine head (active: `enable_ot_refine: true`)

`refine_head = RNN(82 → 63)`: Linear(82,128)–ReLU–Dropout(0.2) → 2-layer LSTM(128), zero initial state → Linear(128,63), output layer zero-initialised (`object_trans.py:301-311`). Input per frame (`object_trans.py:619-631`): $[\mathrm{sg}\,\hat{\mathbf p}_O,\ \mathrm{sg}\,\hat{\mathbf v}_O,\ \mathrm{sg}\,\tilde{\mathbf w},\ \mathrm{sg}(p_L,p_R,p_m),\ \mathrm{sg}\,\hat{\mathbf h}_L,\ \mathrm{sg}\,\hat{\mathbf h}_R,\ \hat{\mathbf r},\ \hat\theta]$ (3+3+4+3+3+3+3+60). Output $[\Delta\theta,\Delta\mathbf r]$; $\theta^{\mathrm{ref}}=\hat\theta+\Delta\theta$, $\mathbf r^{\mathrm{ref}}=\hat{\mathbf r}+\Delta\mathbf r$ (masked by `has_object`). Because OT/VC inputs are detached and HP is frozen in both stages, the refine losses train only the refine head. Online it runs over each window (published prefix values + target; causal) and only the target frame is published; refined pose/root are promoted to the human output (`imuhoi_model.py:418-455,1273-1282`), never fed back upstream (HP history keeps `stage1_*`, `imuhoi_model.py:724-754`). Its effect on the object is only through §7.4.

### 7.4 Evaluator re-fusion with refined palms (`eval_IMUHOI.py:290-349,825-836`; committed code, used by `eval_batch_online.py`)

The reported object trajectory ("Fusion refine/published") is a sequential replay over the whole sequence with the refined-skeleton palms $\hat{\mathbf h}^{\mathrm{ref}}_s$ (FK of $\theta^{\mathrm{ref}},\mathbf r^{\mathrm{ref}}$):
$$\mathbf x'_s(t)=\hat{\mathbf h}^{\mathrm{ref}}_s(t)+\big(\mathbf x_s(t)-\hat{\mathbf h}_s(t)\big),\qquad
\hat{\mathbf p}^{\mathrm{pub}}(t)=\tilde w_L\mathbf x'_L+\tilde w_R\mathbf x'_R+\tilde w_I\big(\hat{\mathbf p}^{\mathrm{pub}}(t-1)+\hat{\mathbf v}_O(t)\Delta t\big)+\tilde w_S\,\hat{\mathbf p}^{\mathrm{pub}}(t-1),$$
$\hat{\mathbf p}^{\mathrm{pub}}(-1)=\mathbf p_{\mathrm{init}}$ (sequence start), with the published per-frame $\tilde{\mathbf w}$ and filtered candidates. The OT state stays raw. Object and HOI metrics use $\hat{\mathbf p}^{\mathrm{pub}}$ and the refined palms. OMOMO, final checkpoint: raw 13.02 cm → published 12.58 cm object error, HOI 9.31 cm (`eval_omomo_final.log`).

---

## 8. Training objective and checkpoint selection

### 8.1 Weights actually in effect

`resolve_object_trans_loss_weights` (`train/rnn/loss/object_trans_loss.py:12-41`) merges only the block named by `object_trans_arch` (= `v2`) into the shared `loss_weights`; the `object_trans_arch_loss_weights.current` block (`obj_trans: 1.0`, ...) is **not** applied. Keys in `_ZERO_DEFAULT_WEIGHT_KEYS` default to 0, others to 1 (`object_trans_loss.py:151-167,586-595`). Resolved (printed from the run config):

| Term | Weight | Definition (all on windows with an object; GT palms $\mathbf h_s$ = SMPL-24 joints 22/23 of GT joints; $\mathcal C_s$ = GT contact frames of hand $s$) | Code |
|---|---|---|---|
| `obj_trans` | 5 | $\frac1{3N}\sum_t\lVert\hat{\mathbf p}_O(t)-\mathbf p_O(t)\rVert^2$ over all frames ($\hat{\mathbf p}_O$ = raw OT state, §7.2) | `:325-326` |
| `obj_vel_cons` | 0.01 | $\frac1{3N}\sum\lVert(\hat{\mathbf p}_O(t)-\hat{\mathbf p}_O(t-1))/\Delta t-\mathbf v_O(t)\rVert^2$; prediction is 0 at the first window frame | `:328-329` |
| `{l,r}hand_obj_direction` | 1 each | $\frac1{3|\mathcal C_s|}\sum_{\mathcal C_s}\lVert\hat{\mathbf u}_s-\mathbf u_s\rVert^2$, $\mathbf u_s=R_O^{\mathrm{gt}\top}(\mathbf p_O-\mathbf h_s)/\lVert\cdot\rVert$ (precomputed GT, `dataset_IMUHOI.py:219-280`) | `:445-449` |
| `{l,r}hand_lb` | 10 each | $\frac1{|\mathcal C_s|}\sum_{\mathcal C_s}(\hat\ell_s-\ell_s)^2$, $\ell_s=\lVert\mathbf p_O-\mathbf h_s\rVert$ | `:397-410` |
| `{l,r}hand_lb_cons` | 1 each | mean over consecutive pairs in $\mathcal C_s$ of $\big((\hat\ell_s(t)-\hat\ell_s(t-1))-(\ell_s(t)-\ell_s(t-1))\big)^2/\Delta t^2$ | `:416-427` |
| `hoi_error_{l,r}` | 10 each | $\frac1{|\mathcal C_s|}\sum_{\mathcal C_s}\lVert\hat{\mathbf u}_s\hat\ell_s-\mathbf u_s\ell_s\rVert$ (object-frame offset, raw head outputs) | `:451-464` |
| `hoi_fused_{l,r}` | 10 each | $\frac1{|\mathcal C_s|}\sum_{\mathcal C_s}\big\lVert(\hat{\mathbf p}_O-\hat{\mathbf h}^{\mathrm{in}}_s)-(\mathbf p_O-\mathbf h_s)\big\rVert$, $\hat{\mathbf h}^{\mathrm{in}}$ = palms OT consumed (`ot_hand_positions`, GT or predicted per mixing draw) — the metric-aligned HOI of the fused state | `:466-482` |
| `bimanual_hoi` | 5 | on $\mathcal C_L\cap\mathcal C_R$: $\frac12\sum_s\lVert(\hat{\mathbf p}^{\mathrm B}-\hat{\mathbf h}^{\mathrm{in}}_s)-(\mathbf p_O-\mathbf h_s)\rVert$ | `:496-503` |
| `bimanual_prior` | 1 | on $\mathcal C_L\cap\mathcal C_R$: $\lVert\hat{\mathbf c}-R^{\mathrm{gt}\top}_O(\mathbf p_O-\tfrac12(\mathbf h_L+\mathbf h_R))\rVert$ (GT object rotation) | `:504-515` |
| `refine_pose` | 100 | MSE of $\theta^{\mathrm{ref}}$ vs GT reduced pose (6D) | `:385-390` |
| `refine_root_trans` | 10 | MSE of $\mathbf r^{\mathrm{ref}}$ vs GT root | `:392-395` |
| `gate_weak` | **0** | (CE of softmax($\mathbf g$) vs smoothed closed-form target from GT contacts) — disabled by the variant override | `:331-383` |
| `{l,r}hand_bone_cons`, `{l,r}hand_bone_acc_smooth` | 0 (v2 block) | inactive | `:431-443` |
| bigrasp/prior_hoi/state_conf/grasp_mode | 0 | inputs absent | |

Norm terms are means of L2 norms in metres (not squared); `_masked_mse` averages over coordinates (`object_trans_loss.py:44-61`). All 60 window frames contribute (no burn-in). Gradients of the fused terms reach the FK heads (through filter and folding), the gate head, $h_\psi$, the closure GRU (through $\hat{\mathbf p}^{\mathrm B}$), $g_\phi$, and the closed-loop recursion; in the joint stage they also reach VC through $\boldsymbol\pi$, the inputs and $\hat{\mathbf v}_O$.

### 8.2 OT stage

$\mathcal L=\mathcal L_{\mathrm{OT}}$; HP and VC frozen and in eval mode (`train_object_trans.py:290-302,675-718`). AdamW (lr $2\times10^{-3}$, weight decay $10^{-4}$, `foreach`), gradient-norm clip 1.0, bf16 autocast (LSTM/GRU cores in fp32), MultiStepLR milestones [100, 200, …], γ = 0.2 (`train_object_trans.py:361-403`); batch 800 windows of 60 frames, 4 random windows per sequence per epoch, 23 steps/epoch (`train/rnn/train_utils.py:350-385`; window start uniform in $[1,T-60]$, `dataset_IMUHOI.py:636-644`). Max 300 epochs.

**Selection** (`object_trans_loss.py:132-146,597-613`): every 5 epochs on one deterministic centred 60-frame window per test sequence (1173 windows; `deterministic_test_windows: true`), offline single pass from the GT window state, predicted upstream inputs, $\Lambda$ = fallback; score = Σ weighted {`obj_trans`, `l/rhand_obj_direction`, `l/rhand_lb`, `l/rhand_lb_cons`, `l/rhand_bone_cons` (0), `hoi_error_l/r`, `hoi_fused_l/r`} (refine terms excluded). Early stopping: patience 40, min 140 epochs (`train_utils.py:639-653`). Run: best epoch 120, stopped at 160.

### 8.3 Joint stage (auto, `--joint_train`; `train_object_trans.py:1290-1360`)

Starts from the OT-stage `best.pt`; VC + OT trainable, HP frozen (`_joint_trainable_modules`, `:209-215`); objective $\mathcal L_{\mathrm{VC}}+\mathcal L_{\mathrm{OT}}$ with `VelocityContactLoss(loss_weights)` (obj_vel, hand_vel, obj_move, hand_contact_cond, hand_contact_marginal 0.5, endpoint/anticipation terms) (`:449-466,880-907`); VC in train mode, so the VC-v5 initializer perturbation (`v5_init_noise_prob: 0.5`, std 0.2 m/s) is active (`velocity_contact_v5.py:225-240`). lr $=0.1\times$ base $=2\times10^{-4}$, milestones every 10 epochs (γ 0.2), max 100 epochs, eval every epoch, patience 30, min 30 (`joint_train_config.yaml`). **Selection score** = weighted `hoi_error_l + hoi_error_r + obj_trans + hoi_fused_l + hoi_fused_r` (VC loss excluded) (`train_object_trans.py:223-245,1013-1027`). Run: best joint epoch 29, stopped at 59; the paper uses the final (epoch-59) OT and VC.

---

## 9. Training-time input regime

* **Window state from GT:** every training window starts from GT: object position, contact labels, and HP/VC initialisers (`utils/utils.py:504-538`). OT's window-initial geometry $\hat{\mathbf u}_s(t_0),\hat\ell_s(t_0)$ is computed from the GT object and the palms OT consumes (GT or predicted).
* **Scheduled sampling** (`train_object_trans.py:689-772`; `scheduled_inputs.py:17-96`): per window a Bernoulli draw with $P(\text{predicted})=\mathrm{clip}(\text{epoch}/30,0,1)$ (`input_mix_start_epoch: 0`, `input_mix_end_epoch: 30`). The single draw is shared by the whole chain: HP outputs fed to VC, and OT's palms, contact $(p_L,p_R,p_m)$, $\hat{\mathbf v}_O$, $\hat\theta$, $\hat{\mathbf r}$. A "GT" window gives OT GT palms, GT binary contact labels $[c_L,c_R,c_{\mathrm{obj}}]$ and GT object velocity (`scheduled_inputs.py:127-198,274-300`); a "predicted" window gives HP outputs and VC run on them. Not mixed: $\mathbf p_{\mathrm{init}}$, $\mathbf c_{\mathrm{init}}$ (always GT) and $\Lambda$ (always GT-derived).
* **The schedule restarts in the joint stage**: the joint trainer counts epochs from 0 and uses the same keys, so joint epoch 0 is all-GT upstream and predicted inputs return linearly by joint epoch 30. The selected best joint checkpoint (epoch 29) was therefore trained mostly under mixed inputs; the final one (59) had 30 further epochs, all predicted, at lr ≤ $1.6\times10^{-6}$.
* **No teacher forcing of the feedback state in training** (§3.2): free-running closed loop within each window from the GT initial state, full BPTT.
* IMU inputs carry the dataset-level, per-sequence fixed noise realisation (`simulate_imu_noise: true`); the Gaussian `*_noise_std` keys are skipped when that noise is applied (`utils/utils.py:403-439`).

---

## 10. Online inference protocol as seen by OT (`imuhoi_model.py:1102-1303`)

* Window $W=60$ (`test.window`), lookahead $D=10$ (`test.online_lookahead`). Warmup: frames $0..59$ are published from one offline pass over $[0,70)$ initialised with the GT initial state $\mathcal S_0$ ($\Lambda$ = fallback, filter starts inactive) (`:1142-1171`).
* For each later target $t$: window $[t_0,t+D]$, $t_0=t-59$. HP and VC are re-run on the window with initialisers from the published stream (`online.py:403-483`; VC object-velocity init = 3-frame backward difference of the published trajectory, `online_obj_vel_init_diff_frames: 3`). OT receives: palms/root/pose = published stage-1 values on $[t_0,t-1]$ + current HP on $[t,t+D]$; contact/velocity = published on the prefix + current VC; $\mathbf p_{\mathrm{init}}=\hat{\mathbf p}_O(t_0)$; $\mathbf c_{\mathrm{init}}$ = published contact at $t_0$; $\Lambda$ from the whole history; teacher-forced prefix = published $\hat{\mathbf p}_O$, $\tilde{\mathbf w}$ and filter states on $[t_0,t-1]$ (`:1226-1271`).
* The prefix is advanced by one batched LSTM call per head with the published feedback (`known_prefix_scan.py:94-147`, enabled by `SUPPORTS_FAST_KNOWN_PREFIX`), then frame $t$ is stepped; OT's scan stops at $t$ (`scan_end`), so OT itself is causal; the lookahead enters only through HP smoothing and VC (e.g. VC's bidirectional object-motion net). The closure GRU, static flags and forearm features are recomputed over the window and are causal.
* Only frame $t$ is appended to the published history (`:1286-1290`).

---

## 11. Differences from `docs/method_ot_vc_vs_imuhoi_20261008.md` §3.3 (and the OT parts of Table 1, §3.4, App. A)

1. **Predictor structure (Eq. 10, §3.3.2 "Shared predictor").** Doc: one shared two-layer LSTM $f_\theta$ for both hands ("a shared state lets the two offsets be estimated consistently"). Final: three independent heads — L-FK (192×2), R-FK (192×2), gate (64×1) — each with its own init MLP and recurrent state, all reading the full input $\mathbf x_t+g_\phi(\mathbf z_t)$ (§3.1). OT size 2.40 M parameters, not 1.36 M; "In OT, the grasp predictor is a two-layer LSTM with 192 units" (§3.4) is outdated.
2. **Fusion weights (Eq. 16, §3.3.4 "Closed-form fusion weights").** Doc: learned logits removed, $\mathbf w\propto\boldsymbol\pi$. Final: learned four-way gate guided by $\boldsymbol\pi$, $\mathbf w=\mathrm{softmax}((\mathbf g+5\log\boldsymbol\pi)/5)$ (§4.2). The doc's motivation paragraph (a learned gate degenerating to dead reckoning, 0.20 vs 0.88 FK weight on BEHAVE) argues against the final design; `experiments/09_ot_combination_search/README.md` §§3, 7 instead reports the prior-guided gate staying near the closed form on OMOMO/PAHOI contact frames and shifting weight to the inertial candidate on single-hand frames of BEHAVE/IMHD.
3. **Pair-gate context (Eq. 14).** Doc: $\mathbf s^{\mathrm{pred}}_t$ = hidden state of the shared predictor. Final: mean of the two FK experts' top-layer hidden states (`object_trans_biclose_fk_context`), not the gate head's state (§2.4).
4. **Five-way weights.** Doc: $[(1-\eta)\mathbf w,\eta]$ with closed-form $\mathbf w$. Final: same algebra, but $\mathbf w$ is the learned prior-guided gate after the static override; $\eta$ remains a separate sigmoid outside the softmax.
5. **Objective (Eqs. 19–21).** Final adds `hoi_fused_l/r` (weight 10 each; metric-aligned HOI of the fused state w.r.t. the palms OT consumed), and these terms also enter both checkpoint-selection scores. `gate_weak` is explicitly 0, so the learned gate has no direct supervision. Other weights match the doc ($\lambda_p=5$, $\lambda_v=0.01$, $\lambda_u=1$, $\lambda_\ell=10$, $\lambda_\Delta=1$, $\lambda_{\mathrm{hoi}}=10$, $\lambda_B=5$, $\lambda_c=1$, refine 100/10).
6. **Input schedule (§3.4, App. A).** Doc: linear over the first 100 epochs (`input_mix_end_epoch: 99`). Final: 30 epochs (`input_mix_end_epoch: 30`), and the schedule restarts at the beginning of the joint stage (§9), which the doc does not mention.
7. **Table 1 rows** "Grasp-offset predictor: one predictor shared by both hands, closed loop" and "Fusion: closed-form contact-driven weights, per-hand FK α–β tracking, IMU-certified static gate" are outdated for the first half of each cell (now: per-hand FK experts + learned prior-guided gate).
8. **Published estimate (Eq. 18) and reported object.** Eq. 18 matches the OT state (§7.2). The doc omits that the reported trajectory is re-fused with the refined palms by the evaluator (§7.4; −0.44 cm object error on OMOMO); it states only that refine outputs are not fed back (true).
9. **Λ in training.** Doc: "simulated from a random causal prefix of the ground-truth sequence". Code: a random prefix of the 60-frame training window, broadcast to all window frames (so not causal with respect to frame $t$), always GT-derived (§3.4).
10. **Unchanged and consistent with the doc:** palm anchors; FK parameterisation (unit direction × softplus length); inertial/static/closure candidates; $\mathbf z_t$ (Eq. 11) and $g_\phi$; $\boldsymbol\beta_s$ (Eq. 13) and $B_s(t_0)$ in the init state; Λ definition and online statistics (0.25, ≥10 frames, fallback); closure features (43-D), GRU 96, bias $-2$, mask $\min(p_L,p_R)\ge0.2$, no latching; folding Eq. 15; α–β filter Eq. 17 (0.35/0.05, hysteresis 0.7/0.3, resets, published state); static gate (5 frames, 0.6°, 0.35 m/s²); joint stage VC + OT at 0.1× lr with HP frozen; online protocol $W=60$, $L=10$.
11. **Outside §3.3, related:** the noise statement in §3.4 ("σ = 0.2 m/s², 0.005") describes keys that are inactive under `simulate_imu_noise: true` (dataset-level Noitom noise is used instead). The contribution item in `docs/latex.tex:569` ("A shared grasp predictor … contact-driven fusion") is also stale for the final OT, whereas the ablation caption `docs/latex.tex:1083` already describes the final design.

---

## 12. Open points / unresolved

* Exact training-time source cannot be byte-verified (no code snapshot); evidence for equivalence: active-path files predate the run, post-run diffs are additive no-ops under this config, strict checkpoint load with matching ablation code.
* Static-gate precision/recall numbers are code-comment claims (not re-measured).
* Whether the evaluator's refined-palm re-fusion (§7.4) should be presented as part of the method or as an output-side correction is an authoring decision; it is not inside the model's online loop (the history keeps the raw state).
* Train/test mismatches by construction: $\mathbf c_{\mathrm{init}}$ is a GT binary label in training but a VC probability online; $\Lambda$ is GT-derived (within-window, partly future) in training but prediction-derived online; filters and LSTM states restart at every training window but continue (filter) or restart from published state (LSTM) online.
* World-frame convention: the code comment calls the up axis $y$ (`object_trans.py:290-293`); OT applies no heading normalisation, so its inputs depend on the absolute heading of the capture.
