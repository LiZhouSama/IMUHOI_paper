# Source pack: the velocity–contact (VC) module of IMU-HOI++

This pack contains every fact you may use. It is a fact sheet, not prose to copy.

## 1. Paper context

- Venue: IEEE TPAMI, regular paper, LaTeX class `IEEEtran` (journal, compsoc).
- The paper is the journal extension of the conference paper IMU-HOI (CVPR), cited as `\cite{imuhoi}`. The journal system is called IMU-HOI++.
- Task: from six body IMUs and one object IMU, recover full-body human motion, the object's 6-DoF trajectory, and hand–object contact, online (causally, with a fixed lag), without any object mesh in training or inference.
- Pipeline: a human-pose module (HP), a velocity–contact module (VC), and an object-translation module (OT). HP is inherited from IMU-HOI and kept. VC and OT are redesigned. In IMU-HOI, the contact estimator ran independently of HP; in IMU-HOI++, VC runs after HP and is conditioned on its output.
- The intro presents this subsection's contribution as "pose-prior-guided contact estimation": factorizing contact through object motion, and reasoning over full-body pose dynamics, palm kinematics, and rotation-invariant hand–object coupling cues.
- You are writing ONLY the subsection describing VC. Other parts of the paper exist and can be referenced with these labels:
  - `sec:overview` (Method overview, defines the notation in Section 2 of this pack), `eq:relrot` (the forearm–object relative rotation, Section 2),
  - `sec:hp` (human-pose module), `sec:ot` (object-translation module; its fusion consumes the VC outputs), `sec:training` (training schedule and online inference protocol),
  - `sec:impl` (Implementation Details in the Experiments section), `sec:exp_vc` (experiments analysing VC),
  - `fig:pipeline` (overall pipeline figure). A dedicated VC figure does not exist yet; you may write one figure environment with a caption and `\label{fig:vc}` (no image file).
- Citation keys you may use: `imuhoi` (preliminary conference version), `lin2017focal` (focal loss). No other citations.

## 2. Notation already defined in the overview (`sec:overview`); reuse without redefinition

- Frame index $t$; frame interval $\Delta t = 1/30$ s.
- Body IMUs at frame $t$: $\mathbf X^{\mathrm{hum}}_t\in\mathbb R^{6\times 9}$ (pelvis, both lower legs, head, both forearms; acceleration plus 6-D orientation each).
- Object IMU: free acceleration $\mathbf a_O(t)$ and orientation $R_O(t)$ (object-to-world).
- Hand index $s\in\{L,R\}$. Forearm IMU of hand $s$: orientation $R_{F,s}(t)$, acceleration $\mathbf a_{F,s}(t)$.
- Palm position of hand $s$ estimated by HP: $\hat{\mathbf h}_s(t)$.
- "Published stream": the estimates already output for earlier frames during online inference.
- Forearm–object relative rotation, Eq. `eq:relrot`: $B_s(t)=R_O(t)^{\top}R_{F,s}(t)$; observable from the IMUs alone and invariant to a global rotation of the scene.
- Online protocol (details in `sec:training`): fixed lag $L=10$ frames (0.33 s); window length $W=60$ frames; frame $t$ is published from a window that ends at frame $t+L$.

## 3. What IMU-HOI's VC did, and what is kept

- IMU-HOI's VC: two recurrent networks regress the hand (wrist) velocities $\hat{\mathbf v}_{H,s}$ from all body IMUs and the object velocity $\hat{\mathbf v}_O$ from the object IMU; contact probabilities are predicted jointly from the forearm and object IMUs and the predicted velocities.
- IMU-HOI++ keeps the two velocity regressors (same architecture). It rebuilds the contact branch and the training procedure.

## 4. Design observations behind the new VC

- (i) For object translation, a hand contact matters only when it moves the object.
- (ii) Reaching and releasing are visible in the body motion before the object starts moving and after it stops.
- (iii) During a grasp, the forearm and the object move as one quasi-rigid body.

## 5. Motion-conditioned contact factorization (from observation i)

- Binary variables: $m_t\in\{0,1\}$ = the object moves at frame $t$; $c_{s,t}\in\{0,1\}$ = hand $s$ is in contact with the object at frame $t$.
- Factorization: $p_s(t)=P(c_{s,t}=1)=p_m(t)\,p_{s\mid m}(t)$ with $p_m(t)=P(m_t=1)$ and $p_{s\mid m}(t)=P(c_{s,t}=1\mid m_t=1)$.
- An object-motion network predicts $p_m$. A causal hand-contact network predicts $p_{s\mid m}$.
- The object-motion network is bidirectional within the window. Because frame $t$ is published from a window ending at $t+L$, it accesses at most $L$ future frames (outside the initial warm-up block of the online protocol).
- Consequences of the factorization: the object IMU, which observes motion directly, gates every hand decision; the hand network only has to decide which hand moves an object that is known to move; the triplet $(p_L,p_R,p_m)$ is exactly what the OT fusion consumes (`sec:ot`).
- Motion labels from the ground-truth object pose: zero-phase low-pass filter at 6 Hz; a frame is moving if the net displacement over $[t-5,t+5]$ exceeds 1 cm or 3°; moving runs shorter than 15 frames are discarded.
- Contact loss:
  $$\mathcal L_{\mathrm{con}}=\mathrm{BCE}(p_m,m)+\frac{\sum_{t,s} m_t\,\omega_{s,t}\,\mathrm{BCE}\big(p_{s\mid m}(t),c_{s,t}\big)}{\sum_{t,s} m_t\,\omega_{s,t}}+\lambda_{\mathrm{mar}}\sum_{s}\mathrm{BCE}(p_s,c_s)$$
  - the conditional (middle) term is restricted to moving frames;
  - $\omega_{s,t}$ = 1 for positives, 2 for negatives, 4 for hard negatives (frames on which the object moves while no hand touches it);
  - the marginal term, $\lambda_{\mathrm{mar}}=0.5$, calibrates the product $p_s=p_m p_{s\mid m}$ that is passed downstream.

## 6. Pose-conditioned interaction prior (from observation ii)

- VC reads the output of HP. The body is divided into five joint groups $g\in\mathcal G$: two arms, torso, two legs.
- Per group inputs: joint rotations (6-D representation); joint velocities and accelerations obtained by finite differences of the estimated joint positions followed by a causal 5-frame moving average; the root velocity.
- All quantities are expressed in the pelvis heading frame (the yaw component of the estimated pelvis orientation). Each modality is normalized separately.
- Encoders: one GRU per group, then a bidirectional GRU over the window; output: boundary features $\mathbf b_t$. $\mathbf b_t$ conditions both contact networks (object-motion and hand-contact). The hand-contact network additionally receives the palm velocity and acceleration.
- Purpose of heading normalization: removes the absolute walking direction, which the network could otherwise memorize. Purpose of per-modality normalization: prevents the large acceleration channels from dominating the feature statistics.
- Auxiliary heads (they read $\mathbf b_t$ only). Reason: a pose stream that is merely concatenated to strong inertial features can simply be ignored by the network; the heads force $\mathbf b_t$ to encode transition evidence, and their accuracy measures how much interaction information the pose stream carries.
  - Endpoint head: predicts six heatmaps $\hat{\mathbf e}_t\in[0,1]^6$ marking the start and the end of left-hand, right-hand, and object-motion segments. Losses: focal loss $\mathcal L_{\mathrm{end}}$ \cite{lin2017focal} against Gaussian-smoothed endpoint targets; soft ordering penalty $\mathcal L_{\mathrm{ord}}=\mathrm{ReLU}(\bar t_{\mathrm{start}}-\bar t_{\mathrm{end}})$ on the expected endpoint times $\bar t=\sum_t t\,\hat e_t/\sum_t \hat e_t$; consistency loss $\mathcal L_{\mathrm{ec}}$ asking the contact state decoded from the endpoints to agree with the (detached) per-frame contact prediction.
  - Anticipation head: predicts, for each of the six channels, whether a transition occurs within the next $k=15$ frames. Focal loss $\mathcal L_{\mathrm{ant}}$; frames whose 15-frame horizon leaves the window are masked.
  - Since body motion leads the contact labels, these targets push $\mathbf b_t$ to encode transition evidence.

## 7. Rotation-invariant hand–object coupling evidence (from observation iii)

- Observation (iii) is not directly accessible from world-frame IMU channels, so VC adds scalar evidence that measures the coupling.
- Rotation speed of a rotation-valued signal: $\omega[R](t)=\angle\big(R(t-1)^{\top}R(t)\big)/\Delta t$, with $\angle(Q)=\arccos\frac{\operatorname{tr}Q-1}{2}$.
- Per hand: $\boldsymbol\gamma_s(t)=\big[\,\omega[B_s](t),\ \omega[R_{F,s}](t),\ \lVert\mathbf a_{F,s}(t)-\mathbf a_O(t)\rVert\,\big]$.
- Object: $\boldsymbol\gamma_O(t)=\big[\omega[R_O](t),\ \lVert\mathbf a_O(t)\rVert\big]$.
- Bimanual: $\boldsymbol\gamma_{LR}(t)=\big[d(t),\ |\dot d(t)|,\ \lVert\dot{\hat{\mathbf h}}_L(t)-\dot{\hat{\mathbf h}}_R(t)\rVert,\ \omega[R_{F,L}^{\top}R_{F,R}](t)\big]$, with palm span $d=\lVert\hat{\mathbf h}_L-\hat{\mathbf h}_R\rVert$.
- Physical meaning: during a firm grasp $\omega[B_s]\approx 0$ even if the forearm and the object rotate; the forearm and object accelerations agree up to lever-arm terms; a bimanual hold keeps $d$ nearly constant.
- Temporal summary of every scalar signal $x$ at two scales and two compressions:
  $$\mathcal M[x](t)=\Big[\bar x_{[t-5,t+5]},\ \bar x_{[t-20,t+10]},\ \log(1+\bar x_{[t-5,t+5]}),\ \log(1+\bar x_{[t-20,t+10]})\Big],$$
  where $\bar x_I$ is the mean over interval $I$; the intervals never extend beyond the 10-frame lookahead of the online protocol.
- Inputs: the hand-contact network receives $\mathcal M$ of all twelve signals (3+3 per-hand, 2 object, 4 bimanual) = 48-D; the object-motion network receives $\mathcal M$ of $\boldsymbol\gamma_O$ = 8-D. Gradients are stopped at these features.
- All of these features are scalars invariant to a global rotation, so they cannot encode the absolute heading of a sequence.

## 8. Initializer-robust training of the velocity regressors

- Sliding-window inference re-initializes the recurrent velocity regressors at every window start with the velocities of the preceding frame, $\mathbf v^{\mathrm{init}}_O$ and $\mathbf v^{\mathrm{init}}_{H,s}$.
- During training these initializers are taken from the ground truth; at test time they come from the published stream (`sec:training`).
- Perturbation: for a random half of the training windows, $\tilde{\mathbf v}^{\mathrm{init}}=\mathbf v^{\mathrm{init}}+\boldsymbol\epsilon$, $\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\sigma^2\mathbf I)$, $\sigma=0.2$ m/s, applied to both the object and the hand velocities, during VC training and during the joint fine-tuning stage (`sec:training`).
- Mechanism: the network learns to weigh the initializer against the inertial evidence.

## 9. Objective and optimization

- $\mathcal L_{\mathrm{VC}}=\mathcal L_{\mathrm{vel}}+\mathcal L_{\mathrm{con}}+\mathcal L_{\mathrm{end}}+\tfrac12\big(\mathcal L_{\mathrm{ord}}+\mathcal L_{\mathrm{ec}}+\mathcal L_{\mathrm{ant}}\big)$, with $\mathcal L_{\mathrm{vel}}=\lVert\hat{\mathbf v}_O-\mathbf v_O\rVert^2+\sum_s\lVert\hat{\mathbf v}_{H,s}-\mathbf v_{H,s}\rVert^2$.
- Two-stage optimization: the velocity regressors are trained first with $\mathcal L_{\mathrm{vel}}$ and frozen at their best state; then the contact branch (object-motion, hand-contact, endpoint, and anticipation heads) is trained with group-wise learning-rate schedules. VC is finally fine-tuned jointly with OT (`sec:training`). HP is frozen throughout VC training.

## 10. Implementation details (normally reported in `sec:impl`)

- Velocity regressors: two-layer LSTMs, 128 units. Object-motion network: one-layer bidirectional LSTM; hand-contact network: one-layer causal LSTM (64 units each). Group encoders: GRUs with 64 units. Boundary encoder: bidirectional GRU with 128 units.

## 11. Measurements available from the experiments (you decide whether any belongs in the Method; all are reported in `sec:exp_vc` or `sec:impl`)

- On long BEHAVE sequences, the online initializer error is 0.23–0.35 m/s, as large as the object speed itself.
- A regressor trained only with exact initializers propagates most of that error: the least-squares slope of its output error on the initializer error is about 0.6. With the perturbation, the slope drops to about 0.2, and the online object-velocity error on BEHAVE decreases by 31–41%; the result becomes insensitive to how the initializer is obtained online.
- Preliminary probe on BEHAVE: a gradient-boosted classifier using only the coupling features reached a per-sequence hand-contact F1 of 0.80, versus 0.78 for the pose-conditioned VC without coupling features, and 0.84 when stacked on that VC's prediction (the two sources are complementary).

## 12. Claim boundaries

- The experiments show cleaner, more decisive contact transitions (especially releases) and fewer spurious switches than IMU-HOI, and the best contact F1 on all five benchmarks.
- The experiments do NOT show that VC detects a contact before it happens: there is no measured onset lead. The anticipation head is a training signal for $\mathbf b_t$; do not claim that the system anticipates or predicts contacts ahead of time.
- No object mesh or object geometry is used anywhere.
