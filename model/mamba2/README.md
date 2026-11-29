# Mamba-2 recurrent cores

This is a **core option of `model_arch: rnn`**, not the earlier `mamba` or `mamba_simple` architectures. The supported pipeline is HP → VC v5 → OT v2. Each stage converts its registered children at the end of construction, before freezing, optimizer creation or checkpoint loading. The default `recurrent_core: lstm` does not import this package. Input/decoder projections (including custom OT initializations), input dropout, head wiring, feedback and losses remain in place. The eight raw GRUs acquire their own input projection. Do not mix backbone checkpoints: converted stages carry `_recurrent_core_mamba2`, checked even in a nested or non-strict load.

```yaml
model_arch: rnn
velocity_contact_arch: v5
object_trans_arch: v2
recurrent_core: mamba2      # omitted / lstm: use original modules
mamba2:                     # all optional, defaults below
  d_state: 16
  headdim: 16
  d_conv: 4
  inner_mult: 2.6666667
  init_rank: 2
  scan_impl: triton         # CUDA; torch is the fp32 reference (also works on CPU)
  activation_checkpoint: false  # true: recompute each block on backward
ot_scan_checkpoint_frames: 0    # Mamba training: use 10 to bound closed-loop BPTT memory
train_window_sampling: length   # optional; independent of backbone
windows_per_sequence: 24        # example for W=60
test_window_tile_frames: 480
hp_gradient_clip: 1.0           # opt in; old gradient_clip is not used by HP
```

`length` samples sequences with replacement, proportional to `T−W` eligible starts; a random valid start is then uniform across the pooled windows. The epoch contains `N × windows_per_sequence` draws before loader `drop_last`. Validation tiling uses adjacent complete windows in the centred span, excluding frame 0; short sequences centre the full windows that fit. Absence of these keys retains the original train sampler and validation indexing. For the specified W=240 experiment, use batch 200 / 6 draws per sequence, rather than batch 800 / 24 at W=60. Keep both `train.window` and `test.window` in sync.

## Math and state boundary

Each direction is an independent stack of `L` residual blocks, followed by RMSNorm. Each block adds `dropout(mixer(RMSNorm(u)))` to its input. Width `H` is unchanged; `inner=max(16,16*round(inner_mult*H/16))`. Residual dropout matches the replaced module's argument (`0.2` for the RNN wrappers; zero for the actual one-layer raw GRUs). Bidirectional output concatenates the forward stack and the time-reversed backward stack after realigning frames. Only a **unidirectional** step loop is equivalent to a full sequence; bidirectional cores see the entire online window.

The mixer projects `z, xBC, dt_raw`. A depthwise causal convolution of the pre-conv `xBC` stream and SiLU produce `x, B, C`. `B` and `C` are shared across heads. With `A=-exp(A_log)` and `dt=softplus(dt_raw+dt_bias)`, one head updates `s = exp(dt*A)*s_prev + dt*x[:,None]*B[None,:]`, reads `s @ C + D*x`, and passes `RMSNorm(y*silu(z))` through the output projection. `D=1` initially, `A_log=log(U[1,16])`, and initial positive time steps are log-uniform on `[0.001,0.1]`. All recurrence and normalization is fp32; the outer RNN projections retain their original autocast behavior.

* Native mixer state: `(conv[B,inner+2*N,d_conv-1], ssm[B,heads,headdim,N])`. `conv` holds raw projection history, oldest first. There is no cache mutation or detach in `step`.
* Wrapper state: `(h[L*D,B,H], c[L*D,B,S])`, in `layer*D+direction` order, where `S=(inner+2*N)*(d_conv-1)+inner*N`. Each `c` row concatenates flattened conv then SSM. `h` contains the final feature in the direction of traversal; the top is post-stack RMSNorm, also the decoder input. OT can use `h[-1]` unchanged. Use `c`, not `h`, for recurrence.
* Learned init: a `n_init → H → H → L*D*r*(inner+N)` ReLU MLP emits independent low-rank factors per layer and direction. Their outer-product sum seeds SSM memory; conv history and `h0` are zero. Both weight and bias of the last linear are scaled by `0.1` at construction. The raw GRU adapter returns `(features,h_n)` and rejects non-`None` initial state.
* A one-frame call uses the differentiable PyTorch recurrence even through `ThreePredictionHeads.forward_with_state`. Longer calls use either the vendored SSD kernel (chunk 64) or a parallel PyTorch semiseparable scan, with identity padding. Both return the same final state, including for non-multiple lengths. In `eval()` a prefix state can be continued with the same unidirectional head's `step`; dropout makes two independently sampled train-mode paths non-identical.

Both backends use fixed 64-frame chunks. The torch backend propagates the boundary state once per chunk (no quadratic matrix across chunks), and tiles large local products to bound peak memory. Optional block checkpointing is active only during gradient-enabled training and preserves dropout RNG. It changes the saved activations and runtime, not the parameters or recurrence. The requested 48,000-frame training budget needs `activation_checkpoint: true` in this environment.

`ot_scan_checkpoint_frames=k>0` replays full, unhinted closed-loop OT training windows in segments of at most `k` frames: flatten the incoming state and per-frame inputs, run the same `_predict_step`, return the frame streams and terminal state, then recompute each segment during backward with dropout RNG restored. This preserves cross-segment BPTT; it does not truncate gradients. During the segment replay, one-frame Mamba calls keep their local activations for that segment: they do not also run an inner block checkpoint. Batched scans, including OT refine and closure, keep block checkpointing. The scope is per invocation and is restored even on an exception. `k=0` retains the original path; validation, inference and known-prefix scans do not replay. For fused CUDA LSTM training use `k=0`: cuDNN's internal dropout RNG is not rewound by PyTorch checkpoints. Native CUDA LSTM is available for parity testing only by explicit backend selection.

The CUDA backend needs Triton; CPU/reference-only imports do not. The local dot precision is selected before JIT, not via a global torch flag. `IMUHOI_SSD_PRECISION=ieee|tf32` is a process-start benchmark override. The exact PyTorch backend requires `torch.backends.cuda.matmul.allow_tf32=False` on CUDA (the SAGE default). No selective-scan or compiled CUDA extension is used. See `ops/NOTICE` and `ops/LICENSE` for upstream provenance.

## Published BEHAVE parameter counts

Counts include the reused projections and any init MLP, not just mixer/LSTM matrices. Each bilateral row marked ×2 gives the count **per instance**. Totals include the other trainable heads and embeddings. The HP body model stores data in buffers, not counted here.

| Stage / wrapper | H | LSTM/GRU | Mamba-2 |
|---|---:|---:|---:|
| HP posers.0.rnn1 |200|1,056,812|1,157,042|
| HP posers.0.rnn2 |200|1,060,412|1,160,642|
| HP posers.1.rnn1 |200|1,050,806|1,151,036|
| HP posers.1.rnn2 |200|1,060,424|1,160,654|
| HP posers.2.rnn1 |200|1,052,606|1,152,836|
| HP posers.2.rnn2 |200|1,062,224|1,162,454|
| HP glb |36|12,858|14,764|
| HP tran_b1 (bidirectional) |64|168,130|153,798|
| HP tran_b2 |128|270,083|282,369|
| **HP total** || **6,794,355** | **7,395,595** |
| VC hand_vel_net |128|437,510|483,332|
| VC obj_vel_net |128|430,979|476,801|
| VC group_encoders.left_arm / right_arm (×2) |64|24,768|42,017|
| VC group_encoders.torso |64|27,072|42,785|
| VC group_encoders.left_leg / right_leg (×2) |64|22,464|41,249|
| VC boundary_rnn (bidirectional) |128|345,600|317,694|
| VC contact_endpoint_rnn |64|37,248|46,177|
| VC obj_move_net (bidirectional) |64|98,241|140,803|
| VC hand_contact_net |64|60,546|81,827|
| VC other ||43,922|43,922|
| **VC total** || **1,575,582** | **1,799,873** |
| OT lhand_fk_head / rhand_fk_head (×2) |192|985,924|1,089,540|
| OT gating_head |64|53,508|74,789|
| OT bimanual_closure.temporal |96|55,872|89,584|
| OT refine_head |128|282,943|295,229|
| OT other ||30,844|30,844|
| **OT total** || **2,395,015** | **2,669,526** |

## Test commands

From the repository root in SAGE, with exclusive GPU access for CUDA commands:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q test/test_mamba2_data.py test/test_mamba2_scan.py test/test_mamba2_wrappers.py test/test_mamba2_checkpoint.py test/test_mamba2_convert.py
IMUHOI_MAMBA2_TEST_BACKEND=triton python -m pytest -q -s test/test_mamba2_integration.py test/test_mamba2_prefix.py test/test_mamba2_ot_checkpoint.py
# CPU reference instead of kernel for the integration tests:
CUDA_VISIBLE_DEVICES='' python -m pytest -q -s test/test_mamba2_integration.py test/test_mamba2_prefix.py test/test_mamba2_ot_checkpoint.py
python -m pytest -q test/test_rnn_ot_known_prefix_fast_path.py test/test_rnn_online_chunked_windows.py test/test_rnn_online_deferred_refine.py test/test_rnn_human_pose_online_state.py
# CPU bitwise oracle: 'capture' on the original tree, 'verify' on the candidate
CUDA_VISIBLE_DEVICES='' python test/test_mamba2_integration.py verify /absolute/path/to/prechange.pt
```
