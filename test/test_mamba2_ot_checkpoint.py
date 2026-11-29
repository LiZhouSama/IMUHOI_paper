"""Frame-segment rematerialization must preserve real OT's complete stochastic BPTT.

Default CPU / exact torch SSD. To exercise CUDA (including real Triton SSD for
open-loop Mamba branches), set IMUHOI_MAMBA2_TEST_BACKEND=triton before pytest.
CUDA LSTM parity uses the native PyTorch backend on both sides: the fused
cuDNN LSTM's private dropout state cannot be rewound across frame replays.
"""
from unittest.mock import patch

import pytest
import torch

from test_mamba2_integration import (CKPTS, SEQUENCE, HumanPoseModule, V2ObjectTransModule,
    V5VelocityContactModule, build_model_input_dict, config, integration_backend,
    load_checkpoint, ot_inputs, real_batch)
from train.rnn.loss import ObjectTransLoss, resolve_object_trans_loss_weights

FRAMES, SEGMENT = 23, 10  # exercise two full chunks plus a non-empty tail
RNG_SEED = 621


@pytest.fixture(scope='module')
def scenario():
    # Upstream predictions can be frozen. They and the GT are identical in all
    # runs (including k=0). The window is bimanual, not an all-static control.
    path = SEQUENCE.with_name('Date02_Sub02_monitor_move2.pt')
    if not path.is_file() or not all(p.is_file() for p in CKPTS.values()):
        pytest.skip('published BEHAVE checkpoints and corpus required')
    device, _ = integration_backend()
    cfg = config('cpu')
    batch = real_batch(cfg, frames=FRAMES, sequence=path)
    assert (batch['lhand_contact'] & batch['rhand_contact']).all()
    data = build_model_input_dict(batch, cfg, 'cpu', add_noise=False)
    hp = HumanPoseModule(cfg, torch.device('cpu')).eval()
    vc = V5VelocityContactModule(cfg).eval()
    load_checkpoint(hp, CKPTS['hp'], 'cpu', strict=True)
    load_checkpoint(vc, CKPTS['vc'], 'cpu', strict=True)
    with torch.no_grad():
        h = hp(data)
        inputs = ot_inputs(data, h, vc(data, hp_out=h))
    return batch, {k: v.to(device) for k, v in inputs.items()}


@pytest.fixture(params=['lstm', 'mamba2'], scope='module')
def pair(request):
    core = request.param
    device, impl = integration_backend()
    nets = []
    for k in (0, SEGMENT):
        torch.manual_seed(42)
        cfg = config(device, impl if core == 'mamba2' else None)
        cfg.ot_scan_checkpoint_frames = k
        if core == 'mamba2':
            cfg.mamba2['activation_checkpoint'] = True
        net = V2ObjectTransModule(cfg).to(device)
        if core == 'lstm' and k == 0:
            load_checkpoint(net, CKPTS['ot'], device, strict=True)
        if k:
            net.load_state_dict(nets[0].state_dict(), strict=True)
        assert net._state_feedback_enabled() and net.three_heads and net.bimanual_closure_enabled
        assert any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in net.modules())
        if core == 'mamba2':
            from model.mamba2.mixer import Mamba2Block
            blocks = [m for m in net.modules() if isinstance(m, Mamba2Block)]
            assert blocks and all(m.activation_checkpoint for m in blocks)
        nets.append(net)
    # Disable only the fused backend, not dropout, for BOTH CUDA LSTM runs.
    use_cudnn = not (device == 'cuda' and core == 'lstm')
    with torch.backends.cudnn.flags(enabled=use_cudnn, benchmark=False, deterministic=True, allow_tf32=False):
        yield core, nets


@pytest.mark.skipif(integration_backend()[0] != 'cuda', reason='guard applies to fused CUDA LSTM only')
def test_fused_cuda_lstm_guard(scenario):
    _, inputs = scenario
    cfg = config('cuda')
    cfg.ot_scan_checkpoint_frames = SEGMENT
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
        net = V2ObjectTransModule(cfg).cuda().train()
        assert any(isinstance(m, torch.nn.LSTM) and m.dropout > 0 for m in net.object_trans_head.modules())
        # Refuse before the first closed-loop frame; do not silently switch to
        # native kernels or run a replay that samples different dropout masks.
        with torch.enable_grad(), patch.object(net, '_predict_step', side_effect=AssertionError('scan started')):
            with pytest.raises(ValueError, match=r'ot_scan_checkpoint_frames.*fused cuDNN CUDA LSTM.*k=0'):
                net(**inputs)
        assert torch.backends.cudnn.enabled
        # The guard must not reject the established fused path without a replay.
        with torch.no_grad():
            assert net(**inputs)['pred_obj_trans'].isfinite().all()
        cfg.ot_scan_checkpoint_frames = 0
        with torch.enable_grad():
            assert net(**inputs)['pred_obj_trans'].requires_grad


def compare_dict(result, reference, prefix):
    """Return largest per-tensor relative infinity norm; no absolute floor."""
    assert result.keys() == reference.keys(), prefix
    worst = (0.0, '')
    for key, ref in reference.items():
        actual = result[key]
        if not isinstance(ref, torch.Tensor):
            assert type(actual) is type(ref) and actual == ref, (prefix, key)
            continue
        assert actual.dtype == ref.dtype and actual.shape == ref.shape, (prefix, key)
        assert actual.isfinite().all() and ref.isfinite().all(), (prefix, key)
        if not ref.is_floating_point():
            assert torch.equal(actual, ref), (prefix, key)
            continue
        assert ref.dtype == torch.float32, (prefix, key, ref.dtype)
        scale = ref.abs().max().item()
        delta = (actual - ref).abs().max().item()
        ratio = delta / scale if scale else (float('inf') if delta else 0.)
        worst = max(worst, (ratio, key))
    assert worst[0] <= 1e-5, (prefix, 'max relative error', worst)
    return worst


def execute(net, scenario, training, grad_enabled, hints=None):
    batch, inputs = scenario
    device, _ = integration_backend()
    net.train(training).zero_grad(set_to_none=True)
    # Also compare upstream derivatives: segment helpers must not implicitly
    # detach per-frame observations or cut the joint-training VC->OT graph.
    inputs = dict(inputs)
    for k in ('hand_positions', 'pred_hand_contact_prob', 'obj_vel_input'):
        inputs[k] = inputs[k].detach().requires_grad_(grad_enabled)
    logs = {'forward': [], 'backward': [], 'prefix': []}
    phase = 'forward'
    step, prefix = net._predict_step, net._batched_known_prefix

    def traced(context, time_index, state, **kw):
        # Use the frame counter of the actual scan, not its context-local index.
        logs[phase].append(int(state['frames_seen']))
        return step(context, time_index, state, **kw)

    def traced_prefix(context, state, known_pos, known_weights, prefix_len, **kw):
        logs['prefix'].append(prefix_len)
        return prefix(context, state, known_pos, known_weights, prefix_len, **kw)

    torch.manual_seed(RNG_SEED)
    with torch.set_grad_enabled(grad_enabled), patch.object(net, '_predict_step', traced), \
            patch.object(net, '_batched_known_prefix', traced_prefix):
        out = net(**inputs, enable_refine=True, **(hints or {}))
        criterion = ObjectTransLoss(weights=resolve_object_trans_loss_weights(net.cfg))
        loss, terms, weighted = criterion(out, batch, device)
        if grad_enabled:
            phase = 'backward'
            loss.backward()
    def snapshot(mapping):
        return {k: t.detach().cpu().clone() if torch.is_tensor(t) else t for k, t in mapping.items()}

    losses = {'total': loss, **{'raw/' + k: v for k, v in terms.items()},
              **{'weighted/' + k: v for k, v in weighted.items()}}
    derivatives = {}
    if grad_enabled:
        derivatives = {k: p.grad for k, p in net.named_parameters() if p.requires_grad}
        derivatives.update({'input/' + k: inputs[k].grad for k in (
            'hand_positions', 'pred_hand_contact_prob', 'obj_vel_input')})
        assert all(v is not None for v in derivatives.values()), [k for k, v in derivatives.items() if v is None]
    return snapshot(out), snapshot(losses), snapshot(derivatives), logs, torch.rand(5, device=device).cpu()


def test_frame_segments_preserve_dropout_bptt(pair, scenario):
    core, (plain, segmented) = pair
    if core == 'mamba2':
        # Trace real block rematerializations, not just the configured flag.
        # An OT mixer runs once in the forward and once in the backward in
        # either variant: local block replay (k=0) OR segment replay (k>0).
        from model.mamba2.mixer import Mamba2Mixer
        native_step = Mamba2Mixer._step
        frame_counts = []
        def run(net):
            calls = []
            def counted(mixer, frame, seed):
                calls.append(1)
                return native_step(mixer, frame, seed)
            with patch.object(Mamba2Mixer, '_step', counted):
                result = execute(net, scenario, training=True, grad_enabled=True)
            frame_counts.append(len(calls))
            return result
        ref, actual = [run(m) for m in (plain, segmented)]
        n_mixers = sum(isinstance(m, Mamba2Mixer) for m in segmented.object_trans_head.modules())
        assert frame_counts == [2 * FRAMES * n_mixers] * 2
    else:
        ref, actual = [execute(m, scenario, training=True, grad_enabled=True) for m in (plain, segmented)]
    assert ref[3]['forward'] == actual[3]['forward'] == list(range(FRAMES))
    assert not ref[3]['backward'] and not ref[3]['prefix'] and not actual[3]['prefix']
    # Prove 3 checkpointed segments (last is partial) really replayed, walking
    # forward within each segment and backward across segment boundaries.
    chunks = [list(range(i, min(i + SEGMENT, FRAMES))) for i in range(0, FRAMES, SEGMENT)]
    assert actual[3]['backward'] == [t for chunk in reversed(chunks) for t in chunk]
    results = {k: compare_dict(actual[i], ref[i], k) for i, k in enumerate(('outputs', 'losses', 'grads'))}
    assert torch.equal(actual[-1], ref[-1]), 'backward replay consumed fresh dropout RNG'
    print(f'{core}, device={integration_backend()[0]}, k=10 vs 0, '
          f'{len(ref[2])-3} parameter + 3 upstream gradients, worst relative errors {results}')


@pytest.mark.parametrize('mode', ['eval_with_grad', 'train_no_grad', 'train_known_prefix'])
def test_segment_checkpoint_bypasses_nontraining_scan(pair, scenario, mode):
    core, (plain, segmented) = pair
    hints = None
    if mode == 'train_known_prefix':
        # In train mode AND with gradients on, the prefix guard has to act
        # independently; an eval-only test cannot establish that.
        published = execute(plain, scenario, training=False, grad_enabled=False)[0]
        n = 5
        device, _ = integration_backend()
        lead = lambda key: published[key][:, :n].to(device)
        hints = dict(known_obj_trans_prefix=lead('pred_obj_trans'),
                     known_gating_weights_prefix=lead('gating_weights'),
                     known_segment_state_prefix={key: lead(key) for key in plain.SEGMENT_STATE_OUTPUT_KEYS},
                     fast_known_prefix=True)
    ref, actual = [execute(m, scenario, training=(mode != 'eval_with_grad'),
                           grad_enabled=(mode != 'train_no_grad'), hints=hints)
                   for m in (plain, segmented)]
    for i, k in enumerate(('outputs', 'losses', 'grads')):
        compare_dict(actual[i], ref[i], core + '/' + mode + '/' + k)
    assert torch.equal(actual[-1], ref[-1])
    assert actual[3] == ref[3]
    assert not actual[3]['backward']
    assert actual[3]['prefix'] == ([5] if hints else [])
    assert actual[3]['forward'] == list(range(5 if hints else 0, FRAMES))
