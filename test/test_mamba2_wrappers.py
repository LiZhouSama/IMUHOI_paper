"""State/continuation contracts for open-loop, closed-loop and bidirectional cores."""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mamba2.mixer import Mamba2Mixer
from model.mamba2.wrappers import Mamba2GRU, Mamba2RNN, Mamba2RNNWithInit
from model.rnn.base import RNN, RNNWithInit
from model.rnn.ot_ablation import ThreePredictionHeads


@pytest.fixture(params=['torch', 'triton'])
def backend(request):
    impl = request.param
    if impl == 'triton' and not torch.cuda.is_available():
        pytest.skip('Triton SSD requires CUDA')
    return impl, ('cuda' if impl == 'triton' else 'cpu')


def close(actual, reference, impl):
    scale = reference.detach().abs().mean().item()
    if impl == 'triton':
        from model.mamba2.ops.precision import DOT_PRECISION
        tf32 = DOT_PRECISION == 'tf32'
    else:
        tf32 = False
    atol = (1e-2 if tf32 else 1e-4) * scale
    torch.testing.assert_close(actual, reference, rtol=0, atol=atol)


def test_mixer_continuation(backend):
    impl, device = backend
    torch.manual_seed(17)
    mixer = Mamba2Mixer(24, scan_impl=impl).to(device).eval()
    x = torch.randn(3, 21, 24, device=device)
    seed = mixer.unpack_state(torch.randn(3, mixer.state_size, device=device))
    y, final = mixer(x, seed, return_state=True)
    state = seed
    steps = []
    for frame in x.unbind(dim=1):
        step, state = mixer.step(frame, state)
        steps.append(step)
    close(y, torch.stack(steps, dim=1), impl)
    for v, ref in zip(final, state):
        close(v, ref, impl)
    _, prefix = mixer(x[:, :-1], seed, return_state=True)
    last, state = mixer.step(x[:, -1], prefix)
    close(last, y[:, -1], impl)
    for v, ref in zip(state, final):
        close(v, ref, impl)


@pytest.mark.parametrize('learned', [False, True], ids=['zero', 'learned'])
def test_wrapped_continuation_and_reuse(backend, learned):
    impl, device = backend
    torch.manual_seed(29)
    old = (RNNWithInit(8, 5, 32, 7, 2) if learned else RNN(8, 5, 32, 2)).to(device).eval()
    cls = Mamba2RNNWithInit if learned else Mamba2RNN
    with torch.no_grad():
        old.linear2.bias[3] = 0.4
    wrapped = cls(old, {'scan_impl': impl})
    assert isinstance(wrapped, type(old))
    assert all(getattr(old, k) is getattr(wrapped, k) for k in ('linear1', 'linear2', 'dropout'))
    assert not wrapped.training and not any(isinstance(m, nn.LSTM) for m in wrapped.modules())
    # state_dict(keep_vars=True) also visits aliases on PyTorch 1.13.
    params = wrapped.state_dict(keep_vars=True).values()
    assert len({id(p) for p in params}) == len(params)
    assert all(block.dropout.p == old.dropout.p for block in wrapped.rnn.stacks[0])

    x = torch.randn(3, 18, 8, device=device)
    meta = torch.randn(3, 7, device=device)
    seed = wrapped.initial_state(meta)
    y, final = wrapped.forward_with_state(x, state=seed)
    default = wrapped.inference((x, meta) if learned else x, inference_mode='online')
    close(default, y, impl)
    ys, state = [], seed
    for frame in x.unbind(1):
        step, state = wrapped.step(frame, state)
        ys.append(step)
    close(y, torch.stack(ys, dim=1), impl)
    for v, ref in zip(final, state):
        close(v, ref, impl)
    _, prefix = wrapped.forward_with_state(x[:, :-1], state=seed)
    last, state = wrapped.step(x[:, -1:], prefix)
    close(last, y[:, -1], impl)
    close(last, wrapped.linear2(state[0][-1]), impl)
    for v, ref in zip(state, final):
        close(v, ref, impl)
    # OT carries state in batch-dim 1, including in heterogeneous batches.
    order = torch.tensor([2, 0], device=device)
    reordered, _ = wrapped.step(x[order, -1], tuple(s[:, order] for s in prefix))
    close(reordered, last[order], impl)


def test_bidirectional_low_rank_initialization():
    torch.manual_seed(40)
    old = RNNWithInit(5, 4, 17, 6, 2, bidirectional=True, dropout=0)
    model = Mamba2RNNWithInit(old, {'scan_impl': 'torch', 'init_rank': 2})
    assert model.init_net is not old.init_net
    meta = torch.randn(3, 6, requires_grad=True)
    x = torch.randn(3, 11, 5)
    seed = model.initial_state(meta)
    mix = model.rnn.mixer_layout
    slots = 4
    assert seed[0].shape == (slots, 3, 17) and seed[0].count_nonzero() == 0
    assert seed[1].shape == (slots, 3, mix.state_size)
    assert seed[1][:, :, :mix.conv_size].count_nonzero() == 0
    factors = model.init_net(meta).reshape(3, slots, 2, mix.d_inner + mix.d_state)
    a, b = factors.split((mix.d_inner, mix.d_state), dim=-1)
    expected = sum(a[:, :, k, :, None] * b[:, :, k, None, :] for k in range(2))
    ssm0 = seed[1][:, :, mix.conv_size:].reshape(slots, 3, mix.d_inner, mix.d_state)
    torch.testing.assert_close(ssm0, expected.transpose(0, 1))

    encoded = model.encode_input(x)
    rep, (h, c) = model.rnn(encoded, seed)
    # Each direction must process its own seed, in its own chronological
    # order, on the common input (not on stacked bidirectional features).
    for direction in (0, 1):
        seq = encoded if direction == 0 else encoded.flip((1,))
        for layer, block in enumerate(model.rnn.stacks[direction]):
            slot = 2 * layer + direction
            state = mix.unpack_state(seed[1][slot])
            frames = []
            for frame in seq.unbind(1):
                delta, state = block.mixer.step(block.norm(frame), state)
                frames.append(frame + delta)
            seq = torch.stack(frames, dim=1)
            if layer == 1:
                seq = model.rnn.final_norms[direction](seq)
            close(h[slot], seq[:, -1], 'torch')
            close(c[slot], mix.pack_state(state), 'torch')
        expected = seq if direction == 0 else seq.flip((1,))
        close(rep.chunk(2, dim=-1)[direction], expected, 'torch')
    model.linear2(rep).square().mean().backward()
    assert meta.grad.isfinite().all() and meta.grad.abs().sum() > 0
    assert model.init_net[-1].weight.grad.reshape(slots, -1).abs().sum(1).min() > 0


@pytest.mark.parametrize('bidirectional', [False, True])
def test_raw_gru(bidirectional):
    torch.manual_seed(31)
    old = nn.GRU(13, 17, num_layers=2, batch_first=True, bidirectional=bidirectional, dropout=0.3)
    gru = Mamba2GRU(old.eval(), {'scan_impl': 'torch'})
    x = torch.randn(2, 9, 13)
    out, h = gru(x)
    directions = 1 + int(bidirectional)
    assert out.shape == (2, 9, 17 * directions)
    assert h.shape == (2 * directions, 2, 17)
    for d in range(directions):
        assert all(block.dropout.p == old.dropout for block in gru.rnn.stacks[d])
        close(h[directions + d], out[:, -1 if d == 0 else 0, d * 17:(d + 1) * 17], 'torch')
    with pytest.raises(ValueError, match='hx=None'):
        gru(x, h)
    with pytest.raises(ValueError, match='batch_first'):
        Mamba2GRU(nn.GRU(13, 17), {})


def test_three_heads_step_bptt_without_scan(monkeypatch):
    torch.manual_seed(28)
    heads = ThreePredictionHeads(8, 5, 17, 2, 0, 0.4, gate_hidden=12, gate_layers=1)
    for name in ('lhand_fk_head', 'rhand_fk_head', 'gating_head'):
        setattr(heads, name, Mamba2RNNWithInit(getattr(heads, name), {'scan_impl': 'triton'}))

    def unexpected_scan(*args, **kwargs):
        pytest.fail('ThreePredictionHeads.step must dispatch the handwritten recurrence')

    monkeypatch.setattr('model.mamba2.mixer.scan', unexpected_scan)
    x = torch.randn(3, 7, 8, requires_grad=True)
    meta = torch.randn(3, 5, requires_grad=True)
    state = heads.initial_state(meta)
    for frame in x.unbind(1):
        y, state = heads.step(frame, state)
    assert y.shape == (3, 11)
    assert state[0][0][-1].shape == (3, 17) and state[2][0][-1].shape == (3, 12)
    y.square().mean().backward()
    assert x.grad[:, 0].abs().sum() > 0 and meta.grad.abs().sum() > 0
    assert all(p.grad is not None and p.grad.isfinite().all() for p in heads.parameters())


def test_autocast_projection_boundary():
    model = Mamba2RNNWithInit(RNNWithInit(12, 5, 16, 6, 1), {'scan_impl': 'torch'}).eval()
    x = torch.randn(2, 5, 12)
    meta = torch.randn(2, 6)
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        assert model.encode_input(x).dtype == torch.bfloat16
        seed = model.initial_state(meta)
        y, final = model.forward_with_state(x, state=seed)
        step, last = model.step(x[:, 0], seed)
    assert y.dtype == step.dtype == torch.bfloat16
    assert all(v.dtype == torch.float32 for v in seed + final + last)
    y.float().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_unit_kernel_has_empty_conv_state():
    mix = Mamba2Mixer(13, d_state=3, d_conv=1, scan_impl='torch')
    x = torch.randn(2, 3, 13)
    y, (conv, ssm) = mix(x, return_state=True)
    assert conv.shape == (2, mix.conv_dim, 0)
    _, state = mix(x[:, :-1], return_state=True)
    last, (_, ssm1) = mix.step(x[:, -1], state)
    close(last, y[:, -1], 'torch')
    close(ssm1, ssm, 'torch')
