"""Training-only activation rematerialization must preserve the original BPTT graph."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mamba2.mixer import Mamba2Block
from model.mamba2.wrappers import Mamba2RNNWithInit
from model.rnn.base import RNNWithInit


def _compare(actual, expected):
    assert actual.isfinite().all() and expected.isfinite().all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4 * expected.abs().mean().item())


@pytest.mark.parametrize('closed_loop', [False, True], ids=['bidirectional-scan', 'ot-step'])
def test_checkpoint_matches_plain_dropout_bptt(closed_loop):
    torch.manual_seed(91)
    opts = dict(d_state=4, scan_impl='torch')

    def build(checkpointed):
        old = RNNWithInit(8, 4, 12, 5, 2, bidirectional=not closed_loop, dropout=0.35)
        return Mamba2RNNWithInit(old, dict(opts, activation_checkpoint=checkpointed)).train()

    plain, chk = build(False), build(True)
    chk.load_state_dict(plain.state_dict())
    inputs = torch.randn(3, 5, 8)
    meta = torch.randn(3, 5)

    def run(model):
        torch.manual_seed(99)  # match forward masks in both runs
        x = inputs.clone().requires_grad_()
        m = meta.clone().requires_grad_()
        seed = model.initial_state(m)
        seed[1].retain_grad()
        if closed_loop:
            state = seed
            feedback = 0
            ys = []
            for t in range(x.shape[1]):
                yt, state = model.step(x[:, t] + feedback, state)
                feedback = yt.repeat(1, 2) * 0.1
                ys.append(yt)
            y = torch.stack(ys, dim=1)
        else:
            y, state = model.forward_with_state(x, state=seed)
        loss = y.square().mean() + 0.01 * (state[0].square().mean() + state[1].square().mean())
        loss.backward()
        assert all(p.grad is not None for p in model.parameters())
        assert seed[1].grad is not None and m.grad.abs().sum() > 0
        return (y, *state, x.grad, m.grad, seed[1].grad, torch.rand(8),
                *(p.grad for p in model.parameters()))

    ref, result = run(plain), run(chk)
    assert len(ref) == len(result)
    for a, b in zip(result, ref):
        _compare(a, b)


@pytest.mark.parametrize('checkpointed,training,grad_enabled,replayed', [
    (False, True, True, False), (True, False, True, False),
    (True, True, False, False), (True, True, True, True),
])
def test_recompute_only_in_opted_in_grad_training(checkpointed, training, grad_enabled, replayed):
    # Both the input and seed are detached, as with a frozen upstream stage.
    # Recompute must still happen and all trainable block weights must get grads.
    torch.manual_seed(371)
    block = Mamba2Block(12, 0.2, activation_checkpoint=checkpointed, d_state=4, scan_impl='torch')
    block.train(training)
    calls = []
    hook = block.norm.register_forward_pre_hook(lambda *_: calls.append(1))
    x = torch.randn(3, 3, 12)
    with torch.set_grad_enabled(grad_enabled):
        y, _ = block(x, None)
        if grad_enabled:
            y.square().mean().backward()
            assert all(p.grad is not None and p.grad.isfinite().all() for p in block.parameters())
        else:
            assert not y.requires_grad
    hook.remove()
    assert len(calls) == (2 if replayed else 1)
