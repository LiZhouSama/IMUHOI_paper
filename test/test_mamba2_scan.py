"""Numerical contract for both SSD implementations, independent of mixer code."""
import math

import pytest
import torch
import torch.nn.functional as F

from model.mamba2.scan import scan


def reference(x, dt, A, B, C, D, s):
    out = []
    for t in range(x.shape[1]):
        u = x[:, t] * dt[:, t, :, None]
        s = ((dt[:, t] * A).exp()[:, :, None, None] * s
             + u[..., None] * B[:, t, None, None, :])
        out.append((s * C[:, t, None, None, :]).sum(-1) + D[:, None] * x[:, t])
    return torch.stack(out, dim=1), s


def inputs(t, device):
    g = torch.Generator(device=device).manual_seed(531)
    def randn(*dims):
        return torch.randn(*dims, device=device, generator=g)
    b, h, p, n = 2, 4, 16, 16
    return [v.requires_grad_() for v in (
        randn(b, t, h, p), F.softplus(randn(b, t, h)*.5 - 3.),
        -torch.linspace(0., math.log(16), h, device=device).exp(),
        randn(b, t, n)*.5, randn(b, t, n)*.5,
        torch.ones(h, device=device), randn(b, h, p, n)*.5)]


def check(actual, ref, tol, name):
    error = (actual - ref).abs().max().item()
    scale = ref.abs().mean().item()
    assert error <= tol * scale, f'{name}: max abs diff {error:g} > {tol:g} * mean abs ref {scale:g}'


@pytest.mark.parametrize('impl', ['torch', 'triton'])
@pytest.mark.parametrize('length', [60, 70, 240, 250])
def test_scan_values_and_gradients(impl, length):
    device = 'cuda' if impl == 'triton' else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('Triton needs CUDA')
    values = inputs(length, device)
    if impl == 'triton':
        # Isolate the two comparisons: exact torch vs independent step loop
        # above, and the vendored kernel vs exact torch (including final VJP).
        from model.mamba2.ops.precision import DOT_PRECISION
        ref = scan(*values, scan_impl='torch')
        tf32 = DOT_PRECISION == 'tf32'
    else:
        ref = reference(*values)
        tf32 = False
    result = scan(*values, scan_impl=impl)
    for name, v, r in zip(('y', 'final_state'), result, ref):
        check(v, r, .01 if tf32 else 1e-4, name)
    # Random independent upstream gradients for both outputs; a y-only loss
    # would miss disconnected final states in training with window prefixes.
    g = torch.Generator(device=device).manual_seed(113)
    vjp = tuple(torch.randn(y.shape, generator=g, device=device) for y in ref)
    grads = torch.autograd.grad(result, values, vjp)
    exact = torch.autograd.grad(ref, values, vjp)
    for name, v, r in zip(('x', 'dt', 'A', 'B', 'C', 'D', 'initial_state'), grads, exact):
        check(v, r, .05 if tf32 else 1e-4, 'grad ' + name)


def test_scan_zero_init_single_frame_and_autocast():
    x, dt, A, B, C, D, state = inputs(1, 'cpu')
    ref = reference(x, dt, A, B, C, D, torch.zeros_like(state))
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        y, final = scan(x, dt, A, B, C, D, scan_impl='torch')
    for v, r in zip((y, final), ref):
        assert v.dtype == torch.float32
        check(v, r, 1e-4, 'zero init')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Triton needs CUDA')
def test_wide_decay_gradient_tile(monkeypatch):
    """Exercise the wide tile even when the tuner happens to prefer square tiles."""
    from model.mamba2.ops.precision import DOT_PRECISION
    from model.mamba2.ops.ssd_chunk_scan import _chunk_scan_bwd_ddAcs_stable_kernel as kernel
    config = next(c for c in kernel.configs if c.kwargs == {'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 128})
    monkeypatch.setattr(kernel, 'configs', [config])
    values = inputs(70, 'cuda')
    exact = scan(*values, scan_impl='torch')
    out = scan(*values, scan_impl='triton')
    dt = values[1]
    vjp = tuple(r.detach() for r in exact)
    got, = torch.autograd.grad(out, dt, vjp)
    ref, = torch.autograd.grad(exact, dt, vjp)
    check(got, ref, .05 if DOT_PRECISION == 'tf32' else 1e-4, 'wide tile dt gradient')
