"""One-group SSD scan with per-example initial and final states."""
import torch
import torch.nn.functional as F


def _decay(log_a):
    """Entry (i,j) is exp(sum(log_a[j+1:i+1])) for j<=i, else zero."""
    size = log_a.shape[-1]
    pos = torch.arange(size, device=log_a.device)
    lower = pos[:, None] > pos
    terms = log_a[..., :, None].masked_fill(~lower, 0.)
    return terms.cumsum(-2).masked_fill(lower.T, -float('inf')).exp()


_CHUNK = 64
# Bound temporary pairwise decays to 32 MiB each in fp32. This is a slab of
# independent examples/chunks, not a change to the temporal chunk length.
_PAIRWISE_TILE_ELEMENTS = 8 * 1024 ** 2


def _local_product(log_a, cb, u):
    return (cb[:, None] * _decay(log_a)) @ u.transpose(1, 2)


def _local_blocks(log_a, cb, u):
    batch, k, h, q = log_a.shape
    p = u.shape[-1]
    slab = max(1, _PAIRWISE_TILE_ELEMENTS // (h * q * q))
    a = log_a.reshape(batch*k, h, q)
    cb = cb.reshape(batch*k, q, q)
    u = u.reshape(batch*k, q, h, p)
    if batch*k <= slab:
        local = _local_product(a, cb, u)
    else:
        from torch.utils.checkpoint import checkpoint
        parts = []
        for aa, cc, uu in zip(a.split(slab), cb.split(slab), u.split(slab)):
            # Recompute local decays in backward rather than saving every
            # slab's [slab,h,64,64] matrices. Non-reentrant supports grad().
            if torch.is_grad_enabled() and any(v.requires_grad for v in (aa, cc, uu)):
                out = checkpoint(_local_product, aa, cc, uu, use_reentrant=False,
                                 preserve_rng_state=False)
            else:
                out = _local_product(aa, cc, uu)
            parts.append(out)
        local = torch.cat(parts, dim=0)
    return local.reshape(batch, k, h, q, p).transpose(2, 3)


def _torch_scan(x, dt, A, B, C, D, initial_state):
    # The exact backend uses IEEE fp32 batched matmuls throughout (incl. bwd).
    if x.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("scan_impl='torch' requires torch.backends.cuda.matmul.allow_tf32=False")
    batch, length, heads, p = x.shape
    n = B.shape[-1]
    q = _CHUNK
    pad = -length % q
    k = (length + pad) // q
    def blocks(v):
        if pad:
            v = torch.cat((v, v.new_zeros((batch, pad, *v.shape[2:]))), dim=1)
        return v.reshape(batch, k, q, *v.shape[2:])

    # Padding dt with zero makes the extra frames identity state transitions.
    u = blocks(x * dt.unsqueeze(-1))                             # b,k,q,h,p
    log_a = blocks(dt * A).transpose(-1, -2)                     # b,k,h,q
    b, c = blocks(B), blocks(C)                                  # b,k,q,n
    prefix = log_a.cumsum(-1)

    # Diagonal blocks: contract state dimension before heads (one B/C group).
    cb = c @ b.transpose(-1, -2)                                 # b,k,q,q
    y_local = _local_blocks(log_a, cb, u)                         # b,k,q,h,p

    # Block-end contributions: decay each input to its own block boundary.
    tail = log_a[..., 1:]
    suffix = F.pad(tail.flip((-1,)).cumsum(-1).flip((-1,)), (0, 1))
    writes = torch.einsum('bklhp,bkln->bkhpn', u * suffix.exp().transpose(-1, -2).unsqueeze(-1), b)
    state = writes.new_zeros(batch, heads, p, n) if initial_state is None else initial_state
    # One affine recurrence per 64 frames. Never construct a k-by-k decay
    # matrix: total work and memory grow linearly with the number of chunks.
    starts = []
    transitions = prefix[..., -1].exp()
    for decay, write in zip(transitions.unbind(1), writes.unbind(1)):
        starts.append(state)
        state = decay[..., None, None] * state + write
    y_prior = torch.einsum('bkln,bkhpn->bklhp', c, torch.stack(starts, dim=1))
    y = y_local + y_prior * prefix.exp().transpose(-1, -2).unsqueeze(-1)
    y = y.reshape(batch, k*q, heads, p)[:, :length] + D[:, None] * x
    return y, state


def scan(x, dt, A, B, C, D, initial_state=None, scan_impl='triton'):
    """Scan x[b,t,h,p] with post-softplus dt[b,t,h], A/D[h], B/C[b,t,n].

    s_t = exp(dt_t A) s_{t-1} + dt_t x_t B_t^T. Return s_t C_t + D x_t
    and s_last[b,h,p,n]; the optional initial state uses the same layout.
    Both backends compute in fp32, regardless of caller autocast state.
    """
    if x.ndim != 4 or x.shape[1] < 1:
        raise ValueError('x must have shape [batch, time>=1, heads, headdim]')
    batch, length, heads, p = x.shape
    if (dt.shape != (batch, length, heads) or A.shape != (heads,) or D.shape != (heads,)
            or B.ndim != 3 or B.shape[:2] != (batch, length) or C.shape != B.shape):
        raise ValueError('Invalid shape for SSD dt/A/B/C/D; see scan()')
    if initial_state is not None and initial_state.shape != (batch, heads, p, B.shape[-1]):
        raise ValueError('initial_state must have shape [batch, heads, headdim, d_state]')
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, dt, A, B, C, D = (v.float() for v in (x, dt, A, B, C, D))
        initial_state = None if initial_state is None else initial_state.float()
        if scan_impl == 'torch':
            return _torch_scan(x, dt, A, B, C, D, initial_state)
        if scan_impl != 'triton':
            raise ValueError("scan_impl must be 'triton' or 'torch'")
        if not x.is_cuda:
            raise ValueError("scan_impl='triton' requires CUDA; select 'torch' on CPU")
        from .ops import mamba_chunk_scan_combined
        return mamba_chunk_scan_combined(x, dt, A, B.unsqueeze(2), C.unsqueeze(2),
                                        chunk_size=64, D=D, initial_states=initial_state,
                                        dt_softplus=False, return_final_states=True)
