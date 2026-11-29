"""Single-group Mamba-2 mixer and residual stack with explicit causal state."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .ot_scan_checkpoint import IN_OT_SEGMENT
from .scan import scan


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight


class Mamba2Mixer(nn.Module):
    """The native state is (pre-conv history [B,C,K-1], SSM [B,h,p,N])."""

    def __init__(self, d_model, d_state=16, headdim=16, d_conv=4,
                 inner_mult=8 / 3, scan_impl="triton"):
        super().__init__()
        if min(d_model, d_state, headdim, d_conv, inner_mult) <= 0:
            raise ValueError("Mamba-2 widths and convolution length must be positive")
        if scan_impl not in ("torch", "triton"):
            raise ValueError("scan_impl must be 'torch' or 'triton'")
        self.d_model = d_model
        self.d_inner = max(16, 16 * round(inner_mult * d_model / 16))
        if self.d_inner % headdim:
            raise ValueError(f"Rounded d_inner={self.d_inner} is not divisible by headdim={headdim}")
        self.d_state = d_state
        self.d_conv = d_conv
        self.headdim = headdim
        self.nheads = self.d_inner // headdim
        self.conv_dim = self.d_inner + 2 * d_state
        self.scan_impl = scan_impl

        self.in_proj = nn.Linear(d_model, self.d_inner + self.conv_dim + self.nheads, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, d_conv, groups=self.conv_dim)
        dt = torch.empty(self.nheads).uniform_(math.log(1e-3), math.log(1e-1)).exp().clamp_min(1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        self.A_log = nn.Parameter(torch.empty(self.nheads).uniform_(1, 16).log())
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    @property
    def conv_size(self):
        return self.conv_dim * (self.d_conv - 1)

    @property
    def state_size(self):
        return self.conv_size + self.d_inner * self.d_state

    def unpack_state(self, packed):
        batch = packed.shape[0]
        conv, ssm = packed.split((self.conv_size, self.d_inner * self.d_state), dim=-1)
        return (conv.reshape(batch, self.conv_dim, self.d_conv - 1),
                ssm.reshape(batch, self.nheads, self.headdim, self.d_state))

    @staticmethod
    def pack_state(state):
        conv, ssm = state
        return torch.cat((conv.flatten(1), ssm.flatten(1)), dim=1)

    def _project(self, u):
        z, xbc, dt = self.in_proj(u).split((self.d_inner, self.conv_dim, self.nheads), dim=-1)
        return z, xbc, F.softplus(dt + self.dt_bias)

    def _split_xbc(self, xbc):
        x, b, c = F.silu(xbc).split((self.d_inner, self.d_state, self.d_state), dim=-1)
        return x.unflatten(-1, (self.nheads, self.headdim)), b, c

    def _output(self, y, z):
        return self.out_proj(self.norm(y.flatten(-2) * F.silu(z)))

    def _history(self, state, xbc):
        if state is None:
            return xbc.new_zeros(xbc.shape[0], self.conv_dim, self.d_conv - 1), None
        return state[0].float(), state[1].float()

    def _step(self, u, state):
        """One differentiable SSD update; no mutation of previous states."""
        z, xbc, dt = self._project(u)
        conv, ssm = self._history(state, xbc)
        window = torch.cat((conv, xbc.unsqueeze(-1)), dim=-1)
        xbc = (window * self.conv1d.weight[:, 0]).sum(dim=-1) + self.conv1d.bias
        x, b, c = self._split_xbc(xbc)
        dx = (dt.unsqueeze(-1) * x).unsqueeze(-1)
        if ssm is None:
            ssm = dx * b[:, None, None, :]
        else:
            decay = torch.exp(-dt * self.A_log.exp())
            ssm = torch.addcmul(ssm * decay[:, :, None, None], dx, b[:, None, None, :])
        y = torch.einsum('bhpn,bn->bhp', ssm, c) + self.D[:, None] * x
        return self._output(y, z), (window[..., 1:], ssm)

    def step(self, u_t, state=None):
        if u_t.ndim != 2:
            raise ValueError("Mamba2Mixer.step expects [B,H]")
        with torch.autocast(device_type=u_t.device.type, enabled=False):
            return self._step(u_t.float(), state)

    def forward(self, u, state=None, return_state=False):
        if u.ndim != 3 or u.shape[1] == 0:
            raise ValueError("Mamba2Mixer.forward expects [B,T>=1,H]")
        with torch.autocast(device_type=u.device.type, enabled=False):
            u = u.float()
            # ThreePredictionHeads.step calls forward_with_state with T=1. Do
            # not dispatch it to the sequence scan, even with a Triton config.
            if u.shape[1] == 1:
                y, final = self._step(u[:, 0], state)
                y = y.unsqueeze(1)
            else:
                z, xbc, dt = self._project(u)
                conv, ssm = self._history(state, xbc)
                window = torch.cat((conv, xbc.transpose(1, 2)), dim=-1)
                x, b, c = self._split_xbc(self.conv1d(window).transpose(1, 2))
                y, ssm = scan(x, dt, -self.A_log.exp(), b, c, self.D, ssm, self.scan_impl)
                y = self._output(y, z)
                final = (window[..., u.shape[1]:], ssm)
        return (y, final) if return_state else y


class Mamba2Block(nn.Module):
    def __init__(self, d_model, dropout, activation_checkpoint=False, **options):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.mixer = Mamba2Mixer(d_model, **options)
        self.dropout = nn.Dropout(dropout)
        self.activation_checkpoint = activation_checkpoint

    def _residual(self, x, state):
        y, state = self.mixer(self.norm(x), state, return_state=True)
        return x + self.dropout(y), state

    def forward(self, x, state):
        if (self.activation_checkpoint and self.training and torch.is_grad_enabled()
                and not (x.shape[1] == 1 and IN_OT_SEGMENT.get())):
            # Non-reentrant checkpointing on torch 1.13 tracks the nested state
            # and parameter grads even when x and the seed are both detached.
            return checkpoint(self._residual, x, state, use_reentrant=False, preserve_rng_state=True)
        return self._residual(x, state)


class Mamba2Stack(nn.Module):
    """Independent stacks per direction, with an LSTM-shaped state boundary.

    h is an observable, not the SSM memory. Its top entry is the final
    normalized feature (the input to the decoder / bimanual closure gate).
    c is sufficient for continuation; slots are layer-major, direction-minor.
    """

    def __init__(self, hidden_size, num_layers, bidirectional, dropout, **options):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.stacks = nn.ModuleList(nn.ModuleList(
            Mamba2Block(hidden_size, dropout, **options) for _ in range(num_layers)
        ) for _ in range(self.num_directions))
        self.final_norms = nn.ModuleList(RMSNorm(hidden_size) for _ in self.stacks)

    @property
    def mixer_layout(self):
        # A property rather than a second registered reference to this module.
        return self.stacks[0][0].mixer

    def forward(self, x, state=None):
        if x.ndim != 3 or x.shape[1] == 0:
            raise ValueError("Mamba2Stack expects [B,T>=1,H]")
        slots = self.num_directions * self.num_layers
        packed = None
        if state is not None:
            h, packed = state
            if (h.shape != (slots, x.shape[0], self.hidden_size) or
                    packed.shape != (slots, x.shape[0], self.mixer_layout.state_size)):
                raise ValueError("Mamba2Stack state must be (h[L*D,B,H], c[L*D,B,S])")
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            outputs, hidden, memory = [], [None] * slots, [None] * slots
            for direction, (blocks, norm) in enumerate(zip(self.stacks, self.final_norms)):
                seq = x if direction == 0 else x.flip((1,))
                for layer, block in enumerate(blocks):
                    slot = layer * self.num_directions + direction
                    initial = None if packed is None else block.mixer.unpack_state(packed[slot])
                    seq, final = block(seq, initial)
                    if layer == self.num_layers - 1:
                        seq = norm(seq)
                    hidden[slot] = seq[:, -1]
                    memory[slot] = block.mixer.pack_state(final)
                outputs.append(seq if direction == 0 else seq.flip((1,)))
            y = outputs[0] if self.num_directions == 1 else torch.cat(outputs, dim=-1)
            return y, (torch.stack(hidden), torch.stack(memory))
