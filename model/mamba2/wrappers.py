"""Drop-in RNNWithInit, RNN and batch-first GRU adapters for the SSD stack."""
import torch
from torch import nn

from model.rnn.base import RNN, RNNWithInit
from .mixer import Mamba2Stack


def _stack(width, layers, bidirectional, dropout, options, device):
    mixer_options = {k: v for k, v in options.items() if k != 'init_rank'}
    return Mamba2Stack(width, layers, bidirectional, dropout, **mixer_options).to(device=device)


def _replace_rnn(new, old, options):
    # Reuse only these three modules. Registering old (or an extra alias to a
    # child) would leave stale weights or duplicate keys in state_dict().
    new.linear1, new.linear2, new.dropout = old.linear1, old.linear2, old.dropout
    new.n_hidden, new.n_rnn_layer = old.n_hidden, old.n_rnn_layer
    new.num_directions = old.num_directions
    new.training = old.training
    new.rnn = _stack(old.n_hidden, old.n_rnn_layer, old.rnn.bidirectional,
                     old.dropout.p, options, old.linear1.weight.device).train(old.training)


class Mamba2RNN(RNN):
    def __init__(self, old, options):
        nn.Module.__init__(self)  # Never construct a throw-away LSTM.
        _replace_rnn(self, old, options)
        self.init_net = None

    def initial_state(self, x):
        """Explicit zero state, when a caller needs one instead of None."""
        shape = (self.n_rnn_layer * self.num_directions, x.shape[0])
        return (x.new_zeros((*shape, self.n_hidden), dtype=torch.float32),
                x.new_zeros((*shape, self.rnn.mixer_layout.state_size), dtype=torch.float32))


class Mamba2RNNWithInit(RNNWithInit):
    """The initializer seeds only SSM memory; the convolution and readout start at zero."""
    def __init__(self, old, options):
        nn.Module.__init__(self)
        _replace_rnn(self, old, options)
        self.init_rank = int(options.get('init_rank', 2))
        if self.init_rank <= 0:
            raise ValueError('init_rank must be positive')
        mixer = self.rnn.mixer_layout
        width = self.n_hidden
        n_factors = self.n_rnn_layer * self.num_directions * self.init_rank
        self.init_net = nn.Sequential(
            nn.Linear(old.init_net[0].in_features, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, n_factors * (mixer.d_inner + mixer.d_state)),
        ).to(device=old.linear1.weight.device).train(old.training)
        with torch.no_grad():
            self.init_net[-1].weight.mul_(0.1)
            self.init_net[-1].bias.mul_(0.1)

    def initial_state(self, x_init):
        mixer = self.rnn.mixer_layout
        slots = self.n_rnn_layer * self.num_directions
        batch = x_init.shape[0]
        with torch.autocast(device_type=x_init.device.type, enabled=False):
            factors = self.init_net(x_init.float()).reshape(batch, slots, self.init_rank, -1)
            a, b = factors.split((mixer.d_inner, mixer.d_state), dim=-1)
            # Contract rank first: no [B,L*D,r,inner,N] intermediate.
            ssm = a.transpose(-2, -1) @ b
            ssm = ssm.flatten(2).transpose(0, 1)
            conv = ssm.new_zeros(slots, batch, mixer.conv_size)
            return ssm.new_zeros(slots, batch, self.n_hidden), torch.cat((conv, ssm), dim=-1)


class Mamba2GRU(nn.Module):
    """GRU-shaped output and terminal h. The repository's GRUs start at zero."""
    def __init__(self, old, options):
        super().__init__()
        if not old.batch_first:
            raise ValueError('Mamba2GRU requires batch_first=True')
        self.input_size, self.hidden_size = old.input_size, old.hidden_size
        self.num_layers, self.bidirectional = old.num_layers, old.bidirectional
        self.batch_first, self.dropout = old.batch_first, old.dropout
        device = old.weight_ih_l0.device
        self.input_proj = nn.Linear(self.input_size, self.hidden_size).to(device=device)
        self.rnn = _stack(self.hidden_size, self.num_layers, self.bidirectional,
                          self.dropout, options, device)
        self.train(old.training)

    def forward(self, input, hx=None):
        if hx is not None:
            raise ValueError('Mamba2GRU accepts only zero initialization (hx=None)')
        output, (h, _) = self.rnn(self.input_proj(input))
        return output, h
