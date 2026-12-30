"""Opt-in OT ablation helpers; default checkpoints retain their original keys."""
import torch
from torch import nn

from .base import RNNWithInit


def register_ot_ablation(module, cfg):
    per_hand = bool(getattr(cfg, 'object_trans_per_hand_heads', False))
    fusion = str(getattr(cfg, 'object_trans_v2_fusion', 'closed_form'))
    static = bool(getattr(cfg, 'object_trans_static_candidate', True))
    oracle = bool(getattr(cfg, 'ot_train_oracle_contact', False))
    three_heads = bool(getattr(cfg, 'object_trans_three_heads', False))
    per_hand_biclose = bool(getattr(cfg, 'object_trans_per_hand_biclose', False))
    small_gate = any(getattr(cfg, key, None) is not None for key in
                     ('object_trans_gate_hidden_dim', 'object_trans_gate_num_layers'))
    if fusion not in ('closed_form', 'learned'):
        raise ValueError('object_trans_v2_fusion must be closed_form or learned')
    if (per_hand or three_heads or fusion != 'closed_form' or not static) and type(module).__name__ != 'V2ObjectTransModule':
        raise ValueError('Per-hand heads and v2 fusion ablations require object_trans_arch=v2')
    # Independent heads: closed-form fusion keeps only the two FK heads (no gate
    # head); learned fusion adds a gate head with one logit per candidate (three,
    # or four when the static candidate is kept).
    if three_heads and per_hand:
        raise ValueError('Three independent heads require no per-hand isolation')
    if three_heads and any(bool(getattr(cfg, key, False)) for key in ('object_trans_grasp_latent', 'object_trans_bigrasp')):
        raise ValueError('Three independent heads do not support grasp latent or bigrasp')
    if per_hand_biclose and not (per_hand and bool(getattr(cfg, 'object_trans_bimanual_closure', False))):
        raise ValueError('Per-hand biclose requires independent hands and bimanual closure')
    # The biclose pair gate reads the predictor's hidden state; a custom-size
    # gate head can only be combined with biclose when the pair gate reads the
    # (predictor-width) mean of the two FK heads instead.
    fk_context = bool(getattr(cfg, 'object_trans_biclose_fk_context', False))
    if fk_context and not (three_heads and bool(getattr(cfg, 'object_trans_bimanual_closure', False))):
        raise ValueError('object_trans_biclose_fk_context requires three heads and biclose')
    if small_gate and (not three_heads or fusion != 'learned'
                       or (bool(getattr(cfg, 'object_trans_bimanual_closure', False)) and not fk_context)):
        raise ValueError('Custom gate dimensions require three heads with learned fusion and without biclose')
    if small_gate and any(getattr(cfg, key, None) is not None and int(getattr(cfg, key)) < 1
                         for key in ('object_trans_gate_hidden_dim', 'object_trans_gate_num_layers')):
        raise ValueError('Gate dimensions must be positive')
    if per_hand:
        forbidden = ('object_trans_state_feedback',
                     'object_trans_forearm_obj_rotation', 'object_trans_grasp_latent', 'object_trans_bigrasp')
        if (any(bool(getattr(cfg, key, False)) for key in forbidden) or fusion != 'closed_form'
                or (bool(getattr(cfg, 'object_trans_bimanual_closure', False)) and not per_hand_biclose)):
            raise ValueError('Per-hand heads require open-loop independent hands and closed-form fusion')
    if not static and str(getattr(cfg, 'object_trans_static_gate', 'none')).lower() not in ('none', 'false'):
        raise ValueError('Disabling the static candidate also requires object_trans_static_gate=none')
    module.ot_ablation_code = (int(per_hand) + 2 * int(fusion == 'learned') + 4 * int(not static)
                              + 8 * int(oracle) + 16 * int(three_heads)
                              + 32 * int(per_hand_biclose) + 64 * int(small_gate)
                              + 128 * int(fk_context))
    if module.ot_ablation_code:
        module.register_buffer('_ot_ablation_code', torch.tensor(module.ot_ablation_code, dtype=torch.int64))


def validate_ot_ablation(module, state_dict, prefix=''):
    marker = state_dict.get(prefix + '_ot_ablation_code')
    code = 0 if marker is None else (int(marker.item()) if isinstance(marker, torch.Tensor) and marker.numel() == 1 else -1)
    if code != module.ot_ablation_code:
        raise ValueError('OT ablation checkpoint code %s does not match configured code %s' % (code, module.ot_ablation_code))
    expected_frame_t = getattr(module, '_refine_coord_frame_code', None)
    expected_frame = int(expected_frame_t.item()) if isinstance(expected_frame_t, torch.Tensor) else 0
    ckpt_frame_t = state_dict.get(prefix + '_refine_coord_frame_code')
    ckpt_frame = 0 if ckpt_frame_t is None else (
        int(ckpt_frame_t.item()) if isinstance(ckpt_frame_t, torch.Tensor) and ckpt_frame_t.numel() == 1 else -1
    )
    if ckpt_frame != expected_frame:
        raise ValueError(
            'OT refine_coord_frame checkpoint code %s does not match configured code %s (%r)'
            % (ckpt_frame, expected_frame, getattr(module, 'refine_coord_frame', 'world'))
        )


class OTCheckpointFlags:
    """Enforce flags even when an external loader requests strict=False."""
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        try:
            validate_ot_ablation(self, state_dict, prefix)
        except ValueError as exc:
            error_msgs.append(str(exc))
            return
        return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                            missing_keys, unexpected_keys, error_msgs)


class ThreePredictionHeads(nn.Module):
    """Independent left FK, right FK and gate RNNs with full v2 observations.

    All three heads retain the shared predictor's input/init features, including
    the feedback embedding added by the causal scan. This splits parameters and
    temporal states without imposing the no_closedloop input-isolation ablation.
    The gate's temporal state also supplies the biclose pair-gate context.

    ``gate_count=0`` (closed-form fusion) keeps only the two FK heads; the
    biclose pair gate then reads the mean of their top hidden states.
    """
    def __init__(self, n_input, n_init, n_hidden, n_rnn_layer, dropout, length_bias,
                 gate_hidden=None, gate_layers=None, gate_count=3):
        super().__init__()
        self.n_hidden, self.n_rnn_layer = n_hidden, n_rnn_layer
        self.gate_count = int(gate_count)
        names = [('lhand_fk_head', 4), ('rhand_fk_head', 4)]
        if self.gate_count:
            names.append(('gating_head', self.gate_count))
        for name, count in names:
            hidden = int(gate_hidden) if name == 'gating_head' and gate_hidden is not None else n_hidden
            layers = int(gate_layers) if name == 'gating_head' and gate_layers is not None else n_rnn_layer
            setattr(self, name, RNNWithInit(n_input, count, hidden, n_init,
                                           layers, bidirectional=False, dropout=dropout))
        with torch.no_grad():
            self.lhand_fk_head.linear2.bias[3] = length_bias
            self.rhand_fk_head.linear2.bias[3] = length_bias

    @property
    def heads(self):
        if self.gate_count:
            return (self.lhand_fk_head, self.rhand_fk_head, self.gating_head)
        return (self.lhand_fk_head, self.rhand_fk_head)

    @property
    def init_net(self):
        return (self.gating_head if self.gate_count else self.lhand_fk_head).init_net

    def initial_state(self, x_init):
        return tuple(head.initial_state(x_init) for head in self.heads)

    def forward_with_state(self, x, x_init=None, state=None):
        if state is None:
            if x_init is None:
                raise ValueError('Three heads require x_init or state')
            state = self.initial_state(x_init)
        pairs = [head.forward_with_state(x, state=state[i]) for i, head in enumerate(self.heads)]
        return torch.cat([pair[0] for pair in pairs], dim=-1), tuple(pair[1] for pair in pairs)

    def step(self, x, state):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError('Three-head step expects a single frame')
        output, state = self.forward_with_state(x, state=state)
        return output[:, 0], state

    def forward(self, inputs, _=None):
        return self.forward_with_state(inputs[0], x_init=inputs[1])[0]


class PerHandGraspHeads(nn.Module):
    """Two isolated RNNs with the shared predictor's stateful call interface.

    Inputs end in hand-major quantiles [Lq10,Lq50,Lq90,Rq10,Rq50,Rq90].
    State is a pair of (h,c) pairs; neither head receives the opposite hand.
    """
    def __init__(self, obj_imu_dim, imu_dim, n_hidden, n_rnn_layer, dropout, length_bias):
        super().__init__()
        self.obj_imu_dim, self.imu_dim = obj_imu_dim, imu_dim
        self.n_hidden, self.n_rnn_layer = n_hidden, n_rnn_layer
        self.heads = nn.ModuleList([
            RNNWithInit(obj_imu_dim + 6 + 2 + 3 + imu_dim + 3, 4, n_hidden, 8,
                        n_rnn_layer, bidirectional=False, dropout=dropout) for _ in range(2)
        ])
        with torch.no_grad():
            for head in self.heads:
                head.linear2.bias[3] = length_bias

    @property
    def init_net(self):
        # Metadata access refers to one head; parameters remain under heads.*.
        return self.heads[0].init_net

    @property
    def linear2(self):
        return self.heads[0].linear2

    def hand_input(self, x, side):
        contact = self.obj_imu_dim + 6
        hand = contact + 3 + side * (3 + self.imu_dim)
        lb = contact + 3 + 2 * (3 + self.imu_dim) + side * 3
        return torch.cat((x[..., :contact], x[..., contact + side:contact + side + 1],
                          x[..., contact + 2:contact + 3], x[..., hand:hand + 3 + self.imu_dim],
                          x[..., lb:lb + 3]), dim=-1)

    @staticmethod
    def hand_init(x, side):
        return torch.cat((x[..., side * 4:side * 4 + 4], x[..., 8 + side:9 + side],
                          x[..., 11 + side * 3:14 + side * 3]), dim=-1)

    def initial_state(self, x_init):
        return tuple(head.initial_state(self.hand_init(x_init, i)) for i, head in enumerate(self.heads))

    def forward_with_state(self, x, x_init=None, state=None):
        if state is None:
            if x_init is None:
                raise ValueError('Per-hand heads require x_init or state')
            state = self.initial_state(x_init)
        pairs = [head.forward_with_state(self.hand_input(x, i), state=state[i]) for i, head in enumerate(self.heads)]
        return torch.cat([p[0] for p in pairs], dim=-1), tuple(p[1] for p in pairs)

    def step(self, x, state):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError('Per-hand step expects a single frame')
        y, state = self.forward_with_state(x, state=state)
        return y[:, 0], state

    def forward(self, inputs, _=None):
        return self.forward_with_state(inputs[0], x_init=inputs[1])[0]
