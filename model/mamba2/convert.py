"""Opt-in recurrent-core conversion at the end of stage construction."""
from collections.abc import Mapping
from functools import partial

import torch
from torch import nn

from model.rnn.base import RNN, RNNWithInit


DEFAULTS = dict(d_state=16, headdim=16, d_conv=4, inner_mult=8 / 3,
                init_rank=2, scan_impl="triton", activation_checkpoint=False)
_MARKER = "_recurrent_core_mamba2"


def _require_marker(state_dict, prefix):
    value = state_dict.get(prefix + _MARKER)
    if not isinstance(value, torch.Tensor) or value.shape != () or value.item() != 1:
        raise ValueError(f"Expected a Mamba-2 checkpoint with marker {prefix + _MARKER!r}; "
                         "an LSTM checkpoint is not compatible.")


def _validate_checkpoint(state_dict, original):
    prefix = "module." if "module." + _MARKER in state_dict else ""
    _require_marker(state_dict, prefix)
    if original is not None:
        original(state_dict)


def _on_load(state_dict, prefix, *args):
    _require_marker(state_dict, prefix)


def apply_recurrent_core(module, cfg):
    """Replace registered recurrent children in place; keep outer projections intact."""
    core = str(getattr(cfg, "recurrent_core", "lstm")).lower()
    if core == "lstm":
        return module
    if core != "mamba2":
        raise ValueError(f"Unknown recurrent_core {core!r}; expected 'lstm' or 'mamba2'")
    options = getattr(cfg, "mamba2", {})
    if not isinstance(options, Mapping) or set(options).difference(DEFAULTS):
        raise ValueError(f"mamba2 must be a mapping with keys from {tuple(DEFAULTS)}")
    options = dict(DEFAULTS, **options)
    if options['scan_impl'] not in ('torch', 'triton'):
        raise ValueError("mamba2.scan_impl must be 'torch' or 'triton'")
    if _MARKER in module._buffers:
        raise ValueError("Recurrent cores have already been converted")

    # V3 replaces the v2 predictor *after* super().__init__ returns. Converting
    # it here would mark an incomplete mix of backbones as a Mamba checkpoint.
    from model.rnn.object_trans_v2 import V2ObjectTransModule
    if isinstance(module, V2ObjectTransModule) and type(module) is not V2ObjectTransModule:
        raise ValueError("Mamba-2 conversion supports OT v2, not a v2 subclass")

    from .wrappers import Mamba2GRU, Mamba2RNN, Mamba2RNNWithInit

    # Use the registration map, not named_children (which deduplicates). An
    # aliased module must stay aliased; list and dict modules use the same map.
    converted = {}

    def visit(parent):
        for name, child in list(parent._modules.items()):
            if child is None:
                continue
            if child in converted:
                replacement = converted[child]
            elif isinstance(child, RNNWithInit):
                replacement = Mamba2RNNWithInit(child, options)
            elif isinstance(child, RNN):
                replacement = Mamba2RNN(child, options)
            elif isinstance(child, nn.GRU):
                replacement = Mamba2GRU(child, options)
            else:
                visit(child)
                replacement = child
            converted[child] = replacement
            if replacement is not child:
                setattr(parent, name, replacement)

    visit(module)
    remaining = [name for name, child in module.named_modules() if isinstance(child, (nn.LSTM, nn.GRU))]
    if remaining:
        raise ValueError(f"Unconverted recurrent modules: {remaining}")
    module.register_buffer(_MARKER, torch.tensor(1, dtype=torch.int64))
    # The repo loader validates before its strict=False shape filter. Preserve
    # its original stage validator, and also defend direct/nested torch loads.
    original = getattr(module, "validate_checkpoint_state_dict", None)
    module.validate_checkpoint_state_dict = partial(_validate_checkpoint, original=original)
    module._register_load_state_dict_pre_hook(_on_load)
    return module
