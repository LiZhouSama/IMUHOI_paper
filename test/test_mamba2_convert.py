"""Converter behavior independent of the published weights / corpus."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from model.mamba2 import apply_recurrent_core
from model.rnn.base import RNN


def test_aliases_and_nested_strict_false():
    core = RNN(3, 5, 16)
    stage = nn.ModuleDict({'seq': nn.ModuleList([core]), 'alias': core})
    pipeline = nn.Sequential(stage)
    original = pipeline.state_dict()
    cfg = SimpleNamespace(recurrent_core='mamba2', mamba2={'scan_impl': 'torch'})
    apply_recurrent_core(stage, cfg)
    assert stage['seq'][0] is stage['alias']
    assert stage['alias'].linear2.weight is core.linear2.weight
    with pytest.raises(ValueError, match='Mamba-2'):
        pipeline.load_state_dict(original, strict=False)
    current = pipeline.state_dict()
    pipeline.load_state_dict(current, strict=True)
    current['0._recurrent_core_mamba2'] = torch.tensor(0)
    with pytest.raises(ValueError, match='Mamba-2'):
        pipeline.load_state_dict(current, strict=False)


def test_lstm_default_and_unknown_core():
    core = nn.Sequential(RNN(3, 5, 16))
    params = list(core.parameters())
    assert apply_recurrent_core(core, SimpleNamespace()) is core
    assert all(a is b for a, b in zip(params, core.parameters()))
    assert isinstance(core[0].rnn, nn.LSTM)
    assert '_recurrent_core_mamba2' not in core.state_dict()
    with pytest.raises(ValueError, match='recurrent_core'):
        apply_recurrent_core(core, SimpleNamespace(recurrent_core='mamba'))
