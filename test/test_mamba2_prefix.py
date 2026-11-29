"""Numerical acceptance gate for OT's batched teacher-forced prefix.

The two passes start independently, with no shared publication history. Both use
identical published BEHAVE HP/VC weights (so the upstream inputs are realistic)
and the same freshly initialized full-size Mamba OT. The reference sets only
fast_known_prefix=False: in particular, scan_end and lookahead do not change.

CPU: python -m pytest -s -q test/test_mamba2_prefix.py
Kernel: IMUHOI_MAMBA2_TEST_BACKEND=triton python -m pytest -s -q test/test_mamba2_prefix.py
"""
from unittest.mock import patch

import pytest
import torch

from test_mamba2_integration import (
    CKPTS, SEQUENCE, V2ObjectTransModule, build_model_input_dict, config,
    integration_backend, load_checkpoint, real_batch,
)
from model.rnn.imuhoi_model import IMUHOIModel

LONG_SEQUENCE = SEQUENCE.with_name('Date02_Sub02_monitor_move2.pt')
LOOKAHEAD = 10


@pytest.mark.parametrize('width', [60, 240])
def test_real_sequence_fast_prefix(width):
    if not LONG_SEQUENCE.is_file() or not all(p.is_file() for p in CKPTS.values()):
        pytest.skip('published BEHAVE checkpoints and corpus required')
    device, impl = integration_backend()
    torch.manual_seed(42)
    dev = torch.device(device)
    upstream_cfg = config(device)
    pipeline = IMUHOIModel(upstream_cfg, dev)
    load_checkpoint(pipeline.human_pose_module, CKPTS['hp'], dev, strict=True)
    load_checkpoint(pipeline.velocity_contact_module, CKPTS['vc'], dev, strict=True)
    ot = V2ObjectTransModule(config(device, impl))
    pipeline.object_trans_module = ot
    pipeline.to(dev).eval()
    assert not any(isinstance(m, (torch.nn.LSTM, torch.nn.GRU)) for m in ot.modules())
    assert ot.SUPPORTS_FAST_KNOWN_PREFIX and ot.fk_filter_enabled
    batch = real_batch(upstream_cfg, full_sequence=True, sequence=LONG_SEQUENCE)
    data = build_model_input_dict(batch, upstream_cfg, dev, add_noise=False)
    source_length = data['human_imu'].shape[1]
    assert source_length >= 600 + LOOKAHEAD
    n_publish = source_length - LOOKAHEAD
    expected_calls = n_publish - width
    calls = []
    batched_prefix = ot._batched_known_prefix

    def counted(context, state, known_pos, known_weights, prefix_len, **kwargs):
        calls.append(prefix_len)
        return batched_prefix(context, state, known_pos, known_weights, prefix_len, **kwargs)

    def rollout():
        return pipeline.inference(data, inference_mode='online', online_window=width,
                                  online_lookahead=LOOKAHEAD, online_chunk=8)['pred_obj_trans']

    original = ot.forward
    sequential_calls = []

    def no_fast_prefix(*args, **kwargs):
        if kwargs.get('fast_known_prefix'):
            sequential_calls.append(kwargs['scan_end'])
            kwargs['fast_known_prefix'] = False
        return original(*args, **kwargs)

    with torch.inference_mode(), patch.object(ot, '_batched_known_prefix', counted):
        fast = rollout()
        assert calls == [width - 1] * expected_calls, (len(calls), expected_calls)
        calls.clear()
        with patch.object(ot, 'forward', no_fast_prefix):
            sequential = rollout()
        assert not calls
        assert sequential_calls == [width] * expected_calls
    assert fast.shape == sequential.shape == (1, n_publish, 3)
    err = (fast - sequential).abs()
    assert torch.isfinite(err).all()
    worst = err.amax(dim=-1).flatten().argmax().item()
    print(f'{LONG_SEQUENCE.stem}, {impl}, W={width}, {n_publish} published frames, '
          f'{expected_calls} batched prefixes, max diff {err.max().item():.8g} m at frame {worst}',
          flush=True)
    assert err.max().item() <= 1e-3
