"""Online state-displacement probe (B3 recovery curves).

`state_injection` adds an offset to the *published* object state of selected
batch rows right after a chosen frame is published, so every later window
reads the displaced state through its normal history paths.  The stub
ObjectTrans is a pure integrator of its own published prefix, so a displaced
frame must persist unchanged in every later frame of that row, while other rows
and all earlier frames stay bit-identical.
"""
import os
import sys

import pytest
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
for path in (PROJECT_ROOT, THIS_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from test_rnn_online_chunked_windows import LOOKAHEAD, WINDOW, _data, _model  # noqa: E402

SEQ_LEN = 16


def _batch(rows=3):
    data = _data(seq_len=SEQ_LEN)
    return {
        key: value.expand(rows, *value.shape[1:]).clone() if isinstance(value, torch.Tensor) else value
        for key, value in data.items()
    }


def _run(model, data, chunk=1, state_injection=None):
    return model.inference(
        data,
        use_object_data=True,
        compute_fk=False,
        refine_human=False,
        inference_mode="online",
        online_window=WINDOW,
        online_lookahead=LOOKAHEAD,
        online_chunk=chunk,
        state_injection=state_injection,
    )


def test_zero_offset_is_bit_identical():
    model, data = _model(), _batch()
    reference = _run(model, data)
    spec = {"frame": [WINDOW + 1, -1, WINDOW + 3], "offsets": {"pred_obj_trans": torch.zeros(3, 3)}}
    probed = _run(model, data, state_injection=spec)
    for key, ref in reference.items():
        if isinstance(ref, torch.Tensor):
            torch.testing.assert_close(probed[key], ref, rtol=0, atol=0, msg=key)


@pytest.mark.parametrize("chunk", [1, 3])
def test_displacement_enters_the_published_state_and_propagates(chunk):
    model, data = _model(), _batch()
    reference = _run(model, data, chunk=chunk)["pred_obj_trans"]
    t0 = WINDOW + 2
    offset = torch.tensor([[0.0, 0.0, 0.0], [0.1, -0.2, 0.3], [0.0, 0.0, 0.0]])
    spec = {"frame": [-1, t0, -1], "offsets": {"pred_obj_trans": offset}}
    probed = _run(model, data, chunk=chunk, state_injection=spec)["pred_obj_trans"]
    # Untouched rows and the displaced row before t0 are bit-identical.
    torch.testing.assert_close(probed[[0, 2]], reference[[0, 2]], rtol=0, atol=0)
    torch.testing.assert_close(probed[1, :t0], reference[1, :t0], rtol=0, atol=0)
    # The stub integrates its own published prefix: the offset persists.
    expected = reference[1, t0:] + offset[1]
    torch.testing.assert_close(probed[1, t0:], expected, rtol=1e-6, atol=1e-5)


def test_span_displaces_the_recent_past_too():
    model, data = _model(), _batch()
    reference = _run(model, data)["pred_obj_trans"]
    t0 = WINDOW + 3
    offset = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]])
    probed = _run(
        model, data, state_injection={"frame": [-1, t0, -1], "offsets": {"pred_obj_trans": offset}, "span": 3}
    )["pred_obj_trans"]
    torch.testing.assert_close(probed[1, : t0 - 2], reference[1, : t0 - 2], rtol=0, atol=0)
    torch.testing.assert_close(probed[1, t0 - 2:], reference[1, t0 - 2:] + offset[1], rtol=1e-6, atol=1e-5)


def test_warmup_frames_cannot_be_displaced():
    model, data = _model(), _batch()
    spec = {"frame": [WINDOW - 1, -1, -1], "offsets": {"pred_obj_trans": torch.ones(3, 3)}}
    with pytest.raises(ValueError, match="warmup"):
        _run(model, data, state_injection=spec)


def test_unknown_state_key_is_rejected():
    model, data = _model(), _batch()
    spec = {"frame": [WINDOW + 1, -1, -1], "offsets": {"v2_fk_filter_pos": torch.ones(3, 3)}}
    with pytest.raises(ValueError, match="v2_fk_filter_pos"):
        _run(model, data, state_injection=spec)
