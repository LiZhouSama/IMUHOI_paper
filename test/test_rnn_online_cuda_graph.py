"""Integration test with real recurrent heads and synthetic SMPL rest joints."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import model.rnn.human_pose as hp
from model.rnn.imuhoi_model import IMUHOIModel
from model.rnn.online import detached_copy


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA graph replay')
@pytest.mark.parametrize('chunk', [1, 3])
def test_published_sequence_owns_replayed_values(chunk, monkeypatch):
    torch.manual_seed(11)
    body = nn.Module()
    body.register_buffer('rest', torch.randn(1, 24, 3))
    monkeypatch.setattr(hp, 'load_body_models_from_cfg', lambda *a, **kw: ({'smplh': body}, 'smplh'))
    monkeypatch.setattr(hp, 'forward_body_model_joints', lambda skeleton, **kw: skeleton.rest)
    cfg = SimpleNamespace(human_pose_hidden=16, human_pose_layers=1, velocity_hidden_dim=32,
                          object_trans_hidden_dim=16, object_trans_num_layers=1,
                          object_trans_state_feedback=False, object_trans_lb_stats=False,
                          velocity_contact_arch='v5', object_trans_arch='v2',
                          online_cuda_graph=True, human_pose_smoothing_half_width=1)
    model = IMUHOIModel(cfg, torch.device('cuda')).cuda().eval()
    args = dict(inference_mode='online', online_window=7, online_lookahead=2, online_chunk=chunk)
    data = {k: torch.randn(shape, device='cuda') for k, shape in {
        'human_imu': (1, 21, 6, 9), 'obj_imu': (1, 21, 9), 'v_init': (1, 6, 3),
        'p_init': (1, 10, 6), 'trans_init': (1, 3), 'obj_trans_init': (1, 3),
        'obj_vel_init': (1, 3), 'hand_vel_glb_init': (1, 2, 3), 'contact_init': (1, 3),
    }.items()}
    with torch.no_grad():
        expected = model.inference(data, online_cuda_graph=False, **args)
        actual = model.inference(data, **args)  # config opt-in
        assert all(call.num_graphs > 0 for call in model._online_graph_calls.values())
        snapshot = detached_copy(actual)
        data['human_imu'] = -data['human_imu']
        model.inference(data, **args)
    assert actual.keys() == expected.keys()
    for key, ref in expected.items():
        if isinstance(ref, torch.Tensor):
            assert torch.equal(actual[key], ref), key
            assert torch.equal(actual[key], snapshot[key]), key
        else:
            assert actual[key] == ref
