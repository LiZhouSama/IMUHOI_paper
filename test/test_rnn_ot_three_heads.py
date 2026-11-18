"""Corrected learned_gate preserves closed loop with independent predictor RNNs."""
import pytest
import torch

from model.rnn.object_trans_v2 import V2ObjectTransModule
from test_rnn_ot_known_prefix_fast_path import _cfg, _inputs


def config(**kwargs):
    values = dict(object_trans_v2_fusion='learned', object_trans_static_candidate=False,
                  object_trans_three_heads=True, object_trans_bimanual_closure=True,
                  object_trans_forearm_obj_rotation=True)
    values.update(kwargs)
    return _cfg(**values)


def test_independent_parameters_states_and_step_sequence_equivalence():
    module = V2ObjectTransModule(config()).eval()
    head = module.object_trans_head
    x = torch.randn(2, 5, module.n_prediction_input)
    init = torch.randn(2, head.init_net[0].in_features)
    expected, final = head.forward_with_state(x, x_init=init)
    state = head.initial_state(init)
    frames = []
    for t in range(5):
        y, state = head.step(x[:, t], state)
        frames.append(y)
    torch.testing.assert_close(expected, torch.stack(frames, 1))
    for a, b in zip(final, state):
        for left, right in zip(a, b):
            torch.testing.assert_close(left, right)
    parameters = [{p.data_ptr() for p in h.parameters()} for h in head.heads]
    assert all(not parameters[i].intersection(parameters[j]) for i in range(3) for j in range(i))
    with torch.no_grad():
        head.lhand_fk_head.linear2.bias.add_(1.)
    changed, _ = head.forward_with_state(x, x_init=init)
    assert not torch.equal(changed[..., :4], expected[..., :4])
    assert torch.equal(changed[..., 4:], expected[..., 4:])


def test_closed_loop_filter_forearm_and_biclose_gradients_retained():
    module = V2ObjectTransModule(config()).eval()
    assert module._state_feedback_enabled() and module.fk_filter_enabled
    assert module.bimanual_closure_enabled and module.forearm_obj_rotation_enabled
    assert module.fk_filter_alpha == .35 and module.fk_filter_beta == .05
    with torch.no_grad():
        module.feedback_embed[-1].weight.normal_(std=.01)
        module.bimanual_closure.min_contact = 0.
        module.bimanual_closure.gate_head[-1].bias.fill_(2.)
    output = module(**_inputs(seed=12), enable_refine=False)
    assert torch.count_nonzero(output['gating_weights'][..., 3]) == 0
    assert torch.isfinite(output['pred_obj_trans']).all()
    output['pred_obj_trans'].square().mean().backward()
    for head in module.object_trans_head.heads:
        assert head.linear2.weight.grad.abs().sum() > 0
    assert module.feedback_embed[-1].weight.grad.abs().sum() > 0
    assert module.bimanual_closure.gate_head[-1].weight.grad.abs().sum() > 0
    assert module.bimanual_closure.prior_head.weight.grad.abs().sum() > 0


def test_old_shared_learned_checkpoint_rejected_even_nonstrict():
    old = V2ObjectTransModule(config(object_trans_three_heads=False))
    new = V2ObjectTransModule(config())
    assert old.ot_ablation_code == 6 and new.ot_ablation_code == 22
    sources = [{key: value.clone() for key, value in model.state_dict().items()} for model in (old, new)]
    for source, target in ((sources[0], new), (sources[1], old)):
        with pytest.raises(ValueError, match='ablation'):
            target.validate_checkpoint_state_dict(source)
        with pytest.raises(RuntimeError, match='ablation'):
            target.load_state_dict(source, strict=False)
    new = V2ObjectTransModule(config())
    new.load_state_dict(new.state_dict())


@pytest.mark.parametrize('changes', [dict(object_trans_v2_fusion='closed_form'),
                                    dict(object_trans_static_candidate=True),
                                    dict(object_trans_per_hand_heads=True)])
def test_invalid_three_head_combinations_rejected(changes):
    with pytest.raises(ValueError, match='Three independent heads'):
        V2ObjectTransModule(config(**changes))
