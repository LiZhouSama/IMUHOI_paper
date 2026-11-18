"""OMOMO regrouping: biclose with isolated FK heads and a small learned gate."""
import pytest
import torch

from model.rnn.object_trans_v2 import V2ObjectTransModule
from test_rnn_ot_known_prefix_fast_path import _cfg, _inputs, _compare, PREFIX


def pair_config(**overrides):
    values = dict(object_trans_arch='v2', object_trans_state_feedback=False,
                  object_trans_per_hand_heads=True, object_trans_per_hand_biclose=True,
                  object_trans_bimanual_closure=True, object_trans_forearm_obj_rotation=False,
                  v2_fk_filter_alpha=1., v2_fk_filter_beta=0.)
    values.update(overrides)
    return _cfg(**values)


def gate_config(**overrides):
    values = dict(object_trans_arch='v2', object_trans_three_heads=True,
                  object_trans_v2_fusion='learned', object_trans_static_candidate=False,
                  object_trans_bimanual_closure=False, object_trans_forearm_obj_rotation=True,
                  object_trans_gate_hidden_dim=64, object_trans_gate_num_layers=1)
    values.update(overrides)
    return _cfg(**values)


def test_pair_gate_consumes_current_hidden_from_both_isolated_heads():
    module = V2ObjectTransModule(pair_config()).eval()
    module.bimanual_closure.min_contact = 0.
    captured = [[], []]
    handles = []
    for side, head in enumerate(module.object_trans_head.heads):
        handles.append(head.rnn.register_forward_hook(
            lambda _, args, output, side=side: captured[side].append(output[1][0][-1])))
    gate_context = []
    handles.append(module.bimanual_closure.gate_head.register_forward_pre_hook(
        lambda _, args: gate_context.append(args[0][:, :module.object_trans_head.n_hidden])))
    output = module(**_inputs(seed=34), enable_refine=False)
    for handle in handles:
        handle.remove()
    assert len(gate_context) == len(captured[0]) == len(captured[1]) == 12
    for t, context in enumerate(gate_context):
        torch.testing.assert_close(context, .5 * (captured[0][t] + captured[1][t]))
    assert not torch.equal(gate_context[0], gate_context[-1])
    (output['pred_obj_trans'].square().mean() + output['pred_bimanual_obj_trans'].square().mean()).backward()
    assert module.bimanual_closure.prior_head.weight.grad.abs().sum() > 0
    assert module.bimanual_closure.gate_head[-1].weight.grad.abs().sum() > 0
    assert all(head.linear2.weight.grad.abs().sum() > 0 for head in module.object_trans_head.heads)


@pytest.mark.parametrize('kind', ['pair', 'small_gate'])
def test_regroup_online_prefix_matches_sequential_and_is_causal(kind):
    module = V2ObjectTransModule(pair_config() if kind == 'pair' else gate_config()).eval()
    if kind == 'pair':
        module.bimanual_closure.min_contact = 0.
        keys = ()
    else:
        keys = module.SEGMENT_STATE_OUTPUT_KEYS
    with torch.no_grad():
        _compare(module, _inputs(seed=35), PREFIX, segment_keys=keys)
        data = _inputs(seed=36)
        before = module(**data, enable_refine=False)
        changed = {k: v.clone() for k, v in data.items()}
        changed['hand_positions'][:, 8:] += 7.
        after = module(**changed, enable_refine=False)
    torch.testing.assert_close(before['pred_obj_trans'][:, :8], after['pred_obj_trans'][:, :8])


def test_small_gate_preserves_fk_capacity_feedback_and_filter_without_pair():
    module = V2ObjectTransModule(gate_config(object_trans_hidden_dim=192)).eval()
    head = module.object_trans_head
    assert [(h.n_hidden, h.n_rnn_layer) for h in head.heads] == [(192, 2), (192, 2), (64, 1)]
    assert module._state_feedback_enabled() and module.fk_filter_enabled
    assert module.forearm_obj_rotation_enabled and not module.bimanual_closure_enabled
    with torch.no_grad():
        module.feedback_embed[-1].weight.normal_(std=.01)
    output = module(**_inputs(seed=37), enable_refine=False)
    assert 'pred_bimanual_obj_trans' not in output
    assert torch.count_nonzero(output['gating_weights'][..., 3]) == 0
    output['pred_obj_trans'].square().mean().backward()
    assert all(h.linear2.weight.grad.abs().sum() > 0 for h in head.heads)
    assert module.feedback_embed[-1].weight.grad.abs().sum() > 0


def test_revision_flags_reject_old_checkpoints_even_without_strict_loading():
    new_pair = V2ObjectTransModule(pair_config())
    old_pair = V2ObjectTransModule(pair_config(object_trans_per_hand_biclose=False,
                                              object_trans_bimanual_closure=False))
    new_gate = V2ObjectTransModule(gate_config())
    old_gate = V2ObjectTransModule(gate_config(object_trans_gate_hidden_dim=None,
                                              object_trans_gate_num_layers=None,
                                              object_trans_bimanual_closure=True))
    assert new_pair.ot_ablation_code == 33 and new_gate.ot_ablation_code == 86
    for a, b in [(old_pair, new_pair), (old_gate, new_gate)]:
        # A rejected PyTorch load may already have copied some buffers.
        sa = {key: value.clone() for key, value in a.state_dict().items()}
        sb = {key: value.clone() for key, value in b.state_dict().items()}
        for source, target in [(sa, b), (sb, a)]:
            with pytest.raises(RuntimeError, match='ablation'):
                target.load_state_dict(source, strict=False)


def test_hybrid_variant_uses_original_ot_and_joint_training_policy():
    from scripts.run_behave_full_pipeline_trust import VARIANTS
    from train.rnn.train_object_trans import _joint_trainable_modules
    recipe = VARIANTS['vc_v5_ot_3branch']
    assert recipe['ot_arch'] == 'imuhoi' and recipe['overrides'] == {}
    assert _joint_trainable_modules(recipe['ot_arch'], True) == (True, False)
