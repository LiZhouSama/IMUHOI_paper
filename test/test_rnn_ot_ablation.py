"""Behavioral contracts of the OT ablations, including strict checkpoint flags."""
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from model.rnn.object_trans import ObjectTransModule
from model.rnn.object_trans_IMUHOI import IMUHOIObjectTransModule
from model.rnn.object_trans_v2 import V2ObjectTransModule
from test_rnn_ot_known_prefix_fast_path import _cfg, _inputs, _compare, PREFIX
from train.rnn.loss.object_trans_loss import ObjectTransLoss, resolve_object_trans_loss_weights
from utils.hoi_metrics import compute_contact_subset_errors


def per_hand_cfg(**kwargs):
    return _cfg(object_trans_arch='v2', object_trans_state_feedback=False,
                object_trans_per_hand_heads=True, v2_fk_filter_alpha=1., v2_fk_filter_beta=0., **kwargs)


def test_per_hand_isolation_initialization_sequence_and_gradients():
    torch.manual_seed(17)
    module = V2ObjectTransModule(per_hand_cfg()).eval()
    head = module.object_trans_head
    x = torch.randn(2, 7, 48, requires_grad=True)
    init = torch.randn(2, 17, requires_grad=True)
    y, _ = head.forward_with_state(x, x_init=init)
    assert y.shape == (2, 7, 8)
    for side in (0, 1):
        other = 1 - side
        changed_x = x.detach().clone()
        changed_x[..., 15 + other] += 10
        changed_x[..., 18 + other * 12:30 + other * 12] += 10
        changed_x[..., 42 + other * 3:45 + other * 3] += 10
        changed_init = init.detach().clone()
        changed_init[..., other * 4:other * 4 + 4] += 10
        changed_init[..., 8 + other] += 10
        changed_init[..., 11 + other * 3:14 + other * 3] += 10
        altered, _ = head.forward_with_state(changed_x, x_init=changed_init)
        assert torch.equal(y[..., side * 4:side * 4 + 4], altered[..., side * 4:side * 4 + 4])
        grad = torch.autograd.grad(y[..., side * 4:side * 4 + 4].sum(), x, retain_graph=True)[0]
        assert torch.count_nonzero(grad[..., 18 + other * 12:30 + other * 12]) == 0
    y.square().mean().backward()
    assert all(h.linear2.weight.grad.abs().sum() > 0 for h in head.heads)
    state = head.initial_state(init.detach())
    frames = []
    for t in range(x.shape[1]):
        output, state = head.step(x[:, t].detach(), state)
        frames.append(output)
    torch.testing.assert_close(torch.stack(frames, 1), y)


@pytest.mark.parametrize('bad', ['object_trans_bimanual_closure', 'object_trans_forearm_obj_rotation'])
def test_per_hand_rejects_cross_hand_features(bad):
    with pytest.raises(ValueError, match='Per-hand'):
        V2ObjectTransModule(per_hand_cfg(**{bad: True}))


def test_per_hand_rejects_feedback_and_wrong_arch():
    cfg = per_hand_cfg()
    cfg.object_trans_state_feedback = True
    with pytest.raises(ValueError):
        V2ObjectTransModule(cfg)
    with pytest.raises(ValueError):
        ObjectTransModule(per_hand_cfg())


@pytest.mark.parametrize('static', [True, False])
def test_learned_gate_prior_weights_and_gradient(static):
    module = V2ObjectTransModule(_cfg(object_trans_v2_fusion='learned', object_trans_static_candidate=static))
    contact = torch.tensor([[.2, .7, .4], [0., 0., 0.], [1., 1., 1.]])
    n = 4 if static else 3
    output = torch.zeros(3, 8 + n, requires_grad=True)
    _, _, weights, logits = module._decode_prediction_output(output, contact)
    if static:
        from utils.object_fusion import build_contact_fusion_weights
        prior = build_contact_fusion_weights(contact).clamp_min(1e-6)
    else:
        prior = torch.tensor([[.2, .7, .3], [0., 0., 1.], [1., 1., 0.]]).clamp_min(1e-6)
        assert torch.count_nonzero(weights[:, 3]) == 0
    torch.testing.assert_close(weights[:, :n], prior / prior.sum(-1, keepdim=True))
    torch.testing.assert_close(weights.sum(-1), torch.ones(3))
    assert logits.shape == (3, n)
    (weights * torch.arange(4.)).sum().backward()
    assert output.grad[:, 8:].abs().sum() > 0


@pytest.mark.parametrize('kind', ['per_hand', 'learned3', 'learned4', 'three_heads'])
def test_ablation_fast_prefix_matches_frame_scan(kind):
    if kind == 'per_hand':
        module = V2ObjectTransModule(per_hand_cfg()).eval()
        keys = ()
    else:
        module = V2ObjectTransModule(_cfg(object_trans_v2_fusion='learned',
                    object_trans_three_heads=kind == 'three_heads',
                    object_trans_static_candidate=kind == 'learned4',
                    object_trans_bimanual_closure=True, object_trans_forearm_obj_rotation=True)).eval()
        keys = module.SEGMENT_STATE_OUTPUT_KEYS
        with torch.no_grad():
            module.bimanual_closure.gate_head[-1].bias.fill_(2.)
            module.bimanual_closure.min_contact = 0.
    with torch.no_grad():
        _compare(module, _inputs(seed=3), PREFIX, segment_keys=keys)


@pytest.mark.parametrize('module_type', [V2ObjectTransModule, IMUHOIObjectTransModule])
def test_oracle_checkpoint_flag_is_checked_even_for_nonstrict_loading(module_type):
    baseline = module_type(_cfg())
    oracle = module_type(_cfg(ot_train_oracle_contact=True))
    assert '_ot_ablation_code' not in baseline.state_dict()
    for source, target in [(baseline, oracle), (oracle, baseline)]:
        with pytest.raises(ValueError, match='ablation'):
            target.validate_checkpoint_state_dict(source.state_dict())
        with pytest.raises(RuntimeError, match='ablation'):
            target.load_state_dict(source.state_dict(), strict=False)
    oracle.load_state_dict(oracle.state_dict())


def test_static_flag_detects_mismatch_despite_identical_head_shapes():
    on = V2ObjectTransModule(_cfg())
    off = V2ObjectTransModule(_cfg(object_trans_static_candidate=False))
    with pytest.raises(RuntimeError, match='ablation'):
        off.load_state_dict(on.state_dict(), strict=False)


def test_learned_fusion_hoi_losses_reach_gate_and_use_recipe_weights():
    from scripts.run_behave_full_pipeline_trust import VARIANTS, deep_update
    import yaml
    from pathlib import Path
    cfg = _cfg(**deep_update(yaml.safe_load((Path(__file__).parents[1] / 'configs/IMUHOI_train_rnn.yaml').read_text()),
                             VARIANTS['v2abl_learned_gate']['overrides']))
    cfg.object_trans_arch = 'v2'
    cfg.object_trans_hidden_dim = 16
    cfg.enable_ot_refine = False
    weights = resolve_object_trans_loss_weights(cfg)
    assert [weights[k] for k in ('obj_trans', 'hoi_fused_l', 'hoi_fused_r')] == [5., 10., 10.]
    module = V2ObjectTransModule(cfg).eval()
    data = _inputs(seed=9)
    output = module(**data, enable_refine=False)
    batch = dict(human_imu=data['human_imu'], obj_trans=torch.randn(2, 12, 3),
                 position_global=torch.randn(2, 12, 24, 3),
                 lhand_contact=torch.ones(2, 12), rhand_contact=torch.ones(2, 12))
    _, losses, _ = ObjectTransLoss(weights)(output, batch, torch.device('cpu'))
    assert losses['hoi_fused_l'] > 0 and losses['hoi_fused_r'] > 0
    (losses['hoi_fused_l'] + losses['hoi_fused_r']).backward()
    assert module.object_trans_head.gating_head.linear2.weight.grad.abs().sum() > 0


def test_contact_subset_metrics_empty_masks_and_hand_major_errors():
    pred = torch.tensor([[.1, 0., 0.], [.2, 0., 0.], [.3, 0., 0.]])
    gt = torch.zeros_like(pred)
    hands = torch.zeros(3, 2, 3)
    result = compute_contact_subset_errors(pred, gt, hands, hands, torch.tensor([1, 1, 0]), torch.tensor([1, 0, 0]))
    assert result['n_bimanual_frames'] == 1 and result['n_single_hand_frames'] == 1
    assert result['obj_trans_err_bimanual'] == pytest.approx(10.)
    assert result['hoi_err_single_hand'] == pytest.approx(20.)
    empty = compute_contact_subset_errors(pred, gt, hands, hands, torch.zeros(3), torch.zeros(3))
    assert math.isnan(empty['hoi_err_bimanual']) and empty['n_bimanual_frames'] == 0


def test_evaluator_retains_every_existing_metric_and_adds_sequence_weighted_subsets(monkeypatch):
    import subprocess
    import types
    from pathlib import Path
    import eval_IMUHOI as current
    root = Path(__file__).resolve().parents[1]
    previous = types.ModuleType('_ot_previous_eval')
    previous.__file__ = str(root / 'eval_IMUHOI.py')
    source = subprocess.check_output(['git', 'show', 'HEAD:eval_IMUHOI.py'], cwd=root, text=True)
    exec(compile(source, previous.__file__, 'exec'), previous.__dict__)
    class Cached(torch.nn.Module):
        def inference(self, data, **kwargs):
            count = data['human_imu'].shape[1]
            error = .1 if count == 3 else .3
            return dict(pred_joints_global=torch.zeros(1, count, 24, 3),
                        root_trans_pred=torch.zeros(1, count, 3),
                        pred_obj_trans=torch.tensor([error, 0., 0.]).expand(1, count, 3))
    batches = []
    for count in (3, 5):
        batches.append(dict(human_imu=torch.zeros(1, count, 6, 9), has_object=torch.ones(1, dtype=torch.bool),
                            position_global=torch.zeros(1, count, 24, 3), trans=torch.zeros(1, count, 3),
                            obj_trans=torch.zeros(1, count, 3), lhand_contact=torch.ones(1, count, dtype=torch.bool),
                            rhand_contact=torch.ones(1, count, dtype=torch.bool), seq_path=['sequence%d' % count]))
    records = []
    results = []
    for evaluator in (previous, current):
        monkeypatch.setattr(evaluator, 'build_model_input_dict', lambda batch, *a, **kw: batch)
        monkeypatch.setattr(evaluator, '_infer_model_kind', lambda model: 'pipeline')
        monkeypatch.setattr(evaluator, '_build_published_object_trans', lambda raw, *a: raw)
        rows = []
        result = evaluator.evaluate_model(Cached(), batches, _cfg(), torch.device('cpu'),
                       evaluate_contacts=False, compare_three=False, sequence_records=rows)
        records.append(rows)
        results.append(result)
    for key, value in results[0].items():
        assert results[1][key] == value or (math.isnan(value) and math.isnan(results[1][key])), key
    assert results[1]['obj_trans_err_bimanual'] == pytest.approx(20.)
    assert results[1]['hoi_err_bimanual'] == pytest.approx(20.)
    assert math.isnan(results[1]['obj_trans_err_single_hand'])
    assert [r['n_bimanual_frames'] for r in records[1]] == [3, 5]
    assert all(r['n_single_hand_frames'] == 0 for r in records[1])


@pytest.mark.parametrize('old', [False, True])
@pytest.mark.parametrize('training', [False, True])
@pytest.mark.parametrize('joint', [False, True])
def test_oracle_contact_replaces_scheduled_or_predicted_inputs(monkeypatch, old, training, joint):
    import train.rnn.train_object_trans as train
    class Dummy(nn.Module):
        pass
    hp, vc, ot = Dummy(), Dummy(), Dummy()
    predicted = torch.full((2, 4, 3), .37, requires_grad=True)
    gt_contact = torch.tensor([[[1., 0., 1.]]]).expand(2, 4, 3)
    hp_out = dict(p_pred=torch.zeros(2, 4, 60), pred_hand_glb_pos=torch.zeros(2, 4, 2, 3),
                  pred_palm_glb_pos=torch.zeros(2, 4, 2, 3), root_trans_pred=torch.zeros(2, 4, 3))
    seen = []
    def infer(model, *args, **kwargs):
        if model is hp:
            return hp_out
        if model is vc:
            return dict(pred_hand_contact_prob=predicted, pred_obj_vel=torch.zeros(2, 4, 3))
        seen.append(args[1])
        assert torch.equal(kwargs['contact_init'], gt_contact[:, 0])
        return dict(pred_obj_trans=torch.zeros(2, 4, 3))
    monkeypatch.setattr(train, 'call_model_inference', infer)
    monkeypatch.setattr(train, 'build_gt_human_pose_outputs', lambda *a, **kw: hp_out)
    monkeypatch.setattr(train, 'build_gt_velocity_contact_outputs', lambda *a, **kw: dict(pred_hand_contact_prob=gt_contact, pred_obj_vel=torch.zeros(2, 4, 3)))
    monkeypatch.setattr(train, 'sample_mix_dict', lambda gt, pred, keys, p, **kw: (pred, torch.ones(2, dtype=torch.bool)))
    monkeypatch.setattr(train, 'sample_mix_tensor', lambda gt, pred, p, **kw: pred)
    trainer = SimpleNamespace(cfg=SimpleNamespace(ot_train_oracle_contact=True), device=torch.device('cpu'),
                hp_model=hp, vc_model=vc, ot_model=ot, hp_trainable=joint and old, vc_trainable=joint and not old,
                imuhoi_arch=old, lb_prior_model=None, lb_stats_enabled=False,
                _perturb_object_init=lambda value, *a: value, _build_rest_state_perturbation=lambda *a: None)
    data = dict(human_imu=torch.zeros(2, 4, 6, 9), obj_imu=torch.zeros(2, 4, 9),
                obj_trans_init=torch.zeros(2, 3), contact_init=gt_contact[:, 0], has_object=torch.ones(2, dtype=torch.bool))
    result, vc_result, _, _ = train.Stage3JointTrainer.forward_all(trainer, data, batch={}, training=training)
    assert torch.equal(seen[0], gt_contact)
    assert vc_result['pred_hand_contact_prob'] is predicted
    assert vc.training == (joint and not old and training)
    assert hp.training == (joint and old and training)


def test_closed_form_independent_fk_heads_keep_fixed_fusion_and_biclose_context():
    """Closed-form fusion with independent L/R FK heads: no gate head, the fixed
    four-way weights, and a same-width symmetric context for the biclose pair gate."""
    from utils.object_fusion import build_contact_fusion_weights
    module = V2ObjectTransModule(_cfg(object_trans_arch='v2', object_trans_three_heads=True,
                                      object_trans_bimanual_closure=True,
                                      object_trans_forearm_obj_rotation=True)).eval()
    head = module.object_trans_head
    assert head.gate_count == 0 and not hasattr(head, 'gating_head') and len(head.heads) == 2
    assert module.ot_ablation_code == 16
    contact = torch.tensor([[.2, .7, .4], [0., 0., 0.], [1., 1., 1.]])
    _, _, weights, logits = module._decode_prediction_output(torch.zeros(3, 8), contact)
    assert logits is None
    torch.testing.assert_close(weights, build_contact_fusion_weights(contact))
    state = head.initial_state(torch.randn(2, head.init_net[0].in_features))
    hidden = module._predictor_hidden(state)
    torch.testing.assert_close(hidden, 0.5 * (state[0][0][-1] + state[1][0][-1]))
    assert hidden.shape[-1] == 32  # predictor width, as the biclose pair gate expects
    with torch.no_grad():
        module.bimanual_closure.gate_head[-1].bias.fill_(2.)
        module.bimanual_closure.min_contact = 0.
        _compare(module, _inputs(seed=5), PREFIX, segment_keys=module.SEGMENT_STATE_OUTPUT_KEYS)
    other = V2ObjectTransModule(_cfg(object_trans_arch='v2', object_trans_bimanual_closure=True,
                                     object_trans_forearm_obj_rotation=True))
    with pytest.raises(RuntimeError):
        other.load_state_dict(module.state_dict(), strict=False)


def test_learned_four_way_gate_with_independent_heads_and_static_gate():
    module = V2ObjectTransModule(_cfg(object_trans_arch='v2', object_trans_three_heads=True,
                                      object_trans_v2_fusion='learned', object_trans_static_candidate=True,
                                      object_trans_static_gate='imu', object_trans_gate_hidden_dim=8,
                                      object_trans_gate_num_layers=1)).eval()
    head = module.object_trans_head
    assert head.gate_count == 4 and head.gating_head.linear2.out_features == 4
    assert module.ot_ablation_code == 2 + 16 + 64
    contact = torch.tensor([[.2, .7, .4], [0., 0., 0.]])
    _, _, weights, logits = module._decode_prediction_output(torch.zeros(2, 12), contact)
    assert logits.shape == (2, 4) and weights.shape == (2, 4)
    with torch.no_grad():
        _compare(module, _inputs(seed=6), PREFIX, segment_keys=module.SEGMENT_STATE_OUTPUT_KEYS)
    with pytest.raises(ValueError):
        V2ObjectTransModule(_cfg(object_trans_arch='v2', object_trans_three_heads=True,
                                 object_trans_gate_hidden_dim=8))  # custom gate needs learned fusion


def test_learned_gate_with_biclose_reads_fk_context():
    module = V2ObjectTransModule(_cfg(object_trans_arch='v2', object_trans_three_heads=True,
                                      object_trans_v2_fusion='learned', object_trans_static_candidate=True,
                                      object_trans_bimanual_closure=True, object_trans_biclose_fk_context=True,
                                      object_trans_forearm_obj_rotation=True,
                                      object_trans_gate_hidden_dim=8, object_trans_gate_num_layers=1)).eval()
    assert module.ot_ablation_code == 2 + 16 + 64 + 128
    head = module.object_trans_head
    state = head.initial_state(torch.randn(2, head.init_net[0].in_features))
    torch.testing.assert_close(module._predictor_hidden(state), 0.5 * (state[0][0][-1] + state[1][0][-1]))
    with torch.no_grad():
        module.bimanual_closure.gate_head[-1].bias.fill_(2.)
        module.bimanual_closure.min_contact = 0.
        _compare(module, _inputs(seed=7), PREFIX, segment_keys=module.SEGMENT_STATE_OUTPUT_KEYS)
    with pytest.raises(ValueError):
        V2ObjectTransModule(_cfg(object_trans_arch='v2', object_trans_biclose_fk_context=True))


def test_hoi_fused_loss_can_leave_checkpoint_selection_unchanged():
    """checkpoint_selection_hoi_fused=False: the fused-HOI terms still train but
    neither the OT-stage nor the joint best.pt score sees them; default keeps them."""
    import train.rnn.train_object_trans as train
    trainer_cls = train.Stage3JointTrainer
    base = ('hoi_error_l', 'hoi_error_r', 'obj_trans')
    weights = {'hoi_fused_l': 10.0, 'hoi_fused_r': 10.0}
    assert trainer_cls.resolve_joint_selection_keys(SimpleNamespace(), weights) == base + ('hoi_fused_l', 'hoi_fused_r')
    assert trainer_cls.resolve_joint_selection_keys(SimpleNamespace(), {}) == base
    off = SimpleNamespace(checkpoint_selection_hoi_fused=False)
    assert trainer_cls.resolve_joint_selection_keys(off, weights) == base

    loss = ObjectTransLoss(weights=weights)
    fixed = {'obj_trans': torch.tensor(1.), 'hoi_fused_l': torch.tensor(2.), 'hoi_fused_r': torch.tensor(3.),
             'refine_pose': torch.tensor(100.)}
    loss.compute_loss = lambda pred, batch, device: (None, None, dict(fixed))
    total, reported = loss.compute_test_loss(None, {}, 'cpu')
    assert float(total) == 6.0 and set(reported) == set(fixed)
    loss.selection_exclude = {'hoi_fused_l', 'hoi_fused_r'}
    total, reported = loss.compute_test_loss(None, {}, 'cpu')
    assert float(total) == 1.0 and set(reported) == set(fixed)  # still reported, just not selected on
