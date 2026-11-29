"""Real published BEHAVE modules, including a two-invocation CPU LSTM oracle.

Run from the project root with the SAGE interpreter, CUDA_VISIBLE_DEVICES='',
OMP_NUM_THREADS=2 and MKL_NUM_THREADS=2:
    python test/test_mamba2_integration.py capture /absolute/scratch/golden.pt
    python test/test_mamba2_integration.py verify  /absolute/scratch/golden.pt
The capture refuses to overwrite an existing pre-change oracle.
"""
import argparse
import os
from pathlib import Path
import sys

import pytest
import torch
from torch.utils.data import default_collate

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import load_config
from dataset.dataset_IMUHOI import IMUDataset
from model.rnn.human_pose import HumanPoseModule
from model.rnn.velocity_contact_v5 import V5VelocityContactModule
from model.rnn.object_trans_v2 import V2ObjectTransModule
from utils.utils import build_model_input_dict, load_checkpoint

RUNS = ROOT / 'outputs/IMUHOI++/RNN_cano'
RECIPE = RUNS / 'ot_combo_20261110/local/behave/v2c_lg_static_biclose_s42/v2c_lg_static_biclose'
JOINT = RECIPE / 'object_trans_v2_11112220_behave_ot_v2c_lg_static_biclose_combo_behave_v2c_lg_static_biclose_s42'
CKPTS = {
    'hp': RUNS / 'behave_full_trust_20260911/hp/human_pose_09111505_behave_hp_20260911/best.pt',
    'vc': JOINT / 'final_velocity_contact.pt',
    'ot': JOINT / 'final_object_trans.pt',
}
SEQUENCE = ROOT / 'process/IMUHOI++cano/processed_split_data_BEHAVE/test/Date01_Sub01_boxlarge_hand.pt'


def config(device='cpu', scan_impl=None):
    cfg = load_config(RECIPE / 'config.yaml')
    cfg.device = str(device)
    if scan_impl is not None:
        cfg.recurrent_core = 'mamba2'
        cfg.mamba2 = dict(d_state=16, headdim=16, d_conv=4, inner_mult=8 / 3,
                          init_rank=2, scan_impl=scan_impl)
    return cfg


def real_batch(cfg, frames=60, full_sequence=False, sequence=SEQUENCE):
    ds = IMUDataset(str(sequence.parent), sequence_paths=[str(sequence)],
                    window_size=frames, full_sequence=full_sequence, random_window=False,
                    simulate_imu_noise=True, simulate_imu_noise_seed=42,
                    require_canonical_skeleton=True)
    assert len(ds) == 1
    return default_collate([ds[0]])


def modules(cfg):
    dev = torch.device(cfg.device)
    return {'hp': HumanPoseModule(cfg, dev).to(dev),
            'vc': V5VelocityContactModule(cfg).to(dev),
            'ot': V2ObjectTransModule(cfg).to(dev)}


def ot_inputs(data, hp, vc):
    return dict(hand_positions=hp['pred_palm_glb_pos'],
                pred_hand_contact_prob=vc['pred_hand_contact_prob'],
                obj_trans_init=data['obj_trans_init'], obj_imu=data['obj_imu'],
                human_imu=data['human_imu'], obj_vel_input=vc['pred_obj_vel'],
                contact_init=data['contact_init'], has_object_mask=data['has_object'],
                human_pose_input=hp['p_pred'], root_trans_input=hp['root_trans_pred'])


def predict(mods, cfg, data):
    hp = mods['hp'](data)
    vc = mods['vc'](data, hp_out=hp)
    ot = mods['ot'](**ot_inputs(data, hp, vc), enable_refine=cfg.enable_ot_refine)
    return dict(hp=hp, vc=vc, ot=ot)


def assert_identical(actual, expected, path=''):
    if isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, path
        # Bit equality also distinguishes the signs of zero (and NaN payloads).
        assert torch.equal(actual.contiguous().reshape(-1).view(torch.uint8),
                           expected.contiguous().reshape(-1).view(torch.uint8)), path
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for k in expected:
            assert_identical(actual[k], expected[k], path + '/' + k)
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected), path
        for i, value in enumerate(expected):
            assert_identical(actual[i], value, path + '/' + str(i))
    else:
        assert type(actual) is type(expected) and actual == expected, path


def lstm_oracle(action, path):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cfg = config()
    assert 'recurrent_core' not in cfg
    mods = modules(cfg)
    for name, mod in mods.items():
        load_checkpoint(mod, CKPTS[name], 'cpu', strict=True)
        mod.eval()
    batch = real_batch(cfg)
    data = build_model_input_dict(batch, cfg, 'cpu', add_noise=False)
    with torch.no_grad():
        outputs = predict(mods, cfg, data)
    if action == 'capture':
        with path.open('xb') as f:
            torch.save(dict(data=data, outputs=outputs, sequence=str(SEQUENCE),
                            window_start=int(batch['window_start']),
                            checkpoints={k: str(v) for k, v in CKPTS.items()}), f)
    else:
        oracle = torch.load(path, map_location='cpu')
        assert_identical(data, oracle['data'], 'inputs')
        assert_identical(outputs, oracle['outputs'], 'outputs')
    print(action, str(path), {k: len(v) for k, v in outputs.items()})


def integration_backend():
    # Opt into CUDA explicitly. A CPU-only check never queries/selects a GPU.
    impl = os.environ.get('IMUHOI_MAMBA2_TEST_BACKEND', 'torch')
    if impl not in ('triton', 'torch'):
        raise ValueError('IMUHOI_MAMBA2_TEST_BACKEND must be triton or torch')
    return ('cuda' if impl == 'triton' else 'cpu'), impl


def assert_real_modules(mods):
    from model.mamba2.wrappers import Mamba2GRU, Mamba2RNN, Mamba2RNNWithInit
    expected = {'hp': (6, 3, 0), 'vc': (4, 0, 7), 'ot': (3, 1, 1)}
    for stage, mod in mods.items():
        children = list(mod.modules())
        assert not any(isinstance(m, (torch.nn.LSTM, torch.nn.GRU)) for m in children), stage
        assert tuple(sum(isinstance(m, cls) for m in children)
                     for cls in (Mamba2RNNWithInit, Mamba2RNN, Mamba2GRU)) == expected[stage], stage


def check_wrapper_grads(module, expected_wrappers):
    # Include the reused projections and initializers as well as the mixers.
    # A zero-initialized refine projection may yield zero (but not missing or
    # non-finite) gradients for the upstream parameters of its own wrapper.
    wrappers = [n for n, m in module.named_modules()
                if type(m).__module__ == 'model.mamba2.wrappers']
    assert len(wrappers) == expected_wrappers, wrappers
    params = [(n, p) for n, p in module.named_parameters()
              if any(n.startswith(w + '.') for w in wrappers)]
    assert params
    for n, p in params:
        assert p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all(), n


def test_real_modules_train_eval_grads_and_checkpoint(tmp_path, monkeypatch):
    from train.rnn.loss import (HumanPoseLoss, VelocityContactLoss, ObjectTransLoss,
                                resolve_object_trans_loss_weights)

    if not SEQUENCE.is_file() or not all(p.is_file() for p in CKPTS.values()):
        pytest.skip('published BEHAVE checkpoints and corpus required')
    device, impl = integration_backend()
    torch.manual_seed(42)
    cfg = config(device, impl)
    mods = modules(cfg)
    assert_real_modules(mods)
    batch = real_batch(cfg)
    data = build_model_input_dict(batch, cfg, device, add_noise=False)
    ot = mods['ot']
    assert ot._state_feedback_enabled() and ot.three_heads and ot.bimanual_closure_enabled
    steps = []
    original = ot.object_trans_head.step

    def counted(x, state):
        steps.append(x.shape[0])
        return original(x, state)

    monkeypatch.setattr(ot.object_trans_head, 'step', counted)
    for training in (False, True):
        for mod in mods.values():
            mod.train(training)
        steps.clear()
        with torch.set_grad_enabled(training):
            out = predict(mods, cfg, data)
            for stage, outputs in out.items():
                for key, value in outputs.items():
                    if torch.is_tensor(value):
                        assert torch.isfinite(value).all(), (stage, key)
            assert out['ot']['pred_obj_trans'].shape == batch['obj_trans'].shape
            assert steps == [data['human_imu'].shape[0]] * data['human_imu'].shape[1]
            if training:
                loss, _, _ = ObjectTransLoss(weights=resolve_object_trans_loss_weights(cfg))(
                    out['ot'], batch, torch.device(device))
                assert torch.isfinite(loss)
                loss.backward(retain_graph=True)
                check_wrapper_grads(ot, 5)
                for head in ot.object_trans_head.heads:
                    assert head.init_net[-1].weight.grad.abs().max() > 0
                # The auxiliary VC endpoint branch is not an OT input. Backprop
                # its actual stage loss, not a made-up surrogate, to also check
                # every upstream Mamba parameter without exempting any heads.
                hp_loss = HumanPoseLoss(weights=cfg.loss_weights)(out['hp'], batch, device)[0]
                vc_loss = VelocityContactLoss(weights=cfg.loss_weights,
                                              anticipation_horizon=cfg.v4_anticipation_horizon)(
                                                  out['vc'], batch, device)[0]
                (hp_loss + vc_loss).backward()
                check_wrapper_grads(mods['hp'], 9)
                check_wrapper_grads(mods['vc'], 11)

    # Freshly constructed instances; exact state equality detects an apparently
    # successful load that merely kept random initialization for missing keys.
    replicas = modules(cfg)
    for name, mod in mods.items():
        saved = tmp_path / (name + '.pt')
        torch.save({'module_state_dict': mod.state_dict()}, saved)
        load_checkpoint(replicas[name], saved, device, strict=True)
        assert_identical(replicas[name].state_dict(), mod.state_dict(), name)
        # This production loader normally filters missing/shape-mismatched keys.
        with pytest.raises(ValueError, match=r'_recurrent_core_mamba2'):
            load_checkpoint(replicas[name], CKPTS[name], device, strict=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['capture', 'verify'])
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    lstm_oracle(args.action, args.path)
