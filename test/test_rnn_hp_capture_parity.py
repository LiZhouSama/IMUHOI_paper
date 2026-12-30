"""All-frame CPU checkpoint oracle against the pre-capture main worktree.

Set IMUHOI_HP_REFERENCE_ROOT to a clean pre-Step-A checkout if it is not the
sibling IMUHOI tree. The two forwards use separate interpreters so imports of
model.rnn and utils cannot accidentally point both sides at the same code.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'outputs' / 'IMUHOI++' / 'RNN_cano'
CORPUS = ROOT / 'process' / 'IMUHOI++cano'
CASES = (
    ('behave', 'smplh', 'behave_full_trust_20260911/hp/human_pose_09111505_behave_hp_20260911/best.pt',
     'processed_split_data_BEHAVE/test/Date01_Sub01_boxlarge_hand.pt'),
    ('omomo', 'smplx', 'omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt',
     'processed_split_data_OMOMO_full/test/1008.pt'),
)


def _random_window(family):
    # Same layout as a published frame's v_pred initializer (8, vs. 6 in offline data).
    rng = torch.Generator().manual_seed(43)
    return dict(human_imu=torch.randn(2, 17, 6, 9, generator=rng),
                v_init=torch.randn(2, 8, 3, generator=rng), p_init=torch.randn(2, 10, 6, generator=rng),
                trans_init=torch.randn(2, 3, generator=rng), prev_foot_pos=torch.randn(2, 2, 3, generator=rng),
                body_model_type=[family, family])


def _run_checkout(root, cfg_path, ckpt_path, inputs_path):
    sys.path.insert(0, str(root))
    from model.rnn import human_pose
    from configs import load_config
    from utils.utils import load_checkpoint

    assert Path(human_pose.__file__).resolve() == root / 'model/rnn/human_pose.py'
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cfg = load_config(str(cfg_path))
    cfg.device = 'cpu'
    model = human_pose.HumanPoseModule(cfg, torch.device('cpu'))
    load_checkpoint(model, str(ckpt_path), 'cpu', strict=True)
    windows = torch.load(inputs_path, map_location='cpu')
    model.eval()
    with torch.no_grad():
        outputs = {name: model(data) for name, data in windows.items()}

    # Exercise training backward separately from the eval oracle, with identical dropout masks.
    model.train()
    torch.manual_seed(53)
    data = windows['random']
    data['human_imu'].requires_grad_()
    out = model(data)
    loss = sum(value.square().mean() for value in out.values() if value.requires_grad)
    loss.backward()
    grads = {name: p.grad for name, p in model.named_parameters() if p.requires_grad}
    assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
    grads['input:human_imu'] = data['human_imu'].grad
    return dict(state_keys=tuple(model.state_dict()), outputs=outputs, gradients=grads)


def _assert_same(a, b, label):
    assert a.keys() == b.keys(), label
    for name in a:
        x, y = a[name], b[name]
        assert x.shape == y.shape and x.dtype == y.dtype, (label, name)
        assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)), (label, name)


@pytest.mark.parametrize('dataset,family,ckpt,seq', CASES, ids=['smplh-behave', 'smplx-omomo'])
def test_real_hp_checkpoint_all_frames_and_gradients(tmp_path, dataset, family, ckpt, seq):
    from configs import load_config
    from dataset.dataset_IMUHOI import IMUDataset
    from torch.utils.data import default_collate
    from utils.utils import build_model_input_dict

    baseline = Path(os.environ.get('IMUHOI_HP_REFERENCE_ROOT', ROOT.with_name('IMUHOI'))).resolve()
    config = RUNS / 'ot_combo_20261110' / 'local' / dataset / 'v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml'
    checkpoint, sequence = RUNS / ckpt, CORPUS / seq
    if baseline == ROOT or not (baseline / 'model/rnn/human_pose.py').is_file():
        pytest.skip('requires a separate pre-Step-A reference checkout')
    if not all(p.is_file() for p in (config, checkpoint, sequence)):
        pytest.skip('requires published HP checkpoint, paper configuration and canonical test sequence')
    cfg = load_config(str(config))
    if any(not (root / path).is_file() for root in (ROOT, baseline) for path in cfg.body_model_paths.values()):
        pytest.skip('requires both neutral body models in each checkout')
    ds = IMUDataset(str(sequence.parent), sequence_paths=[str(sequence)], window_size=70,
                    random_window=False, require_canonical_skeleton=True,
                    simulate_imu_noise=True, simulate_imu_noise_seed=42)
    batch = default_collate([ds[0]])
    real = build_model_input_dict(batch, cfg, 'cpu', add_noise=False)
    assert list(real['body_model_type']) == [family] and real['human_imu'].shape[1] == 70
    inputs = tmp_path / 'windows.pt'
    hp_keys = ('human_imu', 'v_init', 'p_init', 'trans_init', 'body_model_type')
    torch.save(dict(random=_random_window(family), real={k: real[k] for k in hp_keys}), inputs)

    runs = []
    for index, root in enumerate((baseline, ROOT)):
        path = tmp_path / f'outputs_{index}.pt'
        subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), str(root), str(config),
                        str(checkpoint), str(inputs), str(path)], cwd=root, check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1'))
        runs.append(torch.load(path, map_location='cpu'))
    old, new = runs
    assert old['state_keys'] == new['state_keys']
    for name in ('random', 'real'):
        assert len(old['outputs'][name]) == 16
        _assert_same(new['outputs'][name], old['outputs'][name], name)
    _assert_same(new['gradients'], old['gradients'], 'training gradients')


def test_partial_hp_cache_warmed_in_inference_can_train():
    from model.rnn.human_pose import HumanPoseModule

    model = HumanPoseModule.__new__(HumanPoseModule)
    torch.nn.Module.__init__(model)
    model.smoothing_half_width, model.smoothing_polyorder = 2, 2
    slots = (2, 0, 1)
    with torch.inference_mode():
        index = model._joint_index(slots, torch.device('cpu'))
        smooth = model._smoothing_matrix(9, torch.device('cpu'))
    assert {id(t) for t in model.graph_dependencies()} == {id(index), id(smooth)}
    x = torch.randn(1, 9, 3, requires_grad=True)
    model._temporal_smooth(x[:, :, model._joint_index(slots, x.device)]).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert not model.state_dict()


if __name__ == '__main__':
    tree, cfg_path, ckpt_path, inputs_path, output_path = map(Path, sys.argv[1:])
    torch.save(_run_checkout(tree, cfg_path, ckpt_path, inputs_path), output_path)
