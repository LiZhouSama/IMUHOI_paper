"""Coverage of the opt-in sampling protocol, including real DataLoader indexing."""
import pytest
import torch
from easydict import EasyDict
from torch.utils.data import RandomSampler, WeightedRandomSampler

from dataset.dataset_IMUHOI import IMUDataset
from train.rnn import train_utils


def write_sequences(root, lengths):
    paths = []
    for t in lengths:
        path = root / f't{t}.pt'
        torch.save(dict(
            pose=torch.zeros(t, 72), has_object=False, gender='neutral',
            human_imu=torch.zeros(t, 6, 9), trans=torch.zeros(t, 3),
            position_global_full_gt_world=torch.zeros(t, 24, 3),
            rotation_global=torch.eye(3).expand(t, 24, 3, 3),
        ), path)
        paths.append(str(path))
    return paths


@pytest.mark.parametrize('w,expected', [
    (4, {'t28': [6, 10, 14, 18], 't15': [2, 6, 10], 't9': [1, 5], 't5': [1]}),
    (8, {'t28': [6, 14], 't15': [4], 't9': [1]}),
])
def test_centered_tiling(tmp_path, w, expected):
    paths = write_sequences(tmp_path, [28, 15, 9, 5, 4])
    ds = IMUDataset(str(tmp_path), sequence_paths=paths, window_size=w, test_window_tile_frames=16)
    assert len(ds) == sum(map(len, expected.values()))
    before = torch.random.get_rng_state()
    samples = [ds[i] for i in range(len(ds))]
    assert torch.equal(torch.random.get_rng_state(), before)
    assert [(s['seq_name'], s['window_start'], s['window_end']) for s in samples] == [
        (seq, start, start + w) for seq, starts in expected.items() for start in starts]
    with pytest.raises(IndexError):
        ds[len(ds)]


def test_defaults_follow_original_index_and_rng(tmp_path):
    paths = write_sequences(tmp_path, [12, 22])
    for deterministic in (True, False):
        ds = IMUDataset(str(tmp_path), sequence_paths=paths, window_size=4, random_window=not deterministic)
        assert len(ds) == 2
        for i, t in enumerate((12, 22)):
            state = torch.random.get_rng_state()
            start = (1 + (t - 5) // 2 if deterministic else torch.randint(1, t - 4 + 1, (1,)).item())
            post = torch.random.get_rng_state()
            torch.random.set_rng_state(state)
            sample = ds[i]
            assert (sample['seq_name'], sample['window_start']) == (f't{t}', start)
            assert torch.equal(torch.random.get_rng_state(), post)
    whole = IMUDataset(str(tmp_path), sequence_paths=paths, full_sequence=True)
    assert [(whole[i]['window_start'], whole[i]['window_end']) for i in range(2)] == [(0, 12), (0, 22)]


@pytest.mark.parametrize('weighted,k', [(True, 1), (True, 3), (False, 1), (False, 3)])
def test_real_loaders(tmp_path, weighted, k):
    write_sequences(tmp_path, [4, 5, 16, 25])
    cfg = EasyDict(dict(datasets={'behave': dict(train_path=str(tmp_path), test_path=str(tmp_path),
                                                body_model_type='smplh')},
                        body_model_paths=dict(smplh='neutral.npz'), train_datasets=['behave'],
                        train=dict(window=4), test=dict(window=4), debug=False,
                        batch_size=3, windows_per_sequence=k, num_workers=0,
                        deterministic_test_windows=True, dataloader_pin_memory=False))
    if weighted:
        cfg.train_window_sampling = 'length'
        cfg.test_window_tile_frames = 8
    train, test = train_utils.create_dataloaders(cfg)
    assert len(train.dataset) == 3 and len(train.sampler) == k * 3 and len(train) == k
    if weighted:
        assert isinstance(train.sampler, WeightedRandomSampler) and train.sampler.replacement
        assert train.sampler.weights.tolist() == [s['seq_len'] - 4 for s in train.dataset.sequence_info]
        assert len(test.dataset) == 5
    else:
        assert type(train.sampler) is RandomSampler and train.sampler.replacement == (k > 1)
        assert len(test.dataset) == 3
        for i, info in enumerate(test.dataset.sequence_info):
            assert test.dataset[i]['window_start'] == 1 + (info['seq_len'] - 5) // 2
    assert not test.drop_last and train.drop_last


@pytest.mark.parametrize('clip,expected_grad', [(None, 10.), (0., 10.), (1., 1.)])
def test_hp_clipping_opt_in(monkeypatch, clip, expected_grad):
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(0)
    trainer = object.__new__(train_utils.BaseTrainer)
    # 'gradient_clip' already exists in legacy configs and must not affect HP.
    trainer.cfg = EasyDict(gradient_clip=0.001)
    if clip is not None:
        trainer.cfg.hp_gradient_clip = clip
    trainer.model, trainer.device = model, torch.device('cpu')
    trainer.train_loader = [torch.tensor([[10.]])]
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=1.)
    trainer.amp_enabled, trainer.amp_dtype = False, torch.float32
    trainer.scaler = train_utils.GradScaler(enabled=False)
    trainer.writer, trainer.n_iter = None, 0
    monkeypatch.setattr(train_utils, 'build_model_input_dict', lambda x, *a, **kw: x)
    trainer.model_forward = lambda x, **kw: model(x)
    trainer.loss_fn = lambda output, *a: (output.sum(), {}, {})
    trainer.train_epoch(0)
    assert -model.weight.item() == pytest.approx(expected_grad)
