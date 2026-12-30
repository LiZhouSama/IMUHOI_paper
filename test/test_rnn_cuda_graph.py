"""Contracts for one CudaGraphCall, independent of the online loop or checkpoints."""
import gc
import sys
import warnings
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import model.rnn.human_pose as hp
from model.rnn.cuda_graph import CudaGraphCall, _layout, _staging_copy, _verify_equal

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA graph capture')


class Echo(nn.Module):
    def forward(self, x, *, tag=0):
        return {'value': x + tag, 'input': x, 'metadata': [None, ('echo', tag)]}


def test_cpu_eager_does_not_access_cuda_or_admit_signatures(monkeypatch):
    module = Echo().eval()
    runner = CudaGraphCall(module, max_graphs=0)
    runner.begin_sequence()
    monkeypatch.setattr(torch.cuda, 'CUDAGraph', lambda: pytest.fail('attempted CPU capture'))
    x = torch.tensor(3., requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        assert runner(x)['value'].requires_grad
        with torch.no_grad():
            for _ in range(3):
                assert runner(x)['input'] is x
    assert not runner.captured_signatures
    with pytest.raises(ValueError):
        CudaGraphCall(module, max_seen_once=-1)


def test_staging_key_and_actual_layout_agree():
    x = torch.arange(160.).reshape(2, 20, 4)
    rolling = x[:, 1:8]
    sample = x[0, :7].t().unsqueeze(0)
    changed_singleton_stride = sample.as_strided(sample.shape, (12345, *sample.stride()[1:]))
    assert _layout(sample) == _layout(changed_singleton_stride) != ()
    # A gapped permutation is not the same layout as a dense transpose. In
    # particular its key must agree with its *staged* strides, not its offset.
    for source in (x, rolling, rolling.transpose(1, 2), sample, changed_singleton_stride,
                   x[0:1].expand(3, -1, -1)):
        staged = _staging_copy(source)
        assert _layout(staged) == _layout(source)
        assert torch.equal(staged, source) and staged.data_ptr() != source.data_ptr()
    assert _layout(rolling) == _layout(rolling.contiguous()) == _layout(rolling.transpose(1, 2)) == ()


def test_exact_verify_typed_nested_values_and_nan_positions():
    reference = torch.tensor([float('nan'), -float('inf'), 42.])
    def check(a, b):
        _verify_equal({'k': [a]}, {'k': [b]}, 'output', 'Toy.forward')

    check(reference, reference.clone())
    check(float('nan'), float('nan'))
    check(torch.tensor([0x7fc00001], dtype=torch.int32).view(torch.float32), reference[:1])
    with pytest.raises(RuntimeError, match='max abs difference=0.0'):
        check(torch.tensor(-0.), torch.tensor(0.))
    cases = [(reference, reference.roll(1)), (reference, reference.double()),
             (reference, reference.reshape(3, 1)), ('HP', 'OT'), (None, False), (1, True)]
    for a, b in cases:
        with pytest.raises(RuntimeError, match=r"Toy.forward.*output\['k'\]\[0\].*max abs difference"):
            check(a, b)
    large = torch.tensor([2**60], dtype=torch.int64)
    with pytest.raises(RuntimeError, match='max abs difference=1$'):
        check(large, large + 1)
    with pytest.raises(RuntimeError, match='values differ'):
        check(torch.tensor([complex(float('nan'), 1)]), torch.tensor([complex(float('nan'), 2)]))


class TinyLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(4, 8, batch_first=True)

    def forward(self, inputs, *, hp_out, tag):
        assert hp_out is inputs['hp_out']  # Mirrors the VC call with a shared nested dict.
        y, state = self.rnn(hp_out['x'])
        return {'prediction': y + tag, 'hidden': state, 'metadata': [None, ('rnn', tag)]}


@cuda
@pytest.mark.parametrize('context', [torch.inference_mode, torch.no_grad])
def test_lstm_first_eager_second_capture_then_refresh_all_inputs(context):
    module = TinyLSTM().cuda().eval()
    calls = []  # Observe Python forward dispatch without affecting the calculation.
    hook = module.rnn.register_forward_pre_hook(lambda *_: calls.append(1))
    runner = CudaGraphCall(module, verify=False)
    runner.begin_sequence()
    try:
        with context():
            for i, (length, tag, n_graphs, n_calls) in enumerate([
                (5, 0, 0, 1), (5, 0, 1, 2), (5, 0, 1, 2),
                (7, 0, 1, 3), (7, 0, 2, 4), (5, 2, 2, 5), (5, 2, 3, 6),
                (7, 0, 3, 6), (5, 2, 3, 6), (5, 0, 3, 6),
            ]):
                x = (torch.arange(2 * length * 4, device='cuda').float() - i).view(2, length, 4) / 32
                frame = {'hp_out': {'x': x}}
                expected = module.forward(frame, hp_out=frame['hp_out'], tag=tag)
                calls.pop()  # Don't count the test's reference call.
                result = runner(frame, hp_out=frame['hp_out'], tag=tag)
                assert runner.num_graphs == n_graphs and len(calls) == n_calls
                assert torch.equal(result['prediction'], expected['prediction'])
                assert all(torch.equal(a, b) for a, b in zip(result['hidden'], expected['hidden']))
                assert result['metadata'] == expected['metadata']
    finally:
        hook.remove()


@cuda
@torch.inference_mode()
def test_borrowed_outputs_alias_static_slots_not_caller_inputs():
    runner = CudaGraphCall(Echo().eval(), verify=True)
    first = torch.zeros(4, device='cuda')
    assert runner(first)['input'] is first  # Cold call is the actual eager result.
    x = first + 2
    ref = weakref.ref(x)
    out = runner(x)
    assert runner.num_graphs == 1 and out['input'].data_ptr() != x.data_ptr()
    saved = out['value'].clone()
    del x
    gc.collect()
    assert ref() is None
    runner.begin_sequence()
    next_out = runner(first + 9)
    assert out is next_out
    assert out['input'].eq(9).all() and out['value'].eq(9).all() and saved.eq(2).all()
    assert first.eq(0).all()


@cuda
@torch.no_grad()
def test_tensor_alias_pattern_is_in_signature_and_distinct_views_are_independent():
    class Pair(nn.Module):
        def forward(self, pair):
            a, b = pair
            return a + b, a, b, a is b

    runner = CudaGraphCall(Pair().eval())
    x = torch.arange(8, device='cuda')
    view = x.view_as(x)
    for i, b in enumerate((x, x, view, view, x)):
        total, first, second, same = runner([x, b])
        assert torch.equal(total, x + b) and same == (x is b)
        assert runner.num_graphs == (0, 1, 1, 2, 2)[i]
        if i == 3:
            assert first.data_ptr() != second.data_ptr()  # Original views shared storage.
        elif i in (1, 4):
            assert first is second


@cuda
@torch.no_grad()
def test_packed_rolling_views_and_singleton_strides_reuse_slots():
    runner = CudaGraphCall(Echo().eval(), verify=True)
    for i, (length, offset) in enumerate(((12, 1), (21, 3), (35, 5), (9, 0))):
        x = torch.arange(2 * length * 4, device='cuda').reshape(2, length, 4)[:, offset:offset + 4]
        if i == 3:
            x = x.contiguous()
        result = runner(x)
        assert torch.equal(result['value'], x) and runner.num_graphs == int(i > 0)
    for i in range(3):
        x = torch.arange(16, device='cuda').view(4, 4).t().unsqueeze(0)
        x = x.as_strided(x.shape, (999 + i, *x.stride()[1:]))
        result = runner(x)
        if i > 0:
            assert result['input'].stride()[1:] == x.stride()[1:] and runner.num_graphs == 2


@cuda
def test_eval_grad_device_and_inference_mode_guards():
    module = Echo().eval()
    runner = CudaGraphCall(module)
    x = torch.ones(2, device='cuda', requires_grad=True)
    for _ in range(2):
        assert runner(x)['value'].requires_grad
    module.train()
    with torch.no_grad():
        for _ in range(2):
            assert runner(x)['input'] is x
        module.eval()
        assert runner(x)['input'] is x and runner.num_graphs == 0
        assert runner(x)['input'] is not x and runner.num_graphs == 1
        for tag in (object(), torch.tensor(3.)):
            # A mixed-device or unsupported leaf anywhere prevents admission,
            # even if forward happens not to use it.
            class Ignore(nn.Module):
                def forward(self, data):
                    return data['x']
            ignored = CudaGraphCall(Ignore().eval())
            assert all(ignored({'x': x, 'unused': tag}) is x for _ in range(3))
            assert not ignored.num_graphs
    with torch.inference_mode():
        assert runner(x)['input'] is x
        assert runner(x)['input'] is not x and runner.num_graphs == 2
    with torch.no_grad():
        assert not runner(x)['value'].is_inference()


@cuda
@torch.no_grad()
def test_item_capture_failure_warns_once_and_recovers_stream_rng_and_other_graphs():
    class Sync(nn.Module):
        def forward(self, x, *, sync=True):
            return x + (x[0].item() if sync else 2)

    runner = CudaGraphCall(Sync().eval())
    caller = torch.cuda.Stream()
    with torch.cuda.stream(caller), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for i in range(5):
            if i == 3:
                runner.begin_sequence()  # Must not re-arm a failed signature.
            x = torch.full((2,), i + 1, device='cuda')
            assert torch.equal(runner(x), x * 2)
            assert torch.cuda.current_stream() == caller
            assert not torch.cuda.is_current_stream_capturing()
        messages = [str(w.message) for w in caught if 'Sync.forward' in str(w.message)]
        assert len(messages) == 1 and 'RuntimeError' in messages[0] and not runner.num_graphs
        # A failed cudaStreamEndCapture on 1.13 can leave the default generator
        # in graph-capture mode even after otherwise successful eager arithmetic.
        assert torch.isfinite(torch.rand(8, device='cuda')).all()
        for i in range(3):
            assert torch.equal(runner(x + i, sync=False), x + i + 2)
        assert runner.num_graphs == 1


@cuda
@torch.no_grad()
def test_replay_failure_never_returns_last_good_output(monkeypatch):
    runner = CudaGraphCall(Echo().eval())
    x = torch.ones(4, device='cuda')
    runner(x)
    runner(x)
    count = []

    def fail_replay(self):
        count.append(1)
        raise RuntimeError('injected replay error')

    monkeypatch.setattr(torch.cuda.CUDAGraph, 'replay', fail_replay)
    with pytest.warns(RuntimeWarning, match=r'Echo.forward.*injected replay error') as caught:
        for i in (2, 3):
            changed = x + i
            out = runner(changed)
            assert out['input'] is changed and torch.equal(out['value'], changed)
    assert len(caught) == len(count) == 1 and not runner.num_graphs


@cuda
@torch.no_grad()
def test_verify_catches_input_mutation_before_eager_can_mask_it():
    class Mutating(nn.Module):
        def forward(self, data):
            return data['x'].add_(1)

    runner = CudaGraphCall(Mutating().eval(), verify=True)
    warm = torch.zeros(2, device='cuda')
    assert runner({'x': warm}) is warm and warm.eq(1).all()
    x = torch.full_like(warm, 7)
    with pytest.raises(RuntimeError, match=r"Mutating.forward.*args\[0\]\['x'\].*max abs difference=1"):
        runner({'x': x})
    assert not runner.num_graphs and x.eq(7).all()


@cuda
@torch.no_grad()
@pytest.mark.parametrize('bad_key', ['value', 'label'])
def test_verify_switch_reads_per_sequence_and_reports_bad_leaf(monkeypatch, bad_key):
    class Diverges(nn.Module):
        def forward(self, x):
            recording = torch.cuda.is_current_stream_capturing()
            return {'value': x + int(recording and bad_key == 'value'),
                    'label': recording and bad_key == 'label'}

    monkeypatch.delenv('IMUHOI_CUDA_GRAPH_VERIFY', raising=False)
    runner = CudaGraphCall(Diverges().eval())
    x = torch.ones(3, device='cuda')
    runner.begin_sequence()
    runner(x)
    monkeypatch.setenv('IMUHOI_CUDA_GRAPH_VERIFY', '1')
    runner(x)
    assert runner.num_graphs == 1
    runner.begin_sequence()
    with pytest.raises(RuntimeError, match=rf"Diverges.forward.*output\['{bad_key}'\].*max abs difference=1"):
        runner(x)


@cuda
@torch.no_grad()
def test_graph_and_cold_admission_bounds_warn_only_once():
    runner = CudaGraphCall(Echo().eval(), max_graphs=2, max_seen_once=1)
    x = torch.ones(2, device='cuda')
    with pytest.warns(RuntimeWarning, match='signature limit') as caught:
        assert runner(x, tag=1)['input'] is x
        for tag in range(2, 8):
            assert runner(x, tag=tag)['input'] is x
        assert runner(x, tag=1)['input'] is not x
        assert runner(x, tag=2)['input'] is x  # Admission slot freed by the capture above.
        assert runner(x, tag=2)['input'] is not x
        for _ in range(3):
            assert runner(x, tag=3)['input'] is x  # Both graph slots occupied.
            assert torch.equal(runner(x + 8, tag=1)['value'], x + 9)
    assert len(caught) == 1 and len(runner.captured_signatures) == 2


@cuda
@torch.no_grad()
def test_fingerprint_tracks_parameter_and_buffer_storage_not_values(monkeypatch):
    class Affine(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(2))
            self.register_buffer('bias', torch.zeros(2))

        def forward(self, x):
            return x * self.scale + self.bias

    module = Affine().cuda().eval()
    runner = CudaGraphCall(module)
    x = torch.arange(2, device='cuda') + 1
    for replace in ('parameter', 'buffer'):
        runner(x)
        runner(x)
        assert runner.num_graphs == 1
        module.scale.add_(2)
        module.bias.add_(1)
        runner.begin_sequence()
        assert runner.num_graphs == 1
        # The full parameter walk must not occur on a hot frame.
        with monkeypatch.context() as hot:
            hot.setattr(module, 'named_parameters', lambda *a, **kw: pytest.fail('per-frame fingerprint'))
            assert torch.equal(runner(x), module(x))
        if replace == 'parameter':
            module.scale.data = module.scale.data.clone() + 5
        else:
            module.bias = module.bias.clone() - 3
        runner.begin_sequence()
        assert runner.num_graphs == 0 and not runner.captured_signatures
        assert torch.equal(runner(x), module(x)) and runner.num_graphs == 0


@cuda
@torch.inference_mode()
def test_hp_graph_keeps_evicted_smoothing_matrix_alive(monkeypatch):
    # Use the actual HP forward/LSTMs and real cache eviction policy. Only
    # asset loading is stubbed: FK is not needed to exercise the smoothing GEMM.
    monkeypatch.setattr(hp, 'load_body_models_from_cfg', lambda *a, **kw: ({'smplh': nn.Module()}, 'smplh'))
    cfg = SimpleNamespace(human_pose_hidden=8, human_pose_layers=1, human_pose_dropout=0.,
                          human_pose_smoothing_half_width=7, human_pose_smoothing_polyorder=2)
    module = hp.HumanPoseModule(cfg, torch.device('cuda'), no_trans=True).cuda().eval()
    module.body_model = None
    runner = CudaGraphCall(module, verify=True)
    length = 70
    data = {k: torch.randn(shape, device='cuda') for k, shape in {
        'human_imu': (1, length, 6, 9), 'v_init': (1, 6, 3), 'p_init': (1, 10, 6),
    }.items()}
    device = data['human_imu'].device
    runner(data)
    runner(data)
    assert runner.num_graphs == 1
    # The test must not be the owner of the captured matrix.
    captured_matrix = weakref.ref(module._smoothing_matrix(length, device))
    original_ptr = captured_matrix().data_ptr()
    for n in range(80, 100):
        module._smoothing_matrix(n, device)
    assert all(t.data_ptr() != original_ptr for t in module._smoothing_matrix_cache.values())
    gc.collect()
    assert captured_matrix() is not None, 'live graph lost its evicted smoothing constant'
    # Fill *and hold* many equal-sized blocks to make stale raw pointers visible.
    churn = [torch.full((length, length), -17., device=device) for _ in range(32)]
    assert all(t.data_ptr() != original_ptr for t in churn)
    del churn
    runner.begin_sequence()
    fresh = dict(data, human_imu=data['human_imu'] + 1)
    expected = module(fresh)
    actual = runner(fresh)
    assert runner.num_graphs == 1 and expected.keys() == actual.keys()
    assert all(torch.equal(v, actual[k]) for k, v in expected.items())
