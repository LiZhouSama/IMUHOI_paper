"""Opt-in CUDA graph replay for a single inference-only ``module.forward``."""
from __future__ import annotations

import math
import os
import struct
import warnings
from dataclasses import dataclass
from itertools import chain
from typing import Optional

import torch


class _UnsupportedInput(Exception):
    pass


def _literal_key(value):
    kind = type(value)
    if kind is float:
        # Stable for NaNs and distinguishes -0.0 (a possible host branch).
        return (kind, struct.pack('!d', value))
    if value is None or kind in (str, int, bool):
        return (kind, value)
    raise _UnsupportedInput


def _layout(tensor):
    """Order of a dense permutation; () denotes ordinary contiguous staging."""
    if tensor.is_contiguous():
        return ()
    shape, strides = tensor.shape, tensor.stride()
    order = sorted((i for i, n in enumerate(shape) if n > 1), key=strides.__getitem__)
    expected = 1
    for i in order:
        if strides[i] != expected:
            return ()  # Gaps or overlap: stage a packed, contiguous copy.
        expected *= shape[i]
    return tuple(order)


def _node_key(value, memo, tensors):
    kind = type(value)
    is_tensor = isinstance(value, torch.Tensor)
    if not is_tensor and kind not in (dict, list, tuple):
        return _literal_key(value)
    identity = id(value)
    if identity in memo:
        if memo[identity] is None:  # Self-referential containers are not input trees.
            raise _UnsupportedInput
        return ('ref', memo[identity])
    index = len(memo)
    memo[identity] = None
    if is_tensor:
        if (kind is not torch.Tensor or not value.is_cuda or value.layout != torch.strided or value.is_nested
                or value.is_quantized or value.is_conj() or value.is_neg()
                or (tensors and value.device != tensors[0].device)):
            raise _UnsupportedInput
        tensors.append(value)
        node = (torch.Tensor, tuple(value.shape), value.dtype, value.device, _layout(value))
    elif kind is dict:
        # A forward can iterate a dict, including **kwargs, in insertion order.
        node = (dict, tuple((_literal_key(k), _node_key(v, memo, tensors)) for k, v in value.items()))
    else:
        node = (kind, tuple(_node_key(v, memo, tensors) for v in value))
    memo[identity] = index
    return node


def _describe(args, kwargs):
    """Freeze host structure, not device values or source pointers. Number aliases by traversal."""
    tensors, memo = [], {}
    key = (torch.is_inference_mode_enabled(), _node_key(args, memo, tensors), _node_key(kwargs, memo, tensors))
    if not tensors:
        raise _UnsupportedInput
    return key, tensors


def _static_tree(tree, replacements):
    """Rebuild host containers without retaining any caller-owned container or tensor."""
    identity = id(tree)
    if identity in replacements:
        return replacements[identity]
    kind = type(tree)
    if kind is dict:
        result = {k: _static_tree(v, replacements) for k, v in tree.items()}
    elif kind in (tuple, list):
        result = kind(_static_tree(v, replacements) for v in tree)
    else:
        return tree  # Immutable literal; tensor leaves are already in replacements.
    replacements[identity] = result
    return result


def _staging_copy(tensor):
    # preserve_format keeps a dense transpose's strides. For gapped inputs with
    # a permuted dimension order, 1.13 clone() can also produce a *permuted*
    # dense result. Explicitly pack those to honor their contiguous cache key.
    if not tensor.is_contiguous() and not _layout(tensor):
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor.clone()


def _verify_equal(actual, expected, path, name):
    def mismatch(detail, delta='n/a'):
        raise RuntimeError(f'{name}: CUDA graph verification failed at {path}: {detail}; '
                           f'max abs difference={delta}')

    if isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
        if (actual.shape, actual.dtype, actual.device) != (expected.shape, expected.dtype, expected.device):
            mismatch(f'{actual.shape}/{actual.dtype}/{actual.device} != '
                     f'{expected.shape}/{expected.dtype}/{expected.device}')
        if actual.is_complex():
            actual, expected = torch.view_as_real(actual), torch.view_as_real(expected)
        if actual.is_floating_point():
            # torch.equal would accept +0/-0 and reject matching NaNs. Compare
            # same-width integer views first (one exact check in the common case).
            bits = {2: torch.int16, 4: torch.int32, 8: torch.int64}[actual.element_size()]
            a_bits, b_bits = actual.view(bits), expected.view(bits)
            if torch.equal(a_bits, b_bits):
                return
            diff = (a_bits != b_bits) & ~(torch.isnan(actual) & torch.isnan(expected))
        else:
            diff = actual != expected
        if diff.any().item():
            # Only copy mismatching values on the exceptional path. Python
            # subtraction also avoids overflow / lost low bits for int64/bool.
            left, right = actual[diff].tolist(), expected[diff].tolist()
            deltas = (abs(a - b) for a, b in zip(left, right))
            mismatch('tensor values differ', max(math.inf if math.isnan(d) else d for d in deltas))
    elif type(actual) is not type(expected):
        mismatch(f'{type(actual).__name__} != {type(expected).__name__}')
    elif isinstance(actual, dict):
        if list(actual) != list(expected):
            mismatch(f'keys {list(actual)!r} != {list(expected)!r}')
        for key in actual:
            _verify_equal(actual[key], expected[key], f'{path}[{key!r}]', name)
    elif isinstance(actual, (tuple, list)):
        if len(actual) != len(expected):
            mismatch(f'length {len(actual)} != {len(expected)}')
        for i, (a, b) in enumerate(zip(actual, expected)):
            _verify_equal(a, b, f'{path}[{i}]', name)
    elif actual != expected and not (type(actual) is float and math.isnan(actual) and math.isnan(expected)):
        delta = abs(actual - expected) if isinstance(actual, (int, float)) else 'n/a'
        mismatch(f'{actual!r} != {expected!r}', delta)


def _repair_capture(stream):
    """Complete a clean capture to balance 1.13's default CUDA generator prologue.

    cudaStreamEndCapture ends even an invalidated capture, but on that error
    CUDAGraph::capture_end throws *before* CUDAGeneratorImpl::capture_epilogue.
    Merely restoring the stream (or empty_cache/synchronize) leaves subsequent
    eager random ops broken. No replay, random draws or seed reset are needed.
    """
    with torch.cuda.stream(stream):
        marker = torch.empty((), dtype=torch.uint8, device=stream.device)
        repair = torch.cuda.CUDAGraph()
        repair.capture_begin()
        try:
            marker.zero_()
        finally:
            repair.capture_end()


def _capture_forward(module, args, kwargs, device):
    with torch.cuda.device(device):
        caller = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        body_error_id = None
        # torch.cuda.graph synchronizes pending work (including the staging
        # clones) before beginning capture. Its 1.13 __exit__ calls capture_end
        # BEFORE restoring the stream: an independent outer guard is essential.
        try:
            with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
                try:
                    outputs = module.forward(*args, **kwargs)
                except BaseException as exc:
                    body_error_id = id(exc)  # Don't retain a traceback/caller-input cycle.
                    raise
        except Exception as exc:
            if id(exc) != body_error_id and torch.__version__.split('.')[:2] == ['1', '13']:
                _repair_capture(side)
            raise
        finally:
            caller.wait_stream(side)
        return graph, outputs


@dataclass
class _Entry:
    graph: torch.cuda.CUDAGraph
    inputs: list
    args: tuple
    kwargs: dict
    outputs: object
    keepalive: tuple

    def replay(self, tensors):
        for dst, src in zip(self.inputs, tensors):
            dst.copy_(src)
        self.graph.replay()  # Capture records kernels; even the second call must launch them.
        return self.outputs


class CudaGraphCall:
    """Wrap one module's **forward** (not nn.Module.__call__ or its outer hooks).

    ``runner = CudaGraphCall(module)``; call ``runner.begin_sequence()`` once
    before each independent sequence, then ``runner(*args, **kwargs)`` at the
    eligible calls. The first use implicitly begins a sequence if necessary.
    An eligible signature runs eagerly once to populate lazy caches; its second
    use captures and replays. Training, grad-enabled, CPU, autocast, cuDNN
    benchmarking, unsupported inputs and overflow calls stay eager. Plain nested
    dict/list/tuple inputs may contain single-device strided CUDA tensors and
    str/int/float/bool/None literals. Dict order and tensor identity patterns
    matter. Distinct views that share storage are staged *independently*.

    Replay outputs (including views and pass-through inputs) are **borrowed**:
    do not mutate the returned structure/tensors or feed them back as staging
    sources. Use ``t.detach().clone()`` for values needed past the next replay of
    this signature; ``detach()`` alone still aliases graph memory.
    CPU and non-tensor results must be capture-time constants. The wrapper holds
    no caller inputs. It holds parameter/buffer storage and, if implemented,
    ``module.graph_dependencies()`` (an iterable of tensors) for each live graph.
    Modules must expose non-registered, evictable cache entries used by forward
    through this hook. Evicted constants must be semantically interchangeable.

    Use a deterministic, read-only forward after warmup. Replay runs *no* Python:
    no RNG, changing host control/config, stateful hooks, mutation of inputs or
    externally visible host state. Keep the module and all children in eval and
    their storages fixed within a sequence. Updates to existing weight storage
    are visible; begin_sequence invalidates on parameter/buffer reallocation. Calls and use
    of borrowed outputs must be stream-ordered by the caller. Not reentrant:
    capture must not race CUDA work from another thread (e.g. a vis worker).

    ``verify=None`` samples IMUHOI_CUDA_GRAPH_VERIFY=1 at each sequence boundary;
    an explicit bool overrides it. Verification runs eager too, checks staged
    inputs for mutation and checks outputs exactly (matching NaNs compare equal).
    ``num_graphs`` and ``captured_signatures`` expose live capture state without
    retaining inputs. Capture/replay failures warn once and permanently disable
    that signature for this runner. Verification errors raise, never silently pass.
    """

    def __init__(self, module: torch.nn.Module, *, max_graphs: int = 8,
                 max_seen_once: int = 64, verify: Optional[bool] = None):
        if max_graphs < 0 or max_seen_once < 0:
            raise ValueError('CUDA graph cache limits must be non-negative')
        self.module = module
        self.max_graphs = max_graphs
        self.max_seen_once = max_seen_once
        self.verify = verify
        self._name = f'{type(module).__qualname__}.forward'
        self._graphs = {}
        self._seen_once = set()
        self._disabled = set()
        self._warned_limit = False
        self._fingerprint = None

    @property
    def num_graphs(self):
        return len(self._graphs)

    @property
    def captured_signatures(self):
        return tuple(self._graphs)

    def begin_sequence(self):
        """Refresh the debug switch and check registered storage once, not per frame."""
        self._verify = (os.environ.get('IMUHOI_CUDA_GRAPH_VERIFY') == '1'
                        if self.verify is None else self.verify)
        state = chain(self.module.named_parameters(), self.module.named_buffers())
        fingerprint = tuple((name, t.data_ptr(), t.device, t.dtype, tuple(t.shape), t.stride())
                            for name, t in state)
        if fingerprint != self._fingerprint:
            # Replays may still be reading the old storages on the caller's stream.
            for device in {entry.inputs[0].device for entry in self._graphs.values()}:
                torch.cuda.synchronize(device)
            self._graphs.clear()
            self._seen_once.clear()
            self._fingerprint = fingerprint
        self._state_devices = {item[2] for item in fingerprint}
        self._all_eval = not any(m.training for m in self.module.modules())

    def _capture(self, args, kwargs, tensors, device):
        static = [_staging_copy(t) for t in tensors]
        replacements = {id(t): s for t, s in zip(tensors, static)}
        static_args, static_kwargs = _static_tree((args, kwargs), replacements)
        graph, outputs = _capture_forward(self.module, static_args, static_kwargs, device)
        # detach() pins the *current storage*, even if Module._apply/flatten
        # later changes the storage of the same Parameter object via .data/set_.
        params = chain(self.module.parameters(), self.module.buffers())
        keepalive = tuple(t.detach() for t in params)
        dependencies = getattr(self.module, 'graph_dependencies', None)
        if dependencies is not None:
            keepalive += tuple(dependencies())
        return _Entry(graph, static, static_args, static_kwargs, outputs, keepalive)

    def _at_limit(self):
        if not self._warned_limit:
            self._warned_limit = True
            warnings.warn(f'{self._name}: CUDA graph signature limit reached '
                          f'({self.max_graphs} graphs, {self.max_seen_once} cold signatures); '
                          'overflow calls run eagerly', RuntimeWarning, stacklevel=3)

    def __call__(self, *args, **kwargs):
        forward = self.module.forward
        if (self.module.training or torch.is_grad_enabled() or torch.is_autocast_enabled()
                or torch.backends.cudnn.benchmark):
            return forward(*args, **kwargs)
        try:
            key, tensors = _describe(args, kwargs)
        except _UnsupportedInput:
            return forward(*args, **kwargs)
        if torch.cuda.is_current_stream_capturing():
            return forward(*args, **kwargs)  # Let the outer graph own this call.
        if self._fingerprint is None:
            self.begin_sequence()
        device = tensors[0].device
        if (not self._all_eval or self._state_devices - {device} or key in self._disabled):
            return forward(*args, **kwargs)
        entry = self._graphs.get(key)
        if entry is None:
            if len(self._graphs) >= self.max_graphs:
                self._at_limit()
                return forward(*args, **kwargs)
            if key not in self._seen_once:
                # Tombstones also consume admission slots: a stream of distinct
                # failing signatures cannot grow the negative cache indefinitely.
                if len(self._seen_once) + len(self._disabled) >= self.max_seen_once:
                    self._at_limit()
                    return forward(*args, **kwargs)
                result = forward(*args, **kwargs)
                self._seen_once.add(key)
                return result
            self._seen_once.remove(key)

        try:
            if entry is None:
                entry = self._capture(args, kwargs, tensors, device)
                self._graphs[key] = entry
            result = entry.replay(tensors)
        except Exception as exc:
            self._graphs.pop(key, None)
            self._disabled.add(key)
            warnings.warn(f'{self._name}: CUDA graph failed for signature {hash(key):x}: '
                          f'{type(exc).__name__}: {exc}; permanently using eager for this signature',
                          RuntimeWarning, stacklevel=2)
        else:
            if self._verify:
                try:
                    # Compare BEFORE eager can mutate the caller's inputs too.
                    _verify_equal(entry.args, args, 'args', self._name)
                    _verify_equal(entry.kwargs, kwargs, 'kwargs', self._name)
                    _verify_equal(result, forward(*args, **kwargs), 'output', self._name)
                except RuntimeError:
                    del self._graphs[key]
                    self._disabled.add(key)
                    raise
            return result

        # Leave the exception scope (and its references to a partial capture)
        # before evaluating fallback. Never return a stale static result. A
        # genuinely fatal CUDA context error must propagate, not look like success.
        entry = None
        torch.cuda.synchronize(device)
        return forward(*args, **kwargs)
