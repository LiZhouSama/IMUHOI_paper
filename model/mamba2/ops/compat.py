"""Compatibility for Triton 3.1's torch-2-only autotune timer on torch 1.x."""
from time import perf_counter

import torch


def _do_bench(fn, warmup=25, rep=100, grad_to_none=None, quantiles=None,
              fast_flush=True, return_mode="mean", **_kwargs):
    # The scan autotuner needs a short timing sample, not the dynamo-based
    # stream/interface used by triton.testing.do_bench in this release.
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(5):
        for param in grad_to_none or ():
            param.grad = None
        start = perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - start))
    times.sort()
    if quantiles is not None:
        return [times[min(int(q * len(times)), len(times) - 1)] for q in quantiles]
    return {"mean": sum(times) / len(times), "median": times[2],
            "min": times[0], "max": times[-1]}[return_mode]


def apply_compat():
    import triton
    if torch.__version__.split('.')[0] == '1' and triton.__version__.startswith('3.1.'):
        # Patch only the autotuner's imported reference. Leave the public
        # triton.testing.do_bench available to callers with its original API.
        import triton.runtime.autotuner as autotuner
        autotuner.do_bench = _do_bench
