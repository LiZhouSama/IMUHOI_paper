#!/usr/bin/env python3
"""Run one training entry point from a chosen code tree (used by drive.py).

    python run_train.py REPO {vc|ot|<script path>} [training args ...]

"vc" / "ot" are aliases of train/rnn/train_velocity_contact.py and train/rnn/train_object_trans.py.  A CPU-only
run should use the alias: single-lane queue runners decide by the script path in the command line whether a
training job is using the GPU.

Environment
  TRAINPAR_THREADS    number of CPU threads.
  TRAINPAR_SAFE_GELU  "1": make the gradient that reaches every GELU contiguous.  PyTorch 1.13.1 returns garbage
                      from the CPU GELU backward when that gradient is non-contiguous, which is what a batch_first
                      GRU / LSTM hands back (BimanualClosure: LayerNorm -> Linear -> GELU -> GRU).  The forward
                      values are untouched.  The CUDA kernel is correct, so GPU runs do not need it.
  TRAINPAR_DUMP       path: write the first forward outputs and first-step gradients there (dump_hooks.py).
"""
import os
import runpy
import sys

ALIASES = {"vc": "train/rnn/train_velocity_contact.py", "ot": "train/rnn/train_object_trans.py"}

repo, which, args = sys.argv[1], sys.argv[2], sys.argv[3:]
script = os.path.join(repo, ALIASES.get(which, which))
os.chdir(repo)
sys.path.insert(0, repo)
sys.argv = [script] + args

import torch  # noqa: E402

threads = int(os.environ.get("TRAINPAR_THREADS", "0"))
if threads:
    torch.set_num_threads(threads)
if os.environ.get("TRAINPAR_SAFE_GELU") == "1":
    import torch.nn.functional as F

    class _ContiguousGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad):
            return grad.contiguous()

    _native_gelu = F.gelu

    def _safe_gelu(input, *args, **kwargs):
        return _ContiguousGrad.apply(_native_gelu(input, *args, **kwargs))

    F.gelu = _safe_gelu
    print("[run_train] GELU wrapped: upstream gradient made contiguous (CPU backward bug workaround)", flush=True)
if os.environ.get("TRAINPAR_DUMP"):
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    import dump_hooks
    dump_hooks.install(os.environ["TRAINPAR_DUMP"])
runpy.run_path(script, run_name="__main__")
