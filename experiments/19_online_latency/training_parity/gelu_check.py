#!/usr/bin/env python3
"""GELU backward with the gradient layout of a batch_first GRU.  DEVICE=cpu|cuda (default cuda).

PyTorch 1.13.1 returns garbage from the CPU GELU backward when the upstream gradient is non-contiguous.
The same pattern (LayerNorm -> Linear -> GELU -> batch_first GRU) sits in BimanualClosure; this checks a
device in float32 and, on CUDA, inside the bfloat16 autocast region.  Measured 2026-12-02: CPU wrong
(memory-dependent garbage), CUDA correct.
"""
import math
import os
import sys

import torch

device = torch.device(os.environ.get("DEVICE", "cuda"))
gen = torch.Generator().manual_seed(0)


def exact_grad(x, upstream):
    xd = x.detach().double().cpu()
    return upstream.double().cpu() * (0.5 * (1 + torch.erf(xd / math.sqrt(2)))
                                      + xd * torch.exp(-0.5 * xd * xd) / math.sqrt(2 * math.pi))


def report(label, grad, exact, tolerance):
    err = (grad.double().cpu() - exact).abs()
    scale = float(exact.abs().max())
    wrong = int((~(err <= tolerance * scale)).sum())
    print(f"  {label:66s} max|grad| {float(grad.abs().max()):.3e}  exact max {scale:.3e}  off by > {tolerance:.0e}: "
          f"{wrong}/{err.numel()}" + ("   <== WRONG" if wrong else ""))
    return wrong


total = 0
print(f"device {device}, torch {torch.__version__}")
for B, T, H in ((800, 60, 43), (64, 60, 43), (5, 7, 43)):
    print(f"shape [{B},{T},{H}]")
    x = (2.0 * torch.randn(B, T, 96, generator=gen)).to(device).requires_grad_()
    up_t = (1e-5 * torch.randn(T, B, 96, generator=gen)).to(device).transpose(0, 1)
    g, = torch.autograd.grad(torch.nn.functional.gelu(x), x, up_t)
    total += report("float32, transposed (non-contiguous) upstream", g, exact_grad(x, up_t), 1e-3)
    for amp in ((False, True) if device.type == "cuda" else (False,)):
        torch.manual_seed(1)
        enc = torch.nn.Sequential(torch.nn.LayerNorm(H), torch.nn.Linear(H, 96), torch.nn.GELU()).to(device)
        gru = torch.nn.GRU(96, 96, batch_first=True).to(device)
        feats = torch.randn(B, T, H, generator=gen).to(device)
        grads = {}
        import contextlib
        region = torch.autocast("cuda", dtype=torch.bfloat16) if amp else contextlib.nullcontext()
        with region:
            pre = enc[1](enc[0](feats))
            encoded = enc[2](pre)
            pre.register_hook(lambda t: grads.__setitem__("pre", t.detach().clone()))
            encoded.register_hook(lambda t: grads.__setitem__("encoded", (t.detach().clone(), t.is_contiguous())))
            if encoded.is_cuda and encoded.dtype == torch.bfloat16:  # BimanualClosure.forward
                with torch.cuda.amp.autocast(enabled=False):
                    hidden, _ = gru(encoded.float())
            else:
                hidden, _ = gru(encoded)
        (1e-3 * hidden.float().square().mean()).backward()
        up_real, contiguous = grads["encoded"]
        label = f"{'bf16 autocast' if amp else 'float32'}, through a batch_first GRU (upstream {pre.dtype}, contiguous {contiguous})"
        total += report(label, grads["pre"], exact_grad(pre, up_real), 3e-2 if amp else 1e-3)
print("RESULT:", "GELU backward is correct on this device" if not total else f"{total} WRONG entries")
sys.exit(1 if total else 0)
