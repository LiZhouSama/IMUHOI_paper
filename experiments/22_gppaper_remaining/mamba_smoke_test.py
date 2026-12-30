#!/usr/bin/env python3
"""10-second GPU smoke test for Mamba-2 Triton SSD scan + OT closed-loop recurrence."""
from __future__ import annotations

import sys
from pathlib import Path
import torch

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))

from easydict import EasyDict as edict  # noqa: E402
from model.mamba2 import apply_recurrent_core  # noqa: E402
from model.rnn.base import RNN, RNNWithInit  # noqa: E402


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required for Mamba-2 Triton smoke test"
    dev = torch.device("cuda:0")
    gname = torch.cuda.get_device_name(0)
    cfg = edict({
        "recurrent_core": "mamba2",
        "mamba2": {
            "d_state": 16,
            "headdim": 16,
            "d_conv": 4,
            "inner_mult": 2.4,
            "init_rank": 2,
            "scan_impl": "triton",
            "activation_checkpoint": True,
        },
    })

    class ToyContainer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.r1 = RNN(n_input=32, n_output=16, n_hidden=128, n_rnn_layer=2, dropout=0.1)
            self.r2 = RNNWithInit(n_input=32, n_output=16, n_hidden=192, n_init=24, n_rnn_layer=2, dropout=0.1)

    m = ToyContainer()
    apply_recurrent_core(m, cfg)
    m.to(dev).train()

    x = torch.randn(8, 64, 32, device=dev, requires_grad=True)
    init = torch.randn(8, 24, device=dev, requires_grad=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y1, _ = m.r1.forward_with_state(x)
        y2, st = m.r2.forward_with_state(x, x_init=init)
        y_step, _ = m.r2.step(x[:, 0], state=st)
        loss = y1.float().pow(2).mean() + y2.float().pow(2).mean() + y_step.float().pow(2).mean()

    loss.backward()
    torch.cuda.synchronize()
    assert x.grad is not None and torch.isfinite(x.grad).all(), "Non-finite grad in Mamba-2 Triton smoke test!"
    print(f"MAMBA2_SMOKE_PASS gpu={gname} loss={loss.item():.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
