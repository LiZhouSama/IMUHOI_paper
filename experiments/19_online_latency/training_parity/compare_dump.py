#!/usr/bin/env python3
"""Compare the first-step diagnostics two short runs wrote (dump_hooks.py):  python compare_dump.py A.pt B.pt"""
import sys

import torch

a, b = (torch.load(p, map_location="cpu") for p in sys.argv[1:3])


def same(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and torch.equal(
        x.contiguous().view(-1).view(torch.uint8), y.contiguous().view(-1).view(torch.uint8))


bad = 0
for key in sorted(set(a["forward"]) | set(b["forward"])):
    x, y = a["forward"].get(key), b["forward"].get(key)
    if x is None or y is None:
        print(f"forward {key}: recorded on one side only")
        bad += 1
        continue
    diff = [n for n in sorted(set(x) | set(y)) if n not in x or n not in y or not same(x[n], y[n])]
    bad += len(diff)
    dtypes = sorted({str(v.dtype).replace("torch.", "") for v in x.values()})
    print(f"forward {key}: {len(x)} tensors ({', '.join(dtypes)}), differing {len(diff)}")
    for n in diff[:12]:
        if n in x and n in y and x[n].shape == y[n].shape:
            d = (x[n].double() - y[n].double()).abs()
            print(f"     {n}: dtype {x[n].dtype}/{y[n].dtype}, max|d| {float(d.max()):.3e}, {int((d > 0).sum())}/{d.numel()} differ")
        else:
            print(f"     {n}: missing or shape differs")
for key in sorted(set(a["grads"]) | set(b["grads"])):
    x, y = a["grads"].get(key), b["grads"].get(key)
    if x is None or y is None:
        print(f"grads {key}: recorded on one side only")
        bad += 1
        continue
    diff = [i for i, (u, v) in enumerate(zip(x, y)) if (u is None) != (v is None) or (u is not None and not same(u, v))]
    bad += len(diff)
    print(f"grads {key}: {len(x)} tensors, differing {len(diff)}")
print("RESULT:", "identical" if not bad else f"{bad} differing entries")
sys.exit(1 if bad else 0)
