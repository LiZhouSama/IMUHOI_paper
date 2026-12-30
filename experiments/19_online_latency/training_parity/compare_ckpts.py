#!/usr/bin/env python3
"""Byte-wise comparison of every checkpoint two short training runs wrote (used by drive.py).

    python compare_ckpts.py DIR_A DIR_B

Checkpoints are paired by their path with the run timestamp removed.  Every tensor leaf must be equal
byte for byte and every number exactly equal; strings are reported separately (they hold paths).
"""
import math
import re
import sys
from pathlib import Path

import torch

a_root, b_root = Path(sys.argv[1]), Path(sys.argv[2])


def key_of(path, root):
    return re.sub(r"_\d{8}(?=_|$|/)", "_T", str(path.relative_to(root)))


def index(root):
    out = {}
    for path in sorted(root.rglob("*.pt")):
        out.setdefault(key_of(path, root), path)
    return out


stats = {"tensors": 0, "numbers": 0, "strings": 0}
bad, text_diff = [], []


def walk(x, y, where):
    if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
        if not (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)):
            bad.append((where, "tensor vs non-tensor"))
            return
        stats["tensors"] += 1
        if x.shape != y.shape or x.dtype != y.dtype:
            bad.append((where, f"shape/dtype {tuple(x.shape)} {x.dtype} vs {tuple(y.shape)} {y.dtype}"))
            return
        xb = x.detach().cpu().contiguous()
        yb = y.detach().cpu().contiguous()
        same = torch.equal(xb.view(-1).view(torch.uint8), yb.view(-1).view(torch.uint8)) if xb.numel() else True
        if not same:
            if xb.is_floating_point():
                d = (xb.double() - yb.double()).abs()
                scale = xb.double().abs().max().item()
                bad.append((where, f"max|d| {d.max().item():.3e} (max|x| {scale:.3e}), {int((d > 0).sum())}/{d.numel()} differ"))
            else:
                bad.append((where, f"{int((xb != yb).sum())}/{xb.numel()} differ"))
        return
    if isinstance(x, dict) and isinstance(y, dict):
        for key in sorted(set(map(str, x)) | set(map(str, y))):
            kx = next((k for k in x if str(k) == key), None)
            ky = next((k for k in y if str(k) == key), None)
            if kx is None or ky is None:
                bad.append((f"{where}/{key}", "missing on one side"))
            else:
                walk(x[kx], y[ky], f"{where}/{key}")
        return
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        if len(x) != len(y):
            bad.append((where, f"length {len(x)} vs {len(y)}"))
            return
        for i, (u, v) in enumerate(zip(x, y)):
            walk(u, v, f"{where}[{i}]")
        return
    if isinstance(x, str) or isinstance(y, str):
        stats["strings"] += 1
        if x != y:
            text_diff.append((where, f"{str(x)[-60:]!r} vs {str(y)[-60:]!r}"))
        return
    if isinstance(x, (bool, int, float)) and isinstance(y, (bool, int, float)):
        stats["numbers"] += 1
        same = x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))
        if not same:
            bad.append((where, f"{x!r} vs {y!r}"))
        return
    if x is None and y is None:
        return
    import numpy as np
    if isinstance(x, (np.ndarray, np.generic)) or isinstance(y, (np.ndarray, np.generic)):
        xa, ya = np.asarray(x), np.asarray(y)
        if xa.dtype.kind in "OUS" or ya.dtype.kind in "OUS":
            walk(xa.tolist(), ya.tolist(), where)
            return
        stats["tensors"] += 1
        if xa.shape != ya.shape or xa.dtype != ya.dtype:
            bad.append((where, f"array shape/dtype {xa.shape} {xa.dtype} vs {ya.shape} {ya.dtype}"))
        elif xa.tobytes() != ya.tobytes():
            bad.append((where, f"array bytes differ ({int((xa != ya).sum())}/{xa.size} elements)"))
        return
    if hasattr(x, "__dict__") and hasattr(y, "__dict__"):
        walk(dict(vars(x)), dict(vars(y)), where)
        return
    if x != y:
        bad.append((where, f"{type(x).__name__} {x!r} vs {type(y).__name__} {y!r}"))


a_files, b_files = index(a_root), index(b_root)
only = sorted(set(a_files) ^ set(b_files))
for key in only:
    bad.append((key, "checkpoint exists on one side only"))
for key in sorted(set(a_files) & set(b_files)):
    walk(torch.load(a_files[key], map_location="cpu"), torch.load(b_files[key], map_location="cpu"), key)

print(f"checkpoints: {len(a_files)} vs {len(b_files)}; tensors {stats['tensors']}, numbers {stats['numbers']}, "
      f"strings {stats['strings']}")
print(f"mismatching tensor/number leaves: {len(bad)}; differing strings (paths, names): {len(text_diff)}")
for where, why in bad[:40]:
    print("   BAD", where, "|", why)
for where, why in text_diff[:6]:
    print("   str", where, "|", why)
sys.exit(1 if bad else 0)
