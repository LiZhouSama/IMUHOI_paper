#!/usr/bin/env python3
"""Compare published tensor dumps exactly, including dtype, signed zero and NaN bits."""
import argparse

import torch


def compare(reference, actual):
    keys = sorted(reference.keys() | actual.keys())
    bad = []
    for key in keys:
        if key not in reference or key not in actual:
            bad.append((key, 'missing from ' + ('actual' if key in reference else 'reference')))
            continue
        a, b = reference[key], actual[key]
        if a.dtype != b.dtype or a.shape != b.shape:
            bad.append((key, 'shape/dtype: {} {} vs {} {}'.format(a.shape, a.dtype, b.shape, b.dtype)))
            continue
        x = a.contiguous().reshape(-1).view(torch.uint8)
        y = b.contiguous().reshape(-1).view(torch.uint8)
        if not torch.equal(x, y):
            diff = (a.double() - b.double()).abs()
            finite = diff[torch.isfinite(diff)]
            max_diff = finite.max().item() if finite.numel() else float('nan')
            bad.append((key, '{} differing bytes, max finite abs diff {:.9g}'.format(
                (x != y).count_nonzero().item(), max_diff)))
    print('{} keys, mismatching keys: {} (bitwise)'.format(len(keys), len(bad)))
    for key, reason in bad:
        print('  {}: {}'.format(key, reason))
    return not bad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference')
    parser.add_argument('actual')
    args = parser.parse_args()
    torch.set_num_threads(1)
    return int(not compare(torch.load(args.reference, map_location='cpu'),
                           torch.load(args.actual, map_location='cpu')))


if __name__ == '__main__':
    raise SystemExit(main())
