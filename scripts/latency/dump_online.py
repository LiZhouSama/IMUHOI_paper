#!/usr/bin/env python3
"""Dump the published tensors of a paper row, one entire sequence per file.

Use --out-dir for a fresh directory. Multiple sequences share one model; their
outputs are intentionally kept alive until *after* the last inference call.
Set REPO to compare against another checkout (which need not have this tool).
"""
import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from paper_spec import eval_argv, import_evaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('sequences', nargs='+', type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--chunk', type=int, default=1)
    parser.add_argument('--online_batch_size', type=int, default=1)
    parser.add_argument('--online_cuda_graph', action='store_true')
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    stems = {p.stem for p in args.sequences}
    if len(stems) != len(args.sequences):
        parser.error('Requested sequence filenames must have distinct stems.')
    out_dir.mkdir(exist_ok=True, parents=True)
    if any((out_dir / (name + '.pt')).exists() for name in stems):
        parser.error('Refusing to overwrite an existing output dump.')
    argv = eval_argv(args.spec, args.sequences, args.chunk, args.online_cuda_graph, args.online_batch_size)
    evaluator = import_evaluator()
    from model.rnn.online import slice_time_dict
    run_group = evaluator._run_batched_online_group
    outputs = {}

    def recording_group(model, config, device, samples, **kwargs):
        names = [Path(s['_cache_key']).stem for s in samples]
        lengths = [max(0, evaluator._sample_seq_len(s) - kwargs['online_lookahead']) for s in samples]
        # The evaluator may recursively separate short warmups from long sequences.
        # Only the innermost wrapper (the actual batch) should record its rows.
        inference = getattr(model.inference, '_dump_original', model.inference)

        def record(*a, **kw):
            published = inference(*a, **kw)
            rows = evaluator._split_batch_dict(published, len(samples))
            for name, row, length in zip(names, rows, lengths):
                if name not in stems or name in outputs:
                    raise RuntimeError('Unexpected online batch or sequence: ' + name)
                outputs[name] = slice_time_dict(row, 0, length, 1, max(lengths))
            return published

        record._dump_original = inference
        with patch.object(model, 'inference', record):
            result = run_group(model, config, device, samples, **kwargs)
        if args.online_cuda_graph:
            print(names, 'captured graphs:', {k: v.num_graphs for k, v in
                                             getattr(model, '_online_graph_calls', {}).items()})
        return result

    torch.backends.cudnn.benchmark = False
    with patch.object(evaluator, '_run_batched_online_group', recording_group), patch.object(sys, 'argv', argv):
        evaluator.main()
    if set(outputs) != stems:
        raise RuntimeError('Missing sequence(s): ' + str(stems - set(outputs)))
    for name, published in outputs.items():
        tensors = {k: v.detach().cpu() for k, v in published.items() if isinstance(v, torch.Tensor)}
        path = out_dir / (name + '.pt')
        torch.save(tensors, path)
        print('Dumped {} published tensor keys to {}'.format(len(tensors), path))


if __name__ == '__main__':
    main()
