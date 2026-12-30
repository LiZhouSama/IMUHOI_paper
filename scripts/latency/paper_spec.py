"""Select single-stream inputs without writing to a paper run's output paths."""
import json
import os
import sys
from pathlib import Path


REPO = Path(os.environ.get('REPO', Path(__file__).resolve().parents[2])).resolve()


def eval_argv(spec_path, sequences, chunk, graph=False, batch_size=1):
    with open(spec_path, encoding='utf-8') as file:
        argv = iter(json.load(file)['argv'][2:])
    replace = {'--output_json', '--sequence_records_json', '--frame_errors_npz',
               '--online_batch_size', '--online_chunk', '--num_workers', '--sequence_path'}
    args = []
    for arg in argv:
        if arg in replace:
            next(argv)
        elif arg not in {'--per_joint_rot_error', '--online_cuda_graph'}:
            args.append(arg)
    args += ['--online_batch_size', str(batch_size), '--online_chunk', str(chunk), '--num_workers', '0']
    if graph:
        args.append('--online_cuda_graph')
    for path in sequences:
        args += ['--sequence_path', str(Path(path).resolve(strict=True))]
    return ['eval_batch_online.py'] + args


def import_evaluator():
    # Match the paper command's working directory (relative assets/config paths).
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    import eval_batch_online
    return eval_batch_online
