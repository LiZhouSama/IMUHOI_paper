"""Compare HEAD and modified OT modules using all published checkpoints."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import types

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))
from utils.utils import load_config
from model.rnn.object_trans_v2 import V2ObjectTransModule
from model.rnn.object_trans_IMUHOI import IMUHOIObjectTransModule
from test_rnn_ot_known_prefix_fast_path import _inputs


def original(name, source_path, replace=None):
    source = subprocess.check_output(['git', 'show', 'HEAD:' + source_path], cwd=ROOT, text=True)
    if replace:
        source = source.replace(*replace)
    module = types.ModuleType('model.rnn.' + name)
    module.__package__ = 'model.rnn'
    sys.modules[module.__name__] = module
    exec(compile(source, source_path, 'exec'), module.__dict__)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, default=Path('/workspace/IMUHOI'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    original('_ot_reference_base', 'model/rnn/object_trans.py')
    old_v2 = original('_ot_reference_v2', 'model/rnn/object_trans_v2.py',
                      ('from .object_trans import', 'from ._ot_reference_base import')).V2ObjectTransModule
    old_imuhoi = original('_ot_reference_imuhoi', 'model/rnn/object_trans_IMUHOI.py').IMUHOIObjectTransModule
    jobs = json.loads((args.source_root / 'outputs/IMUHOI++/RNN_cano/ot_ablation_20261102/preflight/published_jobs.json').read_text())
    receipt = []
    for job in jobs:
        cfg = load_config(str(args.source_root / job['pipeline'] / 'config.yaml'))
        new_type, old_type = (V2ObjectTransModule, old_v2) if job['ot_arch'] == 'v2' else (IMUHOIObjectTransModule, old_imuhoi)
        torch.manual_seed(42)
        old = old_type(cfg).eval()
        torch.manual_seed(42)
        new = new_type(cfg).eval()
        assert old.state_dict().keys() == new.state_dict().keys()
        assert all(torch.equal(value, new.state_dict()[key]) for key, value in old.state_dict().items())
        state = torch.load(args.source_root / job['ot'], map_location='cpu')['module_state_dict']
        old.load_state_dict(state)
        new.load_state_dict(state)
        data = _inputs(seed=27)
        with torch.no_grad():
            before = old(**data, enable_refine=job['ot_arch'] == 'v2')
            after = new(**data, enable_refine=job['ot_arch'] == 'v2')
        assert before.keys() == after.keys()
        for key, expected in before.items():
            if isinstance(expected, torch.Tensor):
                assert torch.equal(expected, after[key]), (job['dataset'], job['model'], key)
            else:
                assert expected == after[key], key
        row = dict(dataset=job['dataset'], model=job['model'], initialization_bitwise_equal=True,
                   published_checkpoint_forward_bitwise_equal=True, output_keys=len(before))
        receipt.append(row)
        print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
