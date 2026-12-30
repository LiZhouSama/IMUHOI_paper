#!/usr/bin/env python3
"""CPU-only verification of Campaign 22 pyhook (GP-Paper + Noitom + Balanced Unified)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
HOOK = WS / "experiments/22_gppaper_remaining/pyhook"
PY = "/home/l/anaconda3/envs/SAGE/bin/python"


def run_case(name: str, env_extra: dict[str, str], code: str) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{HOOK}:{WS}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.update(env_extra)
    res = subprocess.run([PY, "-c", code], cwd=str(WS), env=env, capture_output=True, text=True, check=False)
    print(f"=== {name} (rc={res.returncode}) ===")
    print(res.stdout.strip())
    if res.returncode != 0:
        print("STDERR:", res.stderr)
        sys.exit(1)


# Case 1: IMUHOI_NOISE_MODEL=noitom + IMUHOI_UNIFIED_BALANCED=1 macro-mean math test
run_case(
    "noitom + unified_balanced",
    {"IMUHOI_NOISE_MODEL": "noitom", "IMUHOI_UNIFIED_BALANCED": "1"},
    """
import train.rnn.train_utils as tu
from dataset.dataset_IMUHOI import IMUDataset
assert not getattr(IMUDataset, '_gppaper_patched', False), 'noitom should NOT patch IMUDataset!'
assert getattr(tu, '_unified_balanced_patched', False), 'train_utils should be patched!'

# Test macro-mean wrappers on dummy BaseTrainer, VelocityContactTrainer, Stage3JointTrainer
class DummyLoader(list):
    pass

class FakeVCTrainer:
    def __init__(self, test_loader):
        self.test_loader = test_loader
    def evaluate_all_losses(self, epoch):
        v = float(self.test_loader[0])
        return v, v * 2.0, {'c': v}

class FakeOTTrainer:
    def __init__(self, test_loader):
        self.test_loader = test_loader
    def evaluate(self, epoch):
        v = float(self.test_loader[0])
        return v, {'ot': v}

VelocityContactTrainer = FakeVCTrainer
Stage3JointTrainer = FakeOTTrainer
tu._install_trainer_macro_wrappers()

main_loader = DummyLoader([999.0])
main_loader._per_dataset_loaders = [
    ('omomo', DummyLoader([1.0])),
    ('imhd', DummyLoader([2.0])),
    ('behave', DummyLoader([3.0])),
    ('hodome', DummyLoader([4.0])),
    ('pahoi', DummyLoader([10.0])),
]
vc_t = VelocityContactTrainer(main_loader)
u, s, c = vc_t.evaluate_all_losses(5)
assert abs(u - 4.0) < 1e-9 and abs(s - 8.0) < 1e-9 and abs(c['c'] - 4.0) < 1e-9, (u, s, c)
assert vc_t.test_loader is main_loader

ot_t = Stage3JointTrainer(main_loader)
l, oc = ot_t.evaluate(5)
assert abs(l - 4.0) < 1e-9 and abs(oc['ot'] - 4.0) < 1e-9, (l, oc)
assert ot_t.test_loader is main_loader
print('PASS: noitom unpatched + 5-dataset macro-mean exact=4.0000')
""",
)

# Case 2: IMUHOI_NOISE_MODEL=gp_paper + IMUHOI_UNIFIED_BALANCED=1
run_case(
    "gp_paper + unified_balanced",
    {"IMUHOI_NOISE_MODEL": "gp_paper", "IMUHOI_UNIFIED_BALANCED": "1"},
    """
import dataset.dataset_IMUHOI as ds_mod
import Comparisons.common.dataset as comp_mod
import train.rnn.train_utils as tu
assert getattr(ds_mod, '_gppaper_patched', False), 'IMUDataset should be patched for gp_paper!'
assert getattr(comp_mod, '_gppaper_patched', False), 'Comparisons should be patched for gp_paper!'
assert getattr(tu, '_unified_balanced_patched', False), 'train_utils should be patched!'
print('PASS: gp_paper + unified_balanced both active!')
""",
)
