#!/usr/bin/env python
"""Run an evaluation script with the pre-2026-11-18 online HP v_init layout.

Before the fix, HumanPoseModule.forward indexed the published 8-vector v_init with the 6-name table, so
the upper-limb SubPoser read the trunk poser's Root/Head velocities.  Disabling the remap reproduces the
numbers published before the fix; the HP-fix batch uses this to check that the current tree still
reproduces every row type before trusting its fixed numbers.

    python scripts/paper_hpfix/legacy_vinit.py SCRIPT [ARGS...]
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from model.rnn.human_pose import HumanPoseModule  # noqa: E402

HumanPoseModule._v_init_to_name_table = lambda self, v_init: v_init

script, args = sys.argv[1], sys.argv[2:]
sys.argv = [script] + args
print(f"[legacy_vinit] HP v_init remap disabled; running {script}", flush=True)
runpy.run_path(script, run_name="__main__")
