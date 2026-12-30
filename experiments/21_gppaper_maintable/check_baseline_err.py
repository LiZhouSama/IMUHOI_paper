#!/usr/bin/env python3
"""Read baseline failure log from gp2."""
from __future__ import annotations
import subprocess
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
out = subprocess.check_output(["bash", "-c", f"source {WS}/scripts/colab/colab_env.sh && env -0"])
env = {k.decode(): v.decode() for item in out.split(b"\x00") if b"=" in item for k, v in [item.split(b"=", 1)]}

code = """
import glob
for p in sorted(glob.glob('/content/IMUHOI_gppaper/outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204/queue/logs/*baseline*.log'))[:3]:
    print('=== ' + p + ' ===')
    print(open(p).read()[-1500:])
for p in sorted(glob.glob('/content/IMUHOI_gppaper/outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204/comparisons/*/*/train.log'))[:3]:
    print('=== ' + p + ' ===')
    print(open(p).read()[-1500:])
"""
r = subprocess.run(["colab", "exec", "--timeout", "45", "-s", "gp2"], input=code, env=env, capture_output=True, text=True, timeout=60, check=True)
print(r.stdout)
