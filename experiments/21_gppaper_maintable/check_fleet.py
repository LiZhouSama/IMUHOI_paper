#!/usr/bin/env python3
"""Quick status inspector across local WSL and all active Colab VMs."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
CAMP = WS / "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
QDIR = CAMP / "queue"


def colab_env() -> dict[str, str]:
    out = subprocess.check_output(["bash", "-c", f"source {WS}/scripts/colab/colab_env.sh && env -0"])
    env = {}
    for item in out.split(b"\x00"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
    return env


def main() -> None:
    env = colab_env()
    print("=== COLAB SESSIONS ===")
    s_out = subprocess.run(["colab", "sessions"], stdin=subprocess.DEVNULL, env=env, capture_output=True, text=True).stdout
    print(s_out.strip())

    code = """
import glob, os, subprocess
gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total', '--format=csv,noheader'], text=True).strip()
print('GPU:', gpu)
pg = subprocess.run(['pgrep', '-af', 'python'], capture_output=True, text=True).stdout.splitlines()
for l in pg:
    if any(k in l for k in ('campaign_runner', 'train_', 'train_comparison', 'eval_')):
        print('PROC:', l[:140])
for rf in sorted(glob.glob('/content/IMUHOI_gppaper/outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204/queue/runner_*.log')):
    print('--- ' + os.path.basename(rf) + ' ---')
    for line in open(rf).read().splitlines()[-6:]:
        print(' ', line)
"""
    for vm in ("gp1", "gp2", "gp3"):
        if f"[{vm}]" not in s_out:
            continue
        print(f"\n=== {vm} ===")
        r = subprocess.run(["colab", "exec", "--timeout", "30", "-s", vm], input=code, env=env, capture_output=True, text=True, timeout=45, check=False)
        print(r.stdout.strip() or r.stderr.strip()[-200:])

    print("\n=== LOCAL RUNNER ===")
    loc_log = QDIR / "runner_local.log"
    if loc_log.is_file():
        for line in loc_log.read_text().splitlines()[-8:]:
            print(" ", line)
    done_files = sorted(p.stem for p in (QDIR / "state").glob("*.done"))
    print(f"\n=== VERIFIED DONE ({len(done_files)}/55) ===")
    print(" ", done_files)


if __name__ == "__main__":
    main()
