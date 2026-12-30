#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Check RAM, CPU load, and disk usage on gp1, gp2, and gp3."""
import subprocess
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
out = subprocess.check_output(["bash", "-c", f"source {WS}/scripts/colab/colab_env.sh && env -0"])
env = {k.decode(): v.decode() for item in out.split(b"\x00") if b"=" in item for k, v in [item.split(b"=", 1)]}

code = (
    "import os, subprocess\n"
    "print('CPUs:', os.cpu_count(), 'Load:', os.getloadavg())\n"
    "print(subprocess.check_output(['free','-h'], text=True).strip())\n"
    "print(subprocess.check_output(['df','-h','/content'], text=True).strip())\n"
)
for vm in ("gp1", "gp2", "gp3"):
    r = subprocess.run(["colab", "exec", "--timeout", "30", "-s", vm], input=code, env=env, capture_output=True, text=True, check=False)
    print(f"=== {vm} ===\n{r.stdout.strip()}")
