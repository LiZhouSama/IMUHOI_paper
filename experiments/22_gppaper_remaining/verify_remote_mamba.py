#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Fire detached Mamba-2 Triton smoke test on gp2 and inspect output."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
REMOTE_WS = "/content/IMUHOI_c22"


def colab_env() -> dict[str, str]:
    out = subprocess.check_output(["bash", "-c", f"source {WS}/scripts/colab/colab_env.sh && env -0"])
    env = {}
    for item in out.split(b"\x00"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
    return env


env = colab_env()
launch = (
    f"import subprocess\n"
    f"cmd = 'PYTHONPATH={REMOTE_WS}/experiments/22_gppaper_remaining/pyhook:{REMOTE_WS}:/content/pydeps "
    f"IMUHOI_NOISE_MODEL=gp_paper nohup python3 {REMOTE_WS}/experiments/22_gppaper_remaining/mamba_smoke_test.py "
    f"> /content/mamba_smoke.log 2>&1 < /dev/null &'\n"
    f"subprocess.run(['bash', '-lc', cmd], check=True)\n"
    f"print('DETACHED_LAUNCH_OK')\n"
)
r1 = subprocess.run(["colab", "exec", "--timeout", "30", "-s", "gp2"], input=launch, env=env, capture_output=True, text=True, check=False)
print("Launch:", r1.stdout.strip(), r1.stderr.strip()[-120:])

time.sleep(25)
read_log = (
    "import os\n"
    "if os.path.isfile('/content/mamba_smoke.log'):\n"
    "    print(open('/content/mamba_smoke.log').read()[-800:])\n"
    "else:\n"
    "    print('NO_LOG_YET')\n"
)
r2 = subprocess.run(["colab", "exec", "--timeout", "30", "-s", "gp2"], input=read_log, env=env, capture_output=True, text=True, check=False)
print("Result:", r2.stdout.strip())
