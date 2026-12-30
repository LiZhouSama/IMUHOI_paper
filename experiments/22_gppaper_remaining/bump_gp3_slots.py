#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Update slots_gp3 to 12 on gp3 (48 vCPUs, 105 GiB free RAM, 45.7 GiB free VRAM)."""
import subprocess
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
out = subprocess.check_output(["bash", "-c", f"source {WS}/scripts/colab/colab_env.sh && env -0"])
env = {k.decode(): v.decode() for item in out.split(b"\x00") if b"=" in item for k, v in [item.split(b"=", 1)]}

code = (
    "from pathlib import Path\n"
    "p = Path('/content/IMUHOI_c22/outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/queue/slots_gp3')\n"
    "p.write_text('12\\n')\n"
    "print('UPDATED slots_gp3 =', p.read_text().strip())\n"
)
r = subprocess.run(["colab", "exec", "--timeout", "30", "-s", "gp3"], input=code, env=env, capture_output=True, text=True, check=True)
print(r.stdout.strip())
