#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Pull already-computed C21 GP-Paper IMU-HOI frames.npz (behave, imhd, hodome) from gp3 and verify against C21 eval.json."""
from __future__ import annotations

import base64
import json
import math
import subprocess
import tempfile
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
C21_REL = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
C22_REL = "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204"
REMOTE_WS = "/content/IMUHOI_c22"
LONG = ("behave", "imhd", "hodome")

out = subprocess.check_output(["bash", "-c", f"source {WS}/scripts/colab/colab_env.sh && env -0"])
env = {k.decode(): v.decode() for item in out.split(b"\x00") if b"=" in item for k, v in [item.split(b"=", 1)]}

code = f"""
import base64, os, subprocess
os.chdir('{REMOTE_WS}')
raw = subprocess.check_output('tar -cf - {C22_REL}/evals/main/imuhoi | zstd -T0 -3', shell=True)
print('B64_START:' + base64.b64encode(raw).decode('ascii') + ':B64_END')
"""
r = subprocess.run(["colab", "exec", "--timeout", "120", "-s", "gp3"], input=code, env=env, capture_output=True, text=True, check=True)
s = r.stdout
b64 = s.split("B64_START:", 1)[1].split(":B64_END", 1)[0].strip()
with tempfile.TemporaryDirectory() as tmpd:
    ltar = Path(tmpd) / "imuhoi_drift.tar.zst"
    ltar.write_bytes(base64.b64decode(b64))
    subprocess.run(["bash", "-c", f"zstd -dc '{ltar}' | tar -C '{WS}' -xf -"], check=True)

for ds in LONG:
    ref = json.loads((WS / C21_REL / f"evals/main/imuhoi/{ds}/eval.json").read_text())["results"][ds]
    got = json.loads((WS / C22_REL / f"evals/main/imuhoi/{ds}/eval.json").read_text())["results"][ds]
    for k in ("obj_trans_err_fusion_refine", "hoi_err_fusion", "root_trans_err"):
        assert math.isclose(ref[k], got[k], rel_tol=5e-4, abs_tol=2e-2), f"Mismatch on {ds} {k}: {ref[k]} vs {got[k]}"
    print(f"[verified] {ds}: reproduced C21 eval.json ({got['obj_trans_err_fusion_refine']:.2f} / {got['hoi_err_fusion']:.2f})")
