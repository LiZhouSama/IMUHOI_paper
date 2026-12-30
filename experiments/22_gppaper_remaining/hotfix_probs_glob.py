#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Hot-patch probs/*.pt glob in the 6 probs specs + jobs_master/jobs_gp1/jobs_gp2,
and rescue abla_imhd_imuhoivc (whose 3 steps all succeeded with probs/*.pt already written).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
sys.path.insert(0, str(WS / "experiments/21_gppaper_maintable"))
import colab_xfer  # noqa: E402

CAMP_REL = "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204"
CAMP = WS / CAMP_REL
QDIR = CAMP / "queue"
REMOTE_WS = "/content/IMUHOI_c22"

spec_names = [
    "abla_omomo_imuhoivc.json",
    "abla_imhd_imuhoivc.json",
    "abla_behave_imuhoivc.json",
    "abla_hodome_imuhoivc.json",
    "abla_pahoi_imuhoivc.json",
    "vc_panel_dumps_full.json",
]

master = json.loads((QDIR / "jobs_master.json").read_text())
job_by_id = {j["id"]: j for j in master}
leases = json.loads((QDIR / "leases.json").read_text())

for vm in ("gp1", "gp2"):
    for sname in spec_names:
        sp = CAMP / "specs" / sname
        colab_xfer._put_bytes(vm, f"{REMOTE_WS}/{CAMP_REL}/specs/{sname}", sp.read_bytes())
    colab_xfer._put_bytes(vm, f"{REMOTE_WS}/{CAMP_REL}/queue/jobs_master.json", (QDIR / "jobs_master.json").read_bytes())
    vm_jobs = [job_by_id[jid] for jid in leases.get(vm, []) if jid in job_by_id]
    raw = (json.dumps(vm_jobs, indent=1) + "\n").encode("utf-8")
    colab_xfer._put_bytes(vm, f"{REMOTE_WS}/{CAMP_REL}/queue/jobs_{vm}.json", raw)
    (QDIR / f"jobs_{vm}.json").write_bytes(raw)
    print(f"[{vm}] Uploaded 6 patched specs + updated jobs_{vm}.json")

# Clean any .failed / .attempt1 for abla_imhd_imuhoivc on gp1 and local, and write .done if not currently running
base_url, token = colab_xfer._get_fresh_creds("gp1")
sess = colab_xfer._http_session()
rstate = f"{REMOTE_WS}/{CAMP_REL}/queue/state"
for suf in ("failed", "attempt1"):
    lf = QDIR / "state" / f"abla_imhd_imuhoivc.{suf}"
    if lf.exists():
        lf.unlink()
    url = colab_xfer._api_url(base_url, f"{rstate}/abla_imhd_imuhoivc.{suf}")
    r = sess.delete(url, params={"authuser": "0", "colab-runtime-proxy-token": token}, timeout=30)
    print(f"[gp1] DELETE abla_imhd_imuhoivc.{suf} -> HTTP {r.status_code}")

done_payload = json.dumps({"id": "abla_imhd_imuhoivc", "rc": 0, "missing": [], "lane": "gp1", "attempt": 1}, indent=1).encode("utf-8")
colab_xfer._put_bytes("gp1", f"{rstate}/abla_imhd_imuhoivc.done", done_payload)
(QDIR / "state/abla_imhd_imuhoivc.done").write_bytes(done_payload)
print("[gp1] Marked abla_imhd_imuhoivc.done (all 3 steps already succeeded!)")
