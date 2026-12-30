#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Hot-patch eval_IMUHOI.py onto gp1, gp2, gp3 via REST, clear hodome_eval_imuhoi.failed/attempt1,
and set slots_c1=9 on gp3 so hodome_eval_imuhoi (~2 min) runs immediately!
"""
from __future__ import annotations
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import colab_xfer  # noqa: E402

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
CAMP_REL = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
QDIR = WS / CAMP_REL / "queue"
RSTATE = f"/content/IMUHOI_gppaper/{CAMP_REL}/queue/state"

eval_bytes = (WS / "eval_IMUHOI.py").read_bytes()
for vm in ("gp1", "gp2", "gp3"):
    colab_xfer._put_bytes(vm, "/content/IMUHOI_gppaper/eval_IMUHOI.py", eval_bytes)
    print(f"[{vm}] Uploaded eval_IMUHOI.py ({len(eval_bytes)} bytes)", flush=True)

# Delete .failed and .attempt1 on gp3 via REST DELETE (zero kernel touch!)
base_url, token = colab_xfer._get_fresh_creds("gp3")
sess = colab_xfer._http_session()
for suffix in ("failed", "attempt1"):
    local_f = QDIR / "state" / f"hodome_eval_imuhoi.{suffix}"
    if local_f.exists():
        local_f.unlink()
    url = colab_xfer._api_url(base_url, f"{RSTATE}/hodome_eval_imuhoi.{suffix}")
    r = sess.delete(url, params={"authuser": "0", "colab-runtime-proxy-token": token}, timeout=30)
    print(f"[gp3] DELETE hodome_eval_imuhoi.{suffix} -> HTTP {r.status_code}", flush=True)

colab_xfer._put_bytes("gp3", f"/content/IMUHOI_gppaper/{CAMP_REL}/queue/slots_c1", b"9\n")
(QDIR / "slots_c1").write_text("9\n")
print("[gp3] Cleared failure markers and set slots_c1=9 so hodome_eval_imuhoi starts immediately!")
