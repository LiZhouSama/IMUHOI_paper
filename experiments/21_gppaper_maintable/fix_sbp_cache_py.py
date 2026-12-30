#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Pure-REST zero-disruption fix for Comparisons/tip/sbp_cache.py across gp1, gp2, gp3.

Uploads `Comparisons/tip/sbp_cache.py` via `/api/contents` PUT and deletes any
`*baseline*.failed` / `*baseline*.attempt1` state markers via `/api/contents` DELETE
so the already-running `campaign_runner.py` on each VM picks up all 4 baselines
automatically on its next 20s tick without interrupting running HP jobs!
"""
from __future__ import annotations

import glob
import os
import subprocess
from pathlib import Path
from colab_cli.common import state
from colab_cli.contents import ContentsClient

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
CAMP_REL = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
LOCAL_STATE = WS / CAMP_REL / "queue/state"


def main() -> None:
    sbp_py = str(WS / "Comparisons/tip/sbp_cache.py")
    assert os.path.isfile(sbp_py), sbp_py

    for vm in ("gp1", "gp2", "gp3"):
        subprocess.run(["/home/l/.local/bin/colab", "status", "-s", vm], stdin=subprocess.DEVNULL, capture_output=True)
        sess = state.get_session(vm)
        if sess is None:
            print(f"[{vm}] not active")
            continue
        cli = ContentsClient(sess)
        remote_py = "content/IMUHOI_gppaper/Comparisons/tip/sbp_cache.py"
        cli.upload(sbp_py, remote_py)
        print(f"[{vm}] uploaded {remote_py}")

        remote_state_dir = f"content/IMUHOI_gppaper/{CAMP_REL}/queue/state"
        try:
            listing = cli.list_dir(remote_state_dir)
            removed = []
            for item in listing.get("content", []):
                name = item.get("name", "")
                if "baseline" in name and (name.endswith(".failed") or name.endswith(".attempt1")):
                    cli.rm(f"{remote_state_dir}/{name}")
                    removed.append(name)
            print(f"[{vm}] cleared remote baseline state markers: {removed}")
        except Exception as exc:
            print(f"[{vm}] state list/rm warning: {exc}")

    # Also clean any synced local baseline failed/attempt1 markers
    local_removed = []
    for pat in ("*baseline*.failed", "*baseline*.attempt1"):
        for p in glob.glob(str(LOCAL_STATE / pat)):
            os.remove(p)
            local_removed.append(os.path.basename(p))
    print(f"[local] cleared baseline state markers: {local_removed}")


if __name__ == "__main__":
    main()
