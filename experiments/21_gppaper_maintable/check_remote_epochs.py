#!/usr/bin/env python3
"""Pure HTTP REST inspection of active epoch progress on gp1, gp2, gp3 (never touches Jupyter kernels)."""
from __future__ import annotations

import base64
import json
import re
import subprocess
from pathlib import Path
import requests

from colab_cli.common import state

COLAB_BIN = "/home/l/.local/bin/colab"
WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
OUT_REL = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
REMOTE_WS = "content/IMUHOI_gppaper"


def get_proxy(vm: str) -> tuple[str, str]:
    subprocess.run([COLAB_BIN, "status", "-s", vm], stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    s = state.get_session(vm)
    return s.url.rstrip("/"), s.token


def list_dir(sess: requests.Session, url: str, token: str, rel: str):
    r = sess.get(f"{url}/api/contents/{rel.lstrip('/')}", headers={"colab-runtime-proxy-token": token}, timeout=20)
    if r.status_code != 200:
        return []
    return r.json().get("content") or []


def read_text(sess: requests.Session, url: str, token: str, rel: str) -> str:
    r = sess.get(
        f"{url}/api/contents/{rel.lstrip('/')}",
        params={"type": "file", "format": "text"},
        headers={"colab-runtime-proxy-token": token},
        timeout=20,
    )
    if r.status_code != 200:
        return ""
    data = r.json()
    content = data.get("content", "")
    if data.get("format") == "base64":
        return base64.b64decode(content).decode("utf-8", errors="replace")
    return content


def main() -> None:
    vm_map = json.loads((WS / OUT_REL / "queue" / "vm_map.json").read_text())
    sess = requests.Session()
    for vm, lane in sorted(vm_map.items()):
        print(f"=== {vm} ({lane}) ===")
        try:
            url, tok = get_proxy(vm)
        except Exception as exc:
            print(f"  status error: {exc}")
            continue
        comp_root = f"{REMOTE_WS}/{OUT_REL}/comparisons"
        for ds_item in list_dir(sess, url, tok, comp_root):
            if ds_item.get("type") != "directory":
                continue
            ds = ds_item["name"]
            for m_item in list_dir(sess, url, tok, f"{comp_root}/{ds}"):
                if m_item.get("type") != "directory":
                    continue
                m = m_item["name"]
                files = {x["name"] for x in list_dir(sess, url, tok, f"{comp_root}/{ds}/{m}")}
                eval_jsons = sorted(f for f in files if f.startswith("eval_") and f.endswith(".json"))
                hist = read_text(sess, url, tok, f"{comp_root}/{ds}/{m}/history.jsonl")
                lines = [ln for ln in hist.splitlines() if ln.strip()]
                ep = json.loads(lines[-1])["epoch"] if lines else 0
                print(f"  comp {ds}/{m}: ep={ep} evals={eval_jsons}")

        # Check active queue/logs/*.log tails for running stages
        logs_root = f"{REMOTE_WS}/{OUT_REL}/queue/logs"
        done_set = {
            x["name"][:-5]
            for x in list_dir(sess, url, tok, f"{REMOTE_WS}/{OUT_REL}/queue/state")
            if x["name"].endswith(".done")
        }
        for l_item in list_dir(sess, url, tok, logs_root):
            lname = l_item["name"]
            if not lname.endswith(".log"):
                continue
            jid = lname[:-4]
            if jid in done_set or "baseline" in jid:
                continue
            txt = read_text(sess, url, tok, f"{logs_root}/{lname}")
            eps = re.findall(r"Epoch\s+(\d+)/(\d+)", txt)
            ep_str = f"{eps[-1][0]}/{eps[-1][1]}" if eps else (txt.splitlines()[-1][-70:] if txt.splitlines() else "empty")
            print(f"  stage {jid}: {ep_str}")


if __name__ == "__main__":
    main()
