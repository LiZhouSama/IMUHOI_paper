#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Push clean `jobs_<vm>.json` and `.done` markers via pure REST (0 kernel wait), then SIGTERM stale PIDs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
sys.path.insert(0, str(WS / "experiments/21_gppaper_maintable"))
import colab_xfer  # noqa: E402

CAMP_REL = "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204"
STATE_DIR = WS / CAMP_REL / "queue/state"
QDIR = WS / CAMP_REL / "queue"
REMOTE_WS = "/content/IMUHOI_c22"


def load_env() -> dict[str, str]:
    out = subprocess.check_output(["bash", "-c", f"source {WS}/scripts/colab/colab_env.sh && env -0"])
    env = {}
    for item in out.split(b"\x00"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
    os.environ.update(env)
    return env


def rest_sync_vm(vm: str) -> set[str]:
    done_files = sorted(STATE_DIR.glob("*.done"))
    done_ids = {p.stem for p in done_files}
    master = {j["id"]: j for j in json.loads((QDIR / "jobs_master.json").read_text())}
    leases = json.loads((QDIR / "leases.json").read_text())

    # 1. Push clean jobs_{vm}.json (excluding done_ids!) via pure REST
    clean_jids = [jid for jid in leases.get(vm, []) if jid not in done_ids and jid in master]
    clean_payload = (json.dumps([master[j] for j in clean_jids], indent=1) + "\n").encode("utf-8")
    try:
        colab_xfer._put_bytes(vm, f"{REMOTE_WS}/{CAMP_REL}/queue/jobs_{vm}.json", clean_payload)
        (QDIR / f"jobs_{vm}.json").write_bytes(clean_payload)
        print(f"[{vm}] REST pushed clean jobs_{vm}.json -> {clean_jids}", flush=True)
    except Exception as exc:
        print(f"[{vm}] REST jobs_{vm}.json note: {exc}", flush=True)

    # 2. Push .done markers for any historically leased jobs of this VM via pure REST
    pushed = 0
    for jid in leases.get(vm, []):
        if jid in done_ids:
            p = STATE_DIR / f"{jid}.done"
            try:
                colab_xfer._put_bytes(vm, f"{REMOTE_WS}/{CAMP_REL}/queue/state/{p.name}", p.read_bytes())
                pushed += 1
            except Exception:
                pass
    print(f"[{vm}] REST pushed {pushed} historical .done markers", flush=True)
    return done_ids


def kill_stale_on_vm(vm: str, env: dict[str, str], done_ids: set[str]) -> None:
    code = f"""
import json, os, signal
rp = '{REMOTE_WS}/{CAMP_REL}/queue/running_{vm}.json'
killed = []
if os.path.isfile(rp):
    for jid, info in json.loads(open(rp).read()).get('running', {{}}).items():
        if jid in {sorted(done_ids)!r}:
            pid = int(info['pid'])
            for fn in (os.killpg, os.kill):
                try:
                    fn(pid, signal.SIGTERM)
                    break
                except Exception:
                    pass
            killed.append((jid, pid))
print('{vm}_KILLED:', killed)
"""
    for att in range(3):
        try:
            r = subprocess.run(["colab", "exec", "-s", vm], input=code, env=env, capture_output=True, text=True, timeout=90)
            if r.returncode == 0:
                print(r.stdout.strip(), flush=True)
                return
        except subprocess.TimeoutExpired:
            print(f"[{vm}] kernel busy unpacking tar (attempt {att+1}/3)...", flush=True)


def main() -> None:
    env = load_env()
    done_ids = rest_sync_vm("gp1")
    rest_sync_vm("gp2")
    kill_stale_on_vm("gp1", env, done_ids)
    kill_stale_on_vm("gp2", env, done_ids)


if __name__ == "__main__":
    main()
