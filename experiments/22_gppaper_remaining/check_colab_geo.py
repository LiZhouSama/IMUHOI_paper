#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Ground-truth check of which GCP region `colab.research.google.com/tun/m/assign` routes to."""
from __future__ import annotations

import subprocess
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")


def load_env() -> dict[str, str]:
    out = subprocess.check_output(["bash", "-c", f"source {WS}/scripts/colab/colab_env.sh && env -0"])
    env = {}
    for item in out.split(b"\x00"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    return env


def main() -> None:
    env = load_env()
    sname = "geo_probe_tmp"
    try:
        r = subprocess.run(["colab", "new", "-s", sname], stdin=subprocess.DEVNULL, env=env, capture_output=True, text=True, timeout=60)
        print("assign stdout:", r.stdout.strip())
        if r.stderr.strip():
            print("assign stderr:", r.stderr.strip())
        s = subprocess.run(["colab", "sessions"], stdin=subprocess.DEVNULL, env=env, capture_output=True, text=True, timeout=30)
        for ln in s.stdout.splitlines():
            if sname in ln:
                print("ASSIGNED_SESSION_LINE:", ln)
        # Also check VM's own egress IP/region inside Google Cloud!
        ex = subprocess.run(
            ["colab", "exec", "-s", sname],
            input="import urllib.request; print('VM_GCP_ZONE:', urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone', headers={'Metadata-Flavor':'Google'}), timeout=3).read().decode())\n",
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        print("exec out:", ex.stdout.strip())
    finally:
        subprocess.run(["colab", "stop", "-s", sname], stdin=subprocess.DEVNULL, env=env, capture_output=True, text=True, timeout=30)
        print("Stopped temporary CPU probe session cleanly.")


if __name__ == "__main__":
    main()
