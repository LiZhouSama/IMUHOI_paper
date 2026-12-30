#!/usr/bin/env python3
"""Test whether the Colab account allows a 4th concurrent GPU session (gp4: G4 or A100)."""
from __future__ import annotations
import subprocess
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")


def colab_env() -> dict[str, str]:
    out = subprocess.check_output(["bash", "-c", f"source {WS}/scripts/colab/colab_env.sh && env -0"])
    env = {}
    for item in out.split(b"\x00"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
    env["COLAB_CLI_ASSIGN_RETRIES"] = "2"
    env["COLAB_CLI_RETRY_BACKOFF"] = "4"
    return env


def main() -> int:
    env = colab_env()
    for flags in (["--gpu", "H100"], ["--gpu", "L4"], ["--gpu", "L4", "--high-mem"]):
        print("Probing gp4 with", flags, flush=True)
        res = subprocess.run(
            ["colab", "new", "-s", "gp4", *flags],
            stdin=subprocess.DEVNULL,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        out = (res.stdout + "\n" + res.stderr).strip()
        print(f"rc={res.returncode}: {' '.join(out.splitlines()[-3:])}", flush=True)
        if res.returncode == 0 and not any(w in out.lower() for w in ("service unavailable", "error", "too many")):
            print("GP4_GRANTED", " ".join(flags), flush=True)
            return 0
        if "412" in out or "too many" in out.lower() or "maximum" in out.lower():
            print("ACCOUNT_SESSION_CAP_REACHED", flush=True)
            return 2
    print("GP4_POOLS_BUSY", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
