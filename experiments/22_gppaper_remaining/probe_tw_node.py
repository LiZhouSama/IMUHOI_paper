#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Verify current proxy exit geo/IP and test Colab high-end GPU assignment endpoint on TW node."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")


def load_colab_env() -> dict[str, str]:
    out = subprocess.check_output(["bash", "-c", f"source {WS}/scripts/colab/colab_env.sh && env -0"])
    env = {}
    for item in out.split(b"\x00"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    return env


def main() -> None:
    env = load_colab_env()
    print("=== 1. Proxy Env & Exit IP Geo ===")
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        if env.get(k):
            print(f"  {k}={env[k]}")
    r_trace = subprocess.run(
        ["curl", "-sS", "--max-time", "10", "https://www.cloudflare.com/cdn-cgi/trace"],
        env=env,
        capture_output=True,
        text=True,
    )
    print("  [cloudflare.com route]:")
    for ln in r_trace.stdout.splitlines():
        if ln.startswith(("ip=", "loc=", "colo=")):
            print("   ", ln)

    # Check Google's own GeoIP detection on *.google.com (same GFE/rule group as colab.research.google.com!)
    import re
    g_html = subprocess.run(
        ["curl", "-sSL", "--max-time", "10", "-A", "Mozilla/5.0", "https://www.google.com/ncr"],
        env=env,
        capture_output=True,
        text=True,
    ).stdout
    # Also check ipinfo.io (general proxy exit) and checkip.amazonaws.com
    ip_info = subprocess.run(
        ["curl", "-sS", "--max-time", "10", "https://ipinfo.io/json"],
        env=env,
        capture_output=True,
        text=True,
    ).stdout.strip()
    print("  [ipinfo.io route]:")
    for ln in ip_info.splitlines():
        if any(k in ln for k in ('"ip"', '"country"', '"region"', '"city"', '"org"')):
            print("   ", ln.strip())
    m_country = re.findall(r'"([A-Z]{2})"', g_html[:5000])
    gl_match = re.search(r'\"gl\":\"([A-Za-z]{2})\"|\bgl=([A-Za-z]{2})\b|\"country\":\"([^\"]+)\"', g_html)
    print("  [google.com GeoIP match]:", gl_match.group(0) if gl_match else "n/a")
    # Also check Google's 0-auth OAuth/CheckConnection or YouTube/Google country code (`https://www.google.com/ preferences` or `https://maps.googleapis.com`)
    yt_sw = subprocess.run(
        ["curl", "-sS", "--max-time", "10", "https://www.youtube.com/sw.js_data"],
        env=env,
        capture_output=True,
        text=True,
    ).stdout[:600]
    m_yt = re.findall(r'"([A-Z]{2})"', yt_sw)
    print("  [Google/YouTube GFE country codes]:", m_yt[:6])

    print("\n=== 2. Colab Account & Active Sessions Over Current Node ===")
    u = subprocess.run(["colab", "usage"], env=env, capture_output=True, text=True, timeout=30)
    print(u.stdout.strip())
    s = subprocess.run(["colab", "sessions"], env=env, capture_output=True, text=True, timeout=30)
    print("Sessions:", s.stdout.strip())

    print("\n=== 3. Live High-End GPU Probe (gp_tw_test: G4 -> H100 -> A100-HM -> A100) ===")
    for label, flags in (
        ("G4", ["--gpu", "G4"]),
        ("H100", ["--gpu", "H100"]),
        ("A100-HM", ["--gpu", "A100", "--high-mem"]),
        ("A100", ["--gpu", "A100"]),
    ):
        t0 = time.time()
        res = subprocess.run(
            ["colab", "new", "-s", "gp2", *flags],
            stdin=subprocess.DEVNULL,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        dt = time.time() - t0
        comb = " | ".join((res.stdout + "\n" + res.stderr).strip().splitlines()[-2:])
        print(f"  [{label}] rc={res.returncode} ({dt:.1f}s): {comb[:180]}")
        if res.returncode == 0 and "service unavailable" not in comb.lower() and "error" not in comb.lower():
            print(f"  >>> GRANTED {label} ON gp2! Leaving gp2 live for orchestrator auto-attach! <<<")
            break


if __name__ == "__main__":
    main()
