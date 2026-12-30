#!/usr/bin/env python3
"""Acquire up to 3 Colab Pro+ GPU VMs with strict G4 > A100 priority and keep them warm.

Policy (confirmed by user):
- Target topology: 2 x G4 + 1 x A100 (Colab caps: max 2 per GPU pool, max 3 total).
- Never touch local GPU.
- Probe G4 first on every sweep. During the first 6 minutes, cap A100 at 1 VM so
  2 full slots remain open for 2 x G4; after 6 minutes if G4 is still 503, allow
  up to 2 x A100 (leaving 1 slot continuously polling G4).
- Strictly refuse L4 unless 0 VMs have been acquired after 90 continuous minutes
  (5400s) of 503 across both G4 and A100, in which case at most 1 temporary L4 is allowed.
- Maintains a lightweight kernel heartbeat every 180s on all acquired VMs while
  waiting for / coordinating with the campaign dispatcher.
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import threading
import time
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
CAMP = WS / "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204"
QDIR = CAMP / "queue"
STATE_FILE = QDIR / "fleet_state.json"
LOG_FILE = QDIR / "acquire_fleet.log"

SESSION_NAMES = ("gp1", "gp2", "gp3")
LOCK = threading.Lock()


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str) -> None:
    QDIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] [fleet] {msg}"
    with open(LOG_FILE, "a") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def colab_env() -> dict[str, str]:
    cmd = f"source {WS}/scripts/colab/colab_env.sh && env -0"
    out = subprocess.check_output(["bash", "-c", cmd])
    env: dict[str, str] = {}
    for item in out.split(b"\x00"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
    env["COLAB_CLI_ASSIGN_RETRIES"] = "1"
    env["COLAB_CLI_RETRY_BACKOFF"] = "3"
    return env


def list_sessions(env: dict[str, str]) -> dict[str, str]:
    """Return {session_name: gpu_pool} for active gp* sessions."""
    res = subprocess.run(
        ["colab", "sessions"],
        stdin=subprocess.DEVNULL,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    found: dict[str, str] = {}
    for line in res.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        first = parts[0].strip("[]")
        if first.startswith("gp"):
            gtype = "UNKNOWN"
            for g in ("G4", "A100", "L4", "H100", "T4"):
                if g in parts:
                    gtype = g
                    break
            found[first] = gtype
    return found


def probe_vm_hw(vm: str, env: dict[str, str]) -> dict[str, str]:
    code = (
        "import os, subprocess\n"
        "g = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader']).decode().strip()\n"
        "print(f'{g} | cpus={os.cpu_count()}')\n"
    )
    res = subprocess.run(
        ["colab", "exec", "-s", vm],
        input=code,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return {"hw": res.stdout.strip(), "rc": str(res.returncode)}


def save_state(sessions: dict[str, dict]) -> None:
    with LOCK:
        QDIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"updated_at": now(), "vms": sessions}, indent=2) + "\n")
        os.replace(tmp, STATE_FILE)


def heartbeat_loop(env: dict[str, str], known_vms: dict[str, dict]) -> None:
    """Keep kernels alive until STOP_FLEET exists (skip VMs with a .deploying lock)."""
    while not (QDIR / "STOP_FLEET").exists():
        time.sleep(150)
        if (QDIR / "STOP_FLEET").exists():
            break
        # If main dispatcher is running its own keepalive, yield cleanly
        if (QDIR / "DISPATCHER_KEEPALIVE_ACTIVE").exists():
            continue
        with LOCK:
            vms = list(known_vms.keys())
        for vm in vms:
            if (QDIR / f"{vm}.deploying").exists():
                continue
            res = subprocess.run(
                ["colab", "exec", "-s", vm],
                input="print('hb_ok')\n",
                env=env,
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            if "hb_ok" in res.stdout:
                log(f"heartbeat ok: {vm}")
            else:
                log(f"heartbeat WARN on {vm}: rc={res.returncode} {res.stderr.strip()[:120]}")


def main() -> int:
    QDIR.mkdir(parents=True, exist_ok=True)
    (QDIR / "STOP_FLEET").unlink(missing_ok=True)
    env = colab_env()
    start_ts = time.time()
    known_vms: dict[str, dict] = {}

    hb_thread = threading.Thread(target=heartbeat_loop, args=(env, known_vms), daemon=True)
    hb_thread.start()

    sweep = 0
    while not (QDIR / "STOP_FLEET").exists():
        sweep += 1
        live = list_sessions(env)
        # Sync known_vms with server truth
        with LOCK:
            for dead in [k for k in known_vms if k not in live]:
                log(f"Session {dead} disappeared on server; marking missing for re-acquire!")
                known_vms.pop(dead, None)
            for vm, pool in live.items():
                if vm not in known_vms:
                    hw = probe_vm_hw(vm, env)
                    slots = 6 if pool == "G4" else (3 if pool == "A100" else 2)
                    known_vms[vm] = {"pool": pool, "slots": slots, "hw": hw["hw"], "acquired_at": now()}
                    log(f"Detected live {vm}: pool={pool} slots={slots} hw={hw['hw']}")
        save_state(known_vms)

        if len(known_vms) >= 3:
            # All 3 fleet slots filled! Sleep and monitor in case any VM gets preempted.
            time.sleep(60)
            continue

        elapsed = time.time() - start_ts
        g4_count = sum(1 for v in known_vms.values() if v["pool"] == "G4")
        a100_count = sum(1 for v in known_vms.values() if v["pool"] == "A100")
        l4_count = sum(1 for v in known_vms.values() if v["pool"] == "L4")

        # Allow 1 A100 immediately (for 2xG4 + 1xA100 target); allow 2nd A100 after 6 min if G4 is 503
        a100_cap = 1 if elapsed < 360 else 2

        candidate_pools: list[tuple[str, list[str], int]] = []
        if g4_count < 2:
            candidate_pools.append(("G4", ["--gpu", "G4"], 6))
        if a100_count < a100_cap:
            candidate_pools.append(("A100", ["--gpu", "A100", "--high-mem"], 3))
            candidate_pools.append(("A100", ["--gpu", "A100"], 3))
        if len(known_vms) == 0 and elapsed >= 5400 and l4_count < 1:
            candidate_pools.append(("L4", ["--gpu", "L4"], 2))

        missing_names = [s for s in SESSION_NAMES if s not in known_vms]
        if not missing_names or not candidate_pools:
            log(f"[sweep {sweep}] {len(known_vms)}/3 VMs active (G4={g4_count}, A100={a100_count}); waiting 30s for G4 window...")
            time.sleep(30)
            continue

        target_vm = missing_names[0]
        granted = False
        for pool, flags, slots in candidate_pools:
            # Re-check dynamic caps
            if pool == "G4" and g4_count >= 2:
                continue
            if pool == "A100" and a100_count >= a100_cap:
                continue
            label = " ".join(flags)
            log(f"[sweep {sweep}] [{target_vm}] requesting {label} (elapsed={int(elapsed)}s) ...")
            res = subprocess.run(
                ["colab", "new", "-s", target_vm, *flags],
                stdin=subprocess.DEVNULL,
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
                check=False,
            )
            combined = (res.stdout + "\n" + res.stderr).strip()
            if res.returncode == 0 and not any(w in combined.lower() for w in ("service unavailable", "error", "too many")):
                hw = probe_vm_hw(target_vm, env)
                with LOCK:
                    known_vms[target_vm] = {
                        "pool": pool,
                        "slots": slots,
                        "hw": hw["hw"],
                        "acquired_at": now(),
                    }
                save_state(known_vms)
                log(f"GRANTED! {target_vm} -> {pool} ({label}), slots={slots}, hw={hw['hw']}")
                granted = True
                break
            else:
                tail = " ".join(combined.splitlines()[-2:])[:180]
                log(f"[{target_vm}] {label} unavailable (rc={res.returncode}): {tail}")
                if "412" in combined or "too many" in combined.lower():
                    if pool == "G4":
                        g4_count = 2
                    elif pool == "A100":
                        a100_count = 2
                time.sleep(1)

        if not granted:
            sleep_s = 30 if len(known_vms) == 0 else 45
            log(f"[sweep {sweep}] Active={len(known_vms)}/3 ({list(known_vms.keys())}); sleeping {sleep_s}s before next G4/A100 poll...")
            time.sleep(sleep_s)

    log("STOP_FLEET detected; exiting acquire_fleet.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
