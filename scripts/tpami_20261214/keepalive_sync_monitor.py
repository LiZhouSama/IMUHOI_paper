#!/usr/bin/env python3
"""Host-side Colab orchestrator: auto-deploy newly allocated VMs, send kernel keepalives,
sync completed outputs back to local repo, and auto-stop finished VMs to save CU.

Usage:
    /home/l/anaconda3/envs/SAGE/bin/python scripts/tpami_20261214/keepalive_sync_monitor.py
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
CAMP = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/colab"
ALLOC_FILE = CAMP / "allocated_vms.jsonl"
SSH_CFG = ROOT / "scripts/colab/ssh_config"
BUNDLES = Path("/tmp/tpami_20261214_bundles")
LOG_FILE = CAMP / "orchestrator.log"

EXPECTED_VMS = ("tp1", "tp2", "tp3")
KEEPALIVE_INTERVAL_S = 480   # 8 min (< 40-60 min idle reclaim)
SYNC_INTERVAL_S = 600        # 10 min


def now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str) -> None:
    line = f"[{now()}] [orch] {msg}"
    CAMP.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def colab_env_prefix() -> str:
    return f"source {ROOT}/scripts/colab/colab_env.sh"


def run_bash(cmd: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", f"{colab_env_prefix()} && {cmd}"],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def active_colab_sessions() -> set[str]:
    res = run_bash("colab sessions < /dev/null", timeout=90)
    names = set()
    for line in (res.stdout + "\n" + res.stderr).splitlines():
        for vm in EXPECTED_VMS:
            if f"[{vm}]" in line or f" {vm} " in line or line.strip().startswith(vm + " "):
                names.add(vm)
    return names


def read_allocated() -> dict[str, dict]:
    out = {}
    if ALLOC_FILE.is_file():
        for line in ALLOC_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                out[rec["name"]] = rec
            except Exception:
                pass
    return out


def bundles_ready(vm: str) -> bool:
    return (BUNDLES / "base_code.tar.zst").is_file() and (BUNDLES / f"data_{vm}.tar.zst").is_file()


def deploy_vm(vm: str) -> bool:
    log(f"Deploying {vm} ...")
    try:
        res = subprocess.run(
            ["bash", str(ROOT / "scripts/tpami_20261214/deploy_vm.sh"), vm],
            capture_output=True,
            text=True,
            timeout=7200,
        )
    except subprocess.TimeoutExpired as exc:
        log(f"DEPLOY TIMEOUT: {vm} after 7200s (partial upload preserved)")
        return False
    (CAMP / f"deploy_{vm}.log").write_text(res.stdout + "\n--- STDERR ---\n" + res.stderr, encoding="utf-8")
    if res.returncode == 0:
        log(f"DEPLOY SUCCESS: {vm}")
        return True
    log(f"DEPLOY FAILED: {vm} rc={res.returncode} tail={res.stderr[-300:]}")
    return False


def kernel_keepalive(vm: str) -> None:
    cmd = f"echo 'import time; print(\"keepalive\", \"{vm}\", time.strftime(\"%T\"))' | colab exec -s {vm} --timeout 60"
    try:
        res = run_bash(cmd, timeout=90)
        out = (res.stdout or "").strip().splitlines()
        log(f"keepalive {vm}: rc={res.returncode} {out[-1] if out else ''}")
    except Exception as exc:
        log(f"keepalive {vm} error: {exc}")


def sync_vm(vm: str, include_ckpts: bool = True) -> tuple[bool, bool]:
    """Sync remote campaign results back to local CAMP. Returns (ok, all_done)."""
    remote_camp = f"colab-{vm}:/content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/"
    local_camp = str(CAMP) + "/"
    # Exclude intermediate last.pt / best.pt to keep sync lean; always pull final*.pt, state/, eval/json/npz/probs!
    excludes = [
        "--exclude=last*.pt",
        "--exclude=best*.pt",
        "--exclude=events.out.tfevents*",
    ]
    if not include_ckpts:
        excludes.append("--exclude=*.pt")

    ok = False
    for attempt in range(1, 4):
        cmd = (
            f"rsync -az --partial {' '.join(excludes)} "
            f"-e 'ssh -F {SSH_CFG}' {remote_camp} {local_camp}"
        )
        try:
            res = run_bash(cmd, timeout=900)
            if res.returncode == 0:
                ok = True
                break
            log(f"sync {vm} attempt {attempt} rc={res.returncode}: {res.stderr.strip()[-200:]}")
        except Exception as exc:
            log(f"sync {vm} attempt {attempt} exc: {exc}")
        time.sleep(8)

    all_done = (CAMP / f"ALL_DONE_{vm}").is_file()
    # Summarize progress from state/
    jobs_file = CAMP / f"jobs_{vm}.json"
    if jobs_file.is_file():
        jids = [j["id"] for j in json.loads(jobs_file.read_text())]
        done_n = sum(1 for jid in jids if (CAMP / "state" / f"{jid}.done").is_file())
        fail_n = sum(1 for jid in jids if (CAMP / "state" / f"{jid}.failed").is_file())
        log(f"sync {vm}: ok={ok} progress={done_n}/{len(jids)} done, {fail_n} failed, all_done={all_done}")
    return ok, all_done


def stop_vm(vm: str) -> None:
    log(f"Stopping finished VM {vm} to save CU ...")
    res = run_bash(f"colab stop -s {vm} < /dev/null", timeout=120)
    log(f"colab stop {vm}: rc={res.returncode} {(res.stdout + res.stderr).strip()[-200:]}")


def main() -> int:
    log("Orchestrator started.")
    deployed: set[str] = set()
    stopped: set[str] = set()
    last_ka: dict[str, float] = {}
    last_sync: dict[str, float] = {}

    # Restore state if restarted
    for vm in EXPECTED_VMS:
        if (CAMP / f"DEPLOYED_{vm}").is_file():
            deployed.add(vm)
        if (CAMP / f"STOPPED_{vm}").is_file():
            stopped.add(vm)

    while len(stopped) < len(EXPECTED_VMS):
        alloc = read_allocated()
        now_t = time.monotonic()

        # 1. Deploy any newly allocated VM once its bundles are ready
        for vm, info in alloc.items():
            if vm in deployed or vm in stopped:
                continue
            if not bundles_ready(vm):
                continue
            if deploy_vm(vm):
                deployed.add(vm)
                (CAMP / f"DEPLOYED_{vm}").write_text(json.dumps(info, indent=2), encoding="utf-8")
                last_ka[vm] = time.monotonic()
                last_sync[vm] = time.monotonic()
            time.sleep(5)

        # 2. Keepalive & sync for running VMs
        for vm in sorted(deployed - stopped):
            if now_t - last_ka.get(vm, 0.0) >= KEEPALIVE_INTERVAL_S:
                kernel_keepalive(vm)
                last_ka[vm] = time.monotonic()
                time.sleep(4)
            if now_t - last_sync.get(vm, 0.0) >= SYNC_INTERVAL_S:
                if (CAMP / f"PAUSE_SYNC_{vm}").is_file():
                    log(f"sync {vm}: paused by PAUSE_SYNC_{vm} (pre-staging upload active)")
                    last_sync[vm] = time.monotonic()
                    continue
                ok, all_done = sync_vm(vm, include_ckpts=True)
                last_sync[vm] = time.monotonic()
                time.sleep(5)
                if ok and all_done:
                    # One final full checkpoint sync before stopping
                    ok2, _ = sync_vm(vm, include_ckpts=True)
                    if ok2:
                        claim_file = CAMP / "TP3_ROLLOVER_CLAIMED"
                        owner = claim_file.read_text(encoding="utf-8").strip() if claim_file.is_file() else ""
                        tp3_done = (CAMP / "ALL_DONE_tp3").is_file()
                        if vm in ("tp1", "tp2") and "tp3" not in alloc and not tp3_done and owner in ("", vm):
                            if not owner:
                                claim_file.write_text(f"{vm}\n", encoding="utf-8")
                                (CAMP / f"READY_FOR_TP3_ROLLOVER_{vm}").write_text(now() + "\n", encoding="utf-8")
                                log(f"HOLDING finished strong VM {vm} for tp3 rollover (tp3 not allocated yet)!")
                        else:
                            stop_vm(vm)
                            stopped.add(vm)
                            (CAMP / f"STOPPED_{vm}").write_text(now() + "\n", encoding="utf-8")

        # 3. Check if all allocated VMs are done and hunter has exited
        if (CAMP / "STOP_ORCHESTRATOR").is_file():
            log("STOP_ORCHESTRATOR detected; exiting.")
            break

        time.sleep(30)

    log(f"Orchestrator finished. Stopped VMs: {sorted(stopped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
