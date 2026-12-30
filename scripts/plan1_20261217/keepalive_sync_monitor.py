#!/usr/bin/env python3
"""Host-side Plan-1 Colab orchestrator:
  - Auto-deploys newly allocated VMs (p1c, p1b, p1a) as soon as their bundles are ready
  - Sends Jupyter kernel keepalives every 8 min (< 40-60 min idle eviction)
  - Syncs remote checkpoints (final*.pt), eval JSON/NPZ/probs, and job state back every 6 min
  - Auto-rolls over an unallocated queue onto a finished strong VM if needed,
    or immediately stops each finished VM to save CU!

Usage:
    /home/l/anaconda3/envs/SAGE/bin/python scripts/plan1_20261217/keepalive_sync_monitor.py
"""
from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
CAMP = ROOT / "outputs/IMUHOI++/plan1_20261217/colab"
ALLOC_FILE = CAMP / "allocated_vms.jsonl"
SSH_CFG = ROOT / "scripts/colab/ssh_config"
BUNDLES = Path("/tmp/plan1_20261217_bundles")
LOG_FILE = CAMP / "orchestrator.log"

EXPECTED_QUEUES = ("p1c", "p1b", "p1a")
KEEPALIVE_INTERVAL_S = 480  # 8 min
SYNC_INTERVAL_S = 360       # 6 min (frequent MD summary updates!)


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


def bundles_ready(queue_vm: str) -> bool:
    return (BUNDLES / "base_code.tar.zst").is_file() and (BUNDLES / f"data_{queue_vm}.tar.zst").is_file()


def deploy_vm(vm: str, queue_vm: str) -> bool:
    log(f"Deploying queue={queue_vm} onto VM={vm} ...")
    try:
        res = subprocess.run(
            ["bash", str(ROOT / "scripts/plan1_20261217/deploy_vm.sh"), vm, queue_vm],
            capture_output=True,
            text=True,
            timeout=7200,
        )
    except subprocess.TimeoutExpired:
        log(f"DEPLOY TIMEOUT: {vm}->{queue_vm} after 7200s (partial upload preserved)")
        return False
    (CAMP / f"deploy_{vm}_{queue_vm}.log").write_text(
        res.stdout + "\n--- STDERR ---\n" + res.stderr, encoding="utf-8"
    )
    if res.returncode == 0:
        log(f"DEPLOY SUCCESS: {vm}->{queue_vm}")
        return True
    log(f"DEPLOY FAILED: {vm}->{queue_vm} rc={res.returncode} tail={res.stderr[-300:]}")
    return False


def kernel_keepalive(vm: str) -> None:
    cmd = f"echo 'import time; print(\"keepalive\", \"{vm}\", time.strftime(\"%T\"))' | colab exec -s {vm} --timeout 60"
    try:
        res = run_bash(cmd, timeout=90)
        out = (res.stdout or "").strip().splitlines()
        log(f"keepalive {vm}: rc={res.returncode} {out[-1] if out else ''}")
    except Exception as exc:
        log(f"keepalive {vm} error: {exc}")


def sync_vm(vm: str, queue_vm: str, include_ckpts: bool = True) -> tuple[bool, bool]:
    remote_camp = f"colab-{vm}:/content/IMUHOI/outputs/IMUHOI++/plan1_20261217/colab/"
    local_camp = str(CAMP) + "/"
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

    all_done = (CAMP / f"ALL_DONE_{queue_vm}").is_file()
    jobs_file = CAMP / f"jobs_{queue_vm}.json"
    if jobs_file.is_file():
        jids = [j["id"] for j in json.loads(jobs_file.read_text(encoding="utf-8"))]
        done_n = sum(1 for jid in jids if (CAMP / "state" / f"{jid}.done").is_file())
        fail_n = sum(1 for jid in jids if (CAMP / "state" / f"{jid}.failed").is_file())
        log(f"sync {vm}({queue_vm}): ok={ok} progress={done_n}/{len(jids)} done, {fail_n} failed, all_done={all_done}")
    return ok, all_done


def stop_vm(vm: str) -> None:
    log(f"Stopping finished VM {vm} to save CU ...")
    res = run_bash(f"colab stop -s {vm} < /dev/null", timeout=120)
    log(f"colab stop {vm}: rc={res.returncode} {(res.stdout + res.stderr).strip()[-200:]}")


def main() -> int:
    log("Plan-1 Orchestrator started.")
    # Map active Colab VM name -> currently running queue name
    vm_to_queue: dict[str, str] = {}
    deployed_queues: set[str] = set()
    completed_queues: set[str] = set()
    stopped_vms: set[str] = set()
    last_ka: dict[str, float] = {}
    last_sync: dict[str, float] = {}

    # Restore state if restarted
    for q in EXPECTED_QUEUES:
        if (CAMP / f"ALL_DONE_{q}").is_file():
            completed_queues.add(q)
            deployed_queues.add(q)
        elif (CAMP / f"DEPLOYED_{q}").is_file():
            info = json.loads((CAMP / f"DEPLOYED_{q}").read_text(encoding="utf-8"))
            host_vm = info.get("host_vm", q)
            deployed_queues.add(q)
            if not (CAMP / f"STOPPED_{host_vm}").is_file():
                vm_to_queue[host_vm] = q
        if (CAMP / f"STOPPED_{q}").is_file():
            stopped_vms.add(q)

    while len(completed_queues) < len(EXPECTED_QUEUES):
        alloc = read_allocated()
        now_t = time.monotonic()

        # 1. Deploy newly allocated VMs to their matching queues once bundles are ready
        for vm, info in alloc.items():
            if vm in stopped_vms or vm in vm_to_queue:
                continue
            if vm in deployed_queues:
                continue
            if not bundles_ready(vm):
                continue
            if deploy_vm(vm, vm):
                vm_to_queue[vm] = vm
                deployed_queues.add(vm)
                rec = dict(info, host_vm=vm, queue=vm, deployed_at=now())
                (CAMP / f"DEPLOYED_{vm}").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                last_ka[vm] = time.monotonic()
                last_sync[vm] = time.monotonic()
            time.sleep(5)

        # 2. Keepalive & sync for all active VMs
        for vm in sorted(list(vm_to_queue.keys())):
            q = vm_to_queue[vm]
            if now_t - last_ka.get(vm, 0.0) >= KEEPALIVE_INTERVAL_S:
                kernel_keepalive(vm)
                last_ka[vm] = time.monotonic()
                time.sleep(4)
            if now_t - last_sync.get(vm, 0.0) >= SYNC_INTERVAL_S:
                ok, all_done = sync_vm(vm, q, include_ckpts=True)
                last_sync[vm] = time.monotonic()
                time.sleep(5)
                if ok and all_done:
                    # Second verified sync to guarantee every final checkpoint & eval json landed locally
                    ok2, _ = sync_vm(vm, q, include_ckpts=True)
                    if ok2:
                        completed_queues.add(q)
                        # Check if any remaining queue is still unallocated & un-deployed -> rollover!
                        unassigned = [
                            cand for cand in EXPECTED_QUEUES
                            if cand not in deployed_queues and cand not in alloc and bundles_ready(cand)
                        ]
                        if unassigned:
                            next_q = unassigned[0]
                            log(f"AUTO-ROLLOVER: VM {vm} finished {q}; rolling over unassigned queue {next_q} onto {vm}!")
                            if deploy_vm(vm, next_q):
                                vm_to_queue[vm] = next_q
                                deployed_queues.add(next_q)
                                rec = {"host_vm": vm, "queue": next_q, "rollover": True, "deployed_at": now()}
                                (CAMP / f"DEPLOYED_{next_q}").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                                last_ka[vm] = time.monotonic()
                                last_sync[vm] = time.monotonic()
                                continue
                        # Otherwise stop finished VM immediately to save CU!
                        stop_vm(vm)
                        del vm_to_queue[vm]
                        stopped_vms.add(vm)
                        (CAMP / f"STOPPED_{vm}").write_text(now() + "\n", encoding="utf-8")

        if (CAMP / "STOP_ORCHESTRATOR").is_file():
            log("STOP_ORCHESTRATOR detected; exiting.")
            break

        time.sleep(25)

    # Stop any remaining active VMs once all queues are done
    for vm in sorted(list(vm_to_queue.keys())):
        if vm not in stopped_vms:
            stop_vm(vm)
            stopped_vms.add(vm)
            (CAMP / f"STOPPED_{vm}").write_text(now() + "\n", encoding="utf-8")
    (CAMP / "STOP_HUNTER").write_text(now() + "\n", encoding="utf-8")
    log(f"Plan-1 Orchestrator ALL DONE! Completed queues: {sorted(completed_queues)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
