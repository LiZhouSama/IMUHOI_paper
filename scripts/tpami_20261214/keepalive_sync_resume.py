#!/usr/bin/env python3
"""Host-side Colab orchestrator for TP3 resume (tp3a = HODome+IMHD, tp3b = PAHOI).

Key features:
  - Runs deploy in background worker threads so kernel keepalives NEVER pause during long uploads.
  - Prioritizes deploying tp3b first when both are allocated (only ~866 MB total -> starts training in ~4 min).
  - Keeps kernel keepalives (< 8 min) and periodic result syncs (< 10 min) running continuously.
  - Auto-rollover: if tp3a finishes while tp3b was never allocated after hunter ends, uploads data_tp3b.tar.zst
    to tp3a and runs jobs_tp3b on tp3a before stopping.
  - Auto-stops each finished VM immediately after final sync to save CU.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
CAMP = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/colab"
ALLOC_FILE = CAMP / "allocated_vms_resume.jsonl"
GRAB_DONE_FILE = CAMP / "GRAB_RESUME_DONE"
SSH_CFG = ROOT / "scripts/colab/ssh_config"
BUNDLES = Path("/tmp/tpami_20261214_bundles")
LOG_FILE = CAMP / "orchestrator_resume.log"

EXPECTED_VMS = ("tp3a", "tp3b")
DEPLOY_PRIORITY = ("tp3b", "tp3a")
KEEPALIVE_INTERVAL_S = 420   # 7 min (< 40-60 min idle reclaim)
SYNC_INTERVAL_S = 600        # 10 min

_LOG_LOCK = threading.Lock()


def now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str) -> None:
    line = f"[{now()}] [orch-resume] {msg}"
    with _LOG_LOCK:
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


def bundles_ready(vm: str) -> bool:
    ok = (BUNDLES / "base_code.tar.zst").is_file() and (BUNDLES / f"data_{vm}.tar.zst").is_file()
    if vm == "tp3a":
        ok = ok and (BUNDLES / "resume_vc_tp3a.tar.zst").is_file()
    return ok


def deploy_vm_sync(vm: str) -> bool:
    log(f"Deploying {vm} ...")
    try:
        res = subprocess.run(
            ["bash", str(ROOT / "scripts/tpami_20261214/deploy_resume_vm.sh"), vm],
            capture_output=True,
            text=True,
            timeout=7200,
        )
    except subprocess.TimeoutExpired:
        log(f"DEPLOY TIMEOUT: {vm} after 7200s (partial upload preserved)")
        return False
    (CAMP / f"deploy_{vm}.log").write_text(res.stdout + "\n--- STDERR ---\n" + res.stderr, encoding="utf-8")
    if res.returncode == 0:
        log(f"DEPLOY SUCCESS: {vm}")
        return True
    log(f"DEPLOY FAILED: {vm} rc={res.returncode} tail={res.stderr[-300:]}")
    return False


def rollover_tp3b_onto_tp3a() -> bool:
    log("Rolling over tp3b (PAHOI, ~350MB) onto finished strong VM tp3a ...")
    cmd = (
        f"rsync -av --partial --append-verify -e 'ssh -F {SSH_CFG}' "
        f"{BUNDLES}/data_tp3b.tar.zst colab-tp3a:/content/bundles/data_tp3b.tar.zst && "
        f"sleep 4 && "
        f"ssh -F {SSH_CFG} colab-tp3a \"bash -lc '"
        f"set -euo pipefail; cd /content/IMUHOI; "
        f"zstd -d -c /content/bundles/data_tp3b.tar.zst | tar -xf -; "
        f"rm -f /content/bundles/data_tp3b.tar.zst; "
        f"nohup env PYTHONPATH=/content/pydeps:/content/IMUHOI TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONUNBUFFERED=1 "
        f"python3 scripts/tpami_20261214/colab_multi_runner.py "
        f"--workspace /content/IMUHOI "
        f"--queue_dir /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab "
        f"--vm tp3b "
        f"> outputs/IMUHOI++/tpami_rebuttal_20261214/colab/launcher_tp3b.out 2>&1 < /dev/null & "
        f"sleep 3; pgrep -af colab_multi_runner.py'\" < /dev/null"
    )
    res = run_bash(cmd, timeout=1800)
    (CAMP / "rollover_tp3b_on_tp3a.log").write_text(res.stdout + "\n--- STDERR ---\n" + res.stderr, encoding="utf-8")
    if res.returncode == 0:
        log("ROLLOVER SUCCESS: tp3b runner launched on tp3a!")
        return True
    log(f"ROLLOVER FAILED rc={res.returncode} tail={res.stderr[-300:]}")
    return False


def kernel_keepalive(vm: str) -> None:
    cmd = f"echo 'import time; print(\"keepalive\", \"{vm}\", time.strftime(\"%T\"))' | colab exec -s {vm} --timeout 60"
    try:
        res = run_bash(cmd, timeout=90)
        out = (res.stdout or "").strip().splitlines()
        log(f"keepalive {vm}: rc={res.returncode} {out[-1] if out else ''}")
    except Exception as exc:
        log(f"keepalive {vm} error: {exc}")


def sync_vm(vm: str, queue_tag: str | None = None) -> tuple[bool, bool]:
    """Sync remote campaign results back to local CAMP. Returns (ok, all_done_for_queue)."""
    qtag = queue_tag or vm
    remote_camp = f"colab-{vm}:/content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/"
    local_camp = str(CAMP) + "/"
    excludes = [
        "--exclude=last*.pt",
        "--exclude=best*.pt",
        "--exclude=events.out.tfevents*",
        "--exclude=*.jsonl",
        "--exclude=orchestrator*.log",
        "--exclude=grab_*.log",
        "--exclude=deploy_*.log",
        "--exclude=DEPLOYED_*",
        "--exclude=STOPPED_*",
        "--exclude=GRAB_*",
        "--exclude=jobs_*.json",
    ]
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

    all_done = (CAMP / f"ALL_DONE_{qtag}").is_file()
    jobs_file = CAMP / f"jobs_{qtag}.json"
    if jobs_file.is_file():
        jids = [j["id"] for j in json.loads(jobs_file.read_text(encoding="utf-8"))]
        done_n = sum(1 for jid in jids if (CAMP / "state" / f"{jid}.done").is_file())
        fail_n = sum(1 for jid in jids if (CAMP / "state" / f"{jid}.failed").is_file())
        log(f"sync {vm} (queue={qtag}): ok={ok} progress={done_n}/{len(jids)} done, {fail_n} failed, all_done={all_done}")
    return ok, all_done


def stop_vm(vm: str) -> None:
    log(f"Stopping finished VM {vm} to save CU ...")
    res = run_bash(f"colab stop -s {vm} < /dev/null", timeout=120)
    log(f"colab stop {vm}: rc={res.returncode} {(res.stdout + res.stderr).strip()[-200:]}")


def main() -> int:
    log("TP3 Resume Orchestrator started.")
    deployed: set[str] = set()
    deploying: set[str] = set()
    stopped: set[str] = set()
    rollover_active_on_tp3a = False
    last_ka: dict[str, float] = {}
    last_sync: dict[str, float] = {}
    state_lock = threading.Lock()

    for vm in EXPECTED_VMS:
        if (CAMP / f"DEPLOYED_{vm}").is_file():
            deployed.add(vm)
        if (CAMP / f"STOPPED_{vm}").is_file():
            stopped.add(vm)
    if (CAMP / "ROLLOVER_TP3B_ON_TP3A").is_file():
        rollover_active_on_tp3a = True

    def _deploy_worker(vm: str, info: dict) -> None:
        ok = deploy_vm_sync(vm)
        with state_lock:
            deploying.discard(vm)
            if ok:
                deployed.add(vm)
                (CAMP / f"DEPLOYED_{vm}").write_text(json.dumps(info, indent=2), encoding="utf-8")
                last_ka[vm] = time.monotonic()
                last_sync[vm] = time.monotonic()

    while True:
        alloc = read_allocated()
        now_t = time.monotonic()

        # Check completion condition
        tp3a_done = (CAMP / "ALL_DONE_tp3a").is_file()
        tp3b_done = (CAMP / "ALL_DONE_tp3b").is_file()
        if tp3a_done and tp3b_done and all(vm in stopped for vm in alloc):
            log("Both tp3a and tp3b are ALL_DONE and all allocated VMs are stopped!")
            break
        if GRAB_DONE_FILE.is_file() and not alloc:
            log("Hunter ended with 0 allocated VMs; exiting.")
            break

        # 1. Start deploying newly allocated VMs (1 upload at a time to avoid bandwidth contention, tp3b first!)
        with state_lock:
            busy_deploy = bool(deploying)
            cur_deployed = set(deployed)
            cur_stopped = set(stopped)
        if not busy_deploy:
            for vm in DEPLOY_PRIORITY:
                if vm in alloc and vm not in cur_deployed and vm not in cur_stopped and bundles_ready(vm):
                    with state_lock:
                        deploying.add(vm)
                        last_ka.setdefault(vm, now_t)
                    threading.Thread(target=_deploy_worker, args=(vm, alloc[vm]), daemon=True).start()
                    break

        # 2. Keepalives for ALL allocated non-stopped VMs (including ones currently uploading!)
        for vm in sorted(set(alloc) - cur_stopped):
            if now_t - last_ka.get(vm, 0.0) >= KEEPALIVE_INTERVAL_S:
                kernel_keepalive(vm)
                last_ka[vm] = time.monotonic()
                time.sleep(4)

        # 3. Periodic sync & completion handling for deployed non-stopped VMs
        with state_lock:
            active_deployed = sorted(deployed - stopped)
        for vm in active_deployed:
            if now_t - last_sync.get(vm, 0.0) < SYNC_INTERVAL_S:
                continue
            qtag = "tp3b" if (vm == "tp3a" and rollover_active_on_tp3a) else vm
            ok, all_done = sync_vm(vm, queue_tag=qtag)
            last_sync[vm] = time.monotonic()
            time.sleep(5)
            if ok and all_done:
                ok2, _ = sync_vm(vm, queue_tag=qtag)
                if not ok2:
                    continue
                if vm == "tp3a" and not rollover_active_on_tp3a and "tp3b" not in alloc and not (CAMP / "ALL_DONE_tp3b").is_file():
                    if GRAB_DONE_FILE.is_file():
                        if rollover_tp3b_onto_tp3a():
                            rollover_active_on_tp3a = True
                            (CAMP / "ROLLOVER_TP3B_ON_TP3A").write_text(now() + "\n", encoding="utf-8")
                            last_sync[vm] = time.monotonic()
                        continue
                    else:
                        log("tp3a finished while hunter still trying for tp3b; waiting before rollover/stop.")
                        continue
                stop_vm(vm)
                with state_lock:
                    stopped.add(vm)
                (CAMP / f"STOPPED_{vm}").write_text(now() + "\n", encoding="utf-8")

        if (CAMP / "STOP_ORCHESTRATOR_RESUME").is_file():
            log("STOP_ORCHESTRATOR_RESUME detected; exiting.")
            break

        time.sleep(20)

    log(f"Resume orchestrator finished. Stopped VMs: {sorted(stopped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
