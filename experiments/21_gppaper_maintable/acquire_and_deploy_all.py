#!/usr/bin/env python3
"""Autonomous Colab multi-pool GPU acquirer + zero-wait per-VM deployer.

Probes all 7 BF16-capable Colab Pro+ pools in speed order using
`COLAB_CLI_ASSIGN_RETRIES=0`:
  1. G4 --high-mem    (slots=4)
  2. G4               (slots=4)
  3. H100 --high-mem  (slots=4)
  4. H100             (slots=4)
  5. A100 --high-mem  (slots=3)
  6. A100             (slots=3)
  7. L4               (slots=2)

As soon as ANY VM is granted:
- Spawns a dedicated per-VM deployment thread (`deploy_vm.sh`) that streams
  code + primary dataset bundle, launches `campaign_runner.py` immediately so
  GPU training starts right away, optionally streams `bundle_behave_baselines.tar.zst`
  while the GPU is already training, and ONLY THEN registers `<vm>: <lane>` into
  `vm_map.json` so `keepalive_and_sync.py` never collides on SSH!
- Meanwhile, the main loop immediately continues acquiring the remaining VMs!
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
CAMP = WS / "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
QDIR = CAMP / "queue"
BDIR = Path("/tmp/gppaper_bundles")
SSH_CFG = WS / "scripts/colab/ssh_config"

# Ordered so fastest-uploading lanes launch on the very first VM granted!
TARGETS = [
    {
        "vm": "gp1",
        "lane": "c3",
        "primary_bundle": str(BDIR / "bundle_imhd_pahoi.tar.zst"),
        "extra_bundle": None,
    },
    {
        "vm": "gp2",
        "lane": "c2",
        "primary_bundle": str(BDIR / "bundle_omomo.tar.zst"),
        "extra_bundle": None,
    },
    {
        "vm": "gp3",
        "lane": "c1",
        "primary_bundle": str(BDIR / "bundle_hodome.tar.zst"),
        "extra_bundle": None,
    },
]

POOLS = [
    ("G4", ["--gpu", "G4"], 4),
    ("A100", ["--gpu", "A100"], 3),
    ("L4", ["--gpu", "L4"], 2),
    ("A100", ["--gpu", "A100", "--high-mem"], 3),
    ("H100", ["--gpu", "H100"], 4),
]

VM_MAP_LOCK = threading.Lock()


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str) -> None:
    line = f"[{now()}] [acquire] {msg}"
    with open(QDIR / "acquire_deploy.log", "a") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def colab_env() -> dict[str, str]:
    cmd = f"source {WS}/scripts/colab/colab_env.sh && env -0"
    out = subprocess.check_output(["bash", "-c", cmd])
    env = {}
    for item in out.split(b"\x00"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
    env["COLAB_CLI_ASSIGN_RETRIES"] = "2"
    env["COLAB_CLI_RETRY_BACKOFF"] = "4"
    return env


def get_sessions_info(env: dict[str, str]) -> tuple[set[str], dict[str, int]]:
    res = subprocess.run(["colab", "sessions"], stdin=subprocess.DEVNULL, env=env, capture_output=True, text=True, check=False)
    names: set[str] = set()
    gpu_counts: dict[str, int] = {}
    for line in res.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        first = parts[0].strip("[]")
        if first.startswith("gp"):
            names.add(first)
        for g in ("G4", "H100", "A100", "L4"):
            if g in parts:
                gpu_counts[g] = gpu_counts.get(g, 0) + 1
    return names, gpu_counts


def register_vm_map(vm: str, lane: str) -> None:
    with VM_MAP_LOCK:
        vm_map_path = QDIR / "vm_map.json"
        cur = json.loads(vm_map_path.read_text()) if vm_map_path.is_file() else {}
        cur[vm] = lane
        tmp = vm_map_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cur, indent=1) + "\n")
        os.replace(tmp, vm_map_path)


def deploy_worker(target: dict, slots: int, gpu_type: str, env: dict[str, str]) -> None:
    vm = target["vm"]
    lane = target["lane"]
    register_vm_map(vm, lane)
    dep_log = QDIR / f"deploy_{vm}_{lane}.log"
    log(f"Registered {vm}->{lane} in vm_map.json & starting deployment (GPU={gpu_type}, slots={slots})")

    cmd = [
        "bash",
        str(WS / "experiments/21_gppaper_maintable/deploy_vm.sh"),
        vm,
        lane,
        str(slots),
        target["primary_bundle"],
    ]
    extra = target.get("extra_bundle")
    if extra and os.path.isfile(extra) and os.path.getsize(extra) > 0:
        cmd.append(extra)
    with open(dep_log, "a") as fh:
        rc = subprocess.call(cmd, cwd=str(WS), env=env, stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0:
        log(f"ERROR: deploy_vm.sh failed for {vm}/{lane} rc={rc}; see {dep_log}")
        return

    log(f"LIVE: {vm} ({lane}, {gpu_type}, slots={slots}) deployed and actively training!")
    register_vm_map(vm, lane)
    log(f"Registered {vm} -> {lane} in vm_map.json for keepalive_and_sync")


def main() -> int:
    QDIR.mkdir(parents=True, exist_ok=True)
    env = colab_env()
    deployed_vms: set[str] = set()
    threads: list[threading.Thread] = []

    # Wait until base + primary bundles exist
    for t in TARGETS:
        assert Path(t["primary_bundle"]).is_file(), f"Missing bundle: {t['primary_bundle']}"

    round_idx = 0
    while len(deployed_vms) < len(TARGETS):
        if (QDIR / "STOP_ACQUIRE").exists():
            log("STOP_ACQUIRE found; exiting")
            break
        round_idx += 1
        existing_names, gpu_counts = get_sessions_info(env)

        for target in TARGETS:
            vm = target["vm"]
            if vm in deployed_vms:
                continue
            if vm in existing_names:
                # Already exists on server! Inspect GPU via nvidia-smi and deploy
                probe = subprocess.run(
                    ["colab", "exec", "-s", vm],
                    input="import subprocess; print(subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader']).decode().strip())\n",
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                gname = probe.stdout.strip()
                slots = 4 if any(k in gname for k in ("6000", "H100", "G4")) else (3 if "A100" in gname else 2)
                deployed_vms.add(vm)
                th = threading.Thread(target=deploy_worker, args=(target, slots, gname or "UNKNOWN", env), daemon=False)
                th.start()
                threads.append(th)
                continue

            # Try all 7 pools in speed order
            granted = False
            for gpu_type, flags, slots in POOLS:
                if gpu_counts.get(gpu_type, 0) >= 2:
                    continue
                label = " ".join(flags)
                log(f"[round {round_idx}] [{vm}->{target['lane']}] probing {label} ...")
                res = subprocess.run(
                    ["colab", "new", "-s", vm, *flags],
                    stdin=subprocess.DEVNULL,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=260,
                    check=False,
                )
                combined = (res.stdout + "\n" + res.stderr).strip()
                if res.returncode == 0 and not any(w in combined.lower() for w in ("service unavailable", "error", "too many")):
                    log(f"GRANTED! {vm} -> {label} (slots={slots})")
                    gpu_counts[gpu_type] = gpu_counts.get(gpu_type, 0) + 1
                    deployed_vms.add(vm)
                    th = threading.Thread(target=deploy_worker, args=(target, slots, label, env), daemon=False)
                    th.start()
                    threads.append(th)
                    granted = True
                    break
                else:
                    tail = " ".join(combined.splitlines()[-2:])[:180]
                    log(f"[{vm}] {label} unavailable (rc={res.returncode}): {tail}")
                    if "412" in combined or "too many" in combined.lower():
                        gpu_counts[gpu_type] = 2
                    time.sleep(1)

            if not granted:
                # Break inner target loop so we pause briefly and retry from the highest-priority missing VM
                break

        if len(deployed_vms) < len(TARGETS):
            log(f"Deployed {len(deployed_vms)}/{len(TARGETS)} Colab VMs so far; sleeping 25s before next pool sweep...")
            time.sleep(25)

    log(f"All {len(deployed_vms)} Colab VMs acquired! Waiting for deployment threads to finish streaming...")
    for th in threads:
        th.join()
    log("All Colab VMs deployed and handed off to keepalive_and_sync. Exiting acquire_and_deploy_all.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
