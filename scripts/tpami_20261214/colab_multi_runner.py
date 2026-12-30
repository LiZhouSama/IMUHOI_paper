#!/usr/bin/env python3
"""Multi-slot DAG job runner for a single Colab GPU VM (auto-detects GPU tier -> slots).

Usage (on Colab VM):
    python3 scripts/tpami_20261214/colab_multi_runner.py \
        --workspace /content/IMUHOI \
        --queue_dir /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab \
        --vm vm1
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import subprocess
import time
from pathlib import Path

MIN_FREE_MIB = 5500
SETTLE_S = 60


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def gpu_info() -> tuple[str, int, int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    name, used, total = [x.strip() for x in out.split(",")]
    return name, int(total) - int(used), int(total)


def auto_slots(gpu_name: str, total_mib: int, n_cpus: int) -> int:
    up = gpu_name.upper()
    if "PRO 6000" in up or total_mib >= 80000:
        return 4 if n_cpus >= 24 else 3
    if "H100" in up or "A100" in up or total_mib >= 38000:
        return 3 if n_cpus >= 12 else 2
    if "L4" in up or total_mib >= 20000:
        return 2
    return 1


def exists(ws: Path, pattern: str) -> bool:
    return bool(glob.glob(pattern if os.path.isabs(pattern) else str(ws / pattern)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--queue_dir", type=Path, required=True)
    ap.add_argument("--vm", required=True)
    ap.add_argument("--slots", type=int, default=0, help="0 = auto by GPU/CPU")
    args = ap.parse_args()

    ws = args.workspace.resolve()
    qdir = args.queue_dir.resolve()
    state = qdir / "state"
    state.mkdir(parents=True, exist_ok=True)
    jobs_path = qdir / f"jobs_{args.vm}.json"
    slots_path = qdir / f"slots_{args.vm}"
    stop_path = qdir / f"STOP_{args.vm}"
    log_path = qdir / f"runner_{args.vm}.log"

    gpu_name, free_mib, total_mib = gpu_info()
    n_cpus = os.cpu_count() or 4
    default_slots = args.slots if args.slots > 0 else auto_slots(gpu_name, total_mib, n_cpus)
    if not slots_path.exists():
        slots_path.write_text(f"{default_slots}\n", encoding="utf-8")

    env = dict(
        os.environ,
        PYTHONPATH=f"/content/pydeps:{ws}",
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
        PYTHONUNBUFFERED="1",
    )

    def log(msg: str) -> None:
        line = f"[{now()}] [{args.vm}] {msg}"
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        print(line, flush=True)

    log(f"start pid={os.getpid()} gpu='{gpu_name}' total={total_mib}MiB free={free_mib}MiB cpus={n_cpus} slots={default_slots}")
    running: dict[str, tuple[subprocess.Popen, float, int, object]] = {}
    last_start = 0.0
    last_note = ""

    while True:
        # 1. Reap finished jobs
        jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
        job_map = {j["id"]: j for j in jobs}
        for jid, (proc, t0, attempt, fh) in list(running.items()):
            if proc.poll() is None:
                continue
            fh.close()
            job = job_map.get(jid, {"success": []})
            missing = [s for s in job.get("success", []) if not exists(ws, s)]
            rec = {
                "id": jid,
                "rc": proc.returncode,
                "missing": missing,
                "end": now(),
                "minutes": round((time.time() - t0) / 60.0, 2),
                "vm": args.vm,
                "gpu": gpu_name,
            }
            if proc.returncode == 0 and not missing:
                (state / f"{jid}.done").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                log(f"DONE {jid} in {rec['minutes']} min")
            elif attempt == 1:
                (state / f"{jid}.attempt1").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                log(f"RETRY {jid} rc={proc.returncode} missing={missing} after {rec['minutes']} min")
            else:
                (state / f"{jid}.failed").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                log(f"FAILED {jid} rc={proc.returncode} missing={missing} (attempt 2)")
            del running[jid]

        slots = int(slots_path.read_text().strip()) if slots_path.exists() else default_slots
        pending = [
            j
            for j in jobs
            if j["id"] not in running
            and not (state / f"{j['id']}.done").exists()
            and not (state / f"{j['id']}.failed").exists()
        ]
        failed = {p.stem for p in state.glob("*.failed")}
        if not pending and not running:
            log("ALL JOBS COMPLETE; exiting.")
            (qdir / f"ALL_DONE_{args.vm}").write_text(now() + "\n", encoding="utf-8")
            break
        if stop_path.exists():
            if not running:
                log("STOP file present and idle; exiting.")
                break
            time.sleep(20)
            continue

        # Transitive dead detection
        dead = set(failed)
        grew = True
        while grew:
            grew = False
            for j in pending:
                if j["id"] not in dead and any(f"state/{d}.done" in r for r in j.get("requires", []) for d in dead):
                    dead.add(j["id"])
                    grew = True
        ready = [
            j
            for j in pending
            if j["id"] not in dead and all(exists(ws, r) for r in j.get("requires", []))
        ]
        if not ready and not running and len(dead & {j["id"] for j in pending}) == len(pending):
            log(f"All remaining pending jobs blocked by failed={sorted(failed)}; exiting.")
            break

        if ready and len(running) < slots and (not running or time.time() - last_start >= SETTLE_S):
            _, free_mib, _ = gpu_info()
            if free_mib >= MIN_FREE_MIB or not running:
                job = ready[0]
                jid = job["id"]
                attempt = 1 + int((state / f"{jid}.attempt1").exists())
                cmd = job["cmd"]
                fh = (state / f"{jid}.log").open("a", encoding="utf-8")
                fh.write(f"\n===== {now()} vm={args.vm} attempt={attempt} cmd={cmd}\n")
                fh.flush()
                proc = subprocess.Popen(
                    ["bash", "-c", cmd],
                    cwd=str(ws),
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
                running[jid] = (proc, time.time(), attempt, fh)
                last_start = time.time()
                last_note = ""
                log(f"START {jid} (attempt={attempt}, active={len(running)}/{slots}, free={free_mib}MiB)")
                continue
            note = f"waiting VRAM before {ready[0]['id']} (free={free_mib}MiB, running={sorted(running)})"
            if note != last_note:
                log(note)
                last_note = note
        time.sleep(15)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
