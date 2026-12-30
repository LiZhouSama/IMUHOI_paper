#!/usr/bin/env python3
"""Dynamic multi-slot job runner for Campaign 22 (runs on remote Colab VMs).

Improvements over Campaign 21:
- Reads `jobs_<lane>.json` and `slots_<lane>` dynamically every tick and NEVER
  exits just because the queue is temporarily empty; waits until `STOP_<lane>`
  exists so the central orchestrator can stream Phase 1 -> Phase 2 jobs and
  work-steal dynamically with zero restarts.
- Writes `running_<lane>.json` atomically on every state change so the central
  orchestrator knows exactly which jobs are currently executing vs merely queued
  (enabling zero-collision work-stealing of unstarted jobs).
- Isolates `env` per job (`IMUHOI_NOISE_MODEL=gp_paper|noitom`,
  `IMUHOI_UNIFIED_BALANCED=1|0`).
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def gpu_free_mib() -> int:
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = res.stdout.strip().splitlines()
    if not lines:
        return 0
    used, total = [int(x.strip()) for x in lines[0].split(",")[:2]]
    return total - used


def exists(pattern: str, ws: Path) -> bool:
    pat = pattern if os.path.isabs(pattern) else str(ws / pattern)
    hits = glob.glob(pat)
    return any(os.path.isfile(h) and os.path.getsize(h) > 0 for h in hits)


def atomic_write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True, help="VM name: gp1 | gp2 | gp3")
    ap.add_argument("--ws", default=None, help="Workspace root")
    ap.add_argument("--camp", default="outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204")
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--min_free_mib", type=int, default=6500)
    ap.add_argument("--settle_s", type=int, default=75)
    args = ap.parse_args()

    ws = Path(args.ws).resolve() if args.ws else Path(__file__).resolve().parents[2]
    camp = Path(args.camp) if os.path.isabs(args.camp) else (ws / args.camp)
    qdir = camp / "queue"
    state = qdir / "state"
    logs_dir = qdir / "logs"
    for d in (qdir, state, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    jobs_path = qdir / f"jobs_{args.lane}.json"
    slots_path = qdir / f"slots_{args.lane}"
    stop_path = qdir / f"STOP_{args.lane}"
    running_path = qdir / f"running_{args.lane}.json"
    runner_log = qdir / f"runner_{args.lane}.log"

    hook_dir = ws / "experiments/22_gppaper_remaining/pyhook"
    assert hook_dir.is_dir(), f"Missing hook dir: {hook_dir}"

    base_env = dict(os.environ)
    pp_parts = [str(hook_dir), str(ws)]
    if Path("/content/pydeps").is_dir():
        pp_parts.append("/content/pydeps")
    if base_env.get("PYTHONPATH"):
        for p in base_env["PYTHONPATH"].split(":"):
            if p and p not in pp_parts:
                pp_parts.append(p)
    base_env["PYTHONPATH"] = ":".join(pp_parts)
    base_env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    base_env["PYTHONUNBUFFERED"] = "1"
    base_env["PY"] = args.py

    def log(msg: str) -> None:
        line = f"[{now()}] [{args.lane}] {msg}"
        with open(runner_log, "a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)

    def publish_running(run_map: dict) -> None:
        atomic_write_json(
            running_path,
            {
                "lane": args.lane,
                "pid": os.getpid(),
                "updated_at": now(),
                "running": {
                    jid: {"pid": proc.pid, "started_elapsed_min": round((time.time() - t0) / 60.0, 2), "attempt": att}
                    for jid, (proc, t0, att, _, _) in run_map.items()
                },
            },
        )

    log(f"runner22 start pid={os.getpid()} ws={ws} py={args.py} min_free_mib={args.min_free_mib} settle_s={args.settle_s}")
    running: dict[str, tuple[subprocess.Popen, float, int, object, dict]] = {}
    last_start = 0.0
    last_note = ""
    publish_running(running)

    while True:
        # 1. Reap finished children
        reaped = False
        for jid, (proc, t0, attempt, fh, job_snapshot) in list(running.items()):
            if proc.poll() is None:
                continue
            fh.close()
            missing = [s for s in job_snapshot.get("success", []) if not exists(s, ws)]
            rec = {
                "id": jid,
                "rc": int(proc.returncode),
                "missing": missing,
                "end": now(),
                "minutes": round((time.time() - t0) / 60.0, 2),
                "lane": args.lane,
                "attempt": attempt,
            }
            if proc.returncode == 0 and not missing:
                atomic_write_json(state / f"{jid}.done", rec)
                log(f"DONE {jid} in {rec['minutes']} min")
            elif attempt == 1:
                atomic_write_json(state / f"{jid}.attempt1", rec)
                log(f"FAILED {jid} rc={proc.returncode} missing={missing[:2]} after {rec['minutes']} min; will retry once")
            else:
                atomic_write_json(state / f"{jid}.failed", rec)
                log(f"FAILED {jid} rc={proc.returncode} missing={missing[:2]} (attempt 2, giving up)")
            del running[jid]
            reaped = True

        if reaped:
            publish_running(running)

        if stop_path.exists():
            if not running:
                publish_running(running)
                log("STOP file detected and 0 running jobs; runner22 exiting cleanly")
                break
            time.sleep(15)
            continue

        if not jobs_path.is_file():
            time.sleep(10)
            continue

        try:
            jobs = json.loads(jobs_path.read_text())
        except Exception:
            time.sleep(5)
            continue

        slots = int(slots_path.read_text().strip()) if slots_path.is_file() else 3
        pending = [
            j for j in jobs
            if j["id"] not in running
            and not (state / f"{j['id']}.done").exists()
            and not (state / f"{j['id']}.failed").exists()
        ]
        failed = {p.stem for p in state.glob("*.failed")}

        dead = set(failed)
        grew = True
        while grew:
            grew = False
            for j in pending:
                if j["id"] not in dead and any(
                    f"state/{d}.done" in r for r in j.get("requires", []) for d in dead
                ):
                    dead.add(j["id"])
                    grew = True

        live_pending = [j for j in pending if j["id"] not in dead]
        ready = [j for j in live_pending if all(exists(r, ws) for r in j.get("requires", []))]

        if ready and len(running) < slots and (time.time() - last_start >= args.settle_s or not running):
            free = gpu_free_mib()
            if free >= args.min_free_mib or not running:
                job = ready[0]
                jid = job["id"]
                attempt = 1 + int((state / f"{jid}.attempt1").exists())
                cmd = job["cmd"].replace("__PY__", args.py)
                jenv = dict(base_env)
                for k, v in (job.get("env") or {}).items():
                    jenv[str(k)] = str(v)

                log_file = logs_dir / f"{jid}.log"
                fh = open(log_file, "a")
                fh.write(f"\n===== {now()} lane={args.lane} attempt={attempt} env={job.get('env')}: {cmd}\n")
                fh.flush()
                proc = subprocess.Popen(
                    ["bash", "-c", cmd],
                    cwd=str(ws),
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    env=jenv,
                    start_new_session=True,
                )
                running[jid] = (proc, time.time(), attempt, fh, job)
                last_start = time.time()
                last_note = ""
                publish_running(running)
                log(f"START {jid} (attempt={attempt}, running={sorted(running)}, free={free} MiB)")
                continue
            else:
                note = f"waiting VRAM before {ready[0]['id']}: free={free} < {args.min_free_mib} MiB (running={sorted(running)})"
                if note != last_note:
                    log(note)
                    last_note = note
        elif not ready and not running:
            note = (
                f"idle: {len(live_pending)} pending waiting on data/deps {[j['id'] for j in live_pending[:3]]}"
                if live_pending else "idle: queue drained, awaiting orchestrator dispatch or STOP"
            )
            if note != last_note:
                log(note)
                last_note = note

        # Refresh running elapsed timestamp periodically
        publish_running(running)
        time.sleep(15)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
