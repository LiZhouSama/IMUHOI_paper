#!/usr/bin/env python3
"""Unified multi-slot / single-slot job runner for 21_gppaper_maintable.

Supports both local WSL (`--lane local`, strict 1-job GPU guard) and Colab VMs
(`--lane c1|c2|c3`, dynamic `slots_<lane>` concurrency + settle delay).
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BUSY_RE = re.compile(
    r"^\S*python[0-9.]*\s.*(train/rnn/train_|train_comparison|eval_comparison|"
    r"eval_batch_online|eval_IMUHOI|eval_with_gp_noise)"
)


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def gpu_free_mib() -> int:
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    line = res.stdout.strip().splitlines()[0]
    used, total = [int(x.strip()) for x in line.split(",")[:2]]
    return total - used


def other_gpu_jobs() -> list[str]:
    out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, check=False).stdout.splitlines()
    hits = []
    my_pid = os.getpid()
    for line in out:
        pid_s, _, args = line.strip().partition(" ")
        if not pid_s.isdigit():
            continue
        pid = int(pid_s)
        if pid != my_pid and BUSY_RE.search(args.strip()):
            hits.append(f"{pid} {args.strip()[:110]}")
    return hits


def exists(pattern: str, ws: Path) -> bool:
    pat = pattern if os.path.isabs(pattern) else str(ws / pattern)
    return bool(glob.glob(pat))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True, help="Lane name: local | c1 | c2 | c3")
    ap.add_argument("--ws", default=None, help="Workspace root (default: auto from script path)")
    ap.add_argument("--camp", default="outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204")
    ap.add_argument("--py", default=sys.executable, help="Python interpreter for jobs")
    ap.add_argument("--min_free_mib", type=int, default=None)
    ap.add_argument("--settle_s", type=int, default=None)
    args = ap.parse_args()

    ws = Path(args.ws).resolve() if args.ws else Path(__file__).resolve().parents[2]
    camp = Path(args.camp) if os.path.isabs(args.camp) else (ws / args.camp)
    qdir = camp / "queue"
    state = qdir / "state"
    logs_dir = qdir / "logs"
    for d in (qdir, state, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    is_local = args.lane == "local"
    min_free_mib = args.min_free_mib if args.min_free_mib is not None else (8500 if is_local else 6500)
    settle_s = args.settle_s if args.settle_s is not None else (15 if is_local else 110)

    jobs_path = qdir / f"jobs_{args.lane}.json"
    slots_path = qdir / f"slots_{args.lane}"
    stop_path = qdir / f"STOP_{args.lane}"
    runner_log = qdir / f"runner_{args.lane}.log"

    hook_dir = ws / "experiments/21_gppaper_maintable/pyhook"
    assert hook_dir.is_dir(), f"Missing hook dir: {hook_dir}"

    env = dict(os.environ)
    pp_parts = [str(hook_dir), str(ws)]
    if Path("/content/pydeps").is_dir():
        pp_parts.append("/content/pydeps")
    if env.get("PYTHONPATH"):
        for p in env["PYTHONPATH"].split(":"):
            if p and p not in pp_parts:
                pp_parts.append(p)
    env["PYTHONPATH"] = ":".join(pp_parts)
    env["IMUHOI_NOISE_MODEL"] = "gp_paper"
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PY"] = args.py

    def log(msg: str) -> None:
        line = f"[{now()}] [{args.lane}] {msg}"
        with open(runner_log, "a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)

    log(f"runner start pid={os.getpid()} ws={ws} py={args.py} min_free_mib={min_free_mib} settle_s={settle_s}")
    running: dict[str, tuple[subprocess.Popen, float, int, object, str]] = {}
    last_start = 0.0
    last_note = ""

    while True:
        # 1. Reap completed children
        for jid, (proc, t0, attempt, fh, cmd_used) in list(running.items()):
            if proc.poll() is None:
                continue
            fh.close()
            cur_jobs = json.loads(jobs_path.read_text()) if jobs_path.is_file() else []
            job = next((j for j in cur_jobs if j["id"] == jid), {"success": []})
            missing = [s for s in job.get("success", []) if not exists(s, ws)]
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
                (state / f"{jid}.done").write_text(json.dumps(rec, indent=1))
                log(f"DONE {jid} in {rec['minutes']} min")
            elif attempt == 1:
                (state / f"{jid}.attempt1").write_text(json.dumps(rec, indent=1))
                log(f"FAILED {jid} rc={proc.returncode} missing={missing} after {rec['minutes']} min; will retry once")
            else:
                (state / f"{jid}.failed").write_text(json.dumps(rec, indent=1))
                log(f"FAILED {jid} rc={proc.returncode} missing={missing} (attempt 2, giving up)")
            del running[jid]

        if not jobs_path.is_file():
            log(f"waiting for {jobs_path} to appear...")
            time.sleep(15)
            continue

        jobs = json.loads(jobs_path.read_text())
        slots = 1 if is_local else (int(slots_path.read_text().strip()) if slots_path.is_file() else 2)
        pending = [
            j for j in jobs
            if j["id"] not in running
            and not (state / f"{j['id']}.done").exists()
            and not (state / f"{j['id']}.failed").exists()
        ]
        failed = {p.stem for p in state.glob("*.failed")}

        if not pending and not running:
            log("all assigned jobs done or failed; runner exiting cleanly")
            break

        if stop_path.exists():
            if not running:
                log("STOP file detected and no running jobs; runner exiting")
                break
            time.sleep(20)
            continue

        # Identify transitively dead jobs (blocked by a .failed dependency)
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
        if not live_pending and not running:
            log(f"{len(pending)} pending jobs all blocked by failed jobs {sorted(failed)}; runner exiting")
            break

        ready = [j for j in live_pending if all(exists(r, ws) for r in j.get("requires", []))]

        if ready and len(running) < slots and (time.time() - last_start >= settle_s or not running):
            free = gpu_free_mib()
            others = other_gpu_jobs() if (is_local and not running) else []
            can_launch = (not others) and (free >= min_free_mib or (not is_local and not running))
            if can_launch:
                job = ready[0]
                jid = job["id"]
                attempt = 1 + int((state / f"{jid}.attempt1").exists())
                cmd = job["cmd_local"] if (is_local and "cmd_local" in job) else job["cmd"]
                cmd = cmd.replace("__PY__", args.py)
                log_file = logs_dir / f"{jid}.log"
                fh = open(log_file, "a")
                fh.write(f"\n===== {now()} lane={args.lane} attempt={attempt}: {cmd}\n")
                fh.flush()
                proc = subprocess.Popen(
                    ["bash", "-c", cmd],
                    cwd=str(ws),
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
                running[jid] = (proc, time.time(), attempt, fh, cmd)
                last_start = time.time()
                last_note = ""
                log(f"START {jid} (attempt={attempt}, running={sorted(running)}, free={free} MiB)")
                continue
            else:
                note = f"waiting before {ready[0]['id']}: free={free} MiB, others={others[:1]}"
                if note != last_note:
                    log(note)
                    last_note = note
        elif not ready and not running and live_pending:
            note = f"waiting on external inputs/handoffs for {[j['id'] for j in live_pending[:3]]}"
            if note != last_note:
                log(note)
                last_note = note

        time.sleep(20)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
