#!/usr/bin/env python3
"""Multi-slot job runner for one Colab VM of the IMHD object-IMU campaign (counterpart of scripts/imhdfix/runner.py).

    python3 colab_runner.py --vm p1

Jobs file  outputs/imhdfix_20261202/queue/colab/jobs_<vm>.json  ([{"id", "cmd", "requires", "success"}], priority
order) and slot file  queue/colab/slots_<vm>  (max concurrent jobs, default 1) are re-read every round, so jobs can be
appended or the slot count changed while the runner is alive.  State uses the same files as the local runner
(queue/state/<id>.{done,attempt1,failed,log}), so the `requires` globs of jobs.json work unchanged.
A new job starts only while fewer than `slots` jobs run, the GPU has MIN_FREE_MIB free and the last start is at least
SETTLE_S old (memory of a new job ramps up during its first minutes).  A failed job is retried once.
The runner waits while pending jobs may still become ready (their inputs can be uploaded later) and exits when every
job is done or failed, or when no job runs and every pending job depends on a failed one.
Stop after the running jobs:  touch outputs/imhdfix_20261202/queue/colab/STOP_<vm>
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

WS = Path("/content/IMUHOI_imhdfix")
CAMP = WS / "outputs/imhdfix_20261202"
LOCAL_PY = "/home/l/anaconda3/envs/SAGE/bin/python"
MIN_FREE_MIB = 7000
SETTLE_S = 180
ENV = dict(os.environ, PYTHONPATH="/content/pydeps", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", PYTHONUNBUFFERED="1")


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def gpu_free_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split(",")
    return int(out[1]) - int(out[0])


def exists(pattern: str) -> bool:
    return bool(glob.glob(pattern if os.path.isabs(pattern) else str(WS / pattern)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vm", required=True)
    args = ap.parse_args()
    qdir = CAMP / "queue"
    cdir = qdir / "colab"
    state = qdir / "state"
    for d in (cdir, state, qdir / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    jobs_path, slots_path, stop_path = cdir / f"jobs_{args.vm}.json", cdir / f"slots_{args.vm}", cdir / f"STOP_{args.vm}"

    def log(msg: str) -> None:
        line = f"[{now()}] {msg}"
        with open(cdir / f"runner_{args.vm}.log", "a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)

    log(f"runner start (pid {os.getpid()})")
    running: dict[str, tuple[subprocess.Popen, float, int, object]] = {}
    last_start, last_note = 0.0, ""
    while True:
        # reap finished jobs
        for jid, (proc, t0, attempt, fh) in list(running.items()):
            if proc.poll() is None:
                continue
            fh.close()
            job = next((j for j in json.loads(jobs_path.read_text()) if j["id"] == jid), {"success": []})
            missing = [s for s in job.get("success", []) if not exists(s)]
            rec = dict(id=jid, rc=proc.returncode, missing=missing, end=now(), minutes=round((time.time() - t0) / 60, 1),
                       host=f"colab:{args.vm}")
            if proc.returncode == 0 and not missing:
                (state / f"{jid}.done").write_text(json.dumps(rec))
                log(f"done {jid} in {rec['minutes']} min")
            elif attempt == 1:
                (state / f"{jid}.attempt1").write_text(json.dumps(rec))
                log(f"FAILED {jid} rc={proc.returncode} missing={missing} after {rec['minutes']} min, will retry once")
            else:
                (state / f"{jid}.failed").write_text(json.dumps(rec))
                log(f"FAILED {jid} rc={proc.returncode} missing={missing} (second attempt)")
            del running[jid]

        jobs = json.loads(jobs_path.read_text())
        slots = int(slots_path.read_text().strip()) if slots_path.exists() else 1
        pending = [j for j in jobs if j["id"] not in running and not (state / f"{j['id']}.done").exists()
                   and not (state / f"{j['id']}.failed").exists()]
        failed = {p.stem for p in state.glob("*.failed")}
        if not pending and not running:
            log("all jobs done or failed; runner exits")
            break
        if stop_path.exists():
            if not running:
                log("STOP file found and nothing running; runner exits")
                break
            time.sleep(30)
            continue
        # jobs that can never run: failed ones and, transitively, jobs requiring their .done
        dead, grew = set(failed), True
        while grew:
            grew = False
            for j in pending:
                if j["id"] not in dead and any(f"state/{d}.done" in r for r in j.get("requires", []) for d in dead):
                    dead.add(j["id"]); grew = True
        blocked = [j for j in pending if j["id"] in dead]
        ready = [j for j in pending if j["id"] not in dead and all(exists(r) for r in j.get("requires", []))]
        if not ready and not running and len(blocked) == len(pending):
            log(f"{len(pending)} jobs pending, all blocked by failed jobs {sorted(failed)}; runner exits")
            break
        if ready and len(running) < slots and time.time() - last_start >= SETTLE_S:
            free = gpu_free_mib()
            if free >= MIN_FREE_MIB or not running:
                job = ready[0]
                jid = job["id"]
                attempt = 1 + int((state / f"{jid}.attempt1").exists())
                cmd = job["cmd"].replace(LOCAL_PY, "python3")
                fh = open(state / f"{jid}.log", "a")
                fh.write(f"\n===== {now()} colab:{args.vm} attempt {attempt}: {cmd}\n")
                fh.flush()
                proc = subprocess.Popen(["bash", "-c", cmd], cwd=WS, stdout=fh, stderr=subprocess.STDOUT, env=ENV,
                                        start_new_session=True)
                running[jid] = (proc, time.time(), attempt, fh)
                last_start, last_note = time.time(), ""
                log(f"start {jid} (attempt {attempt}; running {sorted(running)}; free {free} MiB)")
                continue
            note = f"waiting for GPU memory before {ready[0]['id']}"
            if note != last_note:
                log(f"{note}: free {free} MiB, running {sorted(running)}")
                last_note = note
        time.sleep(20)


if __name__ == "__main__":
    main()
