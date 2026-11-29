#!/usr/bin/env python3
"""Local job runner of the PAHOI fix campaign (fetches, cache builds, uploads, evaluations).

    nohup setsid python scripts/pahoifix/local_runner.py --jobs outputs/pahoifix_20261120/local/jobs.json &

jobs.json: [{"id", "cmd", "requires": [local glob], "remote_requires": [server host glob], "gpu": bool}].
The file is re-read every round; the first pending job whose requirements are met runs next (one job at a
time).  GPU jobs also wait until the GPU has MIN_FREE_MIB free.  A failed job is retried once; a second
failure marks it failed and the runner moves on.  The runner exits when every job is done or failed.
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

WS = Path(__file__).resolve().parents[2]
RSSH = "/tmp/claude-1000/-mnt-d-a-WORK-Projects-PhD-tasks-IMUHOI/3c76a139-30bb-4848-a4ac-d4016d14f174/scratchpad/ssh/rssh.sh"
MIN_FREE_MIB = 4500


def now():
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def gpu_free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split(",")
    return int(out[1]) - int(out[0])


def remote_exists(patterns):
    if not patterns:
        return True
    test = " && ".join(f"ls -d {p} >/dev/null 2>&1" for p in patterns)
    try:
        return subprocess.run(["timeout", "120", RSSH, test], capture_output=True).returncode == 0
    except Exception:  # noqa: BLE001
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    args = ap.parse_args()
    jobs_path = (WS / args.jobs).resolve() if not os.path.isabs(args.jobs) else Path(args.jobs)
    state = jobs_path.parent / "state"
    state.mkdir(parents=True, exist_ok=True)
    log_path = jobs_path.parent / "runner.log"

    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(f"[{now()}] {msg}\n")

    log(f"runner start (pid {os.getpid()})")
    remote_cache = {}
    while True:
        jobs = json.loads(jobs_path.read_text())
        pending = [j for j in jobs if not (state / f"{j['id']}.done").exists()
                   and not (state / f"{j['id']}.failed").exists()]
        if not pending:
            log("all jobs done or failed; runner exits")
            break
        ran = False
        for job in pending:
            if any(not glob.glob(str(WS / r)) if not os.path.isabs(r) else not glob.glob(r)
                   for r in job.get("requires", [])):
                continue
            key = tuple(job.get("remote_requires", []))
            if key:
                hit = remote_cache.get(key)
                if hit is None or (not hit[0] and time.time() - hit[1] > 300):
                    remote_cache[key] = (remote_exists(list(key)), time.time())
                if not remote_cache[key][0]:
                    continue
            if job.get("gpu") and gpu_free_mib() < MIN_FREE_MIB:
                continue
            jid = job["id"]
            attempts = 1 + int((state / f"{jid}.attempt1").exists())
            log(f"start {jid} (attempt {attempts})")
            t0 = time.time()
            with open(state / f"{jid}.log", "a") as fh:
                fh.write(f"\n===== {now()} attempt {attempts}: {job['cmd']}\n")
                fh.flush()
                rc = subprocess.call(["bash", "-c", job["cmd"]], cwd=WS, stdout=fh, stderr=subprocess.STDOUT)
            rec = dict(id=jid, rc=rc, end=now(), minutes=round((time.time() - t0) / 60, 1))
            if rc == 0:
                (state / f"{jid}.done").write_text(json.dumps(rec))
                log(f"done {jid} in {rec['minutes']} min")
            elif attempts == 1:
                (state / f"{jid}.attempt1").write_text(json.dumps(rec))
                log(f"FAILED {jid} rc={rc}, will retry once")
            else:
                (state / f"{jid}.failed").write_text(json.dumps(rec))
                log(f"FAILED {jid} rc={rc} (second attempt)")
            ran = True
            break
        if not ran:
            time.sleep(60)


if __name__ == "__main__":
    main()
