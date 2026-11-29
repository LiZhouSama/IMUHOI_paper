#!/usr/bin/env python3
"""Host-side lane runner of the PAHOI fix campaign: runs jobs inside the docker container.

    nohup setsid python3 lane_runner.py --jobs jobs.json --lane gpu0 --gpu 0 >> lane_gpu0.out 2>&1 &

jobs.json is a list of {"id", "lane", "cmd", "requires": [host glob], "placeholders": {NAME: host glob},
"archive": [host glob]}.  The jobs of one lane run in file order; the file is re-read before every job, so
jobs can be appended while a lane runs.  A job starts once every ``requires`` glob matches; each placeholder
becomes the container path of the newest match.  After a successful job every ``archive`` match is moved
to /disk3 (the container only mounts /disk2/mmzhou) and replaced by a symlink.  A failed job stops its lane.
Python 3.8 (server host).
"""
import argparse
import datetime
import glob
import json
import os
import shutil
import subprocess
import time

HOST_ROOT = "/disk2/mmzhou"
CONTAINER_ROOT = "/workspace"
WORK = "/disk2/mmzhou/IMUHOI_pahoifix"
ARCHIVE = "/disk3/linlizhou/IMUHOI_pahoifix"
CONTAINER = "mmzhou_imuhoi"


def now():
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def to_container(path):
    if not path.startswith(HOST_ROOT + "/"):
        raise ValueError("not under " + HOST_ROOT + ": " + path)
    return CONTAINER_ROOT + path[len(HOST_ROOT):]


def newest(pattern):
    hits = sorted(glob.glob(pattern), key=os.path.getmtime)
    return hits[-1] if hits else None


def archive(path, log):
    """Copy a finished run dir to /disk3 (host side), then replace it by a symlink.  The run was written by the
    container's root user, so deleting it and creating the link happen inside the container."""
    if os.path.islink(path) or not os.path.isdir(path):
        return
    rel = os.path.relpath(path, WORK)
    dst = os.path.join(ARCHIVE, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    subprocess.check_call(["rsync", "-a", path + "/", dst + "/"])
    cpath = to_container(path)
    subprocess.check_call(["docker", "exec", CONTAINER, "bash", "-c",
                           "rm -rf '%s' && ln -s '%s' '%s'" % (cpath, dst, cpath)])
    log("archived %s -> %s" % (rel, dst))


def job_alive(suffix):
    """True while a training process of this job (identified by its run suffix) runs in the container."""
    pattern = "^/workspace/envs/IMUHOI/bin/python train/rnn/train_.*--run_suffix %s " % suffix
    return subprocess.call(["docker", "exec", CONTAINER, "pgrep", "-f", pattern],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0


def write_json(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(value, fh, indent=1)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--lane", required=True)
    ap.add_argument("--gpu", required=True)
    args = ap.parse_args()
    state = os.path.join(os.path.dirname(os.path.abspath(args.jobs)), "state")
    os.makedirs(state, exist_ok=True)

    def log(msg):
        print("[%s] %s: %s" % (now(), args.lane, msg), flush=True)

    log("lane start on gpu %s (pid %d)" % (args.gpu, os.getpid()))
    while True:
        with open(args.jobs) as fh:
            jobs = [j for j in json.load(fh) if j["lane"] == args.lane]
        pending = [j for j in jobs if not os.path.exists(os.path.join(state, j["id"] + ".done"))]
        if not pending:
            log("no pending job; lane finished")
            break
        job = pending[0]
        jid = job["id"]
        if os.path.exists(os.path.join(state, jid + ".failed")):
            log("job %s failed earlier; lane stops (delete state/%s.failed to retry)" % (jid, jid))
            break
        if os.path.exists(os.path.join(state, jid + ".started")) and job_alive(job["suffix"]):
            log("job %s is still running from an earlier runner; adopting it" % jid)
            while job_alive(job["suffix"]):
                time.sleep(60)
            ok = any(glob.glob(p) for p in job["success"])
            record = {"id": jid, "rc": 0 if ok else -1, "end": now(), "adopted": True}
            write_json(os.path.join(state, jid + (".done" if ok else ".failed")), record)
            log("adopted job %s %s" % (jid, "done" if ok else "FAILED (no final checkpoint)"))
            if ok:
                for pattern in job.get("archive", []):
                    for hit in glob.glob(pattern):
                        try:
                            archive(hit, log)
                        except Exception as exc:  # noqa: BLE001
                            log("archive of %s failed: %s" % (hit, exc))
            continue
        announced = False
        while True:
            missing = [r for r in job.get("requires", []) if not glob.glob(r)]
            if not missing:
                break
            if not announced:
                log("job %s waits for %s" % (jid, missing))
                announced = True
            time.sleep(60)
        subs = {}
        for name, pattern in job.get("placeholders", {}).items():
            hit = newest(pattern)
            if hit is None:
                raise RuntimeError("%s: placeholder %s has no match for %s" % (jid, name, pattern))
            subs[name] = to_container(hit)
        cmd = job["cmd"].format(**subs)
        inner = ("cd %s && export CUDA_VISIBLE_DEVICES=%s PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 "
                 "MKL_NUM_THREADS=4 && %s" % (to_container(WORK), args.gpu, cmd))
        write_json(os.path.join(state, jid + ".started"), {"id": jid, "start": now(), "inner": inner})
        log("job %s start" % jid)
        t0 = time.time()
        with open(os.path.join(state, jid + ".log"), "a") as fh:
            rc = subprocess.call(["docker", "exec", CONTAINER, "bash", "-lc", inner],
                                 stdout=fh, stderr=subprocess.STDOUT)
        record = {"id": jid, "rc": rc, "end": now(), "hours": round((time.time() - t0) / 3600.0, 3),
                  "inner": inner}
        if rc != 0:
            write_json(os.path.join(state, jid + ".failed"), record)
            log("job %s FAILED rc=%d; lane stops" % (jid, rc))
            break
        write_json(os.path.join(state, jid + ".done"), record)
        log("job %s done in %.2f h" % (jid, record["hours"]))
        for pattern in job.get("archive", []):
            for hit in glob.glob(pattern):
                try:
                    archive(hit, log)
                except Exception as exc:  # noqa: BLE001
                    log("archive of %s failed: %s" % (hit, exc))


if __name__ == "__main__":
    main()
