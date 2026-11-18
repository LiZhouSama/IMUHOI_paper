#!/usr/bin/env python3
"""B3 state-recovery probe: build and run the injection evals.

Each model row reuses the exact eval_batch_online command that produced its
paper number, with the metric outputs replaced by the state-injection flags:
  full      new full IMUHOI++ (OT v2c_lg_static_biclose, seed 42, final) -- hoiwin/full replay command
  imuhoi    IMU-HOI 3-branch (main-table row)                              -- hoiwin/imuhoi replay command
  wo_state  OT ablation "w/o object-state modelling" (v2n_wo_state, s42 final; no state feedback,
            FK filter, static candidate/gate, biclose) -- orchestrator RUN line of its final eval

    python scripts/state_recovery_b3/run_b3.py list
    python scripts/state_recovery_b3/run_b3.py run [--only full/omomo imuhoi ...] [--batch 48] [--limit N --tag smoke]
    python scripts/state_recovery_b3/run_b3.py commands --root /workspace/IMUHOI --python /workspace/envs/IMUHOI/bin/python
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs/IMUHOI++/RNN_cano"
CAMPAIGN = RUNS / "state_recovery_b3_20261116"
HOIWIN = RUNS / "paper_newfull_20261113/hoiwin"
DATASETS = ("omomo", "behave", "imhd", "hodome", "pahoi")
ROWS = ("full", "imuhoi", "wo_state")
VARIANTS = {"full": "d10,d20,d40,d20f", "imuhoi": "d10,d20,d40", "wo_state": "d10,d20,d40"}
DROP_FLAGS = {"--output_json": 1, "--sequence_records_json": 1, "--frame_errors_npz": 1,
              "--per_joint_rot_error": 0, "--online_batch_size": 1}


def source_command(row, ds):
    if row in ("full", "imuhoi"):
        line = (HOIWIN / row / ds / "run.log").read_text().splitlines()[0]
        assert line.startswith("COMMAND ")
        return json.loads(line[len("COMMAND "):])
    run = RUNS / f"ot_combo_20261110/local/{ds}/v2n_wo_state_s42"
    target = str(run / f"v2n_wo_state/eval_{ds}_final.json")
    hits = [shlex.split(line.split(" RUN ", 1)[1]) for line in (run / "orchestrator.log").read_text().splitlines()
            if " RUN " in line and "eval_batch_online.py" in line and target in line]
    if not hits:
        raise FileNotFoundError(f"no final eval RUN line in {run / 'orchestrator.log'}")
    return hits[-1]


def strip_flags(argv):
    out, i = [], 0
    while i < len(argv):
        if argv[i] in DROP_FLAGS:
            i += 1 + DROP_FLAGS[argv[i]]
            continue
        out.append(argv[i])
        i += 1
    return out


def job(row, ds, batch, tag, limit, root=None, python=None):
    out_dir = CAMPAIGN / "runs" / tag / ds
    argv = strip_flags(source_command(row, ds))
    argv[0] = python or sys.executable
    argv += ["--online_batch_size", str(batch),
             "--state_injection_spec", str(CAMPAIGN / "specs" / f"{ds}.json"),
             "--state_injection_variants", VARIANTS[row],
             "--state_injection_out", str(out_dir / f"{row}.npz")]
    if limit:
        argv += ["--state_injection_limit", str(limit)]
    if root:
        argv = [a.replace(str(ROOT), root) if a.startswith(str(ROOT)) else a for a in argv]
    return dict(row=row, dataset=ds, out_dir=str(out_dir), npz=str(out_dir / f"{row}.npz"),
                log=str(out_dir / f"{row}.log"), command=argv)


GPU_JOB_MARKERS = ("eval_batch_online.py", "eval_IMUHOI.py", "vis_IMUHOI.py", "/train/", "train_object_trans",
                   "train_human_pose", "train_velocity_contact", "run_behave_full_pipeline")


def wait_for_gpu(max_used_mib):
    """WSL: one GPU job at a time. nvidia-smi lists no PIDs here, so look for
    other GPU job command lines and also require the card to be nearly idle."""
    me = os.getpid()
    while True:
        busy = []
        for line in subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()[1:]:
            pid, _, cmd = line.strip().partition(" ")
            if int(pid) != me and "python" in cmd and any(m in cmd for m in GPU_JOB_MARKERS) and "run_b3.py" not in cmd:
                busy.append(pid)
        used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()[0])
        if not busy and used <= max_used_mib:
            return
        print(f"[gate] waiting: foreign GPU jobs {busy}, {used} MiB used", flush=True)
        time.sleep(60)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wait_gpu", type=int, default=0, help="before each job wait for no foreign GPU jobs and "
                    "at most this many MiB used (0 = no gate)")
    ap.add_argument("action", choices=("list", "run", "commands"))
    ap.add_argument("--only", nargs="*", default=None, help="ROW, DS or ROW/DS filters")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--root", default=None, help="rewrite the project root (server copy)")
    ap.add_argument("--python", default=None)
    args = ap.parse_args()
    jobs = [job(row, ds, args.batch, args.tag, args.limit, args.root, args.python) for row in ROWS for ds in DATASETS]
    if args.only:
        jobs = [j for j in jobs if any(f in (j["row"], j["dataset"], f"{j['row']}/{j['dataset']}") for f in args.only)]
    if args.action == "list":
        for j in jobs:
            print(j["row"], j["dataset"], Path(j["npz"]).exists(), " ".join(j["command"][1:8]), "...")
        return 0
    if args.action == "commands":
        for j in jobs:
            print(json.dumps(j))
        return 0
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    for j in jobs:
        # A job is skipped when done or claimed (claims mark jobs handed to another lane / the server).
        claim = Path(j["npz"]).with_suffix(".claim")
        if Path(j["npz"]).exists() or claim.exists():
            continue
        if args.wait_gpu:
            wait_for_gpu(args.wait_gpu)
        if Path(j["npz"]).exists() or claim.exists():
            continue
        Path(j["out_dir"]).mkdir(parents=True, exist_ok=True)
        claim.write_text(f"{os.uname().nodename} pid {os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
        start = time.time()
        with open(j["log"], "a") as log:
            print("COMMAND " + json.dumps(j["command"]), file=log, flush=True)
            rc = subprocess.run(j["command"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{'OK  ' if rc == 0 else 'FAIL'} {j['row']}/{j['dataset']} {time.time() - start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
