#!/usr/bin/env python3
"""B3 echo mechanism probe: new full with one state-modelling component switched off at inference.

Same checkpoints and protocol as the main B3 run, contact events only, 20 cm.  The probe configs are
copies of the full model's config.yaml with one key changed (no retraining):
  nofilter    v2_fk_filter_alpha 1.0          (alpha-beta FK filter off; FK candidates published raw)
  nofeedback  object_trans_state_feedback off (predictor no longer reads the published state per frame)
  bothoff     both
Event ids and directions are those of the main specs, so rows pair with runs/main/<ds>/full.npz.

    python scripts/state_recovery_b3/run_mechanism.py run [--datasets hodome behave] [--probes nofilter nofeedback bothoff]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_b3 as R  # noqa: E402

PROBES = {
    "nofilter": {"v2_fk_filter_alpha": "1.0"},
    "nofeedback": {"object_trans_state_feedback": "false"},
    "bothoff": {"v2_fk_filter_alpha": "1.0", "object_trans_state_feedback": "false"},
}
MECH = R.CAMPAIGN / "mech"


def patched_config(src, ds, probe):
    text = Path(src).read_text()
    for key, value in PROBES[probe].items():
        text, n = re.subn(rf"^{key}:.*$", f"{key}: {value}", text, flags=re.M)
        if n != 1:
            raise ValueError(f"{key} found {n} times in {src}")
    out = MECH / "configs" / f"{ds}_{probe}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return out


def contact_spec(ds):
    spec = json.loads((R.CAMPAIGN / "specs" / f"{ds}.json").read_text())
    spec["events"] = [e for e in spec["events"] if e["stratum"] == "contact"]
    out = MECH / "specs" / f"{ds}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=1) + "\n")
    return out


def build(ds, probe, batch):
    base = R.job("full", ds, batch, "main", 0)
    argv = list(base["command"])
    out_dir = R.CAMPAIGN / "runs" / f"mech_{probe}" / ds

    def put(flag, value):
        argv[argv.index(flag) + 1] = str(value)

    put("--config", patched_config(argv[argv.index("--config") + 1], ds, probe))
    put("--state_injection_spec", contact_spec(ds))
    put("--state_injection_variants", "d20")
    put("--state_injection_out", out_dir / "full.npz")
    return dict(probe=probe, dataset=ds, out_dir=out_dir, npz=out_dir / "full.npz", log=out_dir / "full.log", command=argv)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("run", "list"))
    ap.add_argument("--datasets", nargs="+", default=["hodome", "behave"])
    ap.add_argument("--probes", nargs="+", default=list(PROBES))
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--wait_gpu", type=int, default=7000)
    args = ap.parse_args()
    jobs = [build(ds, probe, args.batch) for ds in args.datasets for probe in args.probes]
    if args.action == "list":
        for j in jobs:
            print(j["probe"], j["dataset"], j["npz"].exists(), " ".join(map(str, j["command"][2:4])))
        return 0
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    for j in jobs:
        if j["npz"].exists():
            continue
        if args.wait_gpu:
            R.wait_for_gpu(args.wait_gpu)
        j["out_dir"].mkdir(parents=True, exist_ok=True)
        start = time.time()
        with open(j["log"], "a") as log:
            print("COMMAND " + json.dumps(j["command"]), file=log, flush=True)
            rc = subprocess.run(j["command"], cwd=R.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{'OK  ' if rc == 0 else 'FAIL'} {j['probe']}/{j['dataset']} {time.time() - start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
