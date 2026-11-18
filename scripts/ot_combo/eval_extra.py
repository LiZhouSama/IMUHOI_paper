#!/usr/bin/env python
"""Extra local evals for the OT combination search (run alone on the GPU, between trainings).

    python scripts/ot_combo/eval_extra.py final <ds> ...
        published IMUHOI++ full (drift_b1 'ours' job) evaluated with its final_* checkpoints
        -> ot_combo_20261110/local_ref/<ds>/eval_<ds>_final{.json,_records.json,.log}
    python scripts/ot_combo/eval_extra.py dump <ds>:<name>[:best|final] ...
        per-frame OT internals (IMUHOI_FRAME_EXTRA=1); <name> is 'full' (published IMUHOI++) or a
        local combo run '<variant>_s<seed>'
        -> ot_combo_20261110/local_diag/<ds>/<name>_<tag>/{eval.json,eval_records.json,frames.npz}

Every job re-runs the exact eval command of its reference (checkpoints, protocol, IMU-noise seed),
only the output paths change; jobs whose reference eval exists are checked against it. Finished
jobs are skipped. Add --dry_run to print the commands.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs/IMUHOI++/RNN_cano"
COMBO = RUNS / "ot_combo_20261110"
PUBLISHED = RUNS / "drift_b1_20261110"
OUTPUT_FLAGS = ("--output_json", "--sequence_records_json", "--frame_errors_npz")
TOL_CM = 2e-3


def strip_outputs(argv: list[str]) -> list[str]:
    out, skip = [], False
    for arg in argv:
        if skip:
            skip = False
        elif arg in OUTPUT_FLAGS:
            skip = True
        else:
            out.append(arg)
    return out


def published_job(ds: str, tag: str) -> tuple[list[str], Path | None]:
    """Published full: the verified drift_b1 'ours' command; final swaps in the final_* checkpoints."""
    job = json.loads((PUBLISHED / ds / "ours" / "job.json").read_text())
    command = job["command"]
    argv = list(command) if isinstance(command, list) else shlex.split(command)
    if tag == "final":
        swapped = [a.replace("/best_velocity_contact.pt", "/final_velocity_contact.pt")
                    .replace("/best_object_trans.pt", "/final_object_trans.pt") for a in argv]
        if sum(a != b for a, b in zip(argv, swapped)) != 2:
            raise SystemExit(f"{ds}: expected exactly two best_* checkpoints in the published command")
        for a in swapped:
            if a.endswith(".pt") and not Path(a).is_file():
                raise SystemExit(f"missing checkpoint {a}")
        return strip_outputs(swapped), None
    return strip_outputs(argv), PUBLISHED / ds / "ours" / "eval.json"


def combo_job(ds: str, name: str, tag: str) -> tuple[list[str], Path]:
    """Local combo run: its orchestrator's own eval command for the requested checkpoint."""
    run = COMBO / "local" / ds / name
    variant = name.rsplit("_s", 1)[0]
    target = str(run / variant / f"eval_{ds}_{tag}.json")
    for line in (run / "orchestrator.log").read_text().splitlines():
        match = re.match(r"\[[^\]]*\] RUN (.*)$", line)
        if match and "eval_batch_online.py" in match.group(1):
            argv = shlex.split(match.group(1))
            if argv[argv.index("--output_json") + 1] == target:
                return strip_outputs(argv), Path(target)
    raise SystemExit(f"no {tag} eval command in {run / 'orchestrator.log'}")


def headline(path: Path, ds: str) -> tuple[float, float]:
    res = json.loads(path.read_text())["results"][ds]
    return res["obj_trans_err_fusion_refine"], res["hoi_err_fusion"]


def execute(ds: str, argv: list[str], out_dir: Path, stem: str, ref: Path | None,
            frames: bool, dry_run: bool) -> None:
    out_json = out_dir / f"{stem}.json"
    cmd = argv + ["--output_json", str(out_json), "--sequence_records_json", str(out_dir / f"{stem}_records.json")]
    if frames:
        cmd += ["--frame_errors_npz", str(out_dir / "frames.npz")]
    if dry_run:
        print(("IMUHOI_FRAME_EXTRA=1 " if frames else "") + shlex.join(cmd))
        return
    if out_json.is_file():
        print(f"skip {out_json} (exists)", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, IMUHOI_FRAME_EXTRA="1") if frames else dict(os.environ)
    with open(out_dir / f"{stem}.log", "w") as log:
        subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    obj, hoi = headline(out_json, ds)
    note = ""
    if ref is not None and ref.is_file():
        r_obj, r_hoi = headline(ref, ds)
        ok = abs(obj - r_obj) <= TOL_CM and abs(hoi - r_hoi) <= TOL_CM
        note = f" (ref {r_obj:.3f}/{r_hoi:.3f}, {'reproduced' if ok else 'MISMATCH'})"
    print(f"{out_dir.relative_to(COMBO)}: obj {obj:.3f} hoi {hoi:.3f}{note}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("final", "dump"))
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    for job in args.jobs:
        if args.mode == "final":
            ds = job
            argv, ref = published_job(ds, "final")
            execute(ds, argv, COMBO / "local_ref" / ds, f"eval_{ds}_final", ref, False, args.dry_run)
            continue
        parts = job.split(":")
        ds, name, tag = parts[0], parts[1], (parts[2] if len(parts) > 2 else "best")
        argv, ref = published_job(ds, tag) if name == "full" else combo_job(ds, name, tag)
        execute(ds, argv, COMBO / "local_diag" / ds / f"{name}_{tag}", "eval", ref, True, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
