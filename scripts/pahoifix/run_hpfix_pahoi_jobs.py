#!/usr/bin/env python3
"""Re-run every PAHOI job of the HP-fix batch in place after the PAHOI-fix swap (one GPU job at a time).

Each job is scripts/paper_hpfix/run_job.py on its spec (command unchanged; checkpoint paths link into the
retrained runs).  run_job.py checks the protocol (checkpoints resolve to byte-identical files) and the sequence
set against the campaign evaluation of the cell ("original", see repoint_hpfix_specs.py) and the spec reference;
on top of that this driver requires every reported metric to equal the campaign value (|delta| <= 1e-9) and,
for B3 npz jobs, every array to equal the campaign array.  Queue state / logs are written in the batch layout.

    python scripts/pahoifix/run_hpfix_pahoi_jobs.py [--only ID,ID] [--skip-done]
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2]
BATCH = MAIN / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118"
PY = "/home/l/anaconda3/envs/SAGE/bin/python"
ORDER = ("main__", "abl__", "probs__", "cross__", "b3__", "sens__")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def exact(spec) -> list[str]:
    out = Path(spec["out_dir"])
    ver = json.loads((out / "verification.json").read_text())
    bad = []
    if spec.get("kind") == "npz":
        import numpy as np
        a, b = np.load(spec["outputs"]["npz"]), np.load(spec["original"]["npz"])
        for k in sorted(set(a.files) | set(b.files)):
            if k in ("meta/elapsed_s", "meta/argv"):
                continue
            if k not in a.files or k not in b.files:
                bad.append(f"{k} missing")
            elif a[k].dtype.kind in "fiub":
                if a[k].shape != b[k].shape or not np.array_equal(a[k], b[k], equal_nan=True):
                    bad.append(k)
            elif not np.array_equal(a[k], b[k]):  # text metadata (paths): reported, not a result difference
                print(f"   note: {spec['id']} text field {k} differs: {str(a[k])[:120]} vs {str(b[k])[:120]}")
        return bad
    for k, v in (ver.get("delta_vs_original") or {}).items():
        if abs(v["delta"]) > 1e-9:
            bad.append(f"{k} {v['delta']:+.3g}")
    if spec["id"] == "probs/imuhoi/pahoi" or not ver.get("delta_vs_original"):
        pass
    return bad


def main():
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    skip_done = "--skip-done" in sys.argv
    specs = sorted((BATCH / "specs").glob("*pahoi*.json"))
    specs = [p for p in specs if not p.name.startswith("legacy__") and (only is None or p.stem in only)]
    specs.sort(key=lambda p: (next(i for i, o in enumerate(ORDER) if p.stem.startswith(o)), p.stem))
    failures = []
    for path in specs:
        spec = json.loads(path.read_text())
        out = Path(spec["out_dir"])
        if skip_done and (out / "job.done").is_file():
            print("skip (done)", path.stem, flush=True)
            continue
        log = BATCH / "queue/logs" / f"{path.stem}.attempt1.log"
        state = dict(job=path.stem, status="running", attempts=1, lane="pahoifix", gpu=0, started_at=now(),
                     log=str(log), command=[PY, str(MAIN / "scripts/paper_hpfix/run_job.py"), str(path)])
        (BATCH / "queue/state" / f"{path.stem}.json").write_text(json.dumps(state, indent=2) + "\n")
        with log.open("w") as f:
            rc = subprocess.run(state["command"], cwd=MAIN, stdout=f, stderr=subprocess.STDOUT,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES="0")).returncode
        bad = [] if rc else ["run_job failed"]
        if not rc:
            bad = exact(spec)
        state.update(status="complete" if not bad else "failed", returncode=rc, ended_at=now(),
                     **({"error_tail": "; ".join(bad)[-400:]} if bad else {}))
        (BATCH / "queue/state" / f"{path.stem}.json").write_text(json.dumps(state, indent=2) + "\n")
        tail = log.read_text().strip().splitlines()[-1] if log.is_file() and log.read_text().strip() else ""
        print(f"{'OK  ' if not bad else 'FAIL'} {path.stem}: {tail[:160]}" + (f" | {bad[:4]}" if bad else ""), flush=True)
        if bad:
            failures.append(path.stem)
    print(f"finished: {len(specs) - len(failures)}/{len(specs)} exact" + (f"; failed {failures}" if failures else ""),
          flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
