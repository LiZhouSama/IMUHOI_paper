#!/usr/bin/env python3
"""Lightweight real-time watcher that refreshes ALL_EXPERIMENTS_SUMMARY.md whenever any new
eval/probs/b2gate/done file lands on disk. CPU-only, zero GPU/network overhead."""
from __future__ import annotations

import time
from pathlib import Path

import build_master_summary as BMS

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
BASE = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214"
COLAB_RUNS = BASE / "colab/runs"
COLAB_STATE = BASE / "colab/state"
LOCAL_EVALS = BASE / "local_evals"
STOP_FILE = BASE / "STOP_SUMMARY_WATCHER"

POLL_INTERVAL_S = 30


def snapshot() -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    patterns = [
        (COLAB_STATE, "*.done"),
        (COLAB_RUNS, "*/*/eval.json"),
        (COLAB_RUNS, "*/*/eval.done"),
        (COLAB_RUNS, "*/eval/probs/*.pt"),
        (LOCAL_EVALS, "*/*/eval.json"),
        (LOCAL_EVALS, "*/*/*/eval.json"),
    ]
    for root_dir, pat in patterns:
        if not root_dir.is_dir():
            continue
        for p in root_dir.glob(pat):
            try:
                st = p.stat()
                snap[str(p)] = (int(st.st_mtime_ns), int(st.st_size))
            except OSError:
                pass
    return snap


def all_experiments_complete() -> bool:
    required = [
        COLAB_RUNS / "imuhoi4h_frozen_imhd/eval_best/eval.json",
        COLAB_RUNS / "imuhoi4h_frozen_imhd/eval_final/eval.json",
        COLAB_RUNS / "imuhoi4h_frozen_pahoi/eval_best/eval.json",
        COLAB_RUNS / "imuhoi4h_frozen_pahoi/eval_final/eval.json",
    ]
    for ds in ("omomo", "imhd", "behave", "hodome", "pahoi"):
        for v in ("direct", "npnc"):
            required.append(COLAB_RUNS / f"vc_{v}_{ds}/b2gate_eval/eval.json")
            required.append(COLAB_RUNS / f"vc_{v}_{ds}/eval/eval.json")
    required.append(COLAB_RUNS / "vc_nopose_behave/b2gate_eval/eval.json")
    return all(p.is_file() for p in required)


def main() -> int:
    last_snap = snapshot()
    BMS.build()
    print(f"[{BMS.now_str()}] Watcher started (tracking {len(last_snap)} artifacts).", flush=True)
    while not STOP_FILE.is_file():
        time.sleep(POLL_INTERVAL_S)
        cur = snapshot()
        if cur != last_snap:
            changed = len(set(cur.items()) ^ set(last_snap.items()))
            BMS.build()
            print(f"[{BMS.now_str()}] Detected {changed} artifact change(s) -> refreshed ALL_EXPERIMENTS_SUMMARY.md", flush=True)
            last_snap = cur
        if all_experiments_complete():
            BMS.build()
            print(f"[{BMS.now_str()}] All experiments complete; final refresh done, watcher exiting.", flush=True)
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
