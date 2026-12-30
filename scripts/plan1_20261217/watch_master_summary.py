#!/usr/bin/env python3
"""Lightweight real-time watcher that refreshes Plan 1 ALL_EXPERIMENTS_SUMMARY.md
whenever any state/*.done, allocated_vms.jsonl, DEPLOYED_*, ALL_DONE_*, or eval.json changes.
CPU-only, zero GPU/network overhead."""
from __future__ import annotations

import time
from pathlib import Path

import build_master_summary as BMS

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
BASE = ROOT / "outputs/IMUHOI++/plan1_20261217"
COLAB_DIR = BASE / "colab"
COLAB_RUNS = COLAB_DIR / "runs"
COLAB_STATE = COLAB_DIR / "state"
STOP_FILE = BASE / "STOP_SUMMARY_WATCHER"

POLL_INTERVAL_S = 30


def snapshot() -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    patterns = [
        (COLAB_DIR, "allocated_vms.jsonl"),
        (COLAB_DIR, "DEPLOYED_*"),
        (COLAB_DIR, "ALL_DONE_*"),
        (COLAB_DIR, "STOPPED_*"),
        (COLAB_STATE, "*.done"),
        (COLAB_STATE, "*.failed"),
        (COLAB_RUNS, "*/*/eval.json"),
        (COLAB_RUNS, "*/*/eval.done"),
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


def all_queues_done() -> bool:
    return all((COLAB_DIR / f"ALL_DONE_{q}").is_file() for q in ("p1c", "p1b", "p1a"))


def main() -> int:
    last_snap = snapshot()
    BMS.build()
    print(f"[{BMS.now_str()}] Plan-1 Summary Watcher started (tracking {len(last_snap)} artifacts).", flush=True)
    while not STOP_FILE.is_file():
        time.sleep(POLL_INTERVAL_S)
        cur = snapshot()
        if cur != last_snap:
            changed = len(set(cur.items()) ^ set(last_snap.items()))
            BMS.build()
            print(f"[{BMS.now_str()}] Detected {changed} artifact change(s) -> refreshed ALL_EXPERIMENTS_SUMMARY.md", flush=True)
            last_snap = cur
        if all_queues_done():
            BMS.build()
            print(f"[{BMS.now_str()}] All 3 Plan-1 queues complete; final refresh done, watcher exiting.", flush=True)
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
