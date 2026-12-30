#!/usr/bin/env python3
"""Self-contained Colab Web Notebook launcher for Plan 1 (2026-12-17).

Designed for Google Colab Web UI (G4 / H100 / A100 / L4) with Google Drive mounted at:
    /content/drive/MyDrive/IMUHOI_plan1_20261217

Features:
  - Extracts data_<queue>.tar.zst onto fast local NVMe (/content/IMUHOI)
  - Restores any previously synced results/colab/ from Drive (seamless resume on reconnect)
  - Runs multi-slot DAG runner (G4 96GB -> 4 slots, H100/A100 -> 3 slots, L4 -> 2 slots)
  - Background daemon syncs final*.pt, eval*.json, records.json, frames.npz, probs/, state/
    and live ALL_EXPERIMENTS_SUMMARY.md back to Google Drive every 3 minutes
  - Supports running 1 queue per tab (multi-tab parallel) OR multiple queues sequentially on 1 G4!
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

WS = Path("/content/IMUHOI")
LOCAL_BASE = WS / "outputs/IMUHOI++/plan1_20261217"
LOCAL_COLAB = LOCAL_BASE / "colab"


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run_cmd(cmd: str, check: bool = True) -> int:
    print(f"[{now()}] $ {cmd}", flush=True)
    res = subprocess.run(["bash", "-lc", cmd])
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {cmd}")
    return res.returncode


def sync_to_drive(drive_dir: Path, stop_evt: threading.Event, interval_s: int = 180) -> None:
    results_colab = drive_dir / "results/colab"
    results_colab.mkdir(parents=True, exist_ok=True)
    summary_dst = drive_dir / "results/ALL_EXPERIMENTS_SUMMARY.md"

    def _do_sync():
        # Refresh live MD summary first
        subprocess.run(
            [sys.executable, str(WS / "scripts/plan1_20261217/build_master_summary.py")],
            cwd=str(WS),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        src_md = LOCAL_BASE / "ALL_EXPERIMENTS_SUMMARY.md"
        if src_md.is_file():
            try:
                tmp = summary_dst.with_suffix(".md.tmp")
                tmp.write_bytes(src_md.read_bytes())
                os.replace(tmp, summary_dst)
            except Exception as exc:
                print(f"[{now()}] [sync] summary copy warn: {exc}", flush=True)

        # Sync colab runs & state (exclude bulky intermediate last*.pt/best*.pt; keep final*.pt & all evals!)
        cmd = [
            "rsync", "-a", "--partial",
            "--exclude=last*.pt",
            "--exclude=best*.pt",
            "--exclude=events.out.tfevents*",
            str(LOCAL_COLAB) + "/",
            str(results_colab) + "/",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            done_n = len(list((LOCAL_COLAB / "state").glob("*.done"))) if (LOCAL_COLAB / "state").is_dir() else 0
            fail_n = len(list((LOCAL_COLAB / "state").glob("*.failed"))) if (LOCAL_COLAB / "state").is_dir() else 0
            print(f"[{now()}] [sync->Drive] OK (total done={done_n}, failed={fail_n})", flush=True)
        else:
            print(f"[{now()}] [sync->Drive] WARN rc={res.returncode}: {res.stderr.strip()[-200:]}", flush=True)

    while not stop_evt.is_set():
        stop_evt.wait(interval_s)
        _do_sync()
    # Final guaranteed flush on exit
    _do_sync()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive_dir", type=Path, required=True)
    ap.add_argument("--queues", nargs="+", required=True, choices=("p1a", "p1b", "p1c"))
    ap.add_argument("--slots", type=int, default=0, help="0 = auto (G4:4, H100/A100:3, L4:2)")
    ap.add_argument("--sync_interval", type=int, default=180)
    args = ap.parse_args()

    drive_dir = args.drive_dir.resolve()
    results_colab = drive_dir / "results/colab"
    results_colab.mkdir(parents=True, exist_ok=True)
    LOCAL_COLAB.mkdir(parents=True, exist_ok=True)

    # Restore any previously synced results/state from Drive (safe resume across disconnects!)
    if any(results_colab.iterdir()):
        print(f"[{now()}] Restoring existing progress from {results_colab} ...", flush=True)
        subprocess.run(
            ["rsync", "-a", "--ignore-existing", str(results_colab) + "/", str(LOCAL_COLAB) + "/"],
            check=False,
        )

    # Start periodic Drive sync thread
    stop_evt = threading.Event()
    t_sync = threading.Thread(
        target=sync_to_drive,
        args=(drive_dir, stop_evt, args.sync_interval),
        daemon=True,
    )
    t_sync.start()

    try:
        for q in args.queues:
            bundle = drive_dir / f"data_{q}.tar.zst"
            wait_logged = False
            while not bundle.is_file() or bundle.stat().st_size < 10_000_000:
                if not wait_logged:
                    print(f"[{now()}] Waiting for {bundle} to finish uploading to Google Drive ...", flush=True)
                    wait_logged = True
                time.sleep(20)
            # Confirm upload finished (size stable for 5s)
            sz1 = bundle.stat().st_size
            time.sleep(5)
            while bundle.stat().st_size != sz1:
                sz1 = bundle.stat().st_size
                time.sleep(5)

            marker = WS / f".extracted_{q}"
            if not marker.is_file():
                print(f"[{now()}] Extracting {bundle} ({sz1/1e9:.2f} GB) onto fast local NVMe ({WS}) ...", flush=True)
                run_cmd(f"cd {WS} && zstd -d -c '{bundle}' | tar -xf -")
                if q in ("p1a", "p1b"):
                    split_arg = "omomo_iso" if q == "p1a" else "behave_xsub"
                    run_cmd(
                        f"cd {WS} && python3 scripts/plan1_20261217/prepare_splits.py "
                        f"--root {WS} "
                        f"--out_dir {WS}/outputs/IMUHOI++/tpami_rebuttal_20261214/splits "
                        f"--from_manifest {WS}/outputs/IMUHOI++/tpami_rebuttal_20261214/splits/splits_manifest.json "
                        f"--only {split_arg}"
                    )
                marker.write_text(now() + "\n", encoding="utf-8")

            print(f"\n[{now()}] ===== LAUNCHING QUEUE {q} (slots={'auto' if args.slots == 0 else args.slots}) =====", flush=True)
            cmd = [
                sys.executable,
                str(WS / "scripts/plan1_20261217/colab_multi_runner.py"),
                "--workspace", str(WS),
                "--queue_dir", str(LOCAL_COLAB),
                "--vm", q,
                "--slots", str(args.slots),
            ]
            env = dict(
                os.environ,
                PYTHONPATH=f"/content/pydeps:{WS}",
                TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
                PYTHONUNBUFFERED="1",
            )
            res = subprocess.run(cmd, cwd=str(WS), env=env)
            print(f"[{now()}] ===== QUEUE {q} EXITED (rc={res.returncode}) =====", flush=True)
    finally:
        stop_evt.set()
        t_sync.join(timeout=600)
        print(f"[{now()}] Final Drive sync complete. Check {drive_dir}/results/ALL_EXPERIMENTS_SUMMARY.md", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
