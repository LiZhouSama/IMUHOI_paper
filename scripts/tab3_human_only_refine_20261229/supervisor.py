#!/usr/bin/env python3
"""
VRAM-budgeted parallel supervisor & watchdog for Table 3 Human-Only Refine (Plan B, 25 pipelines).

Features:
  1. Strict aggregate VRAM budget enforcement (--budget_mb, default 4096 MiB):
     - Enforces per-worker PyTorch allocator ceiling via --mem_frac.
     - Polls nvidia-smi + per-worker heartbeats every --poll_sec seconds.
     - Pre-launch admission checks BOTH estimated aggregate worker VRAM (reserved + ctx_mb)
       AND live GPU free VRAM headroom.
     - Active over-budget / low-free-VRAM guard kills the youngest worker, scales down
       max_workers, and safely re-queues its tag.
  2. Crash / OOM / Hang watchdog:
     - Detects non-zero exit codes, inspects logs for OOM / CUDA errors, automatically
       reduces concurrency & batch sizes, and retries up to --max_retries times.
     - Detects stalled heartbeats (> --hang_sec) and restarts cleanly.
  3. LPT (Longest-Processing-Time first) scheduling: OMOMO -> BEHAVE -> HODome -> IMHD^2 -> PAHOI
     to maximize parallel utilization and minimize tail latency.
  4. Automatic incremental & final aggregation into summary_all25.json and summary_all25.md.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PYTHON_BIN = "/home/l/anaconda3/envs/SAGE/bin/python"
WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
WORKER_SCRIPT = WS / "scripts/tab3_human_only_refine_20261229/run_human_only_worker.py"
OUT_ROOT = WS / "outputs/IMUHOI++/tab3_human_only_refine_20261229"
LOG_DIR = OUT_ROOT / "logs"
RES_DIR = OUT_ROOT / "results"
HB_DIR = OUT_ROOT / "heartbeats"
STATUS_JSON = OUT_ROOT / "monitor_status.json"

# LPT ordering: heaviest datasets first so parallel slots drain evenly
DS_LPT_ORDER = ("omomo", "behave", "hodome", "imhd", "pahoi")
HOST_ORDER = ("main", "dip18", "tip", "transpose", "globalpose")


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def all_25_tags_lpt() -> list[str]:
    tags = []
    for ds in DS_LPT_ORDER:
        for h in HOST_ORDER:
            tags.append(f"main_{ds}" if h == "main" else f"plugin_{ds}_{h}")
    return tags


def query_gpu() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8").strip().splitlines()[0]
        tot, used, free, util, temp = [int(x.strip()) for x in out.split(",")]
        return {"total_mb": tot, "used_mb": used, "free_mb": free, "util_pct": util, "temp_c": temp}
    except Exception as e:
        return {"total_mb": 16376, "used_mb": -1, "free_mb": -1, "util_pct": -1, "temp_c": -1, "err": str(e)}


def read_hb(tag: str) -> dict | None:
    p = HB_DIR / f"{tag}.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def log_tail_has_oom(log_path: Path) -> bool:
    if not log_path.is_file():
        return False
    try:
        txt = log_path.read_text(encoding="utf-8", errors="ignore")[-8000:].lower()
        return any(k in txt for k in (
            "out of memory", "cudaerrormemoryallocation", "cublas_status_alloc_failed",
            "cudnn_status_alloc_failed", "cuda error: out of memory",
        ))
    except Exception:
        return False


def aggregate_results(all_tags: list[str]) -> dict:
    rows = []
    for t in all_tags:
        rp = RES_DIR / f"{t}.json"
        if rp.is_file():
            try:
                rows.append(json.loads(rp.read_text(encoding="utf-8")))
            except Exception:
                pass
    summary = {"updated_at": now_str(), "completed": len(rows), "total": len(all_tags), "rows": rows}
    if not rows:
        return summary

    def _mean(sub, vn, mk):
        vals = [r["metrics"][vn][mk] for r in sub if r["metrics"][vn].get(mk) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    variants = ("stage1", "ho_ungated", "ho_gated", "b2_full135")
    macros = {}
    for label, pred in (
        ("main_5", lambda r: r["kind"] == "main"),
        ("plugin_20", lambda r: r["kind"] == "plugin"),
        ("all_25", lambda r: True),
        ("host_dip18", lambda r: r["ext_method"] == "dip18"),
        ("host_tip", lambda r: r["ext_method"] == "tip"),
        ("host_transpose", lambda r: r["ext_method"] == "transpose"),
        ("host_globalpose", lambda r: r["ext_method"] == "globalpose"),
        ("host_imuhoipp", lambda r: r["ext_method"] is None),
    ):
        sub = [r for r in rows if pred(r)]
        if sub:
            macros[label] = {
                "n": len(sub),
                "metrics": {
                    vn: {
                        mk: _mean(sub, vn, mk)
                        for mk in ("obj", "hoi", "mpjpe", "mpjre", "root", "root_xz", "root_y")
                    }
                    for vn in variants
                },
            }
    summary["macros"] = macros
    (OUT_ROOT / "summary_all25.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render concise Markdown report
    lines = [
        f"# Table 3 Equal-Capacity Human-Only Refine Control (Plan B)",
        f"",
        f"- Updated: `{summary['updated_at']}` ({len(rows)}/{len(all_tags)} completed)",
        f"- Variants: `stage1` (w/o Ref.), `ho_ungated` (Human-Only zero-masked 566k params, g=1), "
        f"`ho_gated` (Human-Only zero-masked 566k params, g=nu_t), `b2_full135` (Object-Aware Refine, Table 3)",
        f"",
        f"## Macro Averages by Host / Group (cm)",
        f"",
        f"| Group (n) | Variant | Obj | HOI | Pos | Root | Root XZ | Root Y |",
        f"|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for grp_key in ("host_imuhoipp", "host_dip18", "host_tip", "host_transpose", "host_globalpose", "plugin_20", "all_25"):
        if grp_key not in macros:
            continue
        m = macros[grp_key]
        for vn in variants:
            mm = m["metrics"][vn]
            lines.append(
                f"| `{grp_key}` ({m['n']}) | `{vn}` | {mm['obj']:.2f} | {mm['hoi']:.2f} | "
                f"{mm['mpjpe']:.2f} | {mm['root']:.2f} | {mm['root_xz']:.2f} | {mm['root_y']:.2f} |"
            )

    lines += [
        f"",
        f"## Per-Pipeline Breakdown (cm)",
        f"",
        f"| Tag | DS | Host | Stage1 (Obj/HOI/Pos/Root) | HO-Ungated (Obj/HOI/Pos/Root) | HO-Gated (Obj/HOI/Pos/Root) | B2-135 (Obj/HOI/Pos/Root) | Parity dObj/dRoot |",
        f"|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda x: (x["kind"], str(x["ext_method"]), x["ds"])):
        def fmt(vn):
            mm = r["metrics"][vn]
            return f"{mm['obj']:.2f}/{mm['hoi']:.2f}/{mm['mpjpe']:.2f}/{mm['root']:.2f}"
        pd = r.get("parity_vs_tab3_b2_full135") or {}
        pstr = f"{pd.get('obj', 0):+.2f}/{pd.get('root', 0):+.2f}" if pd else "--"
        lines.append(
            f"| `{r['tag']}` | {r['ds']} | {r['ext_method'] or 'IMU-HOI++'} | "
            f"{fmt('stage1')} | {fmt('ho_ungated')} | {fmt('ho_gated')} | {fmt('b2_full135')} | {pstr} |"
        )
    (OUT_ROOT / "summary_all25.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget_mb", type=int, default=4096, help="Total VRAM budget across all our workers (MiB).")
    ap.add_argument("--ctx_mb", type=int, default=720, help="Measured CUDA context overhead per worker (MiB).")
    ap.add_argument("--worker_alloc_cap_mb", type=int, default=640, help="Hard PyTorch allocator cap per worker (MiB).")
    ap.add_argument("--max_workers", type=int, default=3, help="Initial maximum concurrent workers.")
    ap.add_argument("--extract_bs", type=int, default=192)
    ap.add_argument("--eval_online_bs", type=int, default=12)
    ap.add_argument("--online_chunk", type=int, default=8)
    ap.add_argument("--poll_sec", type=float, default=5.0)
    ap.add_argument("--hang_sec", type=float, default=1200.0)
    ap.add_argument("--max_retries", type=int, default=3)
    ap.add_argument("--min_host_free_mb", type=int, default=1000, help="Keep at least this much free GPU VRAM on host.")
    ap.add_argument("--tags", nargs="*", default=None, help="Optional subset of tags to run.")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    HB_DIR.mkdir(parents=True, exist_ok=True)

    all_tags = args.tags if args.tags else all_25_tags_lpt()
    gpu0 = query_gpu()
    total_gpu_mb = gpu0["total_mb"]
    baseline_gpu_used_mb = gpu0["used_mb"]

    est_worker_peak_mb = args.ctx_mb + args.worker_alloc_cap_mb
    budget_max_workers = max(1, args.budget_mb // max(1, est_worker_peak_mb))
    cur_max_workers = min(args.max_workers, budget_max_workers)
    cur_worker_alloc_cap_mb = args.worker_alloc_cap_mb
    cur_extract_bs = args.extract_bs
    cur_eval_bs = args.eval_online_bs

    pending = [t for t in all_tags if args.force or not (RES_DIR / f"{t}.json").is_file()]
    done = [t for t in all_tags if t not in pending]
    failed: dict[str, str] = {}
    retries: dict[str, int] = {t: 0 for t in all_tags}
    active: dict[str, dict] = {}  # tag -> {proc, log_f, log_path, start_t, last_hb_t}

    over_budget_streak = 0
    low_free_streak = 0
    last_log_t = 0.0
    t_run_start = time.time()

    def log(msg: str):
        print(f"[{now_str()}] {msg}", flush=True)

    def kill_worker(tag: str, reason: str):
        info = active.pop(tag, None)
        if not info:
            return
        proc = info["proc"]
        log(f"[KILL] Terminating {tag} (pid={proc.pid}) due to: {reason}")
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
        try:
            info["log_f"].close()
        except Exception:
            pass

    def handle_sigterm(signum, frame):
        log(f"[SIGNAL] Received signal {signum}, terminating {len(active)} active workers...")
        for t in list(active.keys()):
            kill_worker(t, f"supervisor signal {signum}")
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, handle_sigterm)
    signal.signal(signal.SIGINT, handle_sigterm)

    log(
        f"Supervisor START | tags={len(all_tags)} (done={len(done)}, pending={len(pending)}) | "
        f"budget={args.budget_mb}MiB | est_worker={est_worker_peak_mb}MiB (ctx={args.ctx_mb}+cap={args.worker_alloc_cap_mb}) | "
        f"cur_max_workers={cur_max_workers} | gpu0={gpu0}"
    )

    while pending or active:
        # 1. Reap finished workers
        for tag in list(active.keys()):
            info = active[tag]
            rc = info["proc"].poll()
            if rc is not None:
                active.pop(tag)
                try:
                    info["log_f"].close()
                except Exception:
                    pass
                elapsed = time.time() - info["start_t"]
                if rc == 0 and (RES_DIR / f"{tag}.json").is_file():
                    done.append(tag)
                    r = json.loads((RES_DIR / f"{tag}.json").read_text(encoding="utf-8"))
                    log(
                        f"[DONE] {tag} ({len(done)}/{len(all_tags)}) in {elapsed:.1f}s | "
                        f"peakResv={r['vram_mb']['peak_reserved']:.0f}MiB | "
                        f"HO_un Root={r['metrics']['ho_ungated']['root']:.2f} vs B2 Root={r['metrics']['b2_full135']['root']:.2f}"
                    )
                    aggregate_results(all_tags)
                else:
                    is_oom = log_tail_has_oom(info["log_path"])
                    retries[tag] += 1
                    if is_oom:
                        cur_max_workers = max(1, cur_max_workers - 1)
                        cur_worker_alloc_cap_mb = min(2400, max(cur_worker_alloc_cap_mb, (args.budget_mb // cur_max_workers) - args.ctx_mb - 150))
                        est_worker_peak_mb = args.ctx_mb + cur_worker_alloc_cap_mb
                        cur_extract_bs = max(64, cur_extract_bs // 2)
                        cur_eval_bs = max(4, cur_eval_bs // 2)
                        log(
                            f"[OOM-GUARD] {tag} crashed with OOM (rc={rc}, retry={retries[tag]}/{args.max_retries}). "
                            f"Scaling down: max_workers={cur_max_workers}, cap={cur_worker_alloc_cap_mb}MiB, "
                            f"extract_bs={cur_extract_bs}, eval_bs={cur_eval_bs}"
                        )
                    else:
                        log(f"[CRASH-GUARD] {tag} exited rc={rc} after {elapsed:.1f}s (retry={retries[tag]}/{args.max_retries})")
                    if retries[tag] <= args.max_retries:
                        pending.insert(0, tag)
                    else:
                        failed[tag] = f"rc={rc} oom={is_oom} after {retries[tag]} retries"
                        log(f"[FAILED-PERMANENT] {tag}: {failed[tag]}")

        # 2. Poll GPU & worker heartbeats
        gpu = query_gpu()
        if not active and gpu["used_mb"] > 0:
            baseline_gpu_used_mb = gpu["used_mb"]

        est_our_vram_mb = 0.0
        worker_states = {}
        now_t = time.time()
        for tag, info in list(active.items()):
            hb = read_hb(tag)
            if hb is not None and hb.get("pid") == info["proc"].pid:
                info["last_hb_t"] = max(info["last_hb_t"], float(hb.get("updated_at", now_t)))
                resv = float(hb.get("reserved_mb", 0.0))
                w_est = args.ctx_mb + max(resv, 100.0)
                worker_states[tag] = {
                    "pid": info["proc"].pid,
                    "phase": hb.get("phase"),
                    "progress": hb.get("progress"),
                    "reserved_mb": resv,
                    "est_total_mb": round(w_est, 1),
                    "elapsed_s": round(now_t - info["start_t"], 1),
                }
            else:
                w_est = est_worker_peak_mb
                worker_states[tag] = {
                    "pid": info["proc"].pid,
                    "phase": "starting",
                    "progress": 0.0,
                    "reserved_mb": -1,
                    "est_total_mb": round(w_est, 1),
                    "elapsed_s": round(now_t - info["start_t"], 1),
                }
            est_our_vram_mb += w_est

            # Hang watchdog
            if now_t - info["last_hb_t"] > args.hang_sec:
                kill_worker(tag, f"heartbeat stale > {args.hang_sec}s")
                retries[tag] += 1
                if retries[tag] <= args.max_retries:
                    pending.insert(0, tag)
                else:
                    failed[tag] = f"hung > {args.hang_sec}s"

        gpu_delta_mb = (gpu["used_mb"] - baseline_gpu_used_mb) if gpu["used_mb"] > 0 else -1

        # 3. Active VRAM guard (protect 4 GB budget AND host free memory)
        over_est = est_our_vram_mb > args.budget_mb
        # Allow +350 MiB WDDM desktop fluctuation margin on raw nvidia-smi delta
        over_smi = (gpu_delta_mb > args.budget_mb + 350)
        over_budget = over_est or over_smi
        low_free = (gpu["free_mb"] >= 0) and (gpu["free_mb"] < args.min_host_free_mb)
        over_budget_streak = (over_budget_streak + 1) if over_budget else 0
        low_free_streak = (low_free_streak + 1) if low_free else 0

        if len(active) > 1 and (over_budget_streak >= 3 or low_free_streak >= 3):
            youngest = max(active.keys(), key=lambda t: active[t]["start_t"])
            reason = (
                f"est_our={est_our_vram_mb:.0f}MiB / smi_delta={gpu_delta_mb}MiB > budget={args.budget_mb}MiB"
                if over_budget_streak >= 3
                else f"gpu_free={gpu['free_mb']}MiB < min_host_free={args.min_host_free_mb}MiB"
            )
            kill_worker(youngest, f"VRAM-GUARD ({reason})")
            cur_max_workers = max(1, len(active))
            pending.insert(0, youngest)
            over_budget_streak = 0
            low_free_streak = 0
            time.sleep(3.0)
            continue

        # 4. Launch new workers if slots & VRAM budget permit
        while pending and len(active) < cur_max_workers:
            projected_our_mb = est_our_vram_mb + est_worker_peak_mb
            if projected_our_mb > args.budget_mb and len(active) > 0:
                break
            if gpu["free_mb"] >= 0 and gpu["free_mb"] < (est_worker_peak_mb + args.min_host_free_mb) and len(active) > 0:
                break

            tag = pending.pop(0)
            mem_frac = min(0.95, cur_worker_alloc_cap_mb / float(total_gpu_mb))
            log_path = LOG_DIR / f"{tag}.log"
            log_f = open(log_path, "w", encoding="utf-8")
            cmd = [
                PYTHON_BIN, str(WORKER_SCRIPT),
                "--tag", tag,
                "--mem_frac", f"{mem_frac:.4f}",
                "--extract_bs", str(cur_extract_bs),
                "--eval_online_bs", str(cur_eval_bs),
                "--online_chunk", str(args.online_chunk),
            ]
            if args.force:
                cmd.append("--force")
            # Clear stale heartbeat before launch
            hb_p = HB_DIR / f"{tag}.json"
            if hb_p.is_file():
                try:
                    hb_p.unlink()
                except Exception:
                    pass
            proc = subprocess.Popen(cmd, cwd=str(WS), stdout=log_f, stderr=subprocess.STDOUT)
            active[tag] = {
                "proc": proc,
                "log_f": log_f,
                "log_path": log_path,
                "start_t": time.time(),
                "last_hb_t": time.time(),
            }
            est_our_vram_mb += est_worker_peak_mb
            log(
                f"[LAUNCH] {tag} pid={proc.pid} (active={len(active)}/{cur_max_workers}, "
                f"pending={len(pending)}, mem_frac={mem_frac:.4f}, proj_our={est_our_vram_mb:.0f}MiB, "
                f"gpu_free={gpu['free_mb']}MiB)"
            )
            # Stagger launches by 4s so CUDA contexts initialize cleanly without simultaneous spikes
            if pending and len(active) < cur_max_workers:
                time.sleep(4.0)
                gpu = query_gpu()

        # 5. Persist live monitor status JSON & periodic log
        status_payload = {
            "updated_at": now_str(),
            "elapsed_min": round((now_t - t_run_start) / 60.0, 2),
            "budget_mb": args.budget_mb,
            "cur_max_workers": cur_max_workers,
            "est_our_vram_mb": round(est_our_vram_mb, 1),
            "gpu_delta_mb": gpu_delta_mb,
            "gpu": gpu,
            "counts": {
                "total": len(all_tags),
                "done": len(done),
                "active": len(active),
                "pending": len(pending),
                "failed": len(failed),
            },
            "active_workers": worker_states,
            "failed": failed,
        }
        tmp_st = STATUS_JSON.with_suffix(".tmp")
        tmp_st.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")
        os.replace(tmp_st, STATUS_JSON)

        if now_t - last_log_t >= 30.0:
            w_desc = ", ".join(
                f"{t}:{w['phase']}({int(w['progress']*100)}%/{w['reserved_mb']}M)"
                for t, w in worker_states.items()
            )
            log(
                f"[MONITOR] done={len(done)}/{len(all_tags)} active={len(active)}/{cur_max_workers} | "
                f"est_our={est_our_vram_mb:.0f}/{args.budget_mb}MiB smi_delta={gpu_delta_mb:+d}M | "
                f"GPU used={gpu['used_mb']}M free={gpu['free_mb']}M util={gpu['util_pct']}% temp={gpu['temp_c']}C | "
                f"[{w_desc}]"
            )
            last_log_t = now_t

        time.sleep(args.poll_sec)

    summary = aggregate_results(all_tags)
    total_min = (time.time() - t_run_start) / 60.0
    log(
        f"Supervisor FINISHED in {total_min:.2f} min | done={len(done)}/{len(all_tags)} | "
        f"failed={len(failed)} | summary={OUT_ROOT / 'summary_all25.md'}"
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
