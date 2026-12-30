#!/usr/bin/env python3
"""
VRAM-budgeted (4 GB) 2x-parallel supervisor for the 5-pipeline Route 2A feasibility probe:
  main_omomo, main_behave, plugin_hodome_tip, main_imhd, plugin_pahoi_transpose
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
WORKER = WS / "scripts/route2a_probe_20261229/run_route2a_worker.py"
OUT_ROOT = WS / "outputs/IMUHOI++/route2a_probe_20261229"
LOG_DIR = OUT_ROOT / "logs"
RES_DIR = OUT_ROOT / "results"
HB_DIR = OUT_ROOT / "heartbeats"
STATUS_JSON = OUT_ROOT / "monitor_status.json"

PROBE_TAGS_LPT = [
    "main_omomo",
    "main_behave",
    "plugin_hodome_tip",
    "main_imhd",
    "plugin_pahoi_transpose",
]
ALL_VARIANTS = ("stage1", "ho_ungated", "b2_full135", "r2a_full135_ug", "r2a_clean17", "r2a_phys_md")


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def query_gpu() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=5,
        ).decode().strip().splitlines()[0]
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


def log_has_oom(p: Path) -> bool:
    if not p.is_file():
        return False
    txt = p.read_text(encoding="utf-8", errors="ignore")[-6000:].lower()
    return any(k in txt for k in ("out of memory", "cudaerrormemoryallocation", "alloc_failed"))


def aggregate(tags: list[str]):
    rows = []
    for t in tags:
        rp = RES_DIR / f"{t}.json"
        if rp.is_file():
            rows.append(json.loads(rp.read_text(encoding="utf-8")))
    if not rows:
        return
    summary = {"updated_at": now_str(), "done": len(rows), "total": len(tags), "rows": rows}
    macros = {}
    for vn in ALL_VARIANTS:
        macros[vn] = {
            mk: round(sum(r["metrics"][vn][mk] for r in rows) / len(rows), 4)
            for mk in ("obj", "hoi", "mpjpe", "root", "root_xz", "root_y", "obj_jit_mm")
        }
    summary["macro_mean"] = macros
    (OUT_ROOT / "summary_probe.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# Route 2A 5-Pipeline Feasibility Probe",
        f"- Updated: `{summary['updated_at']}` ({len(rows)}/{len(tags)} completed)",
        f"",
        f"## 5-Pipeline Macro Average (cm)",
        f"| Variant | Obj | HOI | Pos | Root | Root XZ | Root Y | Obj Jit. |",
        f"|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vn in ALL_VARIANTS:
        m = macros[vn]
        lines.append(
            f"| `{vn}` | {m['obj']:.2f} | {m['hoi']:.2f} | {m['mpjpe']:.2f} | "
            f"{m['root']:.2f} | {m['root_xz']:.2f} | {m['root_y']:.2f} | {m['obj_jit_mm']:.2f} |"
        )
    lines += [
        f"",
        f"## Per-Pipeline Comparison (`Obj / Pos / Root` in cm)",
        f"| Tag | Stage1 | HO-Ungated | B2-135 | R2A-Full135-UG | R2A-Clean17 | R2A-PhysMD |",
        f"|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        def f(vn):
            m = r["metrics"][vn]
            return f"{m['obj']:.2f}/{m['mpjpe']:.2f}/{m['root']:.2f}"
        lines.append(
            f"| `{r['tag']}` | {f('stage1')} | {f('ho_ungated')} | {f('b2_full135')} | "
            f"{f('r2a_full135_ug')} | {f('r2a_clean17')} | {f('r2a_phys_md')} |"
        )
    (OUT_ROOT / "summary_probe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget_mb", type=int, default=4096)
    ap.add_argument("--ctx_mb", type=int, default=720)
    ap.add_argument("--worker_alloc_cap_mb", type=int, default=1150)
    ap.add_argument("--max_workers", type=int, default=2)
    ap.add_argument("--extract_bs", type=int, default=192)
    ap.add_argument("--eval_online_bs", type=int, default=12)
    ap.add_argument("--online_chunk", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for d in (OUT_ROOT, LOG_DIR, RES_DIR, HB_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Self-test first
    subprocess.run([PYTHON_BIN, str(WORKER), "--self_test"], cwd=str(WS), check=True)

    tags = PROBE_TAGS_LPT
    gpu0 = query_gpu()
    tot_gpu_mb = gpu0["total_mb"]
    base_used = gpu0["used_mb"]
    cur_cap = args.worker_alloc_cap_mb
    cur_max = min(args.max_workers, max(1, args.budget_mb // (args.ctx_mb + cur_cap)))
    cur_ex_bs, cur_ev_bs = args.extract_bs, args.eval_online_bs

    pending = [t for t in tags if args.force or not (RES_DIR / f"{t}.json").is_file()]
    done = [t for t in tags if t not in pending]
    failed, retries, active = {}, {t: 0 for t in tags}, {}
    t0 = time.time()
    last_log = 0.0
    over_streak = 0

    def log(msg: str):
        print(f"[{now_str()}] {msg}", flush=True)

    def kill_w(tag: str, reason: str):
        info = active.pop(tag, None)
        if not info:
            return
        log(f"[KILL] {tag} pid={info['proc'].pid}: {reason}")
        try:
            info["proc"].terminate(); info["proc"].wait(timeout=10)
        except Exception:
            try: info["proc"].kill()
            except Exception: pass
        try: info["log_f"].close()
        except Exception: pass

    def _sig(s, _):
        for t in list(active): kill_w(t, f"signal {s}")
        sys.exit(128 + s)

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    log(f"Route2A Probe Supervisor START | tags={tags} | budget={args.budget_mb}M | max_w={cur_max} cap={cur_cap}M | gpu0={gpu0}")

    while pending or active:
        for t in list(active):
            info = active[t]
            rc = info["proc"].poll()
            if rc is not None:
                active.pop(t)
                try: info["log_f"].close()
                except Exception: pass
                el = time.time() - info["start_t"]
                if rc == 0 and (RES_DIR / f"{t}.json").is_file():
                    done.append(t)
                    r = json.loads((RES_DIR / f"{t}.json").read_text(encoding="utf-8"))
                    m = r["metrics"]
                    log(
                        f"[DONE] {t} ({len(done)}/{len(tags)}) in {el:.1f}s | peakResv={r['vram_mb']['peak_reserved']:.0f}M | "
                        f"Root: HO={m['ho_ungated']['root']:.2f} B2={m['b2_full135']['root']:.2f} "
                        f"UG={m['r2a_full135_ug']['root']:.2f} C17={m['r2a_clean17']['root']:.2f} Phys={m['r2a_phys_md']['root']:.2f}"
                    )
                    aggregate(tags)
                else:
                    oom = log_has_oom(info["log_path"])
                    retries[t] += 1
                    if oom:
                        cur_max = max(1, cur_max - 1)
                        cur_cap = min(2400, max(cur_cap, (args.budget_mb // cur_max) - args.ctx_mb - 150))
                        cur_ex_bs = max(64, cur_ex_bs // 2)
                        cur_ev_bs = max(4, cur_ev_bs // 2)
                        log(f"[OOM-GUARD] {t} OOM -> max_w={cur_max}, cap={cur_cap}M, ex_bs={cur_ex_bs}, ev_bs={cur_ev_bs}")
                    else:
                        log(f"[CRASH-GUARD] {t} rc={rc} retry={retries[t]}/3")
                    if retries[t] <= 3:
                        pending.insert(0, t)
                    else:
                        failed[t] = f"rc={rc} oom={oom}"

        gpu = query_gpu()
        est_our = 0.0
        wstates = {}
        now_t = time.time()
        for t, info in list(active.items()):
            hb = read_hb(t)
            if hb and hb.get("pid") == info["proc"].pid:
                info["last_hb_t"] = max(info["last_hb_t"], float(hb.get("updated_at", now_t)))
                resv = float(hb.get("reserved_mb", 0.0))
                est = args.ctx_mb + max(resv, 100.0)
                wstates[t] = {"phase": hb.get("phase"), "progress": hb.get("progress"), "resv": resv}
            else:
                est = args.ctx_mb + cur_cap
                wstates[t] = {"phase": "starting", "progress": 0.0, "resv": -1}
            est_our += est
            if now_t - info["last_hb_t"] > 1200:
                kill_w(t, "hang > 1200s")
                retries[t] += 1
                if retries[t] <= 3: pending.insert(0, t)
                else: failed[t] = "hang"

        delta = (gpu["used_mb"] - base_used) if gpu["used_mb"] > 0 else -1
        over = (est_our > args.budget_mb) or (delta > args.budget_mb + 350) or (0 <= gpu["free_mb"] < 1000)
        over_streak = (over_streak + 1) if over else 0
        if len(active) > 1 and over_streak >= 3:
            youngest = max(active, key=lambda x: active[x]["start_t"])
            kill_w(youngest, f"VRAM-GUARD est={est_our:.0f}M delta={delta}M free={gpu['free_mb']}M")
            cur_max = max(1, len(active))
            pending.insert(0, youngest)
            over_streak = 0
            time.sleep(3.0)
            continue

        while pending and len(active) < cur_max:
            est_one = args.ctx_mb + cur_cap
            if est_our + est_one > args.budget_mb and len(active) > 0:
                break
            t = pending.pop(0)
            mem_frac = min(0.95, cur_cap / float(tot_gpu_mb))
            lp = LOG_DIR / f"{t}.log"
            lf = open(lp, "w", encoding="utf-8")
            cmd = [
                PYTHON_BIN, str(WORKER), "--tag", t,
                "--mem_frac", f"{mem_frac:.4f}",
                "--extract_bs", str(cur_ex_bs),
                "--eval_online_bs", str(cur_ev_bs),
                "--online_chunk", str(args.online_chunk),
            ]
            if args.force:
                cmd.append("--force")
            proc = subprocess.Popen(cmd, cwd=str(WS), stdout=lf, stderr=subprocess.STDOUT)
            active[t] = {"proc": proc, "log_f": lf, "log_path": lp, "start_t": time.time(), "last_hb_t": time.time()}
            est_our += est_one
            log(f"[LAUNCH] {t} pid={proc.pid} (active={len(active)}/{cur_max}, cap={cur_cap}M, free={gpu['free_mb']}M)")
            if pending and len(active) < cur_max:
                time.sleep(4.0)
                gpu = query_gpu()

        STATUS_JSON.write_text(json.dumps({
            "updated_at": now_str(), "elapsed_min": round((now_t - t0) / 60.0, 2),
            "est_our_vram_mb": round(est_our, 1), "gpu_delta_mb": delta, "gpu": gpu,
            "done": len(done), "total": len(tags), "active": wstates, "failed": failed,
        }, indent=2), encoding="utf-8")

        if now_t - last_log >= 30.0:
            wd = ", ".join(f"{k}:{v['phase']}({int(v['progress']*100)}%/{v['resv']}M)" for k, v in wstates.items())
            log(f"[MONITOR] done={len(done)}/{len(tags)} est={est_our:.0f}/{args.budget_mb}M delta={delta:+d}M free={gpu['free_mb']}M util={gpu['util_pct']}% [{wd}]")
            last_log = now_t
        time.sleep(5.0)

    aggregate(tags)
    log(f"Route2A Probe FINISHED in {(time.time()-t0)/60.0:.2f} min | done={len(done)}/{len(tags)} failed={len(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
