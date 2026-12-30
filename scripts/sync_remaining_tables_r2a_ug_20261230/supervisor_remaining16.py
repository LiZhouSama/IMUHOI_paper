#!/usr/bin/env python3
"""
8 GB VRAM-budgeted parallel supervisor for all 16 remaining Refine-affected paper-table jobs:
  - Table 6 (10 jobs): wo_state & wo_fusion x 5 datasets
  - Table 7 (2 jobs) : omomo_iso (4 strata) & behave_xsub
  - Table 8 (1 job)  : unified_joint_5ds (5 test sets)
  - Table 2 (3 jobs) : cvpr_bridge W=120 offline x {omomo, behave, imhd}

(Table 1, Table 3, Table 4, and the new 3-module big ablation Table 5 are already complete!)
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np

PYTHON_BIN = "/home/l/anaconda3/envs/SAGE/bin/python"
WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
WORKER = WS / "scripts/sync_remaining_tables_r2a_ug_20261230/run_remaining_worker.py"
TAB3_R2A_RES = WS / "outputs/IMUHOI++/tab3_r2a_full135_ug_20261229/results"
OUT_ROOT = WS / "outputs/IMUHOI++/sync_remaining_tables_r2a_ug_20261230"
CKPT_DIR = OUT_ROOT / "ckpts"
LOG_DIR = OUT_ROOT / "logs"
RES_DIR = OUT_ROOT / "results"
HB_DIR = OUT_ROOT / "heartbeats"
STATUS_JSON = OUT_ROOT / "monitor_status.json"

ALL_16_TAGS = [
    "t8_unified_joint_5ds",
    "t7_omomo_iso",
    "t6_wo_state_omomo",
    "t6_wo_fusion_omomo",
    "t6_wo_state_behave",
    "t6_wo_fusion_behave",
    "t7_behave_xsub",
    "t6_wo_state_hodome",
    "t6_wo_fusion_hodome",
    "t2_cvpr_omomo",
    "t6_wo_state_imhd",
    "t6_wo_fusion_imhd",
    "t6_wo_state_pahoi",
    "t6_wo_fusion_pahoi",
    "t2_cvpr_behave",
    "t2_cvpr_imhd",
]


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


def aggregate():
    loaded = {}
    for t in ALL_16_TAGS:
        rp = RES_DIR / f"{t}.json"
        if rp.is_file():
            loaded[t] = json.loads(rp.read_text(encoding="utf-8"))

    # Also load main_5 from tab3_r2a_full135_ug_20261229 for complete Table 6 & Table 8 comparison
    main5 = {}
    for ds in ("omomo", "imhd", "behave", "hodome", "pahoi"):
        mp = TAB3_R2A_RES / f"main_{ds}.json"
        if mp.is_file():
            main5[ds] = json.loads(mp.read_text(encoding="utf-8"))

    summary = {"updated_at": now_str(), "done": len(loaded), "total": len(ALL_16_TAGS), "results": loaded}
    (OUT_ROOT / "summary_remaining16.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# Remaining Paper Tables Sync Summary (`r2a_full135_ug`)",
        f"- Updated: `{summary['updated_at']}` ({len(loaded)}/{len(ALL_16_TAGS)} completed)",
        f"",
    ]

    # Table 2
    lines += [
        f"## Table 2 (`tab:prelim_protocol`, CVPR Bridge W=120 Offline)",
        f"| Dataset | Variant | Obj | HOI (egoimu) | HOI (palm) | Pos | Root |",
        f"|---|---|---:|---:|---:|---:|---:|",
    ]
    t2_done = [ds for ds in ("omomo", "imhd", "behave") if f"t2_cvpr_{ds}" in loaded]
    for ds in t2_done:
        r = loaded[f"t2_cvpr_{ds}"]
        for vn in ("orig_b2_native", "r2a_full135_ug"):
            m = r["metrics"][vn]
            lines.append(f"| {ds} | `{vn}` | {m['obj']:.2f} | {m['hoi_egoimu']:.2f} | {m['hoi_contact_palm']:.2f} | {m['mpjpe']:.2f} | {m['root']:.2f} |")
    if len(t2_done) == 3:
        for vn in ("orig_b2_native", "r2a_full135_ug"):
            ms = [loaded[f"t2_cvpr_{ds}"]["metrics"][vn] for ds in ("omomo", "imhd", "behave")]
            lines.append(
                f"| **Mean (3)** | `{vn}` | **{np.mean([x['obj'] for x in ms]):.2f}** | "
                f"**{np.mean([x['hoi_egoimu'] for x in ms]):.2f}** | **{np.mean([x['hoi_contact_palm'] for x in ms]):.2f}** | "
                f"**{np.mean([x['mpjpe'] for x in ms]):.2f}** | **{np.mean([x['root'] for x in ms]):.2f}** |"
            )

    # Table 6
    lines += [
        f"",
        f"## Table 6 (`tab:ablation_ot`, Learned Ablations with `r2a_full135_ug`)",
        f"| Row | DS | Variant | Obj | HOI | JitPub | JitRaw | Root |",
        f"|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in ("wo_state", "wo_fusion"):
        ds_done = [ds for ds in ("omomo", "imhd", "behave", "hodome", "pahoi") if f"t6_{row}_{ds}" in loaded]
        for ds in ds_done:
            r = loaded[f"t6_{row}_{ds}"]
            for vn in ("b2_full135", "r2a_full135_ug"):
                if vn in r["metrics"]:
                    m = r["metrics"][vn]
                    lines.append(f"| `{row}` | {ds} | `{vn}` | {m['obj']:.2f} | {m['hoi']:.2f} | {m['obj_jit_pub']:.2f} | {m['obj_jit_raw']:.2f} | {m['root']:.2f} |")
        if len(ds_done) == 5:
            for vn in ("b2_full135", "r2a_full135_ug"):
                ms = [loaded[f"t6_{row}_{ds}"]["metrics"][vn] for ds in ds_done if vn in loaded[f"t6_{row}_{ds}"]["metrics"]]
                if len(ms) == 5:
                    lines.append(
                        f"| **`{row}` Mean (5)** | ALL | `{vn}` | **{np.mean([x['obj'] for x in ms]):.2f}** | "
                        f"**{np.mean([x['hoi'] for x in ms]):.2f}** | **{np.mean([x['obj_jit_pub'] for x in ms]):.2f}** | "
                        f"**{np.mean([x['obj_jit_raw'] for x in ms]):.2f}** | **{np.mean([x['root'] for x in ms]):.2f}** |"
                    )

    # Table 7
    lines += [
        f"",
        f"## Table 7 (`tab:unseen_gen`, Unseen Subject & Object)",
        f"| Split | Variant | Obj | HOI | Pos | Root |",
        f"|---|---|---:|---:|---:|---:|",
    ]
    if "t7_omomo_iso" in loaded:
        for sk in ("unseen_sub", "unseen_obj", "unseen_both", "all"):
            st = loaded["t7_omomo_iso"]["strata"][sk]
            for vn in ("b2_full135", "r2a_full135_ug"):
                if vn in st["metrics"]:
                    m = st["metrics"][vn]
                    lines.append(f"| OMOMO `{sk}` [{st['n_test']}] | `{vn}` | {m['obj']:.2f} | {m['hoi']:.2f} | {m['mpjpe']:.2f} | {m['root']:.2f} |")
    if "t7_behave_xsub" in loaded:
        st = loaded["t7_behave_xsub"]["strata"]["unseen_sub"]
        for vn in ("b2_full135", "r2a_full135_ug"):
            if vn in st["metrics"]:
                m = st["metrics"][vn]
                lines.append(f"| BEHAVE `unseen_sub` [{st['n_test']}] | `{vn}` | {m['obj']:.2f} | {m['hoi']:.2f} | {m['mpjpe']:.2f} | {m['root']:.2f} |")

    # Table 8
    lines += [
        f"",
        f"## Table 8 (`tab:cross_dataset`, Unified 5-DS Joint vs Single `r2a_full135_ug`)",
        f"| Dataset | Train | Variant | Obj | HOI | Pos | Ang | Root |",
        f"|---|---|---|---:|---:|---:|---:|---:|",
    ]
    if "t8_unified_joint_5ds" in loaded:
        u = loaded["t8_unified_joint_5ds"]["datasets"]
        for ds in ("omomo", "imhd", "behave", "hodome", "pahoi"):
            if ds in main5:
                sm = main5[ds]["metrics"]["r2a_full135_ug"]
                lines.append(f"| {ds} | Single | `r2a_full135_ug` | {sm['obj']:.2f} | {sm['hoi']:.2f} | {sm['mpjpe']:.2f} | {sm['mpjre']:.2f} | {sm['root']:.2f} |")
            for vn in ("b2_full135", "r2a_full135_ug"):
                if vn in u[ds]["metrics"]:
                    jm = u[ds]["metrics"][vn]
                    lines.append(f"| {ds} | Joint | `{vn}` | {jm['obj']:.2f} | {jm['hoi']:.2f} | {jm['mpjpe']:.2f} | {jm['mpjre']:.2f} | {jm['root']:.2f} |")
        if len(main5) == 5:
            sms = [main5[ds]["metrics"]["r2a_full135_ug"] for ds in ("omomo", "imhd", "behave", "hodome", "pahoi")]
            lines.append(
                f"| **Mean (5)** | Single | `r2a_full135_ug` | **{np.mean([x['obj'] for x in sms]):.2f}** | "
                f"**{np.mean([x['hoi'] for x in sms]):.2f}** | **{np.mean([x['mpjpe'] for x in sms]):.2f}** | "
                f"**{np.mean([x['mpjre'] for x in sms]):.2f}** | **{np.mean([x['root'] for x in sms]):.2f}** |"
            )
        for vn in ("b2_full135", "r2a_full135_ug"):
            jms = [u[ds]["metrics"][vn] for ds in ("omomo", "imhd", "behave", "hodome", "pahoi") if vn in u[ds]["metrics"]]
            if len(jms) == 5:
                lines.append(
                    f"| **Mean (5)** | Joint | `{vn}` | **{np.mean([x['obj'] for x in jms]):.2f}** | "
                    f"**{np.mean([x['hoi'] for x in jms]):.2f}** | **{np.mean([x['mpjpe'] for x in jms]):.2f}** | "
                    f"**{np.mean([x['mpjre'] for x in jms]):.2f}** | **{np.mean([x['root'] for x in jms]):.2f}** |"
                )

    (OUT_ROOT / "summary_remaining16.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget_mb", type=int, default=8192)
    ap.add_argument("--ctx_mb", type=int, default=720)
    ap.add_argument("--worker_alloc_cap_mb", type=int, default=1550)
    ap.add_argument("--max_workers", type=int, default=3)
    ap.add_argument("--extract_bs", type=int, default=256)
    ap.add_argument("--eval_online_bs", type=int, default=24)
    ap.add_argument("--online_chunk", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for d in (CKPT_DIR, RES_DIR, LOG_DIR, HB_DIR):
        d.mkdir(parents=True, exist_ok=True)
    aggregate()

    gpu0 = query_gpu()
    tot_gpu_mb = gpu0["total_mb"]
    base_used = gpu0["used_mb"]
    cur_cap = args.worker_alloc_cap_mb
    cur_max = min(args.max_workers, max(1, args.budget_mb // (args.ctx_mb + cur_cap)))
    cur_ex_bs, cur_ev_bs = args.extract_bs, args.eval_online_bs

    pending = [t for t in ALL_16_TAGS if args.force or not (RES_DIR / f"{t}.json").is_file()]
    done = [t for t in ALL_16_TAGS if t not in pending]
    failed, retries, active = {}, {t: 0 for t in ALL_16_TAGS}, {}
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
    log(f"Remaining-16 R2A-UG Supervisor START | total=16 (done={len(done)}, pending={len(pending)}) | budget={args.budget_mb}M | max_w={cur_max} cap={cur_cap}M | gpu0={gpu0}")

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
                    log(f"[DONE] {t} ({len(done)}/16) in {el:.1f}s | peakResv={r['vram_mb']['peak_reserved']:.0f}M | maxSE2={r['max_se2_cm']:.5f}cm")
                    aggregate()
                else:
                    oom = log_has_oom(info["log_path"])
                    retries[t] += 1
                    if oom:
                        cur_max = max(1, cur_max - 1)
                        cur_cap = min(2800, max(cur_cap, (args.budget_mb // cur_max) - args.ctx_mb - 150))
                        cur_ex_bs = max(96, cur_ex_bs // 2)
                        cur_ev_bs = max(8, cur_ev_bs // 2)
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
        over = (est_our > args.budget_mb) or (delta > args.budget_mb + 400) or (0 <= gpu["free_mb"] < 900)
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
            log(f"[LAUNCH] {t} pid={proc.pid} (active={len(active)}/{cur_max}, pending={len(pending)}, cap={cur_cap}M, free={gpu['free_mb']}M)")
            if pending and len(active) < cur_max:
                time.sleep(4.0)
                gpu = query_gpu()

        STATUS_JSON.write_text(json.dumps({
            "updated_at": now_str(), "elapsed_min": round((now_t - t0) / 60.0, 2),
            "est_our_vram_mb": round(est_our, 1), "gpu_delta_mb": delta, "gpu": gpu,
            "done": len(done), "total": len(ALL_16_TAGS), "active": wstates, "failed": failed,
        }, indent=2), encoding="utf-8")

        if now_t - last_log >= 30.0:
            wd = ", ".join(f"{k}:{v['phase']}({int(v['progress']*100)}%/{v['resv']}M)" for k, v in wstates.items())
            log(f"[MONITOR] done={len(done)}/16 est={est_our:.0f}/{args.budget_mb}M delta={delta:+d}M free={gpu['free_mb']}M util={gpu['util_pct']}% [{wd}]")
            last_log = now_t
        time.sleep(5.0)

    aggregate()
    log(f"Remaining-16 R2A-UG Supervisor FINISHED in {(time.time()-t0)/60.0:.2f} min | done={len(done)}/16 failed={len(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
