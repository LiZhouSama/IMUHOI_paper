#!/usr/bin/env python3
"""
VRAM-budgeted (4 GB) 2x-parallel supervisor for all 25 Table 3 pipelines with `r2a_full135_ug`.
Automatically imports the 5 already-completed probe pipelines from route2a_probe_20261229
(zero redundant compute!) and runs the remaining 20 in LPT order (OMOMO -> BEHAVE -> HODome -> IMHD -> PAHOI).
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
import torch

PYTHON_BIN = "/home/l/anaconda3/envs/SAGE/bin/python"
WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
WORKER = WS / "scripts/tab3_r2a_full135_ug_20261229/run_r2a_ug_worker.py"
PROBE_ROOT = WS / "outputs/IMUHOI++/route2a_probe_20261229"
HO_ROOT = WS / "outputs/IMUHOI++/tab3_human_only_refine_20261229"
OUT_ROOT = WS / "outputs/IMUHOI++/tab3_r2a_full135_ug_20261229"
CKPT_DIR = OUT_ROOT / "ckpts"
LOG_DIR = OUT_ROOT / "logs"
RES_DIR = OUT_ROOT / "results"
HB_DIR = OUT_ROOT / "heartbeats"
STATUS_JSON = OUT_ROOT / "monitor_status.json"

DS_LPT = ("omomo", "behave", "hodome", "imhd", "pahoi")
HOSTS = ("main", "dip18", "tip", "transpose", "globalpose")
VARIANTS = ("stage1", "ho_ungated", "ho_gated", "b2_full135", "r2a_full135_ug")


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def all_25_tags_lpt() -> list[str]:
    return [f"main_{ds}" if h == "main" else f"plugin_{ds}_{h}" for ds in DS_LPT for h in HOSTS]


def import_probe_5():
    """Import the 5 already-trained r2a_full135_ug pipelines from route2a_probe_20261229 cleanly."""
    for d in (CKPT_DIR, RES_DIR, LOG_DIR, HB_DIR):
        d.mkdir(parents=True, exist_ok=True)
    imported = 0
    for rp in sorted((PROBE_ROOT / "results").glob("*.json")):
        tag = rp.stem
        dst_res = RES_DIR / f"{tag}.json"
        dst_ck = CKPT_DIR / f"{tag}_r2a_ug.pt"
        src_ck = PROBE_ROOT / f"ckpts/{tag}_r2a.pt"
        if dst_res.is_file() and dst_ck.is_file():
            continue
        if not src_ck.is_file():
            continue
        ck = torch.load(str(src_ck), map_location="cpu", weights_only=False)
        torch.save(
            {
                "protocol": "r2a_full135_ug_moddrop025",
                "tag": tag, "ds": ck["ds"], "ext_method": ck["ext_method"],
                "target_wins": ck["target_wins"], "train_steps": ck["train_steps"],
                "batch_size": 512, "obj_modality_dropout": 0.25,
                "tau_sec": 5.0, "gamma": ck["gamma"],
                "params_per_variant": ck["params_per_variant"],
                "pos_head": ck["pos_head"],
                "vel_head": ck["vel_heads"]["r2a_full135_ug"],
            },
            str(dst_ck),
        )
        pr = json.loads(rp.read_text(encoding="utf-8"))
        ho_r = json.loads((HO_ROOT / f"results/{tag}.json").read_text(encoding="utf-8"))
        metrics = {
            "stage1": pr["metrics"]["stage1"],
            "ho_ungated": pr["metrics"]["ho_ungated"],
            "ho_gated": ho_r["metrics"]["ho_gated"],
            "b2_full135": pr["metrics"]["b2_full135"],
            "r2a_full135_ug": pr["metrics"]["r2a_full135_ug"],
        }
        payload = {
            "kind": ho_r["kind"], "tag": tag, "label": pr["label"], "ds": pr["ds"], "ext_method": pr["ext_method"],
            "protocol": ho_r["protocol"], "n_test": pr["n_test"],
            "target_wins": ck["target_wins"], "train_steps": ck["train_steps"],
            "params_per_variant": 566079, "ckpt_path": str(dst_ck),
            "timing_sec": pr["timing_sec"], "vram_mb": pr["vram_mb"],
            "max_se2_diff_cm": pr["max_se2_diff_cm"]["r2a_full135_ug"],
            "imported_from_probe": True,
            "metrics": metrics,
        }
        dst_res.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        imported += 1
    if imported:
        print(f"[{now_str()}] Imported {imported} completed pipelines from route2a_probe_20261229.", flush=True)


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


def aggregate(all_tags: list[str]):
    rows = []
    for t in all_tags:
        rp = RES_DIR / f"{t}.json"
        if rp.is_file():
            rows.append(json.loads(rp.read_text(encoding="utf-8")))
    if not rows:
        return
    def _mean(sub, vn, mk):
        vals = [r["metrics"][vn][mk] for r in sub if r["metrics"][vn].get(mk) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    macros = {}
    for label, pred in (
        ("main_5", lambda r: r["kind"] == "main"),
        ("plugin_20", lambda r: r["kind"] == "plugin"),
        ("all_25", lambda r: True),
        ("host_imuhoipp", lambda r: r["ext_method"] is None),
        ("host_dip18", lambda r: r["ext_method"] == "dip18"),
        ("host_tip", lambda r: r["ext_method"] == "tip"),
        ("host_transpose", lambda r: r["ext_method"] == "transpose"),
        ("host_globalpose", lambda r: r["ext_method"] == "globalpose"),
        ("ds_omomo", lambda r: r["ds"] == "omomo"),
        ("ds_imhd", lambda r: r["ds"] == "imhd"),
        ("ds_behave", lambda r: r["ds"] == "behave"),
        ("ds_hodome", lambda r: r["ds"] == "hodome"),
        ("ds_pahoi", lambda r: r["ds"] == "pahoi"),
    ):
        sub = [r for r in rows if pred(r)]
        if sub:
            sub_nd = [r for r in sub if r["ext_method"] != "dip18"]
            macros[label] = {
                "n": len(sub),
                "metrics": {
                    vn: {
                        **{mk: _mean(sub, vn, mk) for mk in ("obj", "hoi", "mpjpe", "mpjre", "root", "root_xz", "root_y", "obj_jit_mm")},
                        "root_nodip": _mean(sub_nd, vn, "root") if sub_nd else 0.0,
                    }
                    for vn in VARIANTS
                },
            }

    summary = {"updated_at": now_str(), "done": len(rows), "total": len(all_tags), "macros": macros, "rows": rows}
    (OUT_ROOT / "summary_all25.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# Table 3 Full 25-Pipeline Benchmark: `r2a_full135_ug` vs Human-Only & Original B2-Gate",
        f"- Updated: `{summary['updated_at']}` ({len(rows)}/{len(all_tags)} completed)",
        f"- Capacity: exact `566,079` params (`1.000x`) across `ho_ungated`, `ho_gated`, `b2_full135`, and `r2a_full135_ug`.",
        f"",
        f"## Macro Averages by Group & Host (cm)",
        f"| Group (n) | Variant | Obj | HOI | Pos | Root (noDIP) | Root XZ | Root Y | Obj Jit. |",
        f"|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in ("main_5", "plugin_20", "all_25", "host_dip18", "host_tip", "host_transpose", "host_globalpose"):
        if g not in macros:
            continue
        m = macros[g]
        for vn in VARIANTS:
            mm = m["metrics"][vn]
            lines.append(
                f"| `{g}` ({m['n']}) | `{vn}` | {mm['obj']:.2f} | {mm['hoi']:.2f} | {mm['mpjpe']:.2f} | "
                f"{mm['root']:.2f} ({mm['root_nodip']:.2f}) | {mm['root_xz']:.2f} | {mm['root_y']:.2f} | {mm['obj_jit_mm']:.2f} |"
            )

    lines += [
        f"",
        f"## Per-Pipeline Breakdown (`Obj / HOI / Pos / Root` in cm)",
        f"| Tag | DS | Host | Stage1 | HO-Ungated | B2-135 | **R2A-Full135-UG** | dObj (vs HO) | dRoot (vs HO) |",
        f"|---|---|---|---|---|---|---|---:|---:|",
    ]
    for r in sorted(rows, key=lambda x: (x["kind"], str(x["ext_method"]), x["ds"])):
        def fmt(vn):
            mm = r["metrics"][vn]
            return f"{mm['obj']:.2f}/{mm['hoi']:.2f}/{mm['mpjpe']:.2f}/{mm['root']:.2f}"
        d_obj = r["metrics"]["r2a_full135_ug"]["obj"] - r["metrics"]["ho_ungated"]["obj"]
        d_rt = r["metrics"]["r2a_full135_ug"]["root"] - r["metrics"]["ho_ungated"]["root"]
        lines.append(
            f"| `{r['tag']}` | {r['ds']} | {r['ext_method'] or 'IMU-HOI++'} | "
            f"{fmt('stage1')} | {fmt('ho_ungated')} | {fmt('b2_full135')} | **{fmt('r2a_full135_ug')}** | "
            f"{d_obj:+.2f} | {d_rt:+.2f} |"
        )
    (OUT_ROOT / "summary_all25.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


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

    import_probe_5()
    all_tags = all_25_tags_lpt()
    aggregate(all_tags)

    gpu0 = query_gpu()
    tot_gpu_mb = gpu0["total_mb"]
    base_used = gpu0["used_mb"]
    cur_cap = args.worker_alloc_cap_mb
    cur_max = min(args.max_workers, max(1, args.budget_mb // (args.ctx_mb + cur_cap)))
    cur_ex_bs, cur_ev_bs = args.extract_bs, args.eval_online_bs

    pending = [t for t in all_tags if args.force or not (RES_DIR / f"{t}.json").is_file()]
    done = [t for t in all_tags if t not in pending]
    failed, retries, active = {}, {t: 0 for t in all_tags}, {}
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
    log(f"Tab3 R2A-UG Supervisor START | total=25 (done={len(done)}, pending={len(pending)}) | budget={args.budget_mb}M | max_w={cur_max} cap={cur_cap}M | gpu0={gpu0}")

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
                        f"[DONE] {t} ({len(done)}/25) in {el:.1f}s | peakResv={r['vram_mb']['peak_reserved']:.0f}M | "
                        f"Obj: HO={m['ho_ungated']['obj']:.2f} B2={m['b2_full135']['obj']:.2f} R2A={m['r2a_full135_ug']['obj']:.2f} | "
                        f"Root: HO={m['ho_ungated']['root']:.2f} R2A={m['r2a_full135_ug']['root']:.2f}"
                    )
                    aggregate(all_tags)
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
            log(f"[LAUNCH] {t} pid={proc.pid} (active={len(active)}/{cur_max}, pending={len(pending)}, cap={cur_cap}M, free={gpu['free_mb']}M)")
            if pending and len(active) < cur_max:
                time.sleep(4.0)
                gpu = query_gpu()

        STATUS_JSON.write_text(json.dumps({
            "updated_at": now_str(), "elapsed_min": round((now_t - t0) / 60.0, 2),
            "est_our_vram_mb": round(est_our, 1), "gpu_delta_mb": delta, "gpu": gpu,
            "done": len(done), "total": 25, "active": wstates, "failed": failed,
        }, indent=2), encoding="utf-8")

        if now_t - last_log >= 30.0:
            wd = ", ".join(f"{k}:{v['phase']}({int(v['progress']*100)}%/{v['resv']}M)" for k, v in wstates.items())
            log(f"[MONITOR] done={len(done)}/25 est={est_our:.0f}/{args.budget_mb}M delta={delta:+d}M free={gpu['free_mb']}M util={gpu['util_pct']}% [{wd}]")
            last_log = now_t
        time.sleep(5.0)

    aggregate(all_tags)
    log(f"Tab3 R2A-UG Supervisor FINISHED in {(time.time()-t0)/60.0:.2f} min | done={len(done)}/25 failed={len(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
