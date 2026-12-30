#!/usr/bin/env python3
"""Sequential local RTX 4080 SUPER pure-evaluation runner for TPAMI 2026-12-14 rebuttal.

Runs (zero training, single sequential GPU lane to avoid WSL concurrent corruption):
  1. Frozen-HP Stage-III IMU-HOI (5 datasets, both Stage-III best.pt & final.pt) -> Table 1 & Table 4
  2. Frozen-HP Stage-III Our VC + IMU-HOI OT (3 long datasets, best.pt & final.pt) -> Table 4
  3. Table 5 wo_fusion & wo_state re-evals on ALL 5 datasets with --frame_errors_npz -> Table 5 + Regime-Stratified Table
  4. SE(2) Full baseline eval on ALL 5 datasets with --frame_errors_npz + contact probs -> SE(2) anchor for VC ablations & Table 5

Usage:
  /home/l/anaconda3/envs/SAGE/bin/python scripts/tpami_20261214/run_local_evals.py --dry_run
  /home/l/anaconda3/envs/SAGE/bin/python scripts/tpami_20261214/run_local_evals.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
PY = "/home/l/anaconda3/envs/SAGE/bin/python"
OUT_ROOT = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/local_evals"
HPFIX_SPECS = ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs"
SE2_MAIN = ROOT / "outputs/IMUHOI++/RNN_cano/se2_refine_noitom_20261211/main"


def now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def one(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"No match for glob: {pattern}")
    return hits[-1]


def parse_spec(name: str) -> dict:
    p = HPFIX_SPECS / f"{name}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    argv = d["argv"]

    def get(k: str):
        return argv[argv.index(k) + 1] if k in argv else None

    return {
        "config": get("--config"),
        "hp_ckpt": get("--hp_ckpt"),
        "vc_ckpt": get("--vc_ckpt"),
        "ot_ckpt": get("--ot_ckpt"),
        "vc_arch": get("--velocity_contact_arch"),
        "ot_arch": get("--object_trans_arch"),
    }


def build_jobs() -> list[dict]:
    jobs: list[dict] = []
    imhd_cfg = IMHDFIX / "outputs/imhdfix_20261202/configs"
    imhd_s2r_cfg = IMHDFIX / "outputs/imhdfix_20261202/s2r/configs"
    imhd_tr = IMHDFIX / "outputs/imhdfix_20261202/train"
    imhd_hp = str(IMHDFIX / "outputs/imhdfix_20261202/inputs/hp_imhd/best.pt")

    def add_eval(
        jid: str,
        ds: str,
        cfg: str,
        hp: str,
        vc: str,
        ot: str,
        vc_arch: str,
        ot_arch: str,
        save_frames: bool = True,
        save_probs: bool = False,
        cwd: Path = ROOT,
    ):
        out_dir = OUT_ROOT / jid
        eval_args = [
            "--config", cfg,
            "--dataset", ds,
            "--hp_ckpt", hp,
            "--vc_ckpt", vc,
            "--ot_ckpt", ot,
            "--velocity_contact_arch", vc_arch,
            "--object_trans_arch", ot_arch,
            "--simulate_imu_noise",
            "--simulate_imu_noise_seed", "42",
            "--seed", "42",
            "--num_workers", "2",
            "--online_batch_size", "48",
            "--per_joint_rot_error",
            "--output_json", str(out_dir / "eval.json"),
            "--sequence_records_json", str(out_dir / "records.json"),
        ]
        if save_frames:
            eval_args += ["--frame_errors_npz", str(out_dir / "frames.npz")]
        if save_probs:
            cmd = [
                PY, str(ROOT / "scripts/vc_probe/dump_vc_features.py"),
                "--feature_dir", str(out_dir / "probs"),
                "--probs_only",
                "--",
                *eval_args,
            ]
        else:
            cmd = [PY, str(ROOT / "eval_batch_online.py"), *eval_args]
        jobs.append({
            "id": jid,
            "dataset": ds,
            "out_dir": str(out_dir),
            "cwd": str(cwd),
            "inputs": [cfg, hp, vc, ot],
            "cmd": cmd,
            "save_frames": save_frames,
            "save_probs": save_probs,
        })

    # 1. Frozen-HP Stage-III IMU-HOI (5 datasets, best.pt & final.pt)
    for ds in ("omomo", "behave", "hodome", "pahoi"):
        s_full = parse_spec(f"main__full__{ds}")
        s_imu = parse_spec(f"main__imuhoi__{ds}")
        ot_dir = Path(s_imu["ot_ckpt"]).parent
        for tag in ("best", "final"):
            add_eval(
                jid=f"frozen_hp/imuhoi_{tag}/{ds}",
                ds=ds,
                cfg=s_imu["config"],
                hp=s_full["hp_ckpt"],
                vc=s_imu["vc_ckpt"],
                ot=str(ot_dir / f"{tag}.pt"),
                vc_arch="imuhoi",
                ot_arch="imuhoi",
                save_frames=True,
            )
    # IMHD real object IMU (trained on synth in IMUHOI_imhdfix, eval on real in IMUHOI)
    imhd_vc_imu = one(str(imhd_tr / "vc_imuhoi/*/best.pt"))
    imhd_ot_imu_dir = Path(one(str(imhd_tr / "ot_imuhoi3b/*/best.pt"))).parent
    for tag in ("best", "final"):
        add_eval(
            jid=f"frozen_hp/imuhoi_{tag}/imhd",
            ds="imhd",
            cfg=str(imhd_cfg / "eval_main__imuhoi__imhd.yaml"),
            hp=imhd_hp,
            vc=imhd_vc_imu,
            ot=str(imhd_ot_imu_dir / f"{tag}.pt"),
            vc_arch="imuhoi",
            ot_arch="imuhoi",
            save_frames=True,
        )

    # 1B. Frozen-HP Stage-III IMU-HOI 4-branch (OMOMO, BEHAVE, HODome already on disk!)
    for ds in ("omomo", "behave", "hodome"):
        s_full = parse_spec(f"main__full__{ds}")
        s_imu = parse_spec(f"main__imuhoi__{ds}")
        cfg_4h = str(ROOT / f"outputs/IMUHOI++/RNN_cano/imuhoi4h_all5_20261026/{ds}/vc_imuhoi_ot_4heads/config.yaml")
        ot_4h_dir = Path(one(str(ROOT / f"outputs/IMUHOI++/RNN_cano/imuhoi4h_all5_20261026/{ds}/vc_imuhoi_ot_4heads/*/best.pt"))).parent
        for tag in ("best", "final"):
            add_eval(
                jid=f"frozen_hp/imuhoi4h_{tag}/{ds}",
                ds=ds,
                cfg=cfg_4h,
                hp=s_full["hp_ckpt"],
                vc=s_imu["vc_ckpt"],
                ot=str(ot_4h_dir / f"{tag}.pt"),
                vc_arch="imuhoi",
                ot_arch="imuhoi_4heads",
                save_frames=True,
            )

    # 2. Frozen-HP Stage-III Our VC + IMU-HOI OT (3 long datasets, best.pt & final.pt)
    swap_specs = {
        "behave": (
            parse_spec("main__imuhoi__behave")["config"],
            parse_spec("main__full__behave")["hp_ckpt"],
            one(str(ROOT / "outputs/IMUHOI++/RNN_cano/vc_v5_20260930/behave_v5ar/*/best.pt")),
            Path(one(str(ROOT / "outputs/IMUHOI++/RNN_cano/vc_ablation_behave_20261031/ourvc_imuhoiot/pipeline/vc_imuhoi_ot_3branch/*/best.pt"))).parent,
        ),
        "hodome": (
            parse_spec("main__imuhoi__hodome")["config"],
            parse_spec("main__full__hodome")["hp_ckpt"],
            one(str(ROOT / "outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/vc_v5/*/best.pt")),
            Path(one(str(ROOT / "outputs/IMUHOI++/RNN_cano/vc_ablation_hodome_20261101/ourvc_imuhoiot/pipeline/vc_imuhoi_ot_3branch/*/best.pt"))).parent,
        ),
        "imhd": (
            str(imhd_s2r_cfg / "eval_main__ourvc_imuhoiot__imhd.yaml"),
            imhd_hp,
            one(str(imhd_tr / "vc_ours/*/best.pt")),
            Path(one(str(imhd_tr / "ot_ourvc_imuhoiot/*/best.pt"))).parent,
        ),
    }
    for ds, (cfg, hp, vc, ot_dir) in swap_specs.items():
        for tag in ("best", "final"):
            add_eval(
                jid=f"frozen_hp/ourvc_imuhoiot_{tag}/{ds}",
                ds=ds,
                cfg=cfg,
                hp=hp,
                vc=vc,
                ot=str(ot_dir / f"{tag}.pt"),
                vc_arch="v5",
                ot_arch="imuhoi",
                save_frames=True,
            )

    # 3. Table 5 wo_fusion & wo_state on ALL 5 datasets with --frame_errors_npz
    for row in ("wo_fusion", "wo_state"):
        for ds in ("omomo", "behave", "hodome", "pahoi"):
            s = parse_spec(f"abl__{row}__{ds}")
            add_eval(
                jid=f"table5_frames/{row}/{ds}",
                ds=ds,
                cfg=s["config"],
                hp=s["hp_ckpt"],
                vc=s["vc_ckpt"],
                ot=s["ot_ckpt"],
                vc_arch="v5",
                ot_arch="v2",
                save_frames=True,
            )
        # IMHD real object IMU using imhdfix checkpoints
        imhd_ot_dir = Path(one(str(imhd_tr / f"ot_{row}/*/final_object_trans.pt"))).parent
        add_eval(
            jid=f"table5_frames/{row}/imhd",
            ds="imhd",
            cfg=str(imhd_cfg / f"eval_abl__{row}__imhd.yaml"),
            hp=imhd_hp,
            vc=str(imhd_ot_dir / "final_velocity_contact.pt"),
            ot=str(imhd_ot_dir / "final_object_trans.pt"),
            vc_arch="v5",
            ot_arch="v2",
            save_frames=True,
        )

    # 4. SE(2) Full baseline anchor on ALL 5 datasets (with frames.npz + contact probs!)
    for ds in ("omomo", "behave", "hodome", "pahoi"):
        s_full = parse_spec(f"main__full__{ds}")
        add_eval(
            jid=f"se2_full/{ds}",
            ds=ds,
            cfg=s_full["config"],
            hp=s_full["hp_ckpt"],
            vc=s_full["vc_ckpt"],
            ot=str(SE2_MAIN / ds / "final_object_trans.pt"),
            vc_arch="v5",
            ot_arch="v2",
            save_frames=True,
            save_probs=True,
        )
    imhd_full_dir = Path(one(str(imhd_tr / "ot_full/*/final_velocity_contact.pt"))).parent
    add_eval(
        jid="se2_full/imhd",
        ds="imhd",
        cfg=str(imhd_cfg / "eval_main__full__imhd.yaml"),
        hp=imhd_hp,
        vc=str(imhd_full_dir / "final_velocity_contact.pt"),
        ot=str(SE2_MAIN / "imhd/final_object_trans.pt"),
        vc_arch="v5",
        ot_arch="v2",
        save_frames=True,
        save_probs=True,
    )
    return jobs


def check_nvidia_smi() -> None:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.free,memory.total", "--format=csv,noheader"],
        text=True,
    )
    print(f"[{now()}] GPU status: {out.strip()}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--filter", type=str, default=None, help="Run only jobs whose id contains this substring")
    args = ap.parse_args()

    jobs = build_jobs()
    if args.filter:
        jobs = [j for j in jobs if args.filter in j["id"]]

    missing = []
    for j in jobs:
        for inp in j["inputs"]:
            if not Path(inp).is_file():
                missing.append((j["id"], inp))
    if missing:
        print("MISSING INPUTS:", flush=True)
        for jid, inp in missing:
            print(f"  {jid}: {inp}", flush=True)
        return 1

    print(f"[{now()}] Verified {len(jobs)} jobs (0 missing inputs).", flush=True)
    if args.dry_run:
        for j in jobs:
            print(f"  OK {j['id']} (ds={j['dataset']}, frames={j['save_frames']}, probs={j['save_probs']})")
        return 0

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    check_nvidia_smi()

    failed = []
    for idx, j in enumerate(jobs, 1):
        out_dir = Path(j["out_dir"])
        done_file = out_dir / "job.done"
        if done_file.is_file() and (out_dir / "eval.json").is_file():
            print(f"[{now()}] [{idx}/{len(jobs)}] SKIP (already done): {j['id']}", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "run.log"
        print(f"[{now()}] [{idx}/{len(jobs)}] START {j['id']} ...", flush=True)
        t0 = time.monotonic()
        with log_path.open("w", encoding="utf-8") as lf:
            lf.write(f"CMD: {' '.join(j['cmd'])}\n\n")
            lf.flush()
            env = dict(os.environ, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="0")
            proc = subprocess.run(j["cmd"], cwd=j["cwd"], stdout=lf, stderr=subprocess.STDOUT, env=env)
        dt = round(time.monotonic() - t0, 1)
        eval_ok = (out_dir / "eval.json").is_file()
        frames_ok = (not j["save_frames"]) or (out_dir / "frames.npz").is_file()
        if proc.returncode == 0 and eval_ok and frames_ok:
            summary = {"id": j["id"], "elapsed_s": dt, "finished_at": now()}
            done_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            # Print compact headline metrics
            try:
                ev = json.loads((out_dir / "eval.json").read_text())
                r = ev.get("results", {}).get(j["dataset"], {})
                obj = r.get("obj_trans_err_fusion_refine") or r.get("obj_trans_err_fusion")
                hoi = r.get("hoi_err_fusion")
                root = r.get("root_trans_err")
                print(
                    f"[{now()}] [{idx}/{len(jobs)}] DONE {j['id']} in {dt}s | Obj={obj:.2f} HOI={hoi:.2f} Root={root:.2f}",
                    flush=True,
                )
            except Exception:
                print(f"[{now()}] [{idx}/{len(jobs)}] DONE {j['id']} in {dt}s", flush=True)
        else:
            print(
                f"[{now()}] [{idx}/{len(jobs)}] FAILED {j['id']} rc={proc.returncode} eval={eval_ok} frames={frames_ok} ({dt}s)",
                flush=True,
            )
            failed.append(j["id"])

    print(f"[{now()}] ALL LOCAL EVALS FINISHED. Failed={len(failed)}: {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
