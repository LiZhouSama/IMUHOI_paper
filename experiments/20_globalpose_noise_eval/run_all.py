#!/usr/bin/env python3
"""Sequential single-GPU orchestrator for the 5-dataset GlobalPose 7-IMU noise study.

Evaluates ``IMU-HOI++`` (``full``) and ``IMU-HOI`` (``imuhoi``) across all five datasets
(OMOMO, IMHD [imhdfix synthesized corpus + checkpoints], BEHAVE, HODome, PAHOI) under:
  * ``noitom`` control check on IMHD ``full`` (verifies 0.00 cm parity with imhdfix)
  * ``gp_paper`` (PNP / GlobalPose paper physical noise model on 7 IMUs)
  * ``gp_code``  (released ``imu_synthesis.py`` noise model on 7 IMUs)

Obeys workspace GPU hygiene: checks ``nvidia-smi`` free VRAM and active training/eval
processes before launching each GPU evaluation.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX_ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
PYTHON_BIN = "/home/l/anaconda3/envs/SAGE/bin/python"
EVAL_WRAPPER = PROJECT_ROOT / "experiments/20_globalpose_noise_eval/eval_with_gp_noise.py"
SPECS_DIR = PROJECT_ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs"
OUT_ROOT = PROJECT_ROOT / "outputs/IMUHOI++/RNN_cano/gp_noise_eval_20261203"

DATASETS = ("imhd", "pahoi", "behave", "hodome", "omomo")
ROWS = ("full", "imuhoi")
MODES = ("gp_paper", "gp_code")

BUSY_REGEX = re.compile(
    r"python[0-9.]*\s+.*(train/rnn/train_|train_comparison|eval_comparison|eval_batch_online|"
    r"eval_IMUHOI|dump_vc_features|build_hp_cache|scripts/imhdfix/runner\.py)"
)


def _gpu_free_mib() -> list[tuple[int, int, int]]:
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    gpus = []
    for line in res.stdout.strip().splitlines():
        parts = [int(x.strip()) for x in line.split(",")]
        gpus.append((parts[0], parts[1], parts[2]))
    return gpus


def _other_busy_processes(my_pid: int) -> list[str]:
    res = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=True)
    hits = []
    for line in res.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        cmd = parts[1]
        if pid == my_pid or "eval_with_gp_noise.py" in cmd or "20_globalpose_noise_eval/run_all.py" in cmd:
            continue
        if BUSY_REGEX.search(cmd):
            hits.append(f"{pid}: {cmd[:140]}")
    return hits


def wait_for_idle_gpu(min_free_mib: int = 8000, poll_s: int = 30) -> int:
    my_pid = os.getpid()
    while True:
        busy = _other_busy_processes(my_pid)
        gpus = _gpu_free_mib()
        best_gpu = max(gpus, key=lambda x: x[1])
        if not busy and best_gpu[1] >= min_free_mib:
            return best_gpu[0]
        print(
            f"[{time.strftime('%F %T')}] Waiting for idle GPU: "
            f"free={best_gpu[1]}/{best_gpu[2]} MiB, busy_procs={len(busy)}"
            + (f" ({busy[0]})" if busy else ""),
            flush=True,
        )
        time.sleep(poll_s)


def _prepare_imhd_relocated_config(row: str) -> Path:
    src_cfg_path = IMHDFIX_ROOT / f"outputs/imhdfix_20261202/configs/eval_main__{row}__imhd.yaml"
    cfg = yaml.safe_load(src_cfg_path.read_text(encoding="utf-8"))
    for ds_key in ("imhd", "imhd_full"):
        if ds_key in cfg.get("datasets", {}):
            entry = cfg["datasets"][ds_key]
            for k in ("train_path", "test_path", "debug_path", "full_sequence_test_path"):
                if entry.get(k):
                    entry[k] = str(IMHDFIX_ROOT / entry[k])
            if entry.get("object_geo_root"):
                entry["object_geo_root"] = str(PROJECT_ROOT / entry["object_geo_root"])
    dst_dir = OUT_ROOT / "configs"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_path = dst_dir / f"eval_main__{row}__imhd_imhdfix.yaml"
    dst_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return dst_path


def _resolve_single_glob(pattern: Path) -> str:
    matches = sorted(glob.glob(str(pattern)))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly 1 checkpoint for {pattern}, got {matches}")
    return matches[0]


def build_base_argv(dataset: str, row: str) -> tuple[list[str], Path]:
    """Return (base_argv_without_outputs, reference_noitom_eval_json)."""
    if dataset != "imhd":
        spec_path = SPECS_DIR / f"main__{row}__{dataset}.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        raw_argv = spec["argv"]
        # Strip python + script and output flags (--output_json, --sequence_records_json, --frame_errors_npz)
        cleaned = []
        skip_flags = {"--output_json", "--sequence_records_json", "--frame_errors_npz"}
        i = 2
        while i < len(raw_argv):
            if raw_argv[i] in skip_flags:
                i += 2
                continue
            cleaned.append(raw_argv[i])
            i += 1
        ref_eval = Path(spec["outputs"]["eval"])
        return cleaned, ref_eval

    # IMHD uses the newly retrained synthesized-corpus checkpoints from IMUHOI_imhdfix (Option A).
    cfg_path = _prepare_imhd_relocated_config(row)
    camp = IMHDFIX_ROOT / "outputs/imhdfix_20261202"
    if row == "full":
        hp_ckpt = str(camp / "inputs/hp_imhd/best.pt")
        vc_ckpt = _resolve_single_glob(camp / "train/ot_full/object_trans_*_imhd_ot_full_imhdfix/final_velocity_contact.pt")
        ot_ckpt = _resolve_single_glob(camp / "train/ot_full/object_trans_*_imhd_ot_full_imhdfix/final_object_trans.pt")
        vc_arch, ot_arch = "v5", "v2"
        extra = ["--per_joint_rot_error"]
    elif row == "imuhoi":
        hp_ckpt = _resolve_single_glob(camp / "train/ot_imuhoi3b/object_trans_*_imhd_ot_imuhoi3b_imhdfix/best_human_pose.pt")
        vc_ckpt = _resolve_single_glob(camp / "train/vc_imuhoi/velocity_contact_IMUHOI_*_imhd_vc_imuhoi_imhdfix/best.pt")
        ot_ckpt = _resolve_single_glob(camp / "train/ot_imuhoi3b/object_trans_*_imhd_ot_imuhoi3b_imhdfix/best_object_trans.pt")
        vc_arch, ot_arch = "imuhoi", "imuhoi"
        extra = []
    else:
        raise ValueError(row)

    argv = [
        "--config", str(cfg_path),
        "--dataset", "imhd",
        "--hp_ckpt", hp_ckpt,
        "--vc_ckpt", vc_ckpt,
        "--ot_ckpt", ot_ckpt,
        "--velocity_contact_arch", vc_arch,
        "--object_trans_arch", ot_arch,
        "--simulate_imu_noise",
        "--simulate_imu_noise_seed", "42",
        "--seed", "42",
        "--num_workers", "2",
        "--online_batch_size", "48",
        *extra,
    ]
    ref_eval = camp / f"evals/main/{row}/imhd/eval.json"
    return argv, ref_eval


def run_eval_job(mode: str, dataset: str, row: str, force: bool = False) -> Path:
    out_dir = OUT_ROOT / "runs" / mode / row / dataset
    eval_json = out_dir / "eval.json"
    records_json = out_dir / "records.json"
    log_path = OUT_ROOT / "logs" / f"{mode}__{row}__{dataset}.log"

    if eval_json.exists() and not force:
        print(f"[Skip] {mode}/{row}/{dataset} already exists at {eval_json}", flush=True)
        return eval_json

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    base_argv, _ = build_base_argv(dataset, row)
    gpu_idx = wait_for_idle_gpu()
    cmd = [
        PYTHON_BIN,
        str(EVAL_WRAPPER),
        "--gp_noise_mode", mode,
        *base_argv,
        "--output_json", str(eval_json),
        "--sequence_records_json", str(records_json),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    env["PYTHONPATH"] = str(PROJECT_ROOT)

    t0 = time.time()
    print(f"[{time.strftime('%F %T')}] START {mode}/{row}/{dataset} on GPU {gpu_idx}", flush=True)
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT)
    dt_s = time.time() - t0
    if proc.returncode != 0 or not eval_json.exists():
        raise RuntimeError(
            f"Job {mode}/{row}/{dataset} failed with rc={proc.returncode} after {dt_s:.1f}s; see {log_path}"
        )
    res = json.loads(eval_json.read_text(encoding="utf-8"))["results"][dataset]
    obj_err = res.get("obj_trans_err_fusion", res.get("obj_trans_err_imuhoi", float("nan")))
    hoi_err = res.get("hoi_err_fusion", res.get("hoi_err_imuhoi", float("nan")))
    mpjpe = res.get("mpjpe", float("nan"))
    root_err = res.get("root_trans_err", float("nan"))
    print(
        f"[{time.strftime('%F %T')}] DONE  {mode}/{row}/{dataset} in {dt_s:.1f}s "
        f"| Obj={obj_err:.2f} HOI={hoi_err:.2f} MPJPE={mpjpe:.2f} Root={root_err:.2f}",
        flush=True,
    )
    return eval_json


def verify_noitom_control(force: bool = False) -> None:
    ctrl_eval = run_eval_job("noitom", "imhd", "full", force=force)
    _, ref_eval = build_base_argv("imhd", "full")
    got = json.loads(ctrl_eval.read_text(encoding="utf-8"))["results"]["imhd"]
    ref = json.loads(ref_eval.read_text(encoding="utf-8"))["results"]["imhd"]
    for key in ("obj_trans_err_fusion", "hoi_err_fusion", "mpjpe", "root_trans_err"):
        diff = abs(float(got[key]) - float(ref[key]))
        if diff > 1e-2:
            raise AssertionError(
                f"Noitom control mismatch on IMHD full {key}: got {got[key]} vs ref {ref[key]} (diff={diff})"
            )
    print(
        f"[Control OK] IMHD full noitom wrapper reproduces imhdfix reference: "
        f"Obj={got['obj_trans_err_fusion']:.4f} (ref {ref['obj_trans_err_fusion']:.4f}), "
        f"HOI={got['hoi_err_fusion']:.4f} (ref {ref['hoi_err_fusion']:.4f})",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip_control", action="store_true")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not args.skip_control:
        verify_noitom_control(force=args.force)

    for mode in MODES:
        for dataset in DATASETS:
            for row in ROWS:
                run_eval_job(mode, dataset, row, force=args.force)

    print(f"[{time.strftime('%F %T')}] ALL 20 GlobalPose 7-IMU evaluations completed successfully!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
