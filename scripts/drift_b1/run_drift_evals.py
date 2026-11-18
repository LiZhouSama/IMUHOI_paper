#!/usr/bin/env python
"""B1 error-drift experiment: re-run online evals with a per-frame error export.

Every job reproduces an existing best-checkpoint online eval exactly (checkpoints, architectures,
batch size, seed and IMU-noise protocol are read from that eval's ``*_records.json``) and adds
``--frame_errors_npz``. After each job the new aggregate object / HOI errors are compared with the
reference eval JSON, so a drift curve is only used when its run reproduces the table number.

Rows (per dataset):
  imuhoi3b        published three-branch IMU-HOI (main-table baseline)
  ours            published IMUHOI++ (VC-v5ar + OT v2_armrot_biclose)
  imuhoivc        IMU-HOI VC + our OT (local VC-ablation row)
  ourvc_imuhoiot  our VC + IMU-HOI three-branch OT (local VC-ablation row)
  srv_full        IMUHOI++ retrained on the server (reference of the OT ablations)
  no_closedloop   OT ablation A (server)
  learned_gate    OT ablation B (server)
  ours_newfull      new full IMUHOI++ (OT v2c_lg_static_biclose, seed 42, final ckpts) used in docs/latex.tex
  imuhoivc_newfull  IMU-HOI VC + new full OT (paper refresh 2026-11-13, final ckpts)

The two *_newfull rows take checkpoints and reference evals from the paper refresh's sources.json, so the curves
belong to exactly the models behind the paper tables.

Server pipelines carry /workspace paths; their config.yaml is copied with the paths remapped to this
checkout. IMU noise keys are path-independent since f1bb5b3, so the noise draw is the published one.

Usage:
  python scripts/drift_b1/run_drift_evals.py --list
  python scripts/drift_b1/run_drift_evals.py            # run every pending job, one at a time
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs/IMUHOI++/RNN_cano"
OUT = RUNS / "drift_b1_20261110"
PYTHON = "/home/l/anaconda3/envs/SAGE/bin/python"
DATASETS = ("omomo", "behave", "imhd", "pahoi", "hodome")
ROWS = ("ours", "imuhoi3b", "srv_full", "no_closedloop", "learned_gate", "imuhoivc", "ourvc_imuhoiot",
        "ours_newfull", "imuhoivc_newfull")
# Paper refresh to the new full OT: row -> key prefix in sources.json (value = reference eval JSON).
PAPER_SOURCES = RUNS / "paper_newfull_20261113/results/paper/sources.json"
NEWFULL_SOURCE_KEY = {"ours_newfull": "full", "imuhoivc_newfull": "imuhoivc"}
SERVER_ROOT = RUNS / "ot_ablation_20261102"
SERVER_REVISION = SERVER_ROOT / "revisions/remaining4_new_settings_20261107/formal"
SERVER_OMOMO = {
    "srv_full": SERVER_ROOT / "omomo/full/v2_armrot_biclose",
    "no_closedloop": SERVER_ROOT / "revisions/omomo_biclose_regroup_20261105/formal/no_closedloop/v2abl_no_closedloop_biclose",
    "learned_gate": SERVER_ROOT / "revisions/omomo_biclose_regroup_20261105/formal/learned_gate/v2abl_learned_gate64_nobiclose",
}
SERVER_VARIANT = {"srv_full": ("full", "v2_armrot_biclose"),
                  "no_closedloop": ("no_closedloop", "v2abl_no_closedloop_biclose"),
                  "learned_gate": ("learned_gate", "v2abl_learned_gate64_nobiclose")}
VC_ABLATION_ROOT = {"omomo": "vc_ablation_omomo_20261030", "behave": "vc_ablation_behave_20261031",
                    "imhd": "vc_ablation_imhd_20261101", "pahoi": "vc_ablation_pahoi_20261101",
                    "hodome": "vc_ablation_hodome_20261101"}
# Published OMOMO IMUHOI++ (main table); its records were only written by the bit-identical 10-30 re-run.
OMOMO_OURS = RUNS / "vc_v5_20260930_ot_omomo_v5ar_unified/v2_armrot_biclose"
OMOMO_OURS_STAGE = OMOMO_OURS / "object_trans_v2_10020305_omomo_ot_v2_armrot_biclose_20261002u"
OMOMO_HP = RUNS / "omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt"
TOL_CM = {"local": 1e-3, "server": 0.05}  # server rows: cross-GPU float noise only (noise keys re-rooted)


def remap(path_text: str) -> str:
    text = str(path_text).replace("/workspace/IMUHOI/", str(ROOT) + "/")
    return text.replace("/workspace/datasets/smpl_models", "datasets/smpl_models")


def local_path(path_text: str) -> Path:
    path = Path(remap(path_text))
    return path if path.is_absolute() else ROOT / path


def job_spec(ds: str, row: str) -> dict:
    """Checkpoints + protocol of one (dataset, row) pipeline, and the eval JSON it must reproduce."""
    if row == "ours" and ds == "omomo":
        return {"config": OMOMO_OURS / "config.yaml", "hp": OMOMO_HP,
                "vc": OMOMO_OURS_STAGE / "best_velocity_contact.pt", "ot": OMOMO_OURS_STAGE / "best_object_trans.pt",
                "vc_arch": "v5", "ot_arch": "v2", "reference": OMOMO_OURS / "eval_omomo_best.json", "origin": "local"}
    if row in NEWFULL_SOURCE_KEY:
        reference = ROOT / json.loads(PAPER_SOURCES.read_text())[f"{NEWFULL_SOURCE_KEY[row]}/{ds}"]
        records = reference.with_name(reference.stem + "_records.json")
        origin = "local"
    elif row == "imuhoi3b":
        base = RUNS / "vc_ablation_imuhoi3b_20261104" / ds
        records = base / "records.json"
        reference = Path((base / "reference_eval.txt").read_text().strip())
        origin = "local"
    elif row in ("ours", "imuhoivc", "ourvc_imuhoiot"):
        base = RUNS / VC_ABLATION_ROOT[ds] / ("full" if row == "ours" else row)
        records = base / "records.json"
        config = local_path(json.loads(records.read_text())["config"])
        reference = config.parent / f"eval_{ds}_best.json"
        origin = "local"
    else:
        if ds == "omomo":
            pipe = SERVER_OMOMO[row]
        else:
            row_dir, variant = SERVER_VARIANT[row]
            pipe = SERVER_REVISION / ds / row_dir / variant
        records = pipe / f"eval_{ds}_best_records.json"
        reference = pipe / f"eval_{ds}_best.json"
        origin = "server"
    payload = json.loads(records.read_text())
    protocol = payload["protocol"]
    expected = {"online_window": 60, "online_lookahead": 10, "online_batch_size": 48, "seed": 42,
                "simulate_imu_noise": True, "simulate_imu_noise_seed": 42, "eval_imu_noise": False,
                "object_trans_nocontact_lock_vertical": False, "sequence_paths": None}
    bad = {key: protocol.get(key) for key, value in expected.items() if protocol.get(key) != value}
    if bad:
        raise ValueError(f"{ds}/{row}: unexpected eval protocol {bad} in {records}")
    return {"config": local_path(payload["config"]), "hp": local_path(protocol["human_pose_checkpoint"]),
            "vc": local_path(protocol["velocity_contact_checkpoint"]),
            "ot": local_path(protocol["object_trans_checkpoint"]),
            "vc_arch": protocol["velocity_contact_arch"], "ot_arch": protocol["object_trans_arch"],
            "reference": reference, "origin": origin}


def check_reference(ds: str, spec: dict) -> dict:
    """The reference eval must use the unified 7/3 protocol without oracles."""
    ref = json.loads(Path(spec["reference"]).read_text())
    want = {"human_pose_smoothing_half_width": 7, "online_obj_vel_init_diff_frames": 3, "contact_init_frame": 0,
            "online_window": 60, "online_lookahead": 10, "online_batch_size": 48, "simulate_imu_noise": True,
            "simulate_imu_noise_seed": 42, "seed": 42}
    bad = {key: ref.get(key) for key, value in want.items() if ref.get(key) != value}
    if ref.get("eval_oracle_vc"):
        bad["eval_oracle_vc"] = ref.get("eval_oracle_vc")
    if bad:
        raise ValueError(f"{ds}: reference {spec['reference']} has protocol {bad}")
    return ref["results"][ds]


def prepare(ds: str, row: str) -> dict:
    spec = job_spec(ds, row)
    job_dir = OUT / ds / row
    job_dir.mkdir(parents=True, exist_ok=True)
    config_text = Path(spec["config"]).read_text()
    if "/workspace" in config_text:
        config_text = remap(config_text)
        if "/workspace" in config_text:
            raise ValueError(f"{ds}/{row}: unmapped /workspace path in {spec['config']}")
        local_config = job_dir / "config.yaml"
        local_config.write_text(config_text)
        spec["source_config"] = str(spec["config"])
        spec["config"] = local_config
    for key in ("config", "hp", "vc", "ot", "reference"):
        if not Path(spec[key]).is_file():
            raise FileNotFoundError(f"{ds}/{row}: missing {key} {spec[key]}")
    reference_results = check_reference(ds, spec)
    command = [PYTHON, str(ROOT / "eval_batch_online.py"), "--config", str(spec["config"]), "--dataset", ds,
               "--hp_ckpt", str(spec["hp"]), "--vc_ckpt", str(spec["vc"]), "--ot_ckpt", str(spec["ot"]),
               "--velocity_contact_arch", spec["vc_arch"], "--object_trans_arch", spec["ot_arch"],
               "--simulate_imu_noise", "--simulate_imu_noise_seed", "42", "--seed", "42", "--num_workers", "2",
               "--online_batch_size", "48", "--output_json", str(job_dir / "eval.json"),
               "--sequence_records_json", str(job_dir / "records.json"),
               "--frame_errors_npz", str(job_dir / "frames.npz")]
    spec = {key: str(value) for key, value in spec.items()}
    spec.update({"dataset": ds, "row": row, "command": command,
                 "reference_obj_cm": reference_results["obj_trans_err_fusion_refine"],
                 "reference_hoi_cm": reference_results["hoi_err_fusion"]})
    (job_dir / "job.json").write_text(json.dumps(spec, indent=2))
    return spec


def verify(spec: dict) -> dict:
    job_dir = OUT / spec["dataset"] / spec["row"]
    results = json.loads((job_dir / "eval.json").read_text())["results"][spec["dataset"]]
    delta_obj = results["obj_trans_err_fusion_refine"] - spec["reference_obj_cm"]
    delta_hoi = results["hoi_err_fusion"] - spec["reference_hoi_cm"]
    tol = TOL_CM[spec["origin"]]
    status = {"obj_cm": results["obj_trans_err_fusion_refine"], "hoi_cm": results["hoi_err_fusion"],
              "delta_obj_cm": delta_obj, "delta_hoi_cm": delta_hoi, "tolerance_cm": tol,
              "reproduced": abs(delta_obj) <= tol and abs(delta_hoi) <= tol, "frames_npz": (job_dir / "frames.npz").is_file()}
    (job_dir / "verify.json").write_text(json.dumps(status, indent=2))
    return status


def gpu_busy() -> bool:
    """Another training / eval python on this machine (interpreter-anchored, see memory notes)."""
    pattern = r"^[^ ]*python[0-9.]* [^ ]*(eval_batch_online|train_object_trans|train_velocity_contact|train_human_pose|dump_vc_features)\.py"
    result = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    return bool(result.stdout.strip())


def gpu_free_mib() -> int:
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True)
    return int(result.stdout.split()[0])


def wait_for_gpu(min_free_mib: int = 6000) -> None:
    while gpu_busy() or gpu_free_mib() < min_free_mib:
        time.sleep(60)


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--rows", nargs="+", default=list(ROWS), choices=ROWS)
    parser.add_argument("--list", action="store_true", help="prepare and print the jobs without running them")
    parser.add_argument("--rerun", action="store_true", help="re-run jobs that already have frames.npz")
    args = parser.parse_args()
    # Order: main comparison first (ours + IMU-HOI on all datasets), then the ablation rows.
    jobs = [(ds, row) for row in args.rows for ds in args.datasets]
    specs = [prepare(ds, row) for ds, row in jobs]
    if args.list:
        for spec in specs:
            print(f"{spec['dataset']:7s} {spec['row']:15s} ref obj {spec['reference_obj_cm']:7.2f} "
                  f"hoi {spec['reference_hoi_cm']:7.2f}  ot={spec['ot']}")
        return 0
    failures = 0
    for spec in specs:
        job_dir = OUT / spec["dataset"] / spec["row"]
        if (job_dir / "frames.npz").is_file() and (job_dir / "eval.json").is_file() and not args.rerun:
            status = verify(spec)
            log(f"SKIP {spec['dataset']} {spec['row']} (done, reproduced={status['reproduced']})")
            continue
        wait_for_gpu()
        log(f"JOB {spec['dataset']} {spec['row']}")
        start = time.time()
        with open(job_dir / "eval.log", "w") as handle:
            code = subprocess.run(spec["command"], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT).returncode
        if code != 0 or not (job_dir / "eval.json").is_file():
            failures += 1
            log(f"FAIL {spec['dataset']} {spec['row']} exit {code} ({time.time() - start:.0f} s)")
            continue
        status = verify(spec)
        failures += int(not status["reproduced"])
        log(f"DONE {spec['dataset']} {spec['row']} {time.time() - start:.0f} s obj {status['obj_cm']:.3f} "
            f"(d {status['delta_obj_cm']:+.4f}) hoi {status['hoi_cm']:.3f} (d {status['delta_hoi_cm']:+.4f}) "
            f"reproduced={status['reproduced']}")
    log(f"ALL DONE failures={failures}")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
