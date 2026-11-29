#!/usr/bin/env python3
"""Configs + server job list of the PAHOI fix campaign (retrain every PAHOI row on the fixed corpus).

Every training job repeats the command of the published run (same config, seed 42, schedule, flags);
only the corpus (relative path, now the fixed one inside this workspace) and the upstream checkpoints
(the retrained VC stages) change.  Configs are copied from the published runs with absolute workspace
prefixes made relative, so the same files work locally and in the server container.

    python scripts/pahoifix/make_jobs.py            # writes outputs/pahoifix_20261120/{configs,inputs,lanes}
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

WS = Path(__file__).resolve().parents[2]
MAIN = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
R = MAIN / "outputs/IMUHOI++/RNN_cano"
REF = WS / "outputs/pahoifix_20261120/reference_server"
CAMP = "outputs/pahoifix_20261120"
PREFIXES = ("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/", "/workspace/IMUHOI/")
SERVER_PY = "/workspace/envs/IMUHOI/bin/python"
HOST_WS = "/disk2/mmzhou/IMUHOI_pahoifix"

HP_SRC = R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/hp/human_pose_10100950_pahoi_hp_remaining3_20261010"
HP = f"{CAMP}/inputs/hp_pahoi/best.pt"

# job -> (source config, VC arch, OT arch or None)
SOURCES = {
    "vc_ours": (R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/vc_config.yaml", "v5", None),
    "vc_imuhoi": (R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b/vc_config.yaml", "imuhoi", None),
    "ot_full": (R / "ot_combo_20261110/local/pahoi/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
                "v5", "v2"),
    "ot_wo_fusion": (R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/v2_armrot_biclose/config.yaml",
                     "v5", "v2"),
    "ot_wo_state": (R / "ot_combo_20261110/local/pahoi/v2n_wo_state_s42/v2n_wo_state/config.yaml", "v5", "v2"),
    "ot_imuhoi3b": (R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b/vc_imuhoi_ot_3branch/config.yaml",
                    "imuhoi", "imuhoi"),
    "ot_imuhoivc": (R / "paper_newfull_20261113/train/imuhoivc_pahoi_s42/v2c_lg_static_biclose/config.yaml",
                    "imuhoi", "v2"),
    "ot_ourvc_imuhoiot": (R / "vc_ablation_pahoi_20261101/ourvc_imuhoiot/pipeline/vc_imuhoi_ot_3branch/config.yaml",
                          "v5", "imuhoi"),
}
for m in ("dip18", "tip", "transpose", "globalpose"):
    SOURCES[f"plug_vc_{m}"] = (REF / f"hp_plugin_20261105/pahoi/{m}/pipeline/vc_config.yaml", "v5", None)
    SOURCES[f"plug_ot_{m}"] = (REF / f"paper_newfull_20261113/train/plugin_pahoi_{m}_s42/v2c_lg_static_biclose/config.yaml",
                               "v5", "v2")

VC_OF = {"ot_full": "vc_ours", "ot_wo_fusion": "vc_ours", "ot_wo_state": "vc_ours", "ot_ourvc_imuhoiot": "vc_ours",
         "ot_imuhoi3b": "vc_imuhoi", "ot_imuhoivc": "vc_imuhoi"}
VC_GLOB = {"vc_ours": "velocity_contact_v5_*_pahoi_vc_v5_pahoifix",
           "vc_imuhoi": "velocity_contact_IMUHOI_*_pahoi_vc_imuhoi_pahoifix"}
for m in ("dip18", "tip", "transpose", "globalpose"):
    VC_OF[f"plug_ot_{m}"] = f"plug_vc_{m}"
    VC_GLOB[f"plug_vc_{m}"] = f"velocity_contact_v5_*_pahoi_vc_v5_plug_{m}_pahoifix"

# 2026-11-20 17:50: the v2/v2c OT trainings run ~5x slower on the server's CPUs than locally, so they moved to the
# local training lane (OT ablation rows all on one machine, as in the paper); the server keeps the VC stages and the
# three-branch OT.
# 19:10: the plug-in VCs of TIP / DIP / TransPose run in a second lane on GPU 1 (gpu1b; the trainings are single-thread
# CPU-bound and the host has idle cores), so the long plug-in OTs only wait for their own VC.
# 21:15: plug-in v2 OTs moved to the local lane as well: on GPUs shared at 100 % utilisation the sync-heavy v2 OT
# loop ran at 1.2 epochs / min (plug_ot_tip), > 1 day per run.  The server keeps VCs and three-branch OTs.
LANES = {"gpu0": ["vc_ours", "ot_ourvc_imuhoiot", "plug_vc_globalpose"],
         "gpu1": ["vc_imuhoi", "ot_imuhoi3b", "ot_imuhoi3b_s43"],
         "gpu1b": ["plug_vc_tip", "plug_vc_dip18", "plug_vc_transpose"],
         "gpu1c": ["ot_imuhoi3b_s44", "ot_ourvc_imuhoiot_s44"],  # 20:35: s42 collapsed, s43 healthy 13.35 / 11.65
         "gpu0b": ["ot_ourvc_imuhoiot_s43"]}  # 20:45: Our VC + IMU-HOI OT s42 collapsed as well (gate 0 / 0 / 1)
# ot_imuhoi3b_s43: variance check of the three-branch baseline (same recipe, OT-stage seed 43, seed-42 VC); the
# seed-42 retrain degraded PAHOI obj 12.50 -> 19.71 cm (31/113 sequences worse by > 10 cm).
EXTRA_SEEDS = {"ot_imuhoi3b_s43": ("ot_imuhoi3b", 43), "ot_imuhoi3b_s44": ("ot_imuhoi3b", 44),
               "ot_ourvc_imuhoiot_s43": ("ot_ourvc_imuhoiot", 43), "ot_ourvc_imuhoiot_s44": ("ot_ourvc_imuhoiot", 44)}
LOCAL_TRAIN = ["ot_full", "ot_wo_fusion", "ot_wo_state", "ot_imuhoivc", "plug_ot_dip18", "plug_ot_transpose",
               "plug_ot_tip", "plug_ot_globalpose"]
LOCAL_PY = "/home/l/anaconda3/envs/SAGE/bin/python"
COMMON = "--seed 42 --train_datasets pahoi --num_workers 2 --simulate_imu_noise --epochs 3450"


def relocate(value):
    if isinstance(value, dict):
        return {k: relocate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [relocate(v) for v in value]
    if isinstance(value, str):
        for prefix in PREFIXES:
            if value.startswith(prefix):
                return value[len(prefix):]
    return value


def write_config(job: str) -> str:
    if job in EXTRA_SEEDS:
        return write_config(EXTRA_SEEDS[job][0])
    src, _, _ = SOURCES[job]
    cfg = relocate(yaml.safe_load(src.read_text()))
    cfg["save_dir"] = f"{CAMP}/train/{job}"
    if job.startswith("plug_"):
        method = job.split("_", 2)[2]
        cfg["external_hp_method"] = method
        cfg["external_hp_cache_dir"] = f"{CAMP}/cache/pahoi/{method}"
    pahoi = cfg["datasets"]["pahoi"]
    for key in ("train_path", "test_path", "full_sequence_test_path"):
        if key in pahoi and not str(pahoi[key]).startswith("process/IMUHOI++cano/processed_split_data_PAHOI_full/"):
            raise ValueError(f"{job}: unexpected {key} {pahoi[key]}")
    leftovers = [s for s in json.dumps(cfg).split('"') if s.startswith(("/mnt/", "/workspace"))]
    if leftovers:
        raise ValueError(f"{job}: absolute paths left: {leftovers[:3]}")
    out = WS / CAMP / "configs" / f"{job}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return f"{CAMP}/configs/{job}.yaml"


def hp_arg(job: str) -> str:
    if job.startswith("plug_"):
        return f"{CAMP}/cache/pahoi/{job.split('_', 2)[2]}/manifest.json"
    return HP


def suffix(job: str) -> str:
    if job in EXTRA_SEEDS:
        return f"pahoi_{job}_pahoifix"
    _, vc_arch, ot_arch = SOURCES[job]
    if ot_arch is None:
        plug = "_plug_" + job.split("_", 2)[2] if job.startswith("plug_") else ""
        return f"pahoi_vc_{'v5' if vc_arch == 'v5' else 'imuhoi'}{plug}_pahoifix"
    return f"pahoi_{job}_pahoifix"


def success(job: str, root: str) -> list:
    if job not in EXTRA_SEEDS and SOURCES[job][2] is None:
        return [f"{root}/{CAMP}/train/{job}/velocity_contact_*/final.pt"]
    return [f"{root}/{CAMP}/train/{job}/object_trans_*/final_joint.pt"]


def command(job: str, python: str) -> tuple[str, dict, list]:
    if job in EXTRA_SEEDS:
        base, seed = EXTRA_SEEDS[job]
        cmd, placeholders, requires = command(base, python)
        cmd = (cmd.replace(f"--save_dir {CAMP}/train/{base} ", f"--save_dir {CAMP}/train/{job} ")
                  .replace(f"--run_suffix {suffix(base)} ", f"--run_suffix {suffix(job)} ")
                  .replace("--seed 42 ", f"--seed {seed} "))
        assert f"--seed {seed} " in cmd and f"train/{job} " in cmd and suffix(job) in cmd, cmd
        return cmd, placeholders, requires
    cfg = write_config(job)
    _, vc_arch, ot_arch = SOURCES[job]
    save = f"{CAMP}/train/{job}"
    if ot_arch is None:
        cmd = (f"{python} train/rnn/train_velocity_contact.py --cfg {cfg} --save_dir {save} "
               f"--run_suffix {suffix(job)} {COMMON} --velocity_contact_arch {vc_arch} --hp_ckpt {hp_arg(job)}")
        return cmd, {}, []
    vc_job = VC_OF[job]
    vc_dir = f"{HOST_WS}/{CAMP}/train/{vc_job}/{VC_GLOB[vc_job]}"
    cmd = (f"{python} train/rnn/train_object_trans.py --cfg {cfg} --save_dir {save} --run_suffix {suffix(job)} "
           f"{COMMON} --joint_train --velocity_contact_arch {vc_arch} --object_trans_arch {ot_arch} "
           f"--hp_ckpt {hp_arg(job)} --vc_ckpt {{VC}}/best.pt")
    return cmd, {"VC": vc_dir}, [vc_dir + "/final.pt"]


def main():
    hp_dst = WS / CAMP / "inputs/hp_pahoi"
    hp_dst.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "config.yaml"):
        if not (hp_dst / name).exists():
            shutil.copy2(HP_SRC / name, hp_dst / name)
    jobs = []
    for lane, names in LANES.items():
        for job in names:
            cmd, placeholders, requires = command(job, SERVER_PY)
            if job.startswith("plug_vc_"):
                requires = requires + [f"{HOST_WS}/{CAMP}/cache/pahoi/{job.split('_', 2)[2]}/manifest.json"]
            archive = [f"{HOST_WS}/{CAMP}/train/{job}"] if job.startswith(("ot_", "plug_ot_")) else []
            jobs.append(dict(id=job, lane=lane, cmd=cmd, requires=requires, placeholders=placeholders, archive=archive,
                             suffix=suffix(job), success=success(job, HOST_WS)))
    local = []  # local training runner: same commands, local interpreter, shell globs instead of placeholders
    comp = f"{CAMP}/comparisons/pahoi"
    baselines_done = [f"{comp}/dip18/eval_pahoi_test_online_gtroot.json",  # never next to a baseline training
                      *(f"{comp}/{b}/eval_pahoi_test_online.json" for b in ("tip", "transpose", "globalpose"))]
    for job in LOCAL_TRAIN:
        cmd, placeholders, requires = command(job, LOCAL_PY)
        rel = placeholders["VC"][len(HOST_WS) + 1:]
        cmd = cmd.replace("{VC}", rel)
        requires = [rel + "/final.pt"] + baselines_done
        if job.startswith("plug_"):
            requires.append(f"{CAMP}/cache/pahoi/{job.split('_', 2)[2]}/manifest.json")
        local.append(dict(id=job, cmd=cmd + f" > {CAMP}/local_train/{job}.train.log 2>&1",
                          requires=requires, gpu=True))
    (WS / CAMP / "local_train").mkdir(parents=True, exist_ok=True)
    (WS / CAMP / "local_train/jobs.json").write_text(json.dumps(local, indent=1))
    for job in SOURCES:  # plug-in configs are written now, their jobs are appended once the caches exist
        if job.startswith("plug_"):
            write_config(job)
    out = WS / CAMP / "lanes/jobs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(jobs, indent=1))
    print(out)
    for j in jobs:
        print(j["lane"], j["id"], "|", j["cmd"][:200])


if __name__ == "__main__":
    main()
