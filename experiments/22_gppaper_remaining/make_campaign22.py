#!/usr/bin/env python3
"""Generate all relocated configs, step specs, and master DAG for Campaign 22.

Covers 100% of remaining paper models + All-5 Joint Unified models:
- Phase 1 (47 jobs):
  1. Group 0 (All-5 Joint Unified, Dual Noise: `noitom` + `gp_paper`, `IMU-HOI++` + `IMU-HOI`):
     `u_{noise}_hp`, `u_{noise}_ours` (vc_ours -> ot_full -> 5 evals),
     `u_{noise}_imuhoi` (vc_imuhoi -> ot_imuhoi3b -> 5 evals)  [6 jobs = 10 stages + 20 evals]
  2. Group 1 (Module A: `GP-Paper` OT Ablations & Module Swaps + Table 4 / Table S1 dumps):
     `abla_{ds}_{imuhoivc, ourvc_imuhoiot, wo_fusion, wo_state}` + `vc_panel_dumps_full`
     [21 jobs = 20 OT+Joint stages + 20 online evals + 15 contact/frame dumps]
  3. Group 2 (Module B: `GP-Paper` Plug-in Backbones):
     `plug_{ds}_{dip18, tip, transpose, globalpose}` (cache -> vc -> ot_full -> eval)
     [20 jobs = 20 caches + 40 stages + 20 online evals]
- Phase 2 (26 jobs, auto-chained):
  4. Group 3 (Module C: `GP-Paper` LSTM vs Mamba-2 x Window Length W in {60, 120, 240}):
     `ctx_{ds}_{lstm, mamba2}_w{W}` (hp -> vc -> ot_full -> eval final+best with frames.npz)
     [26 jobs = 78 stages + 52 online evals]
"""
from __future__ import annotations

import copy
import glob
import json
import math
import os
from pathlib import Path
import torch
import yaml

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
R = WS / "outputs/IMUHOI++/RNN_cano"

C21_REL = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
CAMP = "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204"

PREFIXES = (
    str(WS) + "/",
    str(IMHDFIX) + "/",
    "/workspace/IMUHOI/",
    "/workspace/IMUHOI_ctx18/",
)

DATASETS = ("omomo", "imhd", "behave", "hodome", "pahoi")
EPOCHS = {"omomo": 300, "behave": 986, "hodome": 1380, "pahoi": 3450, "imhd": 6900}
PLUG_METHODS = ("tip", "globalpose", "transpose", "dip18")

SEG_GATES = {
    "omomo": [
        "process/IMUHOI++cano/processed_split_data_OMOMO_full/train/*.pt",
        "process/IMUHOI++cano/processed_split_data_OMOMO_full/test/*.pt",
    ],
    "imhd": [
        "process/IMUHOI++cano/processed_seg_data_IMHD_full/train/*.pt",
        "process/IMUHOI++cano/processed_seg_data_IMHD_full/test/*.pt",
        "process/IMUHOI++cano/processed_split_data_IMHD/test/*.pt",
    ],
    "behave": [
        "process/IMUHOI++cano/processed_seg_data_BEHAVE_full/train/*.pt",
        "process/IMUHOI++cano/processed_seg_data_BEHAVE_full/test/*.pt",
        "process/IMUHOI++cano/processed_split_data_BEHAVE/test/*.pt",
    ],
    "hodome": [
        "process/IMUHOI++cano/processed_seg_data_HODOME_full/train/*.pt",
        "process/IMUHOI++cano/processed_seg_data_HODOME_full/test/*.pt",
        "process/IMUHOI++cano/processed_split_data_HODOME/test/*.pt",
    ],
    "pahoi": [
        "process/IMUHOI++cano/processed_split_data_PAHOI_full/train/*.pt",
        "process/IMUHOI++cano/processed_split_data_PAHOI_full/test/*.pt",
    ],
}

SPLIT_GATES = {
    "omomo": [
        "process/IMUHOI++cano/processed_split_data_OMOMO_full/train/*.pt",
        "process/IMUHOI++cano/processed_split_data_OMOMO_full/test/*.pt",
    ],
    "imhd": [
        "process/IMUHOI++cano/processed_split_data_IMHD/train/*.pt",
        "process/IMUHOI++cano/processed_split_data_IMHD/test/*.pt",
    ],
    "behave": [
        "process/IMUHOI++cano/processed_split_data_BEHAVE/train/*.pt",
        "process/IMUHOI++cano/processed_split_data_BEHAVE/test/*.pt",
    ],
    "hodome": [
        "process/IMUHOI++cano/processed_split_data_HODOME/train/*.pt",
        "process/IMUHOI++cano/processed_split_data_HODOME/test/*.pt",
    ],
    "pahoi": [
        "process/IMUHOI++cano/processed_split_data_PAHOI_full/train/*.pt",
        "process/IMUHOI++cano/processed_split_data_PAHOI_full/test/*.pt",
    ],
}

BASE_CONFIGS = {
    "omomo": {
        "hp": R / "omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/config.yaml",
        "vc_ours": R / "vc_v5_20260930/vc_config_omomo_v5ar.yaml",
        "ot_full": R / "ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        "vc_imuhoi": R / "imuhoi3b_20261008_omomo/vc_config.yaml",
        "ot_imuhoi3b": R / "imuhoi3b_20261012_omomo_unified/vc_imuhoi_ot_3branch/config.yaml",
    },
    "behave": {
        "hp": R / "behave_full_trust_20260911/hp_config.yaml",
        "vc_ours": R / "vc_v5_20260930/vc_config_behave_v5ar.yaml",
        "ot_full": R / "ot_combo_20261110/local/behave/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
    },
    "hodome": {
        "hp": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/hp_config.yaml",
        "vc_ours": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/vc_config.yaml",
        "ot_full": R / "ot_combo_20261110/local/hodome/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
    },
    "pahoi": {
        "hp": WS / "outputs/pahoifix_20261120/inputs/hp_pahoi/config.yaml",
        "vc_ours": WS / "outputs/pahoifix_20261120/configs/vc_ours.yaml",
        "ot_full": WS / "outputs/pahoifix_20261120/configs/ot_full.yaml",
    },
    "imhd": {
        "hp": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/proposed/hp_config.yaml",
        "vc_ours": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/proposed/vc_config.yaml",
        "ot_full": R / "ot_combo_20261110/local/imhd/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
    },
}

ABLA_CONFIGS = {
    "imuhoivc": {
        ds: R / f"paper_newfull_20261113/train/imuhoivc_{ds}_s42/v2c_lg_static_biclose/config.yaml"
        for ds in DATASETS
    },
    "ourvc_imuhoiot": {
        "omomo": R / "vc_ablation_omomo_20261030/ourvc_imuhoiot/pipeline/vc_imuhoi_ot_3branch/config.yaml",
        "behave": R / "vc_ablation_behave_20261031/ourvc_imuhoiot/pipeline/vc_imuhoi_ot_3branch/config.yaml",
        "imhd": R / "vc_ablation_imhd_20261101/ourvc_imuhoiot/pipeline/vc_imuhoi_ot_3branch/config.yaml",
        "hodome": R / "vc_ablation_hodome_20261101/ourvc_imuhoiot/pipeline/vc_imuhoi_ot_3branch/config.yaml",
        "pahoi": R / "vc_ablation_pahoi_20261101/ourvc_imuhoiot/pipeline/vc_imuhoi_ot_3branch/config.yaml",
    },
    "wo_fusion": {
        "omomo": R / "vc_v5_20260930_ot_omomo_v5ar_unified/v2_armrot_biclose/config.yaml",
        "behave": R / "vc_v5_20260930_ot_behave_v5ar/v2_armrot_biclose/config.yaml",
        "imhd": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/proposed/v2_armrot_biclose/config.yaml",
        "hodome": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/v2_armrot_biclose/config.yaml",
        "pahoi": R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/v2_armrot_biclose/config.yaml",
    },
    "wo_state": {
        ds: R / f"ot_combo_20261110/local/{ds}/v2n_wo_state_s42/v2n_wo_state/config.yaml"
        for ds in DATASETS
    },
}

CANONICAL_DATASETS_BLOCK = {
    "omomo": {
        "body_model_type": "smplx",
        "train_path": "process/IMUHOI++cano/processed_split_data_OMOMO_full/train",
        "test_path": "process/IMUHOI++cano/processed_split_data_OMOMO_full/test",
        "debug_path": "process/IMUHOI++cano/processed_split_data_OMOMO_full/train",
        "full_sequence_test_path": "process/IMUHOI++cano/processed_split_data_OMOMO_full/test",
        "object_geo_root": "datasets/OMOMO/captured_objects",
    },
    "imhd": {
        "body_model_type": "smplh",
        "train_path": "process/IMUHOI++cano/processed_seg_data_IMHD_full/train",
        "test_path": "process/IMUHOI++cano/processed_seg_data_IMHD_full/test",
        "debug_path": "process/IMUHOI++cano/processed_seg_data_IMHD_full/train",
        "full_sequence_test_path": "process/IMUHOI++cano/processed_split_data_IMHD/test",
        "object_geo_root": "datasets/IMHD/IMHD Dataset/object_templates",
    },
    "behave": {
        "body_model_type": "smplh",
        "train_path": "process/IMUHOI++cano/processed_seg_data_BEHAVE_full/train",
        "test_path": "process/IMUHOI++cano/processed_seg_data_BEHAVE_full/test",
        "debug_path": "process/IMUHOI++cano/processed_seg_data_BEHAVE_full/train",
        "full_sequence_test_path": "process/IMUHOI++cano/processed_split_data_BEHAVE/test",
        "object_geo_root": "datasets/BEHAVE/objects",
    },
    "hodome": {
        "body_model_type": "smplh",
        "train_path": "process/IMUHOI++cano/processed_seg_data_HODOME_full/train",
        "test_path": "process/IMUHOI++cano/processed_seg_data_HODOME_full/test",
        "debug_path": "process/IMUHOI++cano/processed_seg_data_HODOME_full/train",
        "full_sequence_test_path": "process/IMUHOI++cano/processed_split_data_HODOME/test",
        "object_geo_root": "datasets/HODome/scaned_object",
    },
    "pahoi": {
        "body_model_type": "smplx",
        "train_path": "process/IMUHOI++cano/processed_split_data_PAHOI_full/train",
        "test_path": "process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
        "debug_path": "process/IMUHOI++cano/processed_split_data_PAHOI_full/train",
        "full_sequence_test_path": "process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
        "object_geo_root": "datasets/PAHOI/Object_mesh",
    },
}

# Module C (Experiment 18 exact specification)
CTX_SPECS = {
    "behave": {
        "train_path": "process/IMUHOI++cano/processed_split_data_BEHAVE/train",
        "test_path": "process/IMUHOI++cano/processed_split_data_BEHAVE/test",
        "reference_batch": {"hp": 800, "vc": 800, "ot": 800},
        "steps_per_epoch": 7,
        "validation_tile_frames": 480,
        "windows": (240, 120, 60),
        "schedule": None,
    },
    "omomo": {
        "train_path": "process/IMUHOI++cano/processed_split_data_OMOMO_full/train",
        "test_path": "process/IMUHOI++cano/processed_split_data_OMOMO_full/test",
        "reference_batch": {"hp": 200, "vc": 800, "ot": 800},
        "steps_per_epoch": 23,
        "validation_tile_frames": 120,
        "windows": (120, 60),
        "schedule": {
            "hp": R / "omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/config.yaml",
            "vc": R / "vc_v5_20260930/vc_config_omomo_v5ar.yaml",
            "ot": R / "ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        },
    },
    "hodome": {
        "train_path": "process/IMUHOI++cano/processed_split_data_HODOME/train",
        "test_path": "process/IMUHOI++cano/processed_split_data_HODOME/test",
        "reference_batch": {"hp": 800, "vc": 800, "ot": 800},
        "steps_per_epoch": 5,
        "validation_tile_frames": 480,
        "windows": (240, 120, 60),
        "schedule": {
            "hp": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/hp/human_pose_10101550_hodome_hp_remaining3_20261010/config.yaml",
            "vc": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/vc_v5/velocity_contact_v5_10101621_hodome_vc_v5_remaining3_20261010/config.yaml",
            "ot": R / "ot_combo_20261110/local/hodome/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        },
    },
    "imhd": {
        "train_path": "process/IMUHOI++cano/processed_split_data_IMHD/train",
        "test_path": "process/IMUHOI++cano/processed_split_data_IMHD/test",
        "reference_batch": {"hp": 800, "vc": 800, "ot": 800},
        "steps_per_epoch": 1,
        "validation_tile_frames": 480,
        "windows": (240, 120, 60),
        "schedule": {
            "hp": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/proposed/hp/human_pose_10100114_imhd_hp_remaining3_20261010/config.yaml",
            "vc": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/proposed/vc_v5/velocity_contact_v5_10100229_imhd_vc_v5_remaining3_20261010/config.yaml",
            "ot": R / "ot_combo_20261110/local/imhd/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        },
    },
    "pahoi": {
        "train_path": "process/IMUHOI++cano/processed_split_data_PAHOI_full/train",
        "test_path": "process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
        "reference_batch": {"hp": 800, "vc": 800, "ot": 800},
        "steps_per_epoch": 2,
        "validation_tile_frames": 120,
        "windows": (120, 60),
        "schedule": {
            "hp": WS / "outputs/pahoifix_20261120/inputs/hp_pahoi/config.yaml",
            "vc": WS / "outputs/pahoifix_20261120/configs/vc_ours.yaml",
            "ot": WS / "outputs/pahoifix_20261120/configs/ot_full.yaml",
        },
    },
}

CTX_SCHEDULE_KEYS = (
    "train_datasets", "batch_size", "windows_per_sequence", "epochs", "milestones", "eval_interval",
    "input_mix_end_epoch", "early_stopping_min_epochs", "early_stopping_patience_epochs",
    "joint_train_epochs", "joint_train_milestones", "joint_train_eval_interval",
    "joint_train_early_stopping_min_epochs", "joint_train_early_stopping_patience_epochs",
    "vc_velocity_stage_epochs", "vc_joint_stage_epochs", "vc_velocity_lr_milestones",
    "vc_contact_lr_milestones", "vc_endpoint_joint_lr_milestones", "vc_endpoint_finetune_lr_milestones",
)

MAMBA2_CFG = {
    "d_state": 16,
    "headdim": 16,
    "d_conv": 4,
    "inner_mult": 2.4,
    "init_rank": 2,
    "scan_impl": "triton",
    "activation_checkpoint": True,
}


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


def write_colab_cfg(name: str, cfg_dict: dict) -> str:
    cfg = relocate(copy.deepcopy(cfg_dict))
    cfg["dataloader_pin_memory"] = False
    cfg["test_num_workers"] = 0
    cfg["pretrained_modules"] = {}
    leftovers = [s for s in json.dumps(cfg).split('"') if s.startswith(("/mnt/", "/workspace"))]
    if leftovers:
        raise ValueError(f"{name}: absolute paths remained after relocate: {leftovers[:3]}")
    rel = f"{CAMP}/configs/colab/{name}.yaml"
    out = WS / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
    return rel


def write_spec(job_id: str, env: dict[str, str], steps: list[dict]) -> str:
    rel = f"{CAMP}/specs/{job_id}.json"
    out = WS / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"id": job_id, "env": env, "steps": steps}
    text = json.dumps(payload, indent=2) + "\n"
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
    return rel


def c21_ckpt(ds: str, stage: str, pattern: str) -> str:
    hits = sorted((WS / C21_REL / "train" / ds / stage).glob(pattern))
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 C21 ckpt for {ds}/{stage}/{pattern}, got {hits}")
    return str(hits[0].relative_to(WS))


def done_marker(jid: str) -> str:
    return f"{CAMP}/queue/state/{jid}.done"


def count_valid_split_seqs(ds: str, rel_train_path: str, window: int) -> int:
    root = IMHDFIX if ds == "imhd" else WS
    files = sorted((root / rel_train_path).glob("*.pt"))
    assert files, f"No .pt files in {root / rel_train_path}"
    n = 0
    for p in files:
        length = int(torch.load(p, map_location="cpu")["trans"].shape[0])
        n += int(length >= window + 1)
    return n


def main() -> None:
    for sub in ("configs/colab", "specs", "queue/logs", "queue/state", "unified", "abla", "plugin", "ctx", "evals"):
        (WS / CAMP / sub).mkdir(parents=True, exist_ok=True)

    rnn_base = relocate(yaml.safe_load((WS / "configs/IMUHOI_train_rnn.yaml").read_text()))
    rnn_base["datasets"] = copy.deepcopy(CANONICAL_DATASETS_BLOCK)
    rnn_cfg_rel = write_colab_cfg("IMUHOI_train_rnn_cano", rnn_base)

    all_seg_gates = [g for ds in DATASETS for g in SEG_GATES[ds]]
    jobs: list[dict] = []

    def add_job(
        jid: str,
        phase: int,
        priority: int,
        group: str,
        dataset: str,
        env: dict[str, str],
        steps: list[dict],
        requires: list[str],
        sync_globs: list[str],
    ) -> None:
        spec_rel = write_spec(jid, env, steps)
        success = []
        for s in steps:
            success.extend(s.get("done_globs") or [])
        jobs.append({
            "id": jid,
            "phase": phase,
            "priority": priority,
            "group": group,
            "dataset": dataset,
            "env": env,
            "cmd": f"__PY__ experiments/22_gppaper_remaining/run_steps.py --spec {spec_rel}",
            "requires": requires,
            "success": success,
            "sync_globs": sync_globs,
        })

    # =========================================================================
    # GROUP 0: All-5 Joint Unified Models (Dual Noise: gp_paper + noitom)
    # =========================================================================
    all5_list = list(DATASETS)
    for noise in ("gp_paper", "noitom"):
        uroot = f"{CAMP}/unified/{noise}"
        u_env_train = {"IMUHOI_NOISE_MODEL": noise, "IMUHOI_UNIFIED_BALANCED": "1", "IMUHOI_UNIFIED_STEPS_PER_EPOCH": "40"}
        u_env_eval = {"IMUHOI_NOISE_MODEL": noise, "IMUHOI_UNIFIED_BALANCED": "0"}
        u_common = ["--seed", "42", "--train_datasets", *all5_list, "--num_workers", "2", "--simulate_imu_noise", "--epochs", "300"]

        # Stage 1: Shared HP
        hp_cfg_d = relocate(yaml.safe_load(BASE_CONFIGS["omomo"]["hp"].read_text()))
        hp_cfg_d["datasets"] = copy.deepcopy(CANONICAL_DATASETS_BLOCK)
        hp_cfg_d["train_datasets"] = all5_list
        hp_cfg_d["save_dir"] = f"{uroot}/hp"
        hp_cfg_d["body_model_paths"] = {
            "smplh": "datasets/smpl_models/smplh/neutral/model.npz",
            "smplx": "datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz",
        }
        hp_cfg_rel = write_colab_cfg(f"u_{noise}_hp", hp_cfg_d)
        hp_suf = f"unified_{noise}_hp"
        hp_glob = f"{uroot}/hp/human_pose_*_{hp_suf}"
        add_job(
            jid=f"u_{noise}_hp",
            phase=1,
            priority=10,
            group="unified",
            dataset="all5",
            env=u_env_train,
            steps=[{
                "name": "hp",
                "expect_glob": hp_glob,
                "cmd": ["train/rnn/train_human_pose.py", "--cfg", hp_cfg_rel, "--save_dir", f"{uroot}/hp", "--run_suffix", hp_suf, *u_common],
                "done_globs": [f"{hp_glob}/final.pt", f"{hp_glob}/best.pt"],
            }],
            requires=list(all_seg_gates),
            sync_globs=[f"{hp_glob}/best.pt", f"{hp_glob}/final.pt", f"{hp_glob}/config.yaml"],
        )

        # Branch A: IMU-HOI++ (vc_ours -> ot_full -> 5 online evals)
        vco_d = relocate(yaml.safe_load(BASE_CONFIGS["omomo"]["vc_ours"].read_text()))
        vco_d["datasets"] = copy.deepcopy(CANONICAL_DATASETS_BLOCK)
        vco_d["train_datasets"] = all5_list
        vco_d["save_dir"] = f"{uroot}/vc_ours"
        vco_rel = write_colab_cfg(f"u_{noise}_vc_ours", vco_d)
        vco_suf = f"unified_{noise}_vc_v5"
        vco_glob = f"{uroot}/vc_ours/velocity_contact_v5_*_{vco_suf}"

        otf_d = relocate(yaml.safe_load(BASE_CONFIGS["omomo"]["ot_full"].read_text()))
        otf_d["datasets"] = copy.deepcopy(CANONICAL_DATASETS_BLOCK)
        otf_d["train_datasets"] = all5_list
        otf_d["save_dir"] = f"{uroot}/ot_full"
        otf_rel = write_colab_cfg(f"u_{noise}_ot_full", otf_d)
        otf_suf = f"unified_{noise}_ot_full"
        otf_glob = f"{uroot}/ot_full/object_trans_v2_*_{otf_suf}"

        ours_steps = [
            {
                "name": "vc_ours",
                "expect_glob": vco_glob,
                "cmd": [
                    "train/rnn/train_velocity_contact.py", "--cfg", vco_rel, "--save_dir", f"{uroot}/vc_ours",
                    "--run_suffix", vco_suf, *u_common, "--velocity_contact_arch", "v5", "--hp_ckpt", f"{hp_glob}/best.pt",
                ],
                "done_globs": [f"{vco_glob}/final.pt", f"{vco_glob}/best.pt"],
            },
            {
                "name": "ot_full",
                "expect_glob": otf_glob,
                "cmd": [
                    "train/rnn/train_object_trans.py", "--cfg", otf_rel, "--save_dir", f"{uroot}/ot_full",
                    "--run_suffix", otf_suf, *u_common, "--joint_train", "--velocity_contact_arch", "v5",
                    "--object_trans_arch", "v2", "--hp_ckpt", f"{hp_glob}/best.pt", "--vc_ckpt", f"{vco_glob}/best.pt",
                ],
                "done_globs": [f"{otf_glob}/final_joint.pt", f"{otf_glob}/final_velocity_contact.pt", f"{otf_glob}/final_object_trans.pt"],
            },
        ]
        ours_sync = [
            f"{vco_glob}/best.pt", f"{vco_glob}/final.pt", f"{vco_glob}/config.yaml",
            f"{otf_glob}/best*.pt", f"{otf_glob}/final*.pt", f"{otf_glob}/config.yaml",
        ]
        for ds in DATASETS:
            ev_out = f"{CAMP}/evals/unified/{noise}/full/{ds}"
            ours_steps.append({
                "name": f"eval_{ds}",
                "env": u_env_eval,
                "cmd": [
                    "eval_batch_online.py", "--config", otf_rel, "--dataset", ds,
                    "--hp_ckpt", f"{hp_glob}/best.pt",
                    "--vc_ckpt", f"{otf_glob}/final_velocity_contact.pt",
                    "--ot_ckpt", f"{otf_glob}/final_object_trans.pt",
                    "--velocity_contact_arch", "v5", "--object_trans_arch", "v2",
                    "--simulate_imu_noise", "--simulate_imu_noise_seed", "42", "--seed", "42",
                    "--num_workers", "2", "--online_batch_size", "48", "--per_joint_rot_error",
                    "--output_json", f"{ev_out}/eval.json",
                    "--sequence_records_json", f"{ev_out}/records.json",
                ],
                "done_globs": [f"{ev_out}/eval.json", f"{ev_out}/records.json"],
            })
            ours_sync.extend([f"{ev_out}/eval.json", f"{ev_out}/records.json"])

        add_job(
            jid=f"u_{noise}_ours",
            phase=1,
            priority=11,
            group="unified",
            dataset="all5",
            env=u_env_train,
            steps=ours_steps,
            requires=[*all_seg_gates, done_marker(f"u_{noise}_hp"), f"{hp_glob}/best.pt"],
            sync_globs=ours_sync,
        )

        # Branch B: IMU-HOI (vc_imuhoi -> ot_imuhoi3b -> 5 online evals)
        vci_d = relocate(yaml.safe_load(BASE_CONFIGS["omomo"]["vc_imuhoi"].read_text()))
        vci_d["datasets"] = copy.deepcopy(CANONICAL_DATASETS_BLOCK)
        vci_d["train_datasets"] = all5_list
        vci_d["save_dir"] = f"{uroot}/vc_imuhoi"
        vci_d["body_model_paths"] = {
            "smplh": "datasets/smpl_models/smplh/neutral/model.npz",
            "smplx": "datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz",
        }
        vci_rel = write_colab_cfg(f"u_{noise}_vc_imuhoi", vci_d)
        vci_suf = f"unified_{noise}_vc_imuhoi"
        vci_glob = f"{uroot}/vc_imuhoi/velocity_contact_IMUHOI_*_{vci_suf}"

        oti_d = relocate(yaml.safe_load(BASE_CONFIGS["omomo"]["ot_imuhoi3b"].read_text()))
        oti_d["datasets"] = copy.deepcopy(CANONICAL_DATASETS_BLOCK)
        oti_d["train_datasets"] = all5_list
        oti_d["save_dir"] = f"{uroot}/ot_imuhoi3b"
        oti_d["body_model_paths"] = {
            "smplh": "datasets/smpl_models/smplh/neutral/model.npz",
            "smplx": "datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz",
        }
        oti_rel = write_colab_cfg(f"u_{noise}_ot_imuhoi3b", oti_d)
        oti_suf = f"unified_{noise}_ot_imuhoi3b"
        oti_glob = f"{uroot}/ot_imuhoi3b/object_trans_IMUHOI_vc_IMUHOI_*_{oti_suf}"

        imuhoi_steps = [
            {
                "name": "vc_imuhoi",
                "expect_glob": vci_glob,
                "cmd": [
                    "train/rnn/train_velocity_contact.py", "--cfg", vci_rel, "--save_dir", f"{uroot}/vc_imuhoi",
                    "--run_suffix", vci_suf, *u_common, "--velocity_contact_arch", "imuhoi", "--hp_ckpt", f"{hp_glob}/best.pt",
                ],
                "done_globs": [f"{vci_glob}/final.pt", f"{vci_glob}/best.pt"],
            },
            {
                "name": "ot_imuhoi3b",
                "expect_glob": oti_glob,
                "cmd": [
                    "train/rnn/train_object_trans.py", "--cfg", oti_rel, "--save_dir", f"{uroot}/ot_imuhoi3b",
                    "--run_suffix", oti_suf, *u_common, "--joint_train", "--velocity_contact_arch", "imuhoi",
                    "--object_trans_arch", "imuhoi", "--hp_ckpt", f"{hp_glob}/best.pt", "--vc_ckpt", f"{vci_glob}/best.pt",
                ],
                "done_globs": [f"{oti_glob}/final_joint.pt", f"{oti_glob}/best_human_pose.pt", f"{oti_glob}/best_object_trans.pt"],
            },
        ]
        imuhoi_sync = [
            f"{vci_glob}/best.pt", f"{vci_glob}/final.pt", f"{vci_glob}/config.yaml",
            f"{oti_glob}/best*.pt", f"{oti_glob}/final*.pt", f"{oti_glob}/config.yaml",
        ]
        for ds in DATASETS:
            ev_out = f"{CAMP}/evals/unified/{noise}/imuhoi/{ds}"
            imuhoi_steps.append({
                "name": f"eval_{ds}",
                "env": u_env_eval,
                "cmd": [
                    "eval_batch_online.py", "--config", oti_rel, "--dataset", ds,
                    "--hp_ckpt", f"{oti_glob}/best_human_pose.pt",
                    "--vc_ckpt", f"{vci_glob}/best.pt",
                    "--ot_ckpt", f"{oti_glob}/best_object_trans.pt",
                    "--velocity_contact_arch", "imuhoi", "--object_trans_arch", "imuhoi",
                    "--simulate_imu_noise", "--simulate_imu_noise_seed", "42", "--seed", "42",
                    "--num_workers", "2", "--online_batch_size", "48", "--per_joint_rot_error",
                    "--output_json", f"{ev_out}/eval.json",
                    "--sequence_records_json", f"{ev_out}/records.json",
                ],
                "done_globs": [f"{ev_out}/eval.json", f"{ev_out}/records.json"],
            })
            imuhoi_sync.extend([f"{ev_out}/eval.json", f"{ev_out}/records.json"])

        add_job(
            jid=f"u_{noise}_imuhoi",
            phase=1,
            priority=12,
            group="unified",
            dataset="all5",
            env=u_env_train,
            steps=imuhoi_steps,
            requires=[*all_seg_gates, done_marker(f"u_{noise}_hp"), f"{hp_glob}/best.pt"],
            sync_globs=imuhoi_sync,
        )

    # =========================================================================
    # GROUP 1: Module A (GP-Paper OT Ablations & Module Swaps + Table 4/S1 Dumps)
    # Ordered LPT by dataset epoch budget: imhd -> pahoi -> hodome -> behave -> omomo
    # =========================================================================
    gp_env = {"IMUHOI_NOISE_MODEL": "gp_paper", "IMUHOI_UNIFIED_BALANCED": "0"}
    lpt_datasets = ("imhd", "pahoi", "hodome", "behave", "omomo")

    for ds_rank, ds in enumerate(lpt_datasets):
        ep = str(EPOCHS[ds])
        ds_common = ["--seed", "42", "--train_datasets", ds, "--num_workers", "2", "--simulate_imu_noise", "--epochs", ep]
        hp_c21 = c21_ckpt(ds, "hp", "human_pose_*/best.pt")
        vco_c21 = c21_ckpt(ds, "vc_ours", "velocity_contact_v5_*/best.pt")
        vci_c21 = c21_ckpt(ds, "vc_imuhoi", "velocity_contact_IMUHOI_*/best.pt")

        for v_idx, variant in enumerate(("imuhoivc", "ourvc_imuhoiot", "wo_fusion", "wo_state")):
            jid = f"abla_{ds}_{variant}"
            save_dir = f"{CAMP}/abla/{ds}/{variant}"
            cfg_d = relocate(yaml.safe_load(ABLA_CONFIGS[variant][ds].read_text()))
            cfg_d["save_dir"] = save_dir
            cfg_rel = write_colab_cfg(jid, cfg_d)
            suf = f"{ds}_{variant}_gppaper"

            if variant == "imuhoivc":
                vc_arch, ot_arch = "imuhoi", "v2"
                vc_in = vci_c21
                ot_glob = f"{save_dir}/object_trans_v2_vc_IMUHOI_*_{suf}"
                done_train = [f"{ot_glob}/final_joint.pt", f"{ot_glob}/final_velocity_contact.pt", f"{ot_glob}/final_object_trans.pt"]
                eval_hp, eval_vc, eval_ot = hp_c21, f"{ot_glob}/final_velocity_contact.pt", f"{ot_glob}/final_object_trans.pt"
            elif variant == "ourvc_imuhoiot":
                vc_arch, ot_arch = "v5", "imuhoi"
                vc_in = vco_c21
                ot_glob = f"{save_dir}/object_trans_IMUHOI_*_{suf}"
                done_train = [f"{ot_glob}/final_joint.pt", f"{ot_glob}/best_human_pose.pt", f"{ot_glob}/best_object_trans.pt"]
                eval_hp, eval_vc, eval_ot = f"{ot_glob}/best_human_pose.pt", vco_c21, f"{ot_glob}/best_object_trans.pt"
            else:
                vc_arch, ot_arch = "v5", "v2"
                vc_in = vco_c21
                ot_glob = f"{save_dir}/object_trans_v2_*_{suf}"
                done_train = [f"{ot_glob}/final_joint.pt", f"{ot_glob}/final_velocity_contact.pt", f"{ot_glob}/final_object_trans.pt"]
                eval_hp, eval_vc, eval_ot = hp_c21, f"{ot_glob}/final_velocity_contact.pt", f"{ot_glob}/final_object_trans.pt"

            ev_out = f"{CAMP}/evals/abla/{variant}/{ds}"
            steps = [
                {
                    "name": "ot_train",
                    "expect_glob": ot_glob,
                    "cmd": [
                        "train/rnn/train_object_trans.py", "--cfg", cfg_rel, "--save_dir", save_dir,
                        "--run_suffix", suf, *ds_common, "--joint_train",
                        "--velocity_contact_arch", vc_arch, "--object_trans_arch", ot_arch,
                        "--hp_ckpt", hp_c21, "--vc_ckpt", vc_in,
                    ],
                    "done_globs": done_train,
                },
                {
                    "name": "eval",
                    "cmd": [
                        "eval_batch_online.py", "--config", cfg_rel, "--dataset", ds,
                        "--hp_ckpt", eval_hp, "--vc_ckpt", eval_vc, "--ot_ckpt", eval_ot,
                        "--velocity_contact_arch", vc_arch, "--object_trans_arch", ot_arch,
                        "--simulate_imu_noise", "--simulate_imu_noise_seed", "42", "--seed", "42",
                        "--num_workers", "2", "--online_batch_size", "48", "--per_joint_rot_error",
                        "--output_json", f"{ev_out}/eval.json",
                        "--sequence_records_json", f"{ev_out}/records.json",
                        "--frame_errors_npz", f"{ev_out}/frames.npz",
                    ],
                    "done_globs": [f"{ev_out}/eval.json", f"{ev_out}/records.json", f"{ev_out}/frames.npz"],
                },
            ]
            sync = [
                f"{ot_glob}/best*.pt", f"{ot_glob}/final*.pt", f"{ot_glob}/config.yaml",
                f"{ev_out}/eval.json", f"{ev_out}/records.json", f"{ev_out}/frames.npz",
            ]
            if variant == "imuhoivc":
                pr_out = f"{CAMP}/evals/probs/imuhoivc/{ds}"
                steps.append({
                    "name": "probs",
                    "cmd": [
                        "scripts/vc_probe/dump_vc_features.py", "--feature_dir", f"{pr_out}/probs",
                        "--probs_only", "--",
                        "--config", cfg_rel, "--dataset", ds,
                        "--hp_ckpt", eval_hp, "--vc_ckpt", eval_vc, "--ot_ckpt", eval_ot,
                        "--velocity_contact_arch", "imuhoi", "--object_trans_arch", "v2",
                        "--simulate_imu_noise", "--simulate_imu_noise_seed", "42", "--seed", "42",
                        "--num_workers", "2", "--online_batch_size", "48", "--per_joint_rot_error",
                        "--output_json", f"{pr_out}/eval.json",
                        "--sequence_records_json", f"{pr_out}/records.json",
                    ],
                    "done_globs": [f"{pr_out}/eval.json", f"{pr_out}/probs/*.pt"],
                })
                sync.extend([f"{pr_out}/eval.json", f"{pr_out}/records.json", f"{pr_out}/probs/*.pt"])

            add_job(
                jid=jid,
                phase=1,
                priority=20 + ds_rank,
                group="abla",
                dataset=ds,
                env=gp_env,
                steps=steps,
                requires=[*SEG_GATES[ds], hp_c21, vc_in],
                sync_globs=sync,
            )

    # Fast 2-min dump of C21 full probs + frames.npz for Table 4 & Table S1
    dump_steps = []
    dump_reqs = list(all_seg_gates)
    dump_sync = []
    for ds in DATASETS:
        hp_c21 = c21_ckpt(ds, "hp", "human_pose_*/best.pt")
        otf_vc_c21 = c21_ckpt(ds, "ot_full", "object_trans_v2_*/final_velocity_contact.pt")
        otf_ot_c21 = c21_ckpt(ds, "ot_full", "object_trans_v2_*/final_object_trans.pt")
        cfg_d = relocate(yaml.safe_load(BASE_CONFIGS[ds]["ot_full"].read_text()))
        cfg_rel = write_colab_cfg(f"c21_full_dump_{ds}", cfg_d)
        pr_out = f"{CAMP}/evals/probs/full/{ds}"
        dump_steps.append({
            "name": f"probs_frames_{ds}",
            "cmd": [
                "scripts/vc_probe/dump_vc_features.py", "--feature_dir", f"{pr_out}/probs",
                "--probs_only", "--",
                "--config", cfg_rel, "--dataset", ds,
                "--hp_ckpt", hp_c21, "--vc_ckpt", otf_vc_c21, "--ot_ckpt", otf_ot_c21,
                "--velocity_contact_arch", "v5", "--object_trans_arch", "v2",
                "--simulate_imu_noise", "--simulate_imu_noise_seed", "42", "--seed", "42",
                "--num_workers", "2", "--online_batch_size", "48", "--per_joint_rot_error",
                "--output_json", f"{pr_out}/eval.json",
                "--sequence_records_json", f"{pr_out}/records.json",
                "--frame_errors_npz", f"{pr_out}/frames.npz",
            ],
            "done_globs": [f"{pr_out}/eval.json", f"{pr_out}/frames.npz", f"{pr_out}/probs/*.pt"],
        })
        dump_reqs.extend([hp_c21, otf_vc_c21, otf_ot_c21])
        dump_sync.extend([f"{pr_out}/eval.json", f"{pr_out}/records.json", f"{pr_out}/frames.npz", f"{pr_out}/probs/*.pt"])

    add_job(
        jid="vc_panel_dumps_full",
        phase=1,
        priority=26,
        group="abla",
        dataset="all5",
        env=gp_env,
        steps=dump_steps,
        requires=dump_reqs,
        sync_globs=dump_sync,
    )

    # =========================================================================
    # GROUP 2: Module B (GP-Paper Plug-in Backbones — 4 methods x 5 datasets)
    # =========================================================================
    for ds_rank, ds in enumerate(lpt_datasets):
        ep = str(EPOCHS[ds])
        ds_common = ["--seed", "42", "--train_datasets", ds, "--num_workers", "2", "--simulate_imu_noise", "--epochs", ep]
        for m_rank, m in enumerate(PLUG_METHODS):
            jid = f"plug_{ds}_{m}"
            c21_comp_ckpt = f"{C21_REL}/comparisons/{ds}/{m}/selected.pt"
            assert (WS / c21_comp_ckpt).is_file(), f"Missing {c21_comp_ckpt}"
            cache_dir = f"{CAMP}/plugin/cache/{ds}/{m}"
            proot = f"{CAMP}/plugin/train/{ds}/{m}"

            vc_d = relocate(yaml.safe_load(BASE_CONFIGS[ds]["vc_ours"].read_text()))
            vc_d["save_dir"] = f"{proot}/vc"
            vc_d["external_hp_method"] = m
            vc_d["external_hp_cache_dir"] = cache_dir
            vc_rel = write_colab_cfg(f"plug_{ds}_{m}_vc", vc_d)
            vc_suf = f"{ds}_vc_hpplug_{m}_gppaper"
            vc_glob = f"{proot}/vc/velocity_contact_v5_*_{vc_suf}"

            ot_d = relocate(yaml.safe_load(BASE_CONFIGS[ds]["ot_full"].read_text()))
            ot_d["save_dir"] = f"{proot}/ot"
            ot_d["external_hp_method"] = m
            ot_d["external_hp_cache_dir"] = cache_dir
            ot_rel = write_colab_cfg(f"plug_{ds}_{m}_ot", ot_d)
            ot_suf = f"{ds}_ot_hpplug_{m}_gppaper"
            ot_glob = f"{proot}/ot/object_trans_v2_*_{ot_suf}"

            ev_out = f"{CAMP}/evals/plugin/{ds}/{m}"
            p_steps = [
                {
                    "name": "hp_cache",
                    "cmd": [
                        "scripts/hp_plugin/build_hp_cache.py", "--dataset", ds, "--method", m,
                        "--cache_dir", cache_dir, "--checkpoint", c21_comp_ckpt,
                        "--cfg", vc_rel, "--comparison_cfg", rnn_cfg_rel, "--physics_workers", "12",
                    ],
                    "done_globs": [f"{cache_dir}/manifest.json"],
                },
                {
                    "name": "vc_train",
                    "expect_glob": vc_glob,
                    "cmd": [
                        "train/rnn/train_velocity_contact.py", "--cfg", vc_rel, "--save_dir", f"{proot}/vc",
                        "--run_suffix", vc_suf, *ds_common, "--velocity_contact_arch", "v5",
                        "--hp_ckpt", f"{cache_dir}/manifest.json",
                    ],
                    "done_globs": [f"{vc_glob}/final.pt", f"{vc_glob}/best.pt"],
                },
                {
                    "name": "ot_train",
                    "expect_glob": ot_glob,
                    "cmd": [
                        "train/rnn/train_object_trans.py", "--cfg", ot_rel, "--save_dir", f"{proot}/ot",
                        "--run_suffix", ot_suf, *ds_common, "--joint_train",
                        "--velocity_contact_arch", "v5", "--object_trans_arch", "v2",
                        "--hp_ckpt", f"{cache_dir}/manifest.json", "--vc_ckpt", f"{vc_glob}/best.pt",
                    ],
                    "done_globs": [f"{ot_glob}/final_joint.pt", f"{ot_glob}/final_velocity_contact.pt", f"{ot_glob}/final_object_trans.pt"],
                },
                {
                    "name": "eval_final",
                    "cmd": [
                        "eval_batch_online.py", "--config", ot_rel, "--dataset", ds,
                        "--hp_ckpt", f"{cache_dir}/manifest.json",
                        "--vc_ckpt", f"{ot_glob}/final_velocity_contact.pt",
                        "--ot_ckpt", f"{ot_glob}/final_object_trans.pt",
                        "--velocity_contact_arch", "v5", "--object_trans_arch", "v2",
                        "--simulate_imu_noise", "--simulate_imu_noise_seed", "42", "--seed", "42",
                        "--num_workers", "2", "--online_batch_size", "48", "--per_joint_rot_error",
                        "--output_json", f"{ev_out}/eval_final.json",
                        "--sequence_records_json", f"{ev_out}/records_final.json",
                    ],
                    "done_globs": [f"{ev_out}/eval_final.json", f"{ev_out}/records_final.json"],
                },
            ]
            p_sync = [
                f"{cache_dir}/manifest.json",
                f"{vc_glob}/best.pt", f"{vc_glob}/final.pt", f"{vc_glob}/config.yaml",
                f"{ot_glob}/best*.pt", f"{ot_glob}/final*.pt", f"{ot_glob}/config.yaml",
                f"{ev_out}/eval_final.json", f"{ev_out}/records_final.json",
            ]
            add_job(
                jid=jid,
                phase=1,
                priority=30 + ds_rank * 4 + m_rank,
                group="plugin",
                dataset=ds,
                env=gp_env,
                steps=p_steps,
                requires=[*SEG_GATES[ds], c21_comp_ckpt],
                sync_globs=p_sync,
            )

    # =========================================================================
    # GROUP 3 (PHASE 2): Module C (GP-Paper LSTM vs Mamba-2 x Window W)
    # Ordered LPT: mamba2 first, largest W first, longest dataset first
    # =========================================================================
    ctx_base = {
        "hp": relocate(yaml.safe_load(BASE_CONFIGS["behave"]["hp"].read_text())),
        "vc": relocate(yaml.safe_load(BASE_CONFIGS["behave"]["vc_ours"].read_text())),
        "ot": relocate(yaml.safe_load(BASE_CONFIGS["behave"]["ot_full"].read_text())),
    }
    ctx_order = []
    for core in ("mamba2", "lstm"):
        for ds in ("imhd", "pahoi", "hodome", "behave", "omomo"):
            for w in CTX_SPECS[ds]["windows"]:
                ctx_order.append((ds, core, w))

    for idx_c, (ds, core, w) in enumerate(ctx_order):
        spec = CTX_SPECS[ds]
        n_valid = count_valid_split_seqs(ds, spec["train_path"], w) if ds == "behave" else 0
        cell_name = f"{ds}_{core}_w{w}"
        jid = f"ctx_{cell_name}"
        croot = f"{CAMP}/ctx/{cell_name}"
        ep = str(EPOCHS[ds])
        ds_common = ["--seed", "42", "--train_datasets", ds, "--num_workers", "2", "--simulate_imu_noise", "--epochs", ep]

        stage_cfgs = {}
        for stg in ("hp", "vc", "ot"):
            cfg_d = copy.deepcopy(ctx_base[stg])
            if spec["schedule"] is not None:
                pub = relocate(yaml.safe_load(spec["schedule"][stg].read_text()))
                for k in CTX_SCHEDULE_KEYS:
                    if k in pub:
                        cfg_d[k] = pub[k]
                    else:
                        cfg_d.pop(k, None)
                assert cfg_d["train_datasets"] == [ds], cfg_d["train_datasets"]
            batch = spec["reference_batch"][stg] * 60 // w
            steps_ep = spec["steps_per_epoch"]
            cfg_d["save_dir"] = f"{croot}/{stg}"
            cfg_d["recurrent_core"] = core
            if core == "mamba2":
                cfg_d["mamba2"] = dict(MAMBA2_CFG)
                cfg_d["ot_scan_checkpoint_frames"] = 10
            cfg_d["datasets"] = copy.deepcopy(CANONICAL_DATASETS_BLOCK)
            d_entry = cfg_d["datasets"][ds]
            d_entry["train_path"] = spec["train_path"]
            d_entry["test_path"] = spec["test_path"]
            d_entry["debug_path"] = spec["train_path"]
            d_entry["full_sequence_test_path"] = spec["test_path"]
            cfg_d["train_window_sampling"] = "length"
            cfg_d["test_window_tile_frames"] = spec["validation_tile_frames"]
            cfg_d["train"]["window"] = w
            cfg_d["test"]["window"] = w
            cfg_d["batch_size"] = batch
            if ds == "behave":
                wps = math.ceil(steps_ep * batch / n_valid)
                assert (wps * n_valid) // batch == steps_ep
                cfg_d["windows_per_sequence"] = wps
                cfg_d.pop("train_windows_per_epoch", None)
            else:
                cfg_d["windows_per_sequence"] = 1
                cfg_d["train_windows_per_epoch"] = steps_ep * batch
            cfg_d["lr"] = 0.002
            cfg_d["hp_gradient_clip"] = 1.0
            stage_cfgs[stg] = write_colab_cfg(f"{jid}_{stg}", cfg_d)

        hp_suf = f"{cell_name}_hp"
        vc_suf = f"{cell_name}_vc"
        ot_suf = f"{cell_name}_ot"
        hp_glob = f"{croot}/hp/human_pose_*_{hp_suf}"
        vc_glob = f"{croot}/vc/velocity_contact_v5_*_{vc_suf}"
        ot_glob = f"{croot}/ot/object_trans_v2_*_{ot_suf}"

        c_steps = [
            {
                "name": "hp",
                "expect_glob": hp_glob,
                "cmd": ["train/rnn/train_human_pose.py", "--cfg", stage_cfgs["hp"], "--save_dir", f"{croot}/hp", "--run_suffix", hp_suf, *ds_common],
                "done_globs": [f"{hp_glob}/final.pt", f"{hp_glob}/best.pt"],
            },
            {
                "name": "vc",
                "expect_glob": vc_glob,
                "cmd": [
                    "train/rnn/train_velocity_contact.py", "--cfg", stage_cfgs["vc"], "--save_dir", f"{croot}/vc",
                    "--run_suffix", vc_suf, *ds_common, "--velocity_contact_arch", "v5", "--hp_ckpt", f"{hp_glob}/best.pt",
                ],
                "done_globs": [f"{vc_glob}/final.pt", f"{vc_glob}/best.pt"],
            },
            {
                "name": "ot",
                "expect_glob": ot_glob,
                "cmd": [
                    "train/rnn/train_object_trans.py", "--cfg", stage_cfgs["ot"], "--save_dir", f"{croot}/ot",
                    "--run_suffix", ot_suf, *ds_common, "--joint_train", "--velocity_contact_arch", "v5",
                    "--object_trans_arch", "v2", "--hp_ckpt", f"{hp_glob}/best.pt", "--vc_ckpt", f"{vc_glob}/best.pt",
                ],
                "done_globs": [f"{ot_glob}/final_joint.pt", f"{ot_glob}/final_velocity_contact.pt", f"{ot_glob}/final_object_trans.pt"],
            },
        ]
        c_sync = [
            f"{hp_glob}/best.pt", f"{hp_glob}/final.pt", f"{hp_glob}/config.yaml",
            f"{vc_glob}/best.pt", f"{vc_glob}/final.pt", f"{vc_glob}/config.yaml",
            f"{ot_glob}/best*.pt", f"{ot_glob}/final*.pt", f"{ot_glob}/config.yaml",
        ]
        ev_out = f"{CAMP}/evals/ctx/{cell_name}"
        for ckpt_tag in ("final", "best"):
            c_steps.append({
                "name": f"eval_{ckpt_tag}",
                "cmd": [
                    "eval_batch_online.py", "--config", stage_cfgs["ot"], "--dataset", ds,
                    "--hp_ckpt", f"{hp_glob}/best.pt",
                    "--vc_ckpt", f"{ot_glob}/{ckpt_tag}_velocity_contact.pt",
                    "--ot_ckpt", f"{ot_glob}/{ckpt_tag}_object_trans.pt",
                    "--velocity_contact_arch", "v5", "--object_trans_arch", "v2",
                    "--simulate_imu_noise", "--simulate_imu_noise_seed", "42", "--seed", "42",
                    "--num_workers", "2", "--online_batch_size", "48", "--per_joint_rot_error",
                    "--output_json", f"{ev_out}/eval_{ds}_{ckpt_tag}.json",
                    "--sequence_records_json", f"{ev_out}/eval_{ds}_{ckpt_tag}_records.json",
                    "--frame_errors_npz", f"{ev_out}/eval_{ds}_{ckpt_tag}_frames.npz",
                ],
                "done_globs": [
                    f"{ev_out}/eval_{ds}_{ckpt_tag}.json",
                    f"{ev_out}/eval_{ds}_{ckpt_tag}_records.json",
                    f"{ev_out}/eval_{ds}_{ckpt_tag}_frames.npz",
                ],
            })
            c_sync.extend([
                f"{ev_out}/eval_{ds}_{ckpt_tag}.json",
                f"{ev_out}/eval_{ds}_{ckpt_tag}_records.json",
                f"{ev_out}/eval_{ds}_{ckpt_tag}_frames.npz",
            ])

        add_job(
            jid=jid,
            phase=2,
            priority=100 + idx_c,
            group="ctx",
            dataset=ds,
            env=gp_env,
            steps=c_steps,
            requires=list(SPLIT_GATES[ds]),
            sync_globs=c_sync,
        )

    jobs.sort(key=lambda j: (j["priority"], j["id"]))
    master_out = WS / CAMP / "queue/jobs_master.json"
    master_out.write_text(json.dumps(jobs, indent=2) + "\n")

    by_group: dict[str, int] = {}
    for j in jobs:
        by_group[j["group"]] = by_group.get(j["group"], 0) + 1
    print(f"Generated {len(jobs)} jobs -> {master_out}")
    print(f"Group breakdown: {by_group}")


if __name__ == "__main__":
    main()
