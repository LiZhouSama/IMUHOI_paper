#!/usr/bin/env python3
"""Generate Colab DAG job files (jobs_tp1.json, jobs_tp2.json, jobs_tp3.json)
and frozen-HP staging manifest for the TPAMI 2026-12-14 campaign.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
OUT_DIR = ROOT / "outputs/IMUHOI++/tpami_rebuttal_20261214/colab"
COLAB_WS = "/content/IMUHOI"
COLAB_CAMP = "outputs/IMUHOI++/tpami_rebuttal_20261214/colab"

FROZEN_HP_LOCAL = {
    "omomo": str(ROOT / "outputs/IMUHOI++/RNN_cano/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt"),
    "behave": str(ROOT / "outputs/IMUHOI++/RNN_cano/behave_full_trust_20260911/hp/human_pose_09111505_behave_hp_20260911/best.pt"),
    "hodome": str(ROOT / "outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/hp/human_pose_10101550_hodome_hp_remaining3_20261010/best.pt"),
    "pahoi": str(ROOT / "outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/hp/human_pose_10100950_pahoi_hp_remaining3_20261010/best.pt"),
    "imhd": str(IMHDFIX / "outputs/imhdfix_20261202/inputs/hp_imhd/best.pt"),
}


def py_cmd(args_list: list[str]) -> str:
    return "python3 scripts/tpami_20261214/run_colab_job.py " + " ".join(args_list)


def add_vc_ablation_pipeline(
    jobs: list[dict],
    *,
    ds: str,
    vc_variant: str,
    train_path: str,
    test_path: str,
    eval_path: str,
) -> None:
    exp = f"vc_{vc_variant}_{ds}"
    base_dir = f"{COLAB_CAMP}/runs/{exp}"
    hp_ckpt = f"inputs/frozen_hp/hp_{ds}.pt"
    vc_dir = f"{base_dir}/vc"
    ot_dir = f"{base_dir}/ot"
    jt_dir = f"{base_dir}/joint"
    ev_dir = f"{base_dir}/eval"

    # Stage II VC
    jobs.append({
        "id": f"{exp}__vc",
        "requires": [hp_ckpt],
        "success": [f"{vc_dir}/final.pt", f"{vc_dir}/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", exp,
            "--dataset_key", ds,
            "--ds_name", ds,
            "--method", "imuhoipp_se2",
            "--vc_variant", vc_variant,
            "--phase", "vc",
            "--save_dir", vc_dir,
            "--train_path", train_path,
            "--test_path", test_path,
            "--eval_path", eval_path,
            "--hp_ckpt", hp_ckpt,
        ]),
    })
    # Stage III OT (SE(2))
    jobs.append({
        "id": f"{exp}__ot",
        "requires": [f"{COLAB_CAMP}/state/{exp}__vc.done", f"{vc_dir}/final.pt"],
        "success": [f"{ot_dir}/final.pt", f"{ot_dir}/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", exp,
            "--dataset_key", ds,
            "--ds_name", ds,
            "--method", "imuhoipp_se2",
            "--vc_variant", vc_variant,
            "--phase", "ot",
            "--save_dir", ot_dir,
            "--train_path", train_path,
            "--test_path", test_path,
            "--eval_path", eval_path,
            "--hp_ckpt", hp_ckpt,
            "--vc_ckpt", f"{vc_dir}/final.pt",
        ]),
    })
    # Stage IV Joint (VC+OT, HP frozen, SE(2))
    jobs.append({
        "id": f"{exp}__joint",
        "requires": [f"{COLAB_CAMP}/state/{exp}__ot.done", f"{ot_dir}/final.pt"],
        "success": [f"{jt_dir}/final_object_trans.pt", f"{jt_dir}/final_velocity_contact.pt", f"{jt_dir}/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", exp,
            "--dataset_key", ds,
            "--ds_name", ds,
            "--method", "imuhoipp_se2",
            "--vc_variant", vc_variant,
            "--phase", "joint",
            "--save_dir", jt_dir,
            "--train_path", train_path,
            "--test_path", test_path,
            "--eval_path", eval_path,
            "--hp_ckpt", hp_ckpt,
            "--vc_ckpt", f"{vc_dir}/final.pt",
            "--ot_ckpt", f"{ot_dir}/final.pt",
        ]),
    })
    # Online eval + per-frame contact probs dump
    jobs.append({
        "id": f"{exp}__eval",
        "requires": [f"{COLAB_CAMP}/state/{exp}__joint.done", f"{jt_dir}/final_object_trans.pt"],
        "success": [f"{ev_dir}/eval.json", f"{ev_dir}/frames.npz", f"{ev_dir}/eval.done"],
        "cmd": py_cmd([
            "--job_type", "eval_online",
            "--exp_name", exp,
            "--dataset_key", ds,
            "--ds_name", ds,
            "--method", "imuhoipp_se2",
            "--vc_variant", vc_variant,
            "--save_dir", ev_dir,
            "--train_path", train_path,
            "--test_path", test_path,
            "--eval_path", eval_path,
            "--hp_ckpt", hp_ckpt,
            "--vc_ckpt", f"{jt_dir}/final_velocity_contact.pt",
            "--ot_ckpt", f"{jt_dir}/final_object_trans.pt",
            "--save_probs",
        ]),
    })


def build_tp1_jobs() -> list[dict]:
    """VM1 (OMOMO): OMOMO isolated cross-subject/cross-object + OMOMO VC ablations (direct, npnc)."""
    jobs: list[dict] = []
    iso_tr = "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/omomo_iso/train"
    iso_te = "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/omomo_iso/test"
    iso_scale = str(round(23.0 / 21.0, 6))  # 4335*4//800 = 21 steps/epoch -> 329 epochs, 110 joint
    hp_dir = f"{COLAB_CAMP}/runs/omomo_iso_shared/hp"

    # 1. Shared HP on OMOMO isolated split
    jobs.append({
        "id": "omomo_iso__hp",
        "requires": [],
        "success": [f"{hp_dir}/final.pt", f"{hp_dir}/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", "omomo_iso_shared",
            "--dataset_key", "omomo_iso",
            "--ds_name", "omomo",
            "--method", "imuhoipp_se2",
            "--vc_variant", "full",
            "--phase", "hp",
            "--save_dir", hp_dir,
            "--train_path", iso_tr,
            "--test_path", iso_te,
            "--eval_path", iso_te,
            "--scale", iso_scale,
        ]),
    })

    # 2. IMU-HOI (frozen HP) on OMOMO isolated split (VC can start immediately in parallel with HP!)
    imu_base = f"{COLAB_CAMP}/runs/omomo_iso_imuhoi_frozen"
    jobs.append({
        "id": "omomo_iso_imuhoi__vc",
        "requires": [],
        "success": [f"{imu_base}/vc/final.pt", f"{imu_base}/vc/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", "omomo_iso_imuhoi_frozen",
            "--dataset_key", "omomo_iso",
            "--ds_name", "omomo",
            "--method", "imuhoi_frozen",
            "--vc_variant", "full",
            "--phase", "vc",
            "--save_dir", f"{imu_base}/vc",
            "--train_path", iso_tr,
            "--test_path", iso_te,
            "--eval_path", iso_te,
            "--scale", iso_scale,
        ]),
    })

    # 3. OMOMO VC internal ablations (can start immediately in parallel!)
    om_tr = "process/IMUHOI++cano/processed_split_data_OMOMO_full/train"
    om_te = "process/IMUHOI++cano/processed_split_data_OMOMO_full/test"
    add_vc_ablation_pipeline(jobs, ds="omomo", vc_variant="direct", train_path=om_tr, test_path=om_te, eval_path=om_te)
    add_vc_ablation_pipeline(jobs, ds="omomo", vc_variant="npnc", train_path=om_tr, test_path=om_te, eval_path=om_te)

    # 4. IMU-HOI (frozen HP) OT Stage III ONLY (HP & VC frozen, final.pt) + 4 eval strata
    jobs.append({
        "id": "omomo_iso_imuhoi__ot",
        "requires": [f"{COLAB_CAMP}/state/omomo_iso__hp.done", f"{COLAB_CAMP}/state/omomo_iso_imuhoi__vc.done"],
        "success": [f"{imu_base}/ot/final.pt", f"{imu_base}/ot/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", "omomo_iso_imuhoi_frozen",
            "--dataset_key", "omomo_iso",
            "--ds_name", "omomo",
            "--method", "imuhoi_frozen",
            "--vc_variant", "full",
            "--phase", "ot",
            "--save_dir", f"{imu_base}/ot",
            "--train_path", iso_tr,
            "--test_path", iso_te,
            "--eval_path", iso_te,
            "--hp_ckpt", f"{hp_dir}/final.pt",
            "--vc_ckpt", f"{imu_base}/vc/final.pt",
            "--scale", iso_scale,
        ]),
    })
    for stratum, subdir in [
        ("all", "test"),
        ("unseen_sub", "test_unseen_sub"),
        ("unseen_obj", "test_unseen_obj"),
        ("unseen_both", "test_unseen_both"),
    ]:
        ev_dir = f"{imu_base}/eval_{stratum}"
        ev_path = f"outputs/IMUHOI++/tpami_rebuttal_20261214/splits/omomo_iso/{subdir}"
        jobs.append({
            "id": f"omomo_iso_imuhoi__eval_{stratum}",
            "requires": [f"{COLAB_CAMP}/state/omomo_iso_imuhoi__ot.done"],
            "success": [f"{ev_dir}/eval.json", f"{ev_dir}/eval.done"],
            "cmd": py_cmd([
                "--job_type", "eval_online",
                "--exp_name", f"omomo_iso_imuhoi_{stratum}",
                "--dataset_key", "omomo_iso",
                "--ds_name", "omomo",
                "--method", "imuhoi_frozen",
                "--vc_variant", "full",
                "--save_dir", ev_dir,
                "--train_path", iso_tr,
                "--test_path", ev_path,
                "--eval_path", ev_path,
                "--hp_ckpt", f"{hp_dir}/final.pt",
                "--vc_ckpt", f"{imu_base}/vc/final.pt",
                "--ot_ckpt", f"{imu_base}/ot/final.pt",
                "--scale", iso_scale,
            ]),
        })

    # 5. IMU-HOI++ (SE(2), final.pt) on OMOMO isolated split
    ours_base = f"{COLAB_CAMP}/runs/omomo_iso_imuhoipp_se2"
    jobs.append({
        "id": "omomo_iso_ours__vc",
        "requires": [f"{COLAB_CAMP}/state/omomo_iso__hp.done"],
        "success": [f"{ours_base}/vc/final.pt", f"{ours_base}/vc/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", "omomo_iso_imuhoipp_se2",
            "--dataset_key", "omomo_iso",
            "--ds_name", "omomo",
            "--method", "imuhoipp_se2",
            "--vc_variant", "full",
            "--phase", "vc",
            "--save_dir", f"{ours_base}/vc",
            "--train_path", iso_tr,
            "--test_path", iso_te,
            "--eval_path", iso_te,
            "--hp_ckpt", f"{hp_dir}/final.pt",
            "--scale", iso_scale,
        ]),
    })
    jobs.append({
        "id": "omomo_iso_ours__ot",
        "requires": [f"{COLAB_CAMP}/state/omomo_iso_ours__vc.done"],
        "success": [f"{ours_base}/ot/final.pt", f"{ours_base}/ot/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", "omomo_iso_imuhoipp_se2",
            "--dataset_key", "omomo_iso",
            "--ds_name", "omomo",
            "--method", "imuhoipp_se2",
            "--vc_variant", "full",
            "--phase", "ot",
            "--save_dir", f"{ours_base}/ot",
            "--train_path", iso_tr,
            "--test_path", iso_te,
            "--eval_path", iso_te,
            "--hp_ckpt", f"{hp_dir}/final.pt",
            "--vc_ckpt", f"{ours_base}/vc/final.pt",
            "--scale", iso_scale,
        ]),
    })
    jobs.append({
        "id": "omomo_iso_ours__joint",
        "requires": [f"{COLAB_CAMP}/state/omomo_iso_ours__ot.done"],
        "success": [f"{ours_base}/joint/final_object_trans.pt", f"{ours_base}/joint/final_velocity_contact.pt", f"{ours_base}/joint/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", "omomo_iso_imuhoipp_se2",
            "--dataset_key", "omomo_iso",
            "--ds_name", "omomo",
            "--method", "imuhoipp_se2",
            "--vc_variant", "full",
            "--phase", "joint",
            "--save_dir", f"{ours_base}/joint",
            "--train_path", iso_tr,
            "--test_path", iso_te,
            "--eval_path", iso_te,
            "--hp_ckpt", f"{hp_dir}/final.pt",
            "--vc_ckpt", f"{ours_base}/vc/final.pt",
            "--ot_ckpt", f"{ours_base}/ot/final.pt",
            "--scale", iso_scale,
        ]),
    })
    for stratum, subdir in [
        ("all", "test"),
        ("unseen_sub", "test_unseen_sub"),
        ("unseen_obj", "test_unseen_obj"),
        ("unseen_both", "test_unseen_both"),
    ]:
        ev_dir = f"{ours_base}/eval_{stratum}"
        ev_path = f"outputs/IMUHOI++/tpami_rebuttal_20261214/splits/omomo_iso/{subdir}"
        jobs.append({
            "id": f"omomo_iso_ours__eval_{stratum}",
            "requires": [f"{COLAB_CAMP}/state/omomo_iso_ours__joint.done"],
            "success": [f"{ev_dir}/eval.json", f"{ev_dir}/eval.done"],
            "cmd": py_cmd([
                "--job_type", "eval_online",
                "--exp_name", f"omomo_iso_ours_{stratum}",
                "--dataset_key", "omomo_iso",
                "--ds_name", "omomo",
                "--method", "imuhoipp_se2",
                "--vc_variant", "full",
                "--save_dir", ev_dir,
                "--train_path", iso_tr,
                "--test_path", ev_path,
                "--eval_path", ev_path,
                "--hp_ckpt", f"{hp_dir}/final.pt",
                "--vc_ckpt", f"{ours_base}/joint/final_velocity_contact.pt",
                "--ot_ckpt", f"{ours_base}/joint/final_object_trans.pt",
                "--scale", iso_scale,
            ]),
        })
    return jobs


def build_tp2_jobs() -> list[dict]:
    """VM2 (BEHAVE): BEHAVE cross-subject (Sub07+08) + BEHAVE VC ablations (direct, npnc, nopose)."""
    jobs: list[dict] = []
    xs_tr = "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/behave_xsub/train_seg"
    xs_te = "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/behave_xsub/test_seg"
    xs_ev = "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/behave_xsub/test_full"
    xs_scale = str(round(986.0 / 300.0, 6))  # 1554*4//800 = 7 steps/epoch -> 986 epochs, 329 joint
    hp_dir = f"{COLAB_CAMP}/runs/behave_xsub_shared/hp"

    # 1. Shared HP on BEHAVE cross-subject
    jobs.append({
        "id": "behave_xsub__hp",
        "requires": [],
        "success": [f"{hp_dir}/final.pt", f"{hp_dir}/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", "behave_xsub_shared",
            "--dataset_key", "behave_xsub",
            "--ds_name", "behave",
            "--method", "imuhoipp_se2",
            "--vc_variant", "full",
            "--phase", "hp",
            "--save_dir", hp_dir,
            "--train_path", xs_tr,
            "--test_path", xs_te,
            "--eval_path", xs_ev,
            "--scale", xs_scale,
        ]),
    })

    # 2. IMU-HOI (frozen HP) VC on BEHAVE cross-subject (parallel with HP!)
    imu_base = f"{COLAB_CAMP}/runs/behave_xsub_imuhoi_frozen"
    jobs.append({
        "id": "behave_xsub_imuhoi__vc",
        "requires": [],
        "success": [f"{imu_base}/vc/final.pt", f"{imu_base}/vc/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", "behave_xsub_imuhoi_frozen",
            "--dataset_key", "behave_xsub",
            "--ds_name", "behave",
            "--method", "imuhoi_frozen",
            "--vc_variant", "full",
            "--phase", "vc",
            "--save_dir", f"{imu_base}/vc",
            "--train_path", xs_tr,
            "--test_path", xs_te,
            "--eval_path", xs_ev,
            "--scale", xs_scale,
        ]),
    })

    # 3. BEHAVE VC internal ablations (Scheme A direct + npnc, Scheme B nopose)
    bh_tr = "process/IMUHOI++cano/processed_seg_data_BEHAVE_full/train"
    bh_te = "process/IMUHOI++cano/processed_seg_data_BEHAVE_full/test"
    bh_ev = "process/IMUHOI++cano/processed_split_data_BEHAVE/test"
    add_vc_ablation_pipeline(jobs, ds="behave", vc_variant="direct", train_path=bh_tr, test_path=bh_te, eval_path=bh_ev)
    add_vc_ablation_pipeline(jobs, ds="behave", vc_variant="npnc", train_path=bh_tr, test_path=bh_te, eval_path=bh_ev)
    add_vc_ablation_pipeline(jobs, ds="behave", vc_variant="nopose", train_path=bh_tr, test_path=bh_te, eval_path=bh_ev)

    # 4. IMU-HOI (frozen HP) OT Stage III ONLY + eval on BEHAVE cross-subject
    jobs.append({
        "id": "behave_xsub_imuhoi__ot",
        "requires": [f"{COLAB_CAMP}/state/behave_xsub__hp.done", f"{COLAB_CAMP}/state/behave_xsub_imuhoi__vc.done"],
        "success": [f"{imu_base}/ot/final.pt", f"{imu_base}/ot/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", "behave_xsub_imuhoi_frozen",
            "--dataset_key", "behave_xsub",
            "--ds_name", "behave",
            "--method", "imuhoi_frozen",
            "--vc_variant", "full",
            "--phase", "ot",
            "--save_dir", f"{imu_base}/ot",
            "--train_path", xs_tr,
            "--test_path", xs_te,
            "--eval_path", xs_ev,
            "--hp_ckpt", f"{hp_dir}/final.pt",
            "--vc_ckpt", f"{imu_base}/vc/final.pt",
            "--scale", xs_scale,
        ]),
    })
    jobs.append({
        "id": "behave_xsub_imuhoi__eval",
        "requires": [f"{COLAB_CAMP}/state/behave_xsub_imuhoi__ot.done"],
        "success": [f"{imu_base}/eval/eval.json", f"{imu_base}/eval/eval.done"],
        "cmd": py_cmd([
            "--job_type", "eval_online",
            "--exp_name", "behave_xsub_imuhoi_frozen",
            "--dataset_key", "behave_xsub",
            "--ds_name", "behave",
            "--method", "imuhoi_frozen",
            "--vc_variant", "full",
            "--save_dir", f"{imu_base}/eval",
            "--train_path", xs_tr,
            "--test_path", xs_ev,
            "--eval_path", xs_ev,
            "--hp_ckpt", f"{hp_dir}/final.pt",
            "--vc_ckpt", f"{imu_base}/vc/final.pt",
            "--ot_ckpt", f"{imu_base}/ot/final.pt",
            "--scale", xs_scale,
        ]),
    })

    # 5. IMU-HOI++ (SE(2), final.pt) on BEHAVE cross-subject
    ours_base = f"{COLAB_CAMP}/runs/behave_xsub_imuhoipp_se2"
    jobs.append({
        "id": "behave_xsub_ours__vc",
        "requires": [f"{COLAB_CAMP}/state/behave_xsub__hp.done"],
        "success": [f"{ours_base}/vc/final.pt", f"{ours_base}/vc/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", "behave_xsub_imuhoipp_se2",
            "--dataset_key", "behave_xsub",
            "--ds_name", "behave",
            "--method", "imuhoipp_se2",
            "--vc_variant", "full",
            "--phase", "vc",
            "--save_dir", f"{ours_base}/vc",
            "--train_path", xs_tr,
            "--test_path", xs_te,
            "--eval_path", xs_ev,
            "--hp_ckpt", f"{hp_dir}/final.pt",
            "--scale", xs_scale,
        ]),
    })
    jobs.append({
        "id": "behave_xsub_ours__ot",
        "requires": [f"{COLAB_CAMP}/state/behave_xsub_ours__vc.done"],
        "success": [f"{ours_base}/ot/final.pt", f"{ours_base}/ot/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", "behave_xsub_imuhoipp_se2",
            "--dataset_key", "behave_xsub",
            "--ds_name", "behave",
            "--method", "imuhoipp_se2",
            "--vc_variant", "full",
            "--phase", "ot",
            "--save_dir", f"{ours_base}/ot",
            "--train_path", xs_tr,
            "--test_path", xs_te,
            "--eval_path", xs_ev,
            "--hp_ckpt", f"{hp_dir}/final.pt",
            "--vc_ckpt", f"{ours_base}/vc/final.pt",
            "--scale", xs_scale,
        ]),
    })
    jobs.append({
        "id": "behave_xsub_ours__joint",
        "requires": [f"{COLAB_CAMP}/state/behave_xsub_ours__ot.done"],
        "success": [f"{ours_base}/joint/final_object_trans.pt", f"{ours_base}/joint/final_velocity_contact.pt", f"{ours_base}/joint/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", "behave_xsub_imuhoipp_se2",
            "--dataset_key", "behave_xsub",
            "--ds_name", "behave",
            "--method", "imuhoipp_se2",
            "--vc_variant", "full",
            "--phase", "joint",
            "--save_dir", f"{ours_base}/joint",
            "--train_path", xs_tr,
            "--test_path", xs_te,
            "--eval_path", xs_ev,
            "--hp_ckpt", f"{hp_dir}/final.pt",
            "--vc_ckpt", f"{ours_base}/vc/final.pt",
            "--ot_ckpt", f"{ours_base}/ot/final.pt",
            "--scale", xs_scale,
        ]),
    })
    jobs.append({
        "id": "behave_xsub_ours__eval",
        "requires": [f"{COLAB_CAMP}/state/behave_xsub_ours__joint.done"],
        "success": [f"{ours_base}/eval/eval.json", f"{ours_base}/eval/eval.done"],
        "cmd": py_cmd([
            "--job_type", "eval_online",
            "--exp_name", "behave_xsub_imuhoipp_se2",
            "--dataset_key", "behave_xsub",
            "--ds_name", "behave",
            "--method", "imuhoipp_se2",
            "--vc_variant", "full",
            "--save_dir", f"{ours_base}/eval",
            "--train_path", xs_tr,
            "--test_path", xs_ev,
            "--eval_path", xs_ev,
            "--hp_ckpt", f"{hp_dir}/final.pt",
            "--vc_ckpt", f"{ours_base}/joint/final_velocity_contact.pt",
            "--ot_ckpt", f"{ours_base}/joint/final_object_trans.pt",
            "--scale", xs_scale,
        ]),
    })
    return jobs


def build_tp3_jobs() -> list[dict]:
    """VM3 (HODOME + IMHD2 + PAHOI): Scheme A VC internal ablations (direct, npnc)."""
    jobs: list[dict] = []
    specs = [
        (
            "hodome",
            "process/IMUHOI++cano/processed_seg_data_HODOME_full/train",
            "process/IMUHOI++cano/processed_seg_data_HODOME_full/test",
            "process/IMUHOI++cano/processed_split_data_HODOME/test",
        ),
        (
            "imhd",
            # Synthetic object IMU for training (from IMUHOI_imhdfix), REAL object IMU for eval (from IMUHOI)
            "process/IMUHOI++cano/processed_seg_data_IMHD_synth/train",
            "process/IMUHOI++cano/processed_seg_data_IMHD_synth/test",
            "process/IMUHOI++cano/processed_split_data_IMHD_real/test",
        ),
        (
            "pahoi",
            "process/IMUHOI++cano/processed_split_data_PAHOI_full/train",
            "process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
            "process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
        ),
    ]
    for ds, tr, te, ev in specs:
        for vc_variant in ("direct", "npnc"):
            add_vc_ablation_pipeline(jobs, ds=ds, vc_variant=vc_variant, train_path=tr, test_path=te, eval_path=ev)

    # Also train IMU-HOI (frozen HP) 4-branch on IMHD2 (synth->real) & PAHOI (post-fix),
    # which do not have valid up-to-date Stage-III 4-branch checkpoints locally.
    for ds, tr, te, ev in specs:
        if ds not in ("imhd", "pahoi"):
            continue
        exp = f"imuhoi4h_frozen_{ds}"
        base_dir = f"{COLAB_CAMP}/runs/{exp}"
        hp_ckpt = f"inputs/frozen_hp/hp_{ds}.pt"
        vc_ckpt = f"inputs/frozen_vc_imuhoi/vc_imuhoi_{ds}.pt"
        ot_dir = f"{base_dir}/ot"
        ev_dir = f"{base_dir}/eval"
        jobs.append({
            "id": f"{exp}__ot",
            "requires": [hp_ckpt, vc_ckpt],
            "success": [f"{ot_dir}/final.pt", f"{ot_dir}/stage.done"],
            "cmd": py_cmd([
                "--job_type", "train_stage",
                "--exp_name", exp,
                "--dataset_key", ds,
                "--ds_name", ds,
                "--method", "imuhoi4h_frozen",
                "--vc_variant", "full",
                "--phase", "ot",
                "--save_dir", ot_dir,
                "--train_path", tr,
                "--test_path", te,
                "--eval_path", ev,
                "--hp_ckpt", hp_ckpt,
                "--vc_ckpt", vc_ckpt,
            ]),
        })
        for tag in ("best", "final"):
            ev_sub = f"{ev_dir}_{tag}"
            jobs.append({
                "id": f"{exp}__eval_{tag}",
                "requires": [f"{COLAB_CAMP}/state/{exp}__ot.done", f"{ot_dir}/{tag}.pt"],
                "success": [f"{ev_sub}/eval.json", f"{ev_sub}/frames.npz", f"{ev_sub}/eval.done"],
                "cmd": py_cmd([
                    "--job_type", "eval_online",
                    "--exp_name", f"{exp}_{tag}",
                    "--dataset_key", ds,
                    "--ds_name", ds,
                    "--method", "imuhoi4h_frozen",
                    "--vc_variant", "full",
                    "--save_dir", ev_sub,
                    "--train_path", tr,
                    "--test_path", ev,
                    "--eval_path", ev,
                    "--hp_ckpt", hp_ckpt,
                    "--vc_ckpt", vc_ckpt,
                    "--ot_ckpt", f"{ot_dir}/{tag}.pt",
                ]),
            })
    return jobs


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, p in FROZEN_HP_LOCAL.items():
        if not Path(p).is_file():
            raise FileNotFoundError(f"Missing frozen HP for {k}: {p}")

    (OUT_DIR / "frozen_hp_manifest.json").write_text(json.dumps(FROZEN_HP_LOCAL, indent=2), encoding="utf-8")
    plans = {
        "tp1": build_tp1_jobs(),
        "tp2": build_tp2_jobs(),
        "tp3": build_tp3_jobs(),
    }
    for vm, jobs in plans.items():
        path = OUT_DIR / f"jobs_{vm}.json"
        path.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
        print(f"Wrote {path} ({len(jobs)} jobs)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
