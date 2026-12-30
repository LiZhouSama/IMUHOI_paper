#!/usr/bin/env python3
"""Generate Colab DAG job queues (jobs_p1c.json, jobs_p1b.json, jobs_p1a.json)
for the Plan 1 (2026-12-17) campaign.

VM Partition (heaviest queue gets strongest GPU first: p1c -> p1b -> p1a):
  - p1c: cvpr_imhd (W=120 B2-Gate) + main_imuhoi_{imhd,hodome,pahoi} + swap_ourvc_imuhoiot_{imhd,hodome}
  - p1b: cvpr_behave (W=120 B2-Gate) + main_imuhoi_behave + swap_ourvc_imuhoiot_behave + tab6_behave_xsub_imuhoi
  - p1a: cvpr_omomo (W=120 B2-Gate) + main_imuhoi_omomo + tab6_omomo_iso_imuhoi
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
OUT_DIR = ROOT / "outputs/IMUHOI++/plan1_20261217/colab"
COLAB_CAMP = "outputs/IMUHOI++/plan1_20261217/colab"


def py_cmd(args_list: list[str]) -> str:
    return "python3 scripts/plan1_20261217/run_plan1_job.py " + " ".join(args_list)


def add_cvpr_pipeline(
    jobs: list[dict],
    *,
    ds: str,
    train_path: str,
    test_path: str,
    eval_path: str,
    scale: str,
) -> None:
    exp = f"cvpr_w120_b2gate_{ds}"
    base = f"{COLAB_CAMP}/runs/{exp}"
    dkey = f"cvpr_{ds}"

    # Stage I HP (W=120, final.pt)
    jobs.append({
        "id": f"{exp}__hp",
        "requires": [],
        "success": [f"{base}/hp/final.pt", f"{base}/hp/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", exp,
            "--dataset_key", dkey,
            "--ds_name", ds,
            "--method", "cvpr_imuhoipp_b2gate",
            "--phase", "hp",
            "--save_dir", f"{base}/hp",
            "--train_path", train_path,
            "--test_path", test_path,
            "--eval_path", eval_path,
            "--scale", scale,
        ]),
    })
    # Stage II VC-v5ar (W=120, ZeroLeak final.pt)
    jobs.append({
        "id": f"{exp}__vc",
        "requires": [f"{COLAB_CAMP}/state/{exp}__hp.done", f"{base}/hp/final.pt"],
        "success": [f"{base}/vc/final.pt", f"{base}/vc/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", exp,
            "--dataset_key", dkey,
            "--ds_name", ds,
            "--method", "cvpr_imuhoipp_b2gate",
            "--phase", "vc",
            "--save_dir", f"{base}/vc",
            "--train_path", train_path,
            "--test_path", test_path,
            "--eval_path", eval_path,
            "--hp_ckpt", f"{base}/hp/final.pt",
            "--scale", scale,
        ]),
    })
    # Stage III OT-v2 + native Route B2-Gate 135D (W=120, final.pt)
    jobs.append({
        "id": f"{exp}__ot",
        "requires": [f"{COLAB_CAMP}/state/{exp}__vc.done", f"{base}/vc/final.pt"],
        "success": [f"{base}/ot/final.pt", f"{base}/ot/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", exp,
            "--dataset_key", dkey,
            "--ds_name", ds,
            "--method", "cvpr_imuhoipp_b2gate",
            "--phase", "ot",
            "--save_dir", f"{base}/ot",
            "--train_path", train_path,
            "--test_path", test_path,
            "--eval_path", eval_path,
            "--hp_ckpt", f"{base}/hp/final.pt",
            "--vc_ckpt", f"{base}/vc/final.pt",
            "--scale", scale,
        ]),
    })
    # Stage IV Joint VC+OT (HP frozen, W=120, B2-Gate, final.pt)
    jobs.append({
        "id": f"{exp}__joint",
        "requires": [f"{COLAB_CAMP}/state/{exp}__ot.done", f"{base}/ot/final.pt"],
        "success": [
            f"{base}/joint/final_object_trans.pt",
            f"{base}/joint/final_velocity_contact.pt",
            f"{base}/joint/stage.done",
        ],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", exp,
            "--dataset_key", dkey,
            "--ds_name", ds,
            "--method", "cvpr_imuhoipp_b2gate",
            "--phase", "joint",
            "--save_dir", f"{base}/joint",
            "--train_path", train_path,
            "--test_path", test_path,
            "--eval_path", eval_path,
            "--hp_ckpt", f"{base}/hp/final.pt",
            "--vc_ckpt", f"{base}/vc/final.pt",
            "--ot_ckpt", f"{base}/ot/final.pt",
            "--scale", scale,
        ]),
    })
    # Evals: Offline (primary CVPR Table 2) + Online W=60 + Online W=120
    for tag, mode, win in (
        ("eval_offline_final", "offline", 60),
        ("eval_online_w60_final", "online", 60),
        ("eval_online_w120_final", "online", 120),
    ):
        ev_dir = f"{base}/{tag}"
        jobs.append({
            "id": f"{exp}__{tag}",
            "requires": [
                f"{COLAB_CAMP}/state/{exp}__joint.done",
                f"{base}/joint/final_object_trans.pt",
                f"{base}/joint/final_velocity_contact.pt",
            ],
            "success": [f"{ev_dir}/eval.json", f"{ev_dir}/eval.coverage.json", f"{ev_dir}/eval.done"],
            "cmd": py_cmd([
                "--job_type", "eval_cvpr",
                "--exp_name", f"{exp}_{tag}",
                "--dataset_key", dkey,
                "--ds_name", ds,
                "--method", "cvpr_imuhoipp_b2gate",
                "--save_dir", ev_dir,
                "--train_path", train_path,
                "--test_path", eval_path,
                "--eval_path", eval_path,
                "--hp_ckpt", f"{base}/hp/final.pt",
                "--vc_ckpt", f"{base}/joint/final_velocity_contact.pt",
                "--ot_ckpt", f"{base}/joint/final_object_trans.pt",
                "--scale", scale,
                "--cvpr_eval_mode", mode,
                "--online_window", str(win),
            ]),
        })


def add_main_imuhoi_pipeline(
    jobs: list[dict],
    *,
    ds: str,
    train_path: str,
    test_path: str,
    eval_path: str,
    hp_ckpt: str,
    run_joint: bool = True,
    exp_prefix: str = "main_imuhoi",
    dataset_key: str | None = None,
    scale: str | None = None,
    extra_eval_strata: list[tuple[str, str]] | None = None,
) -> None:
    exp = f"{exp_prefix}_{ds}"
    base = f"{COLAB_CAMP}/runs/{exp}"
    dkey = dataset_key or ds
    scale_args = ["--scale", scale] if scale else []

    # Stage II IMU-HOI VC (obj_vel=10, hand_vel=10, final.pt) — independent of HP!
    jobs.append({
        "id": f"{exp}__vc",
        "requires": [],
        "success": [f"{base}/vc/final.pt", f"{base}/vc/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", exp,
            "--dataset_key", dkey,
            "--ds_name", ds,
            "--method", "main_imuhoi",
            "--phase", "vc",
            "--save_dir", f"{base}/vc",
            "--train_path", train_path,
            "--test_path", test_path,
            "--eval_path", eval_path,
            *scale_args,
        ]),
    })
    # Stage III IMU-HOI 3-branch OT (wrist input, obj_trans=1, obj_vel_cons=1, final.pt) -> frozen HP endpoint
    jobs.append({
        "id": f"{exp}__ot",
        "requires": [f"{COLAB_CAMP}/state/{exp}__vc.done", f"{base}/vc/final.pt", hp_ckpt],
        "success": [f"{base}/ot/final.pt", f"{base}/ot/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", exp,
            "--dataset_key", dkey,
            "--ds_name", ds,
            "--method", "main_imuhoi",
            "--phase", "ot",
            "--save_dir", f"{base}/ot",
            "--train_path", train_path,
            "--test_path", test_path,
            "--eval_path", eval_path,
            "--hp_ckpt", hp_ckpt,
            "--vc_ckpt", f"{base}/vc/final.pt",
            *scale_args,
        ]),
    })
    # Evaluate Stage III (IMU-HOI frozen HP)
    if extra_eval_strata:
        for stratum, ev_p in extra_eval_strata:
            ev_dir = f"{base}/eval_frozen_{stratum}"
            jobs.append({
                "id": f"{exp}__eval_frozen_{stratum}",
                "requires": [f"{COLAB_CAMP}/state/{exp}__ot.done", f"{base}/ot/final.pt"],
                "success": [f"{ev_dir}/eval.json", f"{ev_dir}/eval.done"],
                "cmd": py_cmd([
                    "--job_type", "eval_online",
                    "--exp_name", f"{exp}_frozen_{stratum}",
                    "--dataset_key", dkey,
                    "--ds_name", ds,
                    "--method", "main_imuhoi",
                    "--save_dir", ev_dir,
                    "--train_path", train_path,
                    "--test_path", ev_p,
                    "--eval_path", ev_p,
                    "--hp_ckpt", hp_ckpt,
                    "--vc_ckpt", f"{base}/vc/final.pt",
                    "--ot_ckpt", f"{base}/ot/final.pt",
                    *scale_args,
                ]),
            })
    else:
        ev_dir = f"{base}/eval_frozen"
        jobs.append({
            "id": f"{exp}__eval_frozen",
            "requires": [f"{COLAB_CAMP}/state/{exp}__ot.done", f"{base}/ot/final.pt"],
            "success": [f"{ev_dir}/eval.json", f"{ev_dir}/frames.npz", f"{ev_dir}/eval.done"],
            "cmd": py_cmd([
                "--job_type", "eval_online",
                "--exp_name", f"{exp}_frozen",
                "--dataset_key", dkey,
                "--ds_name", ds,
                "--method", "main_imuhoi",
                "--save_dir", ev_dir,
                "--train_path", train_path,
                "--test_path", eval_path,
                "--eval_path", eval_path,
                "--hp_ckpt", hp_ckpt,
                "--vc_ckpt", f"{base}/vc/final.pt",
                "--ot_ckpt", f"{base}/ot/final.pt",
                "--save_probs",
                *scale_args,
            ]),
        })

    if run_joint:
        # Stage IV IMU-HOI Joint (HP + OT fine-tuned, VC frozen, lr=2e-4, final.pt) -> full IMU-HOI endpoint
        jobs.append({
            "id": f"{exp}__joint",
            "requires": [f"{COLAB_CAMP}/state/{exp}__ot.done", f"{base}/ot/final.pt"],
            "success": [
                f"{base}/joint/final_object_trans.pt",
                f"{base}/joint/final_human_pose.pt",
                f"{base}/joint/stage.done",
            ],
            "cmd": py_cmd([
                "--job_type", "train_stage",
                "--exp_name", exp,
                "--dataset_key", dkey,
                "--ds_name", ds,
                "--method", "main_imuhoi",
                "--phase", "joint",
                "--save_dir", f"{base}/joint",
                "--train_path", train_path,
                "--test_path", test_path,
                "--eval_path", eval_path,
                "--hp_ckpt", hp_ckpt,
                "--vc_ckpt", f"{base}/vc/final.pt",
                "--ot_ckpt", f"{base}/ot/final.pt",
                *scale_args,
            ]),
        })
        ev_jdir = f"{base}/eval_joint"
        jobs.append({
            "id": f"{exp}__eval_joint",
            "requires": [
                f"{COLAB_CAMP}/state/{exp}__joint.done",
                f"{base}/joint/final_object_trans.pt",
                f"{base}/joint/final_human_pose.pt",
            ],
            "success": [f"{ev_jdir}/eval.json", f"{ev_jdir}/frames.npz", f"{ev_jdir}/eval.done"],
            "cmd": py_cmd([
                "--job_type", "eval_online",
                "--exp_name", f"{exp}_joint",
                "--dataset_key", dkey,
                "--ds_name", ds,
                "--method", "main_imuhoi",
                "--save_dir", ev_jdir,
                "--train_path", train_path,
                "--test_path", eval_path,
                "--eval_path", eval_path,
                "--hp_ckpt", f"{base}/joint/final_human_pose.pt",
                "--vc_ckpt", f"{base}/vc/final.pt",
                "--ot_ckpt", f"{base}/joint/final_object_trans.pt",
                *scale_args,
            ]),
        })


def add_swap_ourvc_imuhoiot_pipeline(
    jobs: list[dict],
    *,
    ds: str,
    train_path: str,
    test_path: str,
    eval_path: str,
) -> None:
    exp = f"swap_ourvc_imuhoiot_{ds}"
    base = f"{COLAB_CAMP}/runs/{exp}"
    hp_ckpt = f"inputs/frozen_hp/hp_{ds}.pt"
    vc_ckpt = f"inputs/frozen_vc_ours/vc_ours_{ds}.pt"

    jobs.append({
        "id": f"{exp}__ot",
        "requires": [hp_ckpt, vc_ckpt],
        "success": [f"{base}/ot/final.pt", f"{base}/ot/stage.done"],
        "cmd": py_cmd([
            "--job_type", "train_stage",
            "--exp_name", exp,
            "--dataset_key", ds,
            "--ds_name", ds,
            "--method", "swap_ourvc_imuhoiot",
            "--phase", "ot",
            "--save_dir", f"{base}/ot",
            "--train_path", train_path,
            "--test_path", test_path,
            "--eval_path", eval_path,
            "--hp_ckpt", hp_ckpt,
            "--vc_ckpt", vc_ckpt,
        ]),
    })
    ev_dir = f"{base}/eval"
    jobs.append({
        "id": f"{exp}__eval",
        "requires": [f"{COLAB_CAMP}/state/{exp}__ot.done", f"{base}/ot/final.pt"],
        "success": [f"{ev_dir}/eval.json", f"{ev_dir}/frames.npz", f"{ev_dir}/eval.done"],
        "cmd": py_cmd([
            "--job_type", "eval_online",
            "--exp_name", exp,
            "--dataset_key", ds,
            "--ds_name", ds,
            "--method", "swap_ourvc_imuhoiot",
            "--save_dir", ev_dir,
            "--train_path", train_path,
            "--test_path", eval_path,
            "--eval_path", eval_path,
            "--hp_ckpt", hp_ckpt,
            "--vc_ckpt", vc_ckpt,
            "--ot_ckpt", f"{base}/ot/final.pt",
        ]),
    })


def reorder_critical_path_first(jobs: list[dict]) -> list[dict]:
    """Place critical-path cvpr_* jobs ahead of independent B1/B2/B3 jobs so Slot 1 always advances cvpr_*."""
    cvpr = [j for j in jobs if j["id"].startswith("cvpr_")]
    rest = [j for j in jobs if not j["id"].startswith("cvpr_")]
    return cvpr + rest


def build_p1c_jobs() -> list[dict]:
    """VM #1 (strongest GPU first): CVPR IMHD + Main IMHD/HODome/PAHOI + Swap IMHD/HODome."""
    jobs: list[dict] = []
    # Module A: CVPR IMHD W=120 + B2-Gate
    add_cvpr_pipeline(
        jobs,
        ds="imhd",
        train_path="outputs/IMUHOI++/cvpr_bridge_se2_20261213/data/imhd/train",
        test_path="outputs/IMUHOI++/cvpr_bridge_se2_20261213/data/imhd/test",
        eval_path="outputs/IMUHOI++/cvpr_bridge_se2_20261213/data/imhd/test",
        scale="23.0",
    )
    # Module B1: Main IMU-HOI on IMHD (S2R), HODome, PAHOI
    im_tr = "process/IMUHOI++cano/processed_seg_data_IMHD_synth/train"
    im_te = "process/IMUHOI++cano/processed_seg_data_IMHD_synth/test"
    im_ev = "process/IMUHOI++cano/processed_split_data_IMHD_real/test"
    ho_tr = "process/IMUHOI++cano/processed_seg_data_HODOME_full/train"
    ho_te = "process/IMUHOI++cano/processed_seg_data_HODOME_full/test"
    ho_ev = "process/IMUHOI++cano/processed_split_data_HODOME/test"
    pa_tr = "process/IMUHOI++cano/processed_split_data_PAHOI_full/train"
    pa_te = "process/IMUHOI++cano/processed_split_data_PAHOI_full/test"

    add_main_imuhoi_pipeline(jobs, ds="imhd", train_path=im_tr, test_path=im_te, eval_path=im_ev, hp_ckpt="inputs/frozen_hp/hp_imhd.pt")
    add_main_imuhoi_pipeline(jobs, ds="hodome", train_path=ho_tr, test_path=ho_te, eval_path=ho_ev, hp_ckpt="inputs/frozen_hp/hp_hodome.pt")
    add_main_imuhoi_pipeline(jobs, ds="pahoi", train_path=pa_tr, test_path=pa_te, eval_path=pa_te, hp_ckpt="inputs/frozen_hp/hp_pahoi.pt")

    # Module B2: Table 4 Swap (Our VC + IMU-HOI OT) on IMHD, HODome
    add_swap_ourvc_imuhoiot_pipeline(jobs, ds="imhd", train_path=im_tr, test_path=im_te, eval_path=im_ev)
    add_swap_ourvc_imuhoiot_pipeline(jobs, ds="hodome", train_path=ho_tr, test_path=ho_te, eval_path=ho_ev)
    return reorder_critical_path_first(jobs)


def build_p1b_jobs() -> list[dict]:
    """VM #2: CVPR BEHAVE + Main BEHAVE + Swap BEHAVE + Table 6 BEHAVE xsub."""
    jobs: list[dict] = []
    # Module A: CVPR BEHAVE W=120 + B2-Gate
    add_cvpr_pipeline(
        jobs,
        ds="behave",
        train_path="outputs/IMUHOI++/cvpr_bridge_se2_20261213/data/behave/train",
        test_path="outputs/IMUHOI++/cvpr_bridge_se2_20261213/data/behave/test",
        eval_path="outputs/IMUHOI++/cvpr_bridge_se2_20261213/data/behave/eval",
        scale="3.285714",
    )
    # Module B1: Main IMU-HOI on BEHAVE
    bh_tr = "process/IMUHOI++cano/processed_seg_data_BEHAVE_full/train"
    bh_te = "process/IMUHOI++cano/processed_seg_data_BEHAVE_full/test"
    bh_ev = "process/IMUHOI++cano/processed_split_data_BEHAVE/test"
    add_main_imuhoi_pipeline(jobs, ds="behave", train_path=bh_tr, test_path=bh_te, eval_path=bh_ev, hp_ckpt="inputs/frozen_hp/hp_behave.pt")

    # Module B2: Table 4 Swap on BEHAVE
    add_swap_ourvc_imuhoiot_pipeline(jobs, ds="behave", train_path=bh_tr, test_path=bh_te, eval_path=bh_ev)

    # Module B3: Table 6 BEHAVE xsub IMU-HOI (frozen HP, reusing Tab 6 HP final.pt)
    xs_tr = "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/behave_xsub/train_seg"
    xs_te = "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/behave_xsub/test_seg"
    xs_ev = "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/behave_xsub/test_full"
    add_main_imuhoi_pipeline(
        jobs,
        ds="behave",
        train_path=xs_tr,
        test_path=xs_te,
        eval_path=xs_ev,
        hp_ckpt="inputs/tab6_hp_final/hp_behave_xsub.pt",
        run_joint=False,
        exp_prefix="tab6_xsub_imuhoi",
        dataset_key="behave_xsub",
        scale="3.286667",
    )
    return reorder_critical_path_first(jobs)


def build_p1a_jobs() -> list[dict]:
    """VM #3: CVPR OMOMO + Main OMOMO + Table 6 OMOMO iso (4 strata)."""
    jobs: list[dict] = []
    # Module A: CVPR OMOMO W=120 + B2-Gate (4115 eligible T>=121, bs=400, K=2 -> 20 steps/ep -> scale=1.15 -> 345/115 ep)
    add_cvpr_pipeline(
        jobs,
        ds="omomo",
        train_path="outputs/IMUHOI++/egoimu_split_seed10_omomo_20261016/data/train",
        test_path="outputs/IMUHOI++/egoimu_split_seed10_omomo_20261016/data/test",
        eval_path="outputs/IMUHOI++/egoimu_split_seed10_omomo_20261016/data/test",
        scale="1.15",
    )
    # Module B1: Main IMU-HOI on OMOMO
    om_tr = "process/IMUHOI++cano/processed_split_data_OMOMO_full/train"
    om_te = "process/IMUHOI++cano/processed_split_data_OMOMO_full/test"
    add_main_imuhoi_pipeline(jobs, ds="omomo", train_path=om_tr, test_path=om_te, eval_path=om_te, hp_ckpt="inputs/frozen_hp/hp_omomo.pt")

    # Module B3: Table 6 OMOMO isolated IMU-HOI (frozen HP, reusing Tab 6 HP final.pt, 4 eval strata)
    iso_tr = "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/omomo_iso/train"
    iso_te = "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/omomo_iso/test"
    strata = [
        ("all", "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/omomo_iso/test"),
        ("unseen_sub", "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/omomo_iso/test_unseen_sub"),
        ("unseen_obj", "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/omomo_iso/test_unseen_obj"),
        ("unseen_both", "outputs/IMUHOI++/tpami_rebuttal_20261214/splits/omomo_iso/test_unseen_both"),
    ]
    add_main_imuhoi_pipeline(
        jobs,
        ds="omomo",
        train_path=iso_tr,
        test_path=iso_te,
        eval_path=iso_te,
        hp_ckpt="inputs/tab6_hp_final/hp_omomo_iso.pt",
        run_joint=False,
        exp_prefix="tab6_iso_imuhoi",
        dataset_key="omomo_iso",
        scale="1.095238",
        extra_eval_strata=strata,
    )
    return reorder_critical_path_first(jobs)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    queues = {
        "p1c": build_p1c_jobs(),
        "p1b": build_p1b_jobs(),
        "p1a": build_p1a_jobs(),
    }
    total = 0
    for vm, jobs in queues.items():
        path = OUT_DIR / f"jobs_{vm}.json"
        path.write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
        total += len(jobs)
        print(f"Wrote {path} ({len(jobs)} jobs):")
        for j in jobs:
            print(f"  - {j['id']} (req={len(j['requires'])})")
    print(f"Total Plan-1 Colab jobs: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
