#!/usr/bin/env python3
"""Generate relocated configs and 4-lane job manifests for 21_gppaper_maintable.

All 6 Main-Table rows x 5 datasets:
  - Proposed (`IMU-HOI++`): hp -> vc_ours -> ot_full -> eval_full
  - Baseline (`IMU-HOI`):   hp (shared) -> vc_imuhoi -> ot_imuhoi3b -> eval_imuhoi
  - 4 External Baselines:   dip18, tip, transpose, globalpose (protocol v3 'paper')

Noise protocol:
  `IMUHOI_NOISE_MODEL=gp_paper` (deterministic 7-IMU GlobalPose physical noise, seed 42).

Corpus rules:
  - IMHD uses `/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix/process/IMUHOI++cano/...`
    locally and unpacked relative `process/IMUHOI++cano/...` on Colab.
  - OMOMO, BEHAVE, HODome, PAHOI use canonical `process/IMUHOI++cano/...`.
"""
from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
import yaml

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
R = WS / "outputs/IMUHOI++/RNN_cano"
SPECS = R / "paper_hpfix_20261118/specs"

CAMP = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
TAG = "gppaper"
PREFIXES = (str(WS) + "/", str(IMHDFIX) + "/", "/workspace/IMUHOI/", "/workspace/IMUHOI_ctx18/")

DATASETS = ("omomo", "imhd", "behave", "hodome", "pahoi")
EPOCHS = {"omomo": 300, "behave": 986, "hodome": 1380, "pahoi": 3450, "imhd": 6900}
BASELINES = ("dip18", "transpose", "tip", "globalpose")

CONFIG_SOURCES = {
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
        "vc_imuhoi": R / "imuhoi3b_20261008_behave/vc_config.yaml",
        "ot_imuhoi3b": R / "imuhoi3b_20261008_behave/vc_imuhoi_ot_3branch/config.yaml",
    },
    "hodome": {
        "hp": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/hp_config.yaml",
        "vc_ours": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/vc_config.yaml",
        "ot_full": R / "ot_combo_20261110/local/hodome/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        "vc_imuhoi": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/imuhoi3b/vc_config.yaml",
        "ot_imuhoi3b": R / "remaining3_v5ar_vs_imuhoi3b_20261010/hodome/imuhoi3b/vc_imuhoi_ot_3branch/config.yaml",
    },
    "pahoi": {
        "hp": R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/hp_config.yaml",
        "vc_ours": R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/vc_config.yaml",
        "ot_full": R / "ot_combo_20261110/local/pahoi/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        "vc_imuhoi": R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b/vc_config.yaml",
        "ot_imuhoi3b": R / "remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b/vc_imuhoi_ot_3branch/config.yaml",
    },
    "imhd": {
        "hp": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/proposed/hp_config.yaml",
        "vc_ours": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/proposed/vc_config.yaml",
        "ot_full": R / "ot_combo_20261110/local/imhd/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        "vc_imuhoi": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/imuhoi3b/vc_config.yaml",
        "ot_imuhoi3b": R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd/imuhoi3b/vc_imuhoi_ot_3branch/config.yaml",
    },
}

DATA_GATES = {
    "omomo": ["process/IMUHOI++cano/processed_split_data_OMOMO_full/train/*.pt",
              "process/IMUHOI++cano/processed_split_data_OMOMO_full/test/*.pt"],
    "imhd": ["process/IMUHOI++cano/processed_seg_data_IMHD_full/train/*.pt",
             "process/IMUHOI++cano/processed_split_data_IMHD/test/*.pt"],
    "behave": ["process/IMUHOI++cano/processed_seg_data_BEHAVE_full/train/*.pt",
               "process/IMUHOI++cano/processed_split_data_BEHAVE/test/*.pt"],
    "hodome": ["process/IMUHOI++cano/processed_seg_data_HODOME_full/train/*.pt",
               "process/IMUHOI++cano/processed_split_data_HODOME/test/*.pt"],
    "pahoi": ["process/IMUHOI++cano/processed_split_data_PAHOI_full/train/*.pt",
              "process/IMUHOI++cano/processed_split_data_PAHOI_full/test/*.pt"],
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


def write_pair_configs(name: str, src: Path, save_dir: str | None = None) -> tuple[str, str]:
    """Write both Colab (pure relative paths) and Local WSL (IMHD->imhdfix, pin_memory=false) configs."""
    base_cfg = relocate(yaml.safe_load(src.read_text()))
    if save_dir is not None:
        base_cfg["save_dir"] = save_dir
    base_cfg["dataloader_pin_memory"] = False
    base_cfg["test_num_workers"] = 0

    leftovers = [s for s in json.dumps(base_cfg).split('"') if s.startswith(("/mnt/", "/workspace"))]
    if leftovers:
        raise ValueError(f"{name}: absolute paths remained after relocate: {leftovers[:3]}")

    colab_rel = f"{CAMP}/configs/colab/{name}.yaml"
    colab_out = WS / colab_rel
    colab_out.parent.mkdir(parents=True, exist_ok=True)
    text_colab = yaml.safe_dump(base_cfg, sort_keys=False)
    if not colab_out.exists() or colab_out.read_text() != text_colab:
        colab_out.write_text(text_colab)

    local_cfg = json.loads(json.dumps(base_cfg))
    datasets_dict = local_cfg.get("datasets", {})
    for ds_key in ("imhd", "imhd_full"):
        if ds_key in datasets_dict:
            for k in ("train_path", "test_path", "full_sequence_test_path"):
                if k in datasets_dict[ds_key] and datasets_dict[ds_key][k]:
                    rel_p = str(datasets_dict[ds_key][k])
                    if not rel_p.startswith("/"):
                        datasets_dict[ds_key][k] = str(IMHDFIX / rel_p)

    local_rel = f"{CAMP}/configs/local/{name}.yaml"
    local_out = WS / local_rel
    local_out.parent.mkdir(parents=True, exist_ok=True)
    text_local = yaml.safe_dump(local_cfg, sort_keys=False)
    if not local_out.exists() or local_out.read_text() != text_local:
        local_out.write_text(text_local)

    return colab_rel, local_rel


def done_marker(jid: str) -> str:
    return f"{CAMP}/queue/state/{jid}.done"


def build_dataset_jobs(ds: str, rnn_cfg_colab: str, rnn_cfg_local: str) -> dict[str, dict]:
    ep = EPOCHS[ds]
    common = f"--seed 42 --train_datasets {ds} --num_workers 2 --simulate_imu_noise --epochs {ep}"
    troot = f"{CAMP}/train/{ds}"
    gates = DATA_GATES[ds]
    local_gates = (
        [str(IMHDFIX / g) for g in gates] if ds == "imhd" else list(gates)
    )

    jobs: dict[str, dict] = {}

    def add_stage(
        short: str,
        script: str,
        cfg_src: Path,
        suffix: str,
        expect_prefix: str,
        extra_args: list[str],
        req_jobs: list[str],
        req_files: list[str],
        success_file: str,
    ) -> str:
        jid = f"{ds}_{short}"
        save_dir = f"{troot}/{short}"
        cfg_c, cfg_l = write_pair_configs(f"{ds}_{short}", cfg_src, save_dir)
        expect_glob = f"{save_dir}/{expect_prefix}_*_{suffix}"
        extra = " ".join(extra_args)
        cmd_c = (
            f"__PY__ experiments/21_gppaper_maintable/run_stage.py --expect_glob {shlex.quote(expect_glob)} -- "
            f"{script} --cfg {cfg_c} --save_dir {save_dir} --run_suffix {suffix} {common}"
            + (f" {extra}" if extra else "")
        )
        cmd_l = cmd_c.replace(f"--cfg {cfg_c}", f"--cfg {cfg_l}")
        jobs[jid] = {
            "id": jid,
            "dataset": ds,
            "kind": "train",
            "gpu": True,
            "cmd": cmd_c,
            "cmd_local": cmd_l,
            "requires": [*gates, *[done_marker(r) for r in req_jobs], *req_files],
            "requires_local": [*local_gates, *[done_marker(r) for r in req_jobs], *req_files],
            "success": [f"{expect_glob}/{success_file}"],
        }
        return expect_glob

    hp_glob = add_stage(
        "hp",
        "train/rnn/train_human_pose.py",
        CONFIG_SOURCES[ds]["hp"],
        f"{ds}_hp_{TAG}",
        "human_pose",
        [],
        [],
        [],
        "final.pt",
    )
    vc_ours_glob = add_stage(
        "vc_ours",
        "train/rnn/train_velocity_contact.py",
        CONFIG_SOURCES[ds]["vc_ours"],
        f"{ds}_vc_v5_{TAG}",
        "velocity_contact_v5",
        ["--velocity_contact_arch", "v5", "--hp_ckpt", f"{hp_glob}/best.pt"],
        [f"{ds}_hp"],
        [f"{hp_glob}/best.pt"],
        "final.pt",
    )
    ot_full_glob = add_stage(
        "ot_full",
        "train/rnn/train_object_trans.py",
        CONFIG_SOURCES[ds]["ot_full"],
        f"{ds}_ot_full_{TAG}",
        "object_trans_v2",
        [
            "--joint_train",
            "--velocity_contact_arch", "v5",
            "--object_trans_arch", "v2",
            "--hp_ckpt", f"{hp_glob}/best.pt",
            "--vc_ckpt", f"{vc_ours_glob}/best.pt",
        ],
        [f"{ds}_hp", f"{ds}_vc_ours"],
        [f"{hp_glob}/best.pt", f"{vc_ours_glob}/best.pt"],
        "final_joint.pt",
    )
    vc_imuhoi_glob = add_stage(
        "vc_imuhoi",
        "train/rnn/train_velocity_contact.py",
        CONFIG_SOURCES[ds]["vc_imuhoi"],
        f"{ds}_vc_imuhoi_{TAG}",
        "velocity_contact_IMUHOI",
        ["--velocity_contact_arch", "imuhoi", "--hp_ckpt", f"{hp_glob}/best.pt"],
        [f"{ds}_hp"],
        [f"{hp_glob}/best.pt"],
        "final.pt",
    )
    ot_imuhoi_glob = add_stage(
        "ot_imuhoi3b",
        "train/rnn/train_object_trans.py",
        CONFIG_SOURCES[ds]["ot_imuhoi3b"],
        f"{ds}_ot_imuhoi3b_{TAG}",
        "object_trans_IMUHOI_vc_IMUHOI",
        [
            "--joint_train",
            "--velocity_contact_arch", "imuhoi",
            "--object_trans_arch", "imuhoi",
            "--hp_ckpt", f"{hp_glob}/best.pt",
            "--vc_ckpt", f"{vc_imuhoi_glob}/best.pt",
        ],
        [f"{ds}_hp", f"{ds}_vc_imuhoi"],
        [f"{hp_glob}/best.pt", f"{vc_imuhoi_glob}/best.pt"],
        "final_joint.pt",
    )

    # Evaluations for full (IMU-HOI++) and imuhoi (IMU-HOI)
    eval_specs = {
        "full": (
            CONFIG_SOURCES[ds]["ot_full"],
            f"{hp_glob}/best.pt",
            f"{ot_full_glob}/final_velocity_contact.pt",
            f"{ot_full_glob}/final_object_trans.pt",
            "v5",
            "v2",
            [f"{ds}_ot_full"],
        ),
        "imuhoi": (
            CONFIG_SOURCES[ds]["ot_imuhoi3b"],
            f"{ot_imuhoi_glob}/best_human_pose.pt",
            f"{vc_imuhoi_glob}/best.pt",
            f"{ot_imuhoi_glob}/best_object_trans.pt",
            "imuhoi",
            "imuhoi",
            [f"{ds}_vc_imuhoi", f"{ds}_ot_imuhoi3b"],
        ),
    }
    for row, (cfg_src, hp_c, vc_c, ot_c, vc_arch, ot_arch, reqs) in eval_specs.items():
        jid = f"{ds}_eval_{row}"
        cfg_col, cfg_loc = write_pair_configs(f"{ds}_eval_{row}", cfg_src)
        out_dir = f"{CAMP}/evals/main/{row}/{ds}"
        base_eval = (
            f"__PY__ experiments/21_gppaper_maintable/run_stage.py -- "
            f"eval_batch_online.py --config {cfg_col} --dataset {ds} "
            f"--hp_ckpt {shlex.quote(hp_c)} --vc_ckpt {shlex.quote(vc_c)} --ot_ckpt {shlex.quote(ot_c)} "
            f"--velocity_contact_arch {vc_arch} --object_trans_arch {ot_arch} "
            f"--simulate_imu_noise --simulate_imu_noise_seed 42 --seed 42 "
            f"--num_workers 2 --online_batch_size 48 --per_joint_rot_error "
            f"--output_json {out_dir}/eval.json --sequence_records_json {out_dir}/records.json"
        )
        jobs[jid] = {
            "id": jid,
            "dataset": ds,
            "kind": "eval",
            "gpu": True,
            "cmd": base_eval,
            "cmd_local": base_eval.replace(f"--config {cfg_col}", f"--config {cfg_loc}"),
            "requires": [*gates, *[done_marker(r) for r in reqs], hp_c, vc_c, ot_c],
            "requires_local": [*local_gates, *[done_marker(r) for r in reqs], hp_c, vc_c, ot_c],
            "success": [f"{out_dir}/eval.json"],
        }

    # 4 External Baselines
    comp_root = f"{CAMP}/comparisons/{ds}"
    for m in BASELINES:
        jid = f"{ds}_baseline_{m}"
        target_json = f"{comp_root}/{m}/eval_{ds}_test_online" + ("_gtroot" if m == "dip18" else "") + ".json"
        cmd_c = (
            f"PY=__PY__ DATASET={ds} COMPARISON_ROOT={comp_root} CFG_PATH={rnn_cfg_colab} "
            f"bash experiments/21_gppaper_maintable/run_comparison_chain.sh {m}"
        )
        cmd_l = cmd_c.replace(f"CFG_PATH={rnn_cfg_colab}", f"CFG_PATH={rnn_cfg_local}")
        sbp_req = []
        if m == "tip":
            tr_dir = Path(DATA_GATES[ds][0]).parent.relative_to("process")
            sbp_req = [f"Comparisons/tip/sbp_cache/{tr_dir}/*.pt"]
        jobs[jid] = {
            "id": jid,
            "dataset": ds,
            "kind": "baseline",
            "gpu": True,
            "cmd": cmd_c,
            "cmd_local": cmd_l,
            "requires": [*gates, *sbp_req],
            "requires_local": [*local_gates, *sbp_req],
            "success": [target_json],
        }

    return jobs


def for_lane(job: dict, is_local: bool) -> dict:
    out = dict(job)
    if is_local:
        out["requires"] = list(job["requires_local"])
    out.pop("requires_local", None)
    return out


def atomic_write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n")
    os.replace(tmp, path)


def main() -> None:
    for sub in ("configs/colab", "configs/local", "queue/logs", "queue/state", "train", "evals", "comparisons"):
        (WS / CAMP / sub).mkdir(parents=True, exist_ok=True)

    rnn_cfg_colab, rnn_cfg_local = write_pair_configs("IMUHOI_train_rnn", WS / "configs/IMUHOI_train_rnn.yaml")

    all_by_ds = {ds: build_dataset_jobs(ds, rnn_cfg_colab, rnn_cfg_local) for ds in DATASETS}
    all_jobs = [j for ds in DATASETS for j in all_by_ds[ds].values()]
    atomic_write_json(WS / CAMP / "queue/jobs_all.json", all_jobs)

    # Lane local: BEHAVE primary chain + fast baselines first, followed by fallback tail across
    # PAHOI -> IMHD -> OMOMO -> HODome (core + fast baselines first, heavy tip/globalpose last)
    # so local RTX 4080S never idles overnight if Colab GPU pools have regional 503 bursts,
    # while avoiding collision with Colab lanes (which prioritize hp + globalpose + tip first).
    b = all_by_ds["behave"]
    lane_local_jobs = [
        for_lane(b[jid], is_local=True) for jid in (
            "behave_hp",
            "behave_vc_ours",
            "behave_ot_full",
            "behave_eval_full",
            "behave_vc_imuhoi",
            "behave_ot_imuhoi3b",
            "behave_eval_imuhoi",
            "behave_baseline_dip18",
            "behave_baseline_transpose",
            "behave_baseline_tip",
            "behave_baseline_globalpose",
        )
    ]
    for ds_order in ("pahoi", "imhd", "omomo", "hodome"):
        dmap = all_by_ds[ds_order]
        for short in (
            f"{ds_order}_hp",
            f"{ds_order}_vc_ours",
            f"{ds_order}_ot_full",
            f"{ds_order}_eval_full",
            f"{ds_order}_vc_imuhoi",
            f"{ds_order}_ot_imuhoi3b",
            f"{ds_order}_eval_imuhoi",
            f"{ds_order}_baseline_dip18",
            f"{ds_order}_baseline_transpose",
            f"{ds_order}_baseline_tip",
            f"{ds_order}_baseline_globalpose",
        ):
            lane_local_jobs.append(for_lane(dmap[short], is_local=True))
    atomic_write_json(WS / CAMP / "queue/jobs_local.json", lane_local_jobs)

    # Lane c1: HODome all 11 jobs (longest jobs + hp first so multi-slot GPU stays saturated)
    h = all_by_ds["hodome"]
    lane_c1_ids = [
        "hodome_hp",
        "hodome_baseline_globalpose",
        "hodome_baseline_tip",
        "hodome_vc_ours",
        "hodome_ot_full",
        "hodome_eval_full",
        "hodome_vc_imuhoi",
        "hodome_ot_imuhoi3b",
        "hodome_eval_imuhoi",
        "hodome_baseline_transpose",
        "hodome_baseline_dip18",
    ]
    atomic_write_json(
        WS / CAMP / "queue/jobs_c1.json",
        [for_lane(h[jid], is_local=False) for jid in lane_c1_ids],
    )

    # Lane c2: OMOMO all 11 jobs
    o = all_by_ds["omomo"]
    lane_c2_jobs = [
        for_lane(o[jid], is_local=False) for jid in (
            "omomo_hp",
            "omomo_baseline_globalpose",
            "omomo_baseline_tip",
            "omomo_vc_ours",
            "omomo_ot_full",
            "omomo_eval_full",
            "omomo_vc_imuhoi",
            "omomo_ot_imuhoi3b",
            "omomo_eval_imuhoi",
            "omomo_baseline_transpose",
            "omomo_baseline_dip18",
        )
    ]
    atomic_write_json(WS / CAMP / "queue/jobs_c2.json", lane_c2_jobs)

    # Lane c3: IMHD all 11 + PAHOI all 11
    im = all_by_ds["imhd"]
    pa = all_by_ds["pahoi"]
    lane_c3_jobs = [
        for_lane(im["imhd_hp"], is_local=False),
        for_lane(pa["pahoi_hp"], is_local=False),
        for_lane(im["imhd_baseline_globalpose"], is_local=False),
        for_lane(pa["pahoi_baseline_globalpose"], is_local=False),
        for_lane(im["imhd_vc_ours"], is_local=False),
        for_lane(im["imhd_ot_full"], is_local=False),
        for_lane(im["imhd_eval_full"], is_local=False),
        for_lane(pa["pahoi_vc_ours"], is_local=False),
        for_lane(pa["pahoi_ot_full"], is_local=False),
        for_lane(pa["pahoi_eval_full"], is_local=False),
        for_lane(im["imhd_vc_imuhoi"], is_local=False),
        for_lane(im["imhd_ot_imuhoi3b"], is_local=False),
        for_lane(im["imhd_eval_imuhoi"], is_local=False),
        for_lane(pa["pahoi_vc_imuhoi"], is_local=False),
        for_lane(pa["pahoi_ot_imuhoi3b"], is_local=False),
        for_lane(pa["pahoi_eval_imuhoi"], is_local=False),
        for_lane(im["imhd_baseline_tip"], is_local=False),
        for_lane(pa["pahoi_baseline_tip"], is_local=False),
        for_lane(im["imhd_baseline_transpose"], is_local=False),
        for_lane(pa["pahoi_baseline_transpose"], is_local=False),
        for_lane(im["imhd_baseline_dip18"], is_local=False),
        for_lane(pa["pahoi_baseline_dip18"], is_local=False),
    ]
    atomic_write_json(WS / CAMP / "queue/jobs_c3.json", lane_c3_jobs)

    print(f"Generated {len(all_jobs)} unique campaign jobs under {CAMP}")
    for lane in ("local", "c1", "c2", "c3"):
        lj = json.loads((WS / CAMP / f"queue/jobs_{lane}.json").read_text())
        print(f"  jobs_{lane}.json: {len(lj)} entries")


if __name__ == "__main__":
    main()
