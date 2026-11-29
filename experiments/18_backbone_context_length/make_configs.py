"""Write the HP / VC / OT stage configs of one backbone x context cell.

Base configs are the published BEHAVE recipe (HP 2026-09-11, VC-v5ar 2026-09-30,
OT v2c_lg_static_biclose 2026-11-11). Only the keys listed in README section 4
change: recurrent core, context window, frame-budget batch, full-sequence data,
length-weighted window sampling, tiled validation windows, learning rate and
HP gradient clipping.

OMOMO, HODome, IMHD and PAHOI cells start from the same BEHAVE base configs, so the
model keys are identical across datasets, and take every schedule key (epochs,
lr milestones, early stopping, eval intervals, VC stage lengths, reference
batch) from the published run of each stage on that dataset. For OT that equals the
published config; HP differs only in keys the HP trainer does not read (object/contact
arch names, VC/OT keys; HP training forces output smoothing off). VC equals the
published OMOMO config; the published HODome/IMHD/PAHOI VC runs (2026-10-10 recipe)
additionally carried HP output smoothing 7 during VC training and OT-only keys, which
the BEHAVE base (and therefore every experiment-18 VC) does not.

Usage:
  python experiments/18_backbone_context_length/make_configs.py \
      --window 240 --core mamba2 --lr 1e-3 --run_dir outputs/.../behave_mamba2_w240
  python experiments/18_backbone_context_length/make_configs.py --dataset omomo \
      --window 120 --core lstm --lr 2e-3 --run_dir outputs/.../omomo_lstm_w120
"""
import argparse
import glob
import math
import os

import torch
import yaml

ROOT = "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
RUNS = "outputs/IMUHOI++/RNN_cano"
BASE = {
    "hp": f"{RUNS}/behave_full_trust_20260911/hp_config.yaml",
    "vc": f"{RUNS}/vc_v5_20260930/vc_config_behave_v5ar.yaml",
    "ot": f"{RUNS}/ot_combo_20261110/local/behave/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
}
REFERENCE_WINDOW = 60

DATASETS = {
    "behave": {
        "train_path": "process/IMUHOI++cano/processed_split_data_BEHAVE/train",
        "test_path": "process/IMUHOI++cano/processed_split_data_BEHAVE/test",
        # Published BEHAVE recipe: 800 windows x 60 frames per step in every
        # stage, 7 steps/epoch (1536 segments x 4 / 800).
        "reference_batch": {"hp": 800, "vc": 800, "ot": 800},
        "steps_per_epoch": 7,
        # Central 480 frames of every test sequence, tiled into 480/W windows.
        "validation_tile_frames": 480,
        "schedule": None,  # the BEHAVE base configs already carry it
    },
    "omomo": {
        "train_path": "process/IMUHOI++cano/processed_split_data_OMOMO_full/train",
        "test_path": "process/IMUHOI++cano/processed_split_data_OMOMO_full/test",
        # Published OMOMO recipe: HP 200 windows per step, VC/OT 800 x 4 per
        # sequence; both give 23 steps/epoch on the 4705 training sequences.
        "reference_batch": {"hp": 200, "vc": 800, "ot": 800},
        "steps_per_epoch": 23,
        # OMOMO sequences are short (median 170 f): the central 120 frames,
        # i.e. two windows at W=60 and one at W=120 -- the same frames at both W.
        "validation_tile_frames": 120,
        "schedule": {
            "hp": f"{RUNS}/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/config.yaml",
            "vc": f"{RUNS}/vc_v5_20260930/vc_config_omomo_v5ar.yaml",
            "ot": f"{RUNS}/ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        },
    },
    # HODome / IMHD: long sequences (median ~1800 f), validated like BEHAVE. Published
    # recipe: 800 x 4 windows per sequence on the 151-300 f segments (1130 / 329
    # segments) = 5 / 1 steps per epoch; the schedule is the OMOMO one scaled by 23/steps.
    "hodome": {
        "train_path": "process/IMUHOI++cano/processed_split_data_HODOME/train",
        "test_path": "process/IMUHOI++cano/processed_split_data_HODOME/test",
        "reference_batch": {"hp": 800, "vc": 800, "ot": 800},
        "steps_per_epoch": 5,
        "validation_tile_frames": 480,
        "schedule": {
            "hp": f"{RUNS}/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/hp/human_pose_10101550_hodome_hp_remaining3_20261010/config.yaml",
            "vc": f"{RUNS}/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/vc_v5/velocity_contact_v5_10101621_hodome_vc_v5_remaining3_20261010/config.yaml",
            "ot": f"{RUNS}/ot_combo_20261110/local/hodome/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        },
    },
    "imhd": {
        "train_path": "process/IMUHOI++cano/processed_split_data_IMHD/train",
        "test_path": "process/IMUHOI++cano/processed_split_data_IMHD/test",
        "reference_batch": {"hp": 800, "vc": 800, "ot": 800},
        "steps_per_epoch": 1,
        "validation_tile_frames": 480,
        "schedule": {
            "hp": f"{RUNS}/remaining3_v5ar_vs_imuhoi3b_20261010/imhd/proposed/hp/human_pose_10100114_imhd_hp_remaining3_20261010/config.yaml",
            "vc": f"{RUNS}/remaining3_v5ar_vs_imuhoi3b_20261010/imhd/proposed/vc_v5/velocity_contact_v5_10100229_imhd_vc_v5_remaining3_20261010/config.yaml",
            "ot": f"{RUNS}/ot_combo_20261110/local/imhd/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml",
        },
    },
    # PAHOI: short sequences (median 204 f, none longer than 461), validated like OMOMO.
    # Published recipe (fixed corpus, 2026-11-20): 447 sequences x 4 / 800 = 2 steps/epoch.
    "pahoi": {
        "train_path": "process/IMUHOI++cano/processed_split_data_PAHOI_full/train",
        "test_path": "process/IMUHOI++cano/processed_split_data_PAHOI_full/test",
        "reference_batch": {"hp": 800, "vc": 800, "ot": 800},
        "steps_per_epoch": 2,
        "validation_tile_frames": 120,
        "schedule": {
            "hp": "outputs/pahoifix_20261120/inputs/hp_pahoi/config.yaml",
            "vc": "outputs/pahoifix_20261120/configs/vc_ours.yaml",
            "ot": "outputs/pahoifix_20261120/configs/ot_full.yaml",
        },
    },
}
# Keys that differ between the published BEHAVE and OMOMO stage configs apart
# from data paths and run bookkeeping (checked 2026-11-25). A key absent from
# the published config is removed (e.g. the OMOMO HP run had no early stopping).
SCHEDULE_KEYS = (
    "train_datasets", "batch_size", "windows_per_sequence", "epochs", "milestones", "eval_interval",
    "input_mix_end_epoch", "early_stopping_min_epochs", "early_stopping_patience_epochs",
    "joint_train_epochs", "joint_train_milestones", "joint_train_eval_interval",
    "joint_train_early_stopping_min_epochs", "joint_train_early_stopping_patience_epochs",
    "vc_velocity_stage_epochs", "vc_joint_stage_epochs", "vc_velocity_lr_milestones",
    "vc_contact_lr_milestones", "vc_endpoint_joint_lr_milestones", "vc_endpoint_finetune_lr_milestones",
)

MAMBA2 = {
    "d_state": 16,
    "headdim": 16,
    "d_conv": 4,
    # One global width: d_inner = round16(2.4 * H). With init_rank 2 the stage
    # totals vs LSTM are HP -0.4 %, VC +5.0 %, OT +1.9 %, pipeline +0.9 %
    # (8/3 gave +10.2 %).
    "inner_mult": 2.4,
    "init_rank": 2,
    "scan_impl": "triton",
    # Recompute each block in backward: same values, ~1/3 of the activation memory.
    "activation_checkpoint": True,
}
# Exact frame-segment recomputation of the OT closed loop (Mamba only; the
# fused cuDNN LSTM cannot replay its dropout and does not need it).
OT_SCAN_CHECKPOINT_FRAMES = 10


def count_valid_sequences(train_path, window):
    """Training sequences long enough for one window that starts at frame >= 1."""
    files = sorted(glob.glob(os.path.join(ROOT, train_path, "*.pt")))
    n = 0
    for path in files:
        length = int(torch.load(path, map_location="cpu")["trans"].shape[0])
        n += int(length >= window + 1)
    return n


def load_yaml(path):
    with open(os.path.join(ROOT, path)) as fh:
        return yaml.safe_load(fh)


def build(stage, args, n_valid):
    spec = DATASETS[args.dataset]
    cfg = load_yaml(BASE[stage])
    if spec["schedule"] is not None:
        published = load_yaml(spec["schedule"][stage])
        for key in SCHEDULE_KEYS:
            if key in published:
                cfg[key] = published[key]
            else:
                cfg.pop(key, None)
        assert cfg["train_datasets"] == [args.dataset], cfg["train_datasets"]
    assert args.window % REFERENCE_WINDOW == 0 or REFERENCE_WINDOW % args.window == 0
    batch = spec["reference_batch"][stage] * REFERENCE_WINDOW // args.window
    steps = spec["steps_per_epoch"]

    cfg["save_dir"] = os.path.join(ROOT, args.run_dir)
    cfg["recurrent_core"] = args.core
    if args.core == "mamba2":
        cfg["mamba2"] = dict(MAMBA2)
        cfg["ot_scan_checkpoint_frames"] = OT_SCAN_CHECKPOINT_FRAMES
    data = cfg["datasets"][args.dataset]
    data["train_path"] = spec["train_path"]
    data["test_path"] = spec["test_path"]
    data["debug_path"] = spec["train_path"]
    data["full_sequence_test_path"] = spec["test_path"]
    cfg["train_window_sampling"] = "length"
    cfg["test_window_tile_frames"] = spec["validation_tile_frames"]
    cfg["train"]["window"] = args.window
    cfg["test"]["window"] = args.window
    cfg["batch_size"] = batch
    if args.dataset == "behave":
        # Integer windows per sequence hit 7 steps exactly on BEHAVE (configs of
        # the finished BEHAVE cells are reproduced byte for byte).
        windows_per_sequence = math.ceil(steps * batch / n_valid)
        assert (windows_per_sequence * n_valid) // batch == steps
        cfg["windows_per_sequence"] = windows_per_sequence
    else:
        cfg["windows_per_sequence"] = 1
        cfg["train_windows_per_epoch"] = steps * batch
    cfg["lr"] = args.lr
    cfg["hp_gradient_clip"] = 1.0
    # Validation in the main process: forked validation workers segfaulted
    # intermittently on WSL in the Mamba runs (2 of 3 HP probes).
    cfg["test_num_workers"] = 0
    # Checkpoints come from the chain via --hp_ckpt / --vc_ckpt only.
    cfg["pretrained_modules"] = {}
    return cfg, batch, cfg["windows_per_sequence"], steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="behave")
    parser.add_argument("--window", type=int, required=True)
    parser.add_argument("--core", choices=["lstm", "mamba2"], required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--run_dir", required=True, help="relative to the repo root")
    args = parser.parse_args()

    os.makedirs(os.path.join(ROOT, args.run_dir), exist_ok=True)
    n_valid = count_valid_sequences(DATASETS[args.dataset]["train_path"], args.window)
    for stage in ("hp", "vc", "ot"):
        cfg, batch, wps, steps = build(stage, args, n_valid)
        out = os.path.join(ROOT, args.run_dir, f"{stage}_config.yaml")
        with open(out, "w") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
        print(f"{out}: {args.dataset} W={args.window} batch={batch} windows/seq={wps} "
              f"valid seqs={n_valid} steps/epoch={steps}")


if __name__ == "__main__":
    main()
