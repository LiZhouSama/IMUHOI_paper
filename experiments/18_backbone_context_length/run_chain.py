"""Train HP -> VC -> OT(+joint) for one cell and run the online evals.

The stage configs must already exist in <run_dir> (make_configs.py). Every stage
is retried from its last.pt after a crash; finished stages are skipped, so the
script can simply be relaunched. Launch detached:
  setsid nohup python experiments/18_backbone_context_length/run_chain.py \
      --run_dir outputs/.../behave_mamba2_w60 --online_batch_size 48 < /dev/null &
"""
import argparse
import datetime
import glob
import os
import subprocess
import sys

# IMUHOI_ROOT / IMUHOI_PYTHON override the local defaults (server container runs).
ROOT = os.environ.get("IMUHOI_ROOT", "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
PY = os.environ.get("IMUHOI_PYTHON", "/home/l/anaconda3/envs/SAGE/bin/python")
# Stage epoch budget of the published recipe per dataset (early stopping and the
# joint stage come from the stage configs).
EPOCHS = {"behave": 986, "omomo": 300, "hodome": 1380, "imhd": 6900, "pahoi": 3450}


def common_args(dataset):
    return ["--seed", "42", "--train_datasets", dataset, "--num_workers", "2",
            "--simulate_imu_noise", "--epochs", str(EPOCHS[dataset])]


def log(run_dir, message):
    line = f"[{datetime.datetime.now().isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    with open(os.path.join(run_dir, "chain.log"), "a") as fh:
        fh.write(line + "\n")


def stage_dir(save_dir, prefix, suffix):
    hits = sorted(glob.glob(os.path.join(save_dir, f"{prefix}_*_{suffix}")))
    return hits[-1] if hits else None


def run(run_dir, name, cmd, logfile):
    log(run_dir, f"RUN {name}: {' '.join(cmd)}")
    with open(logfile, "a") as fh:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    log(run_dir, f"END {name} rc={rc}")
    return rc


def train_stage(run_dir, name, script, prefix, done_file, extra, common, attempts=5):
    save_dir = os.path.join(run_dir, name)
    suffix = f"{os.path.basename(run_dir)}_{name}"
    for attempt in range(1, attempts + 1):
        found = stage_dir(save_dir, prefix, suffix)
        if found and os.path.exists(os.path.join(found, done_file)):
            log(run_dir, f"{name} done: {found}")
            return found
        resume = []
        if found and os.path.exists(os.path.join(found, "last.pt")):
            resume = ["--resume_dir", found]
        cmd = [PY, script, "--cfg", os.path.join(run_dir, f"{name}_config.yaml"),
               "--save_dir", save_dir, "--run_suffix", suffix] + common + extra + resume
        run(run_dir, f"{name} attempt {attempt}", cmd, os.path.join(run_dir, f"{name}.log"))
    found = stage_dir(save_dir, prefix, suffix)
    if found and os.path.exists(os.path.join(found, done_file)):
        return found
    log(run_dir, f"{name} FAILED")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--online_batch_size", type=int, default=48)
    parser.add_argument("--dataset", choices=sorted(EPOCHS), default="behave")
    args = parser.parse_args()
    run_dir = os.path.join(ROOT, args.run_dir)
    common = common_args(args.dataset)

    hp = train_stage(run_dir, "hp", "train/rnn/train_human_pose.py", "human_pose", "final.pt", [], common)
    hp_ckpt = os.path.join(hp, "best.pt")
    vc = train_stage(run_dir, "vc", "train/rnn/train_velocity_contact.py", "velocity_contact_v5",
                     "final.pt", ["--velocity_contact_arch", "v5", "--hp_ckpt", hp_ckpt], common)
    vc_ckpt = os.path.join(vc, "best.pt")
    ot = train_stage(run_dir, "ot", "train/rnn/train_object_trans.py", "object_trans_v2",
                     "final_object_trans.pt",
                     ["--joint_train", "--velocity_contact_arch", "v5", "--object_trans_arch", "v2",
                      "--hp_ckpt", hp_ckpt, "--vc_ckpt", vc_ckpt], common)

    for ckpt in ("final", "best"):
        out = os.path.join(run_dir, f"eval_{args.dataset}_{ckpt}")
        if os.path.exists(out + ".json"):
            log(run_dir, f"eval {ckpt} done")
            continue
        cmd = [PY, "eval_batch_online.py", "--config", os.path.join(run_dir, "ot_config.yaml"),
               "--dataset", args.dataset, "--hp_ckpt", hp_ckpt,
               "--vc_ckpt", os.path.join(ot, f"{ckpt}_velocity_contact.pt"),
               "--ot_ckpt", os.path.join(ot, f"{ckpt}_object_trans.pt"),
               "--velocity_contact_arch", "v5", "--object_trans_arch", "v2",
               "--simulate_imu_noise", "--simulate_imu_noise_seed", "42", "--seed", "42",
               "--num_workers", "2", "--online_batch_size", str(args.online_batch_size),
               "--per_joint_rot_error", "--output_json", out + ".json",
               "--sequence_records_json", out + "_records.json",
               "--frame_errors_npz", out + "_frames.npz"]
        run(run_dir, f"eval {ckpt}", cmd, out + ".log")
    log(run_dir, "chain complete")


if __name__ == "__main__":
    main()
