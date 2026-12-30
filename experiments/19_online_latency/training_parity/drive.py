#!/usr/bin/env python3
"""Does a code change alter training?  Short runs of the published IMHD commands from two code trees,
then a byte-wise comparison of every checkpoint they write.

    TRAINPAR_WORK=<dir> python drive.py {cpu|gpu} JOB [JOB ...]     jobs: vc_v5 vc_v4 vc_imuhoi ot_full ot_imuhoi3b

<dir>/head must hold the reference code tree with its data links, e.g.

    git archive <commit> train model utils configs dataset | tar -x -C <dir>/head
    for d in process datasets noitom; do ln -s "$(readlink -f $d)" <dir>/head/$d; done

The other tree ("new") is this checkout.  Configs, runs and logs go to <dir>/cfg and <dir>/runs.

Modes
  cpu  hides the GPU: float32, AMP off.  Set TRAINPAR_SAFE_GELU=1 (see run_train.py), otherwise the gradients of
       every GELU that feeds a batch_first GRU are garbage on PyTorch 1.13.1 and the comparison is meaningless.
  gpu  keeps the published device and bfloat16 AMP.  Needs the GPU alone.

Environment: TREES (default "head new"; "headb" is the reference tree a second time, a run-to-run control),
EPOCHS (default 3), BATCH (batch-size override), RUNS_TAG (suffix of the run directory).
The schedule is shrunk identically for both trees (one- or two-epoch stages, evaluation every epoch).  The
string-hash seed is fixed because the trainers add up their loss terms in set order, which otherwise moves
the last digit of the logged total from run to run.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

S = Path(__file__).resolve().parent
MAIN = S.parents[2]
WORK = Path(os.environ["TRAINPAR_WORK"]).resolve()
TREES = {"head": WORK / "head", "headb": WORK / "head", "new": MAIN}
PY = sys.executable
R = MAIN / "outputs/IMUHOI++/RNN_cano"
REM = R / "remaining3_v5ar_vs_imuhoi3b_20261010/imhd"
HP = REM / "proposed/hp/human_pose_10100114_imhd_hp_remaining3_20261010/best.pt"
VC5 = REM / "proposed/vc_v5/velocity_contact_v5_10100229_imhd_vc_v5_remaining3_20261010/best.pt"
VCI = REM / "imuhoi3b/vc_imuhoi/velocity_contact_IMUHOI_10100654_imhd_vc_imuhoi_remaining3_20261010/best.pt"
OT_FULL = R / "ot_combo_20261110/local/imhd/v2c_lg_static_biclose_s42/v2c_lg_static_biclose/config.yaml"
# job -> (trainer, published config, published flags)
JOBS = {
    "vc_v5": ("vc", REM / "proposed/vc_config.yaml", ["--velocity_contact_arch", "v5", "--hp_ckpt", HP]),
    "vc_v4": ("vc", REM / "proposed/vc_config.yaml", ["--velocity_contact_arch", "v4", "--hp_ckpt", HP]),
    "vc_imuhoi": ("vc", REM / "imuhoi3b/vc_config.yaml", ["--velocity_contact_arch", "imuhoi", "--hp_ckpt", HP]),
    "ot_full": ("ot", OT_FULL, ["--joint_train", "--velocity_contact_arch", "v5", "--object_trans_arch", "v2",
                                "--hp_ckpt", HP, "--vc_ckpt", VC5]),
    "ot_imuhoi3b": ("ot", REM / "imuhoi3b/vc_imuhoi_ot_3branch/config.yaml",
                    ["--joint_train", "--velocity_contact_arch", "imuhoi", "--object_trans_arch", "imuhoi",
                     "--hp_ckpt", HP, "--vc_ckpt", VCI]),
}
ENTRY = {"vc": "train/rnn/train_velocity_contact.py", "ot": "train/rnn/train_object_trans.py"}
SHRINK = {"use_tensorboard": False, "eval_interval": 1, "joint_train_eval_interval": 1, "joint_train_epochs": 2,
          "vc_velocity_stage_epochs": 1, "vc_joint_stage_epochs": 1, "input_mix_end_epoch": 2}

mode, names = sys.argv[1], sys.argv[2:]
assert mode in ("cpu", "gpu") and names and all(n in JOBS for n in names)
assert (WORK / "head" / "train").is_dir(), f"no reference tree at {WORK / 'head'} (see the docstring)"
trees = os.environ.get("TREES", "head new").split()
epochs = os.environ.get("EPOCHS", "3")
(WORK / "cfg").mkdir(parents=True, exist_ok=True)
failures = 0
for name in names:
    kind, src, extra = JOBS[name]
    cfg = yaml.safe_load(Path(src).read_text())
    for key, value in SHRINK.items():
        if key in cfg:
            cfg[key] = value
    if os.environ.get("BATCH"):
        cfg["batch_size"] = int(os.environ["BATCH"])
    cfg_path = WORK / "cfg" / f"{mode}_{name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    out = WORK / "runs" / (mode + os.environ.get("RUNS_TAG", "")) / name
    for tree in trees:
        save = out / tree
        if save.exists() and any(save.rglob("*.pt")):
            print(f"[{name}/{tree}] already has checkpoints, skipping the run", flush=True)
            continue
        save.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED=os.environ.get("PYTHONHASHSEED", "0"))
        entry = kind
        if mode == "cpu":
            env.update(CUDA_VISIBLE_DEVICES="", TRAINPAR_THREADS=os.environ.get("TRAINPAR_THREADS", "8"))
        else:
            entry = ENTRY[kind]  # the real script path: other sessions' queue runners then see a training job
        argv = [PY, "-B", str(S / "run_train.py"), str(TREES[tree]), entry, "--cfg", str(cfg_path),
                "--save_dir", str(save), "--run_suffix", f"trainpar_{name}", "--seed", "42",
                "--train_datasets", "imhd", "--num_workers", "0" if mode == "cpu" else "2",
                "--simulate_imu_noise", "--epochs", epochs] + [str(x) for x in extra]
        env["TRAINPAR_DUMP"] = str(save / "first_step_dump.pt")
        t0 = time.time()
        with open(save / "train.log", "w") as log:
            rc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        print(f"[{name}/{tree}] exit {rc} in {time.time() - t0:.0f} s", flush=True)
        if rc:
            failures += 1
            print((save / "train.log").read_text()[-1500:], flush=True)
    if len(trees) == 2 and all(any((out / t).rglob("*.pt")) for t in trees):
        a, b = (out / t for t in trees)
        rc = subprocess.run([PY, "-B", str(S / "compare_ckpts.py"), str(a), str(b)]).returncode
        print(f"[{name}] checkpoint comparison exit {rc}", flush=True)
        failures += bool(rc)
        rc = subprocess.run([PY, "-B", str(S / "compare_dump.py"), str(a / "first_step_dump.pt"),
                             str(b / "first_step_dump.pt")], env=dict(os.environ, CUDA_VISIBLE_DEVICES="")).returncode
        print(f"[{name}] first-step forward / gradient comparison exit {rc}", flush=True)
        failures += bool(rc)
sys.exit(1 if failures else 0)
