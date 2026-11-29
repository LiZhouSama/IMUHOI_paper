#!/bin/bash
# Learning-rate probe for the Mamba-2 backbone: HP stage only, BEHAVE, W=60,
# 160 epochs (before the first lr milestone at 329), validation every 16 epochs.
# Usage: lr_probe.sh <lr> [<lr> ...]
cd /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI || exit 1
PY=/home/l/anaconda3/envs/SAGE/bin/python
ROOT=outputs/IMUHOI++/RNN_cano/backbone_ctx_20261123/lrprobe
for lr in "$@"; do
  RUN=$ROOT/w60_lr$lr
  $PY experiments/18_backbone_context_length/make_configs.py --window 60 --core mamba2 --lr $lr --run_dir $RUN
  echo "[$(date +%FT%T)] probe lr=$lr start" >> $ROOT/probe.log
  TMPDIR=/tmp $PY train/rnn/train_human_pose.py --cfg $RUN/hp_config.yaml --save_dir $RUN/hp \
    --run_suffix lrprobe_w60_lr$lr --seed 42 --train_datasets behave --num_workers 2 \
    --simulate_imu_noise --epochs 160 > $RUN/hp.log 2>&1
  rc=$?
  echo "[$(date +%FT%T)] probe lr=$lr exit $rc" >> $ROOT/probe.log
done
