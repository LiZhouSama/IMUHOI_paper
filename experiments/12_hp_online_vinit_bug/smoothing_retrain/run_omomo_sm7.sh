#!/bin/bash
# HP-smoothing check (2026-11-17): OMOMO VC-v5ar retrained with HP smoothing 7 (otherwise identical to the
# 09-30 run, outputs/IMUHOI++/RNN_cano/vc_v5_20260930/train_vc.sh), then OT + joint with the published
# v2c_lg_static_biclose recipe (scripts/ot_combo/launch_local.sh) on top of it, seed 42, eval seed 42.
set -u
cd /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI || exit 1
PY=/home/l/anaconda3/envs/SAGE/bin/python
A=outputs/IMUHOI++/RNN_cano
ROOT=$A/hp_smoothing_vc_20261117
E=experiments/12_hp_online_vinit_bug/smoothing_retrain
HP=$A/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt
mkdir -p $ROOT
SUFFIX=omomo_vc_v5ar_sm7_20261117
SAVE=$ROOT/omomo_v5ar_sm7
echo "[$(date +%FT%T)] VC start"
$PY train/rnn/train_velocity_contact.py --cfg $E/vc_config_omomo_v5ar_sm7.yaml --save_dir $SAVE \
  --run_suffix $SUFFIX --seed 42 --train_datasets omomo --num_workers 2 --simulate_imu_noise \
  --epochs 300 --velocity_contact_arch v5 --hp_ckpt $HP >> $ROOT/vc_omomo_sm7.log 2>&1
rc=$?; echo "[$(date +%FT%T)] VC exit $rc"; [ $rc -eq 0 ] || exit $rc
VC=$(ls $SAVE/velocity_contact_v5_*_${SUFFIX}/best.pt)
[ -f "$VC" ] || { echo "no VC best.pt"; exit 3; }
OUT=$ROOT/omomo/v2c_lg_static_biclose_s42
mkdir -p $ROOT/omomo
export IMUHOI_PYTHON=$PY OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
echo "[$(date +%FT%T)] OT+joint start (VC=$VC)"
$PY -u scripts/run_behave_full_pipeline_trust.py --dataset omomo \
  --experiment_root $OUT --run_tag hpsm_omomo_v2c_lg_static_biclose_s42 --vc_arch v5 --skip_hp $HP --skip_vc $VC \
  --max_parallel 1 --max_attempts 1 --variants v2c_lg_static_biclose --gpu 0 --seed 42 --eval_seed 42 --num_workers 2 \
  --eval_batch_size 48 --eval_records \
  --set human_pose_smoothing_half_width=7 --set online_obj_vel_init_diff_frames=3 \
  --set v2_fk_filter_alpha=0.35 --set v2_fk_filter_beta=0.05 --set v5_heading_normalize_imu=false \
  --set v5_init_noise_prob=0.5 --set v5_obj_vel_init_noise_std=0.2 --set v5_hand_vel_init_noise_std=0.2 \
  --set v5_contact_init_flip_prob=0.0 >> $ROOT/ot_omomo_sm7.log 2>&1
rc=$?; echo "[$(date +%FT%T)] OT+joint exit $rc"; exit $rc
