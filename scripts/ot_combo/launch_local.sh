#!/bin/bash
# Local launcher for the 2026-11-10 OT combination search (same recipe as the
# server OT ablation: published HP/VC stages, OT + joint retrained, unified 7/3
# online eval on the seed-42 noise draw).
# usage: scripts/ot_combo/launch_local.sh <ds> <variant> [seed]
set -e
DS=$1; VAR=$2; SEED=${3:-42}
ROOT=/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI
PY=/home/l/anaconda3/envs/SAGE/bin/python
A=$ROOT/outputs/IMUHOI++/RNN_cano
R=$A/ot_combo_20261110/local
case $DS in
  omomo) HP=$A/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt; VC=$(ls $A/vc_v5_20260930/omomo_v5ar/*/best.pt);;
  behave) HP=$A/behave_full_trust_20260911/hp/human_pose_09111505_behave_hp_20260911/best.pt; VC=$(ls $A/vc_v5_20260930/behave_v5ar/*/best.pt);;
  imhd|pahoi|hodome) HP=$(ls $A/remaining3_v5ar_vs_imuhoi3b_20261010/$DS/proposed/hp/*/best.pt); VC=$(ls $A/remaining3_v5ar_vs_imuhoi3b_20261010/$DS/proposed/vc_v5/*/best.pt);;
  *) echo "bad dataset $DS"; exit 2;;
esac
[ -f "$HP" ] && [ -f "$VC" ] || { echo "missing upstream"; exit 3; }
OUT=$R/$DS/${VAR}_s$SEED
RES=()
if [ -e "$OUT" ]; then
  # RESUME=1: the orchestrator resumes an interrupted stage from last*.pt (or only redoes the evals).
  [ "${RESUME:-0}" = 1 ] || { echo "refusing to overwrite $OUT"; exit 4; }
  RES=(--resume)
fi
mkdir -p $R/logs
cd $ROOT
export IMUHOI_PYTHON=$PY OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
exec $PY -u scripts/run_behave_full_pipeline_trust.py --dataset $DS \
  --experiment_root $OUT --run_tag combo_${DS}_${VAR}_s${SEED} --vc_arch v5 --skip_hp $HP --skip_vc $VC \
  --max_parallel 1 --max_attempts 1 --variants $VAR --gpu 0 --seed $SEED --eval_seed 42 --num_workers 2 \
  --eval_batch_size 48 --eval_records \
  --set human_pose_smoothing_half_width=7 --set online_obj_vel_init_diff_frames=3 \
  --set v2_fk_filter_alpha=0.35 --set v2_fk_filter_beta=0.05 --set v5_heading_normalize_imu=false \
  --set v5_init_noise_prob=0.5 --set v5_obj_vel_init_noise_std=0.2 --set v5_hand_vel_init_noise_std=0.2 \
  --set v5_contact_init_flip_prob=0.0 "${RES[@]}" >> $R/logs/${DS}_${VAR}_s${SEED}.log 2>&1
