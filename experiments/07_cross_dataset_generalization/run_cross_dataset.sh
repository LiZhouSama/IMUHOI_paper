#!/usr/bin/env bash
# Cross-dataset generalization: IMUHOI++ trained on OMOMO only, evaluated on the
# full-sequence test sets of IMHD / BEHAVE / HODome / PAHOI.
#
# Unified online protocol (batch-online, window 60 / lookahead 10, HP smoothing 7,
# diff-3 velocity init, initial contact 0, Noitom noise seed 42, batch 48). The
# model FK uses the target dataset's canonical body model (SMPL-H for
# BEHAVE/IMHD/HODome, SMPL-X for PAHOI).
#
# Jobs run strictly one at a time (shared WSL GPU).
#
#   bash experiments/07_cross_dataset_generalization/run_cross_dataset.sh
set -euo pipefail

ROOT=/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI
PY=${IMUHOI_PYTHON:-/home/l/anaconda3/envs/SAGE/bin/python}
RUNS=$ROOT/outputs/IMUHOI++/RNN_cano
OUT=$RUNS/cross_dataset_omomo_20261109/imuhoi++
mkdir -p "$OUT"
cd "$ROOT"

# OMOMO unified-protocol run: VC-v5ar + OT v2_armrot_biclose, best checkpoints.
PP_DIR=$RUNS/vc_v5_20260930_ot_omomo_v5ar_unified/v2_armrot_biclose
PP_JOINT=$PP_DIR/object_trans_v2_10020305_omomo_ot_v2_armrot_biclose_20261002u

for ds in pahoi imhd hodome behave; do
  json=$OUT/eval_${ds}.json
  if [[ -f $json ]]; then echo "[skip] $json"; continue; fi
  echo "[$(date '+%F %T')] imuhoi++ -> $ds"
  "$PY" eval_batch_online.py --config "$PP_DIR/config.yaml" --dataset "$ds" \
      --hp_ckpt "$RUNS/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt" \
      --vc_ckpt "$PP_JOINT/best_velocity_contact.pt" \
      --ot_ckpt "$PP_JOINT/best_object_trans.pt" \
      --velocity_contact_arch v5 --object_trans_arch v2 \
      --simulate_imu_noise --simulate_imu_noise_seed 42 --seed 42 --num_workers 2 \
      --online_batch_size 48 --per_joint_rot_error \
      --output_json "$json" --sequence_records_json "$OUT/eval_${ds}_records.json" \
      > "$OUT/eval_${ds}.log" 2>&1
  echo "[$(date '+%F %T')] done imuhoi++ -> $ds"
done
echo "[$(date '+%F %T')] all done"
