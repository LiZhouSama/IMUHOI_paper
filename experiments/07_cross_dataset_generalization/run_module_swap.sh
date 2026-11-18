#!/usr/bin/env bash
# Module swap for the cross-dataset gap: mix OMOMO-trained and target-trained (in-domain) IMUHOI++ modules.
#
# Stage 1, HP vs VC/OT (2x2 with the existing in-domain and OMOMO-trained rows):
#   hp_own__vcot_omomo     target HP + OMOMO VC/OT
#   hp_omomo__vcot_own     OMOMO HP + target VC/OT
# Stage 2, VC vs OT at the target HP:
#   hp_own__vc_omomo__ot_own
#   hp_own__vc_own__ot_omomo
#
# Eval-only, same unified online protocol and flags as run_cross_dataset.sh. Modules exchange explicit outputs only
# (VC reads HP pose / joints / root / palms; OT reads VC contact, object-motion probabilities and object velocity), and
# the OMOMO and target run configs differ only in training-schedule keys, so the config choice does not change
# inference. Jobs run strictly one at a time and wait for a free GPU (shared WSL GPU).
#
#   bash experiments/07_cross_dataset_generalization/run_module_swap.sh
set -euo pipefail

ROOT=/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI
PY=${IMUHOI_PYTHON:-/home/l/anaconda3/envs/SAGE/bin/python}
RUNS=$ROOT/outputs/IMUHOI++/RNN_cano
OUT=$RUNS/cross_dataset_omomo_20261109/module_swap
cd "$ROOT"

# OMOMO-trained modules (same as run_cross_dataset.sh).
O_CFG=$RUNS/vc_v5_20260930_ot_omomo_v5ar_unified/v2_armrot_biclose/config.yaml
O_HP=$RUNS/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt
O_JOINT=$RUNS/vc_v5_20260930_ot_omomo_v5ar_unified/v2_armrot_biclose/object_trans_v2_10020305_omomo_ot_v2_armrot_biclose_20261002u
O_VC=$O_JOINT/best_velocity_contact.pt
O_OT=$O_JOINT/best_object_trans.pt

# Target-trained (in-domain, published) modules.
R3=$RUNS/remaining3_v5ar_vs_imuhoi3b_20261010
declare -A T_CFG T_HP T_JOINT
T_CFG[imhd]=$R3/imhd/proposed/v2_armrot_biclose/config.yaml
T_HP[imhd]=$R3/imhd/proposed/hp/human_pose_10100114_imhd_hp_remaining3_20261010/best.pt
T_JOINT[imhd]=$R3/imhd/proposed/v2_armrot_biclose/object_trans_v2_10100427_imhd_ot_v2_armrot_biclose_remaining3_20261010
T_CFG[hodome]=$R3/hodome/proposed/v2_armrot_biclose/config.yaml
T_HP[hodome]=$R3/hodome/proposed/hp/human_pose_10101550_hodome_hp_remaining3_20261010/best.pt
T_JOINT[hodome]=$R3/hodome/proposed/v2_armrot_biclose/object_trans_v2_10101710_hodome_ot_v2_armrot_biclose_remaining3_20261010
T_CFG[pahoi]=$R3/pahoi/proposed/v2_armrot_biclose/config.yaml
T_HP[pahoi]=$R3/pahoi/proposed/hp/human_pose_10100950_pahoi_hp_remaining3_20261010/best.pt
T_JOINT[pahoi]=$R3/pahoi/proposed/v2_armrot_biclose/object_trans_v2_10101149_pahoi_ot_v2_armrot_biclose_remaining3_20261010
T_CFG[behave]=$RUNS/vc_v5_20260930_ot_behave_v5ar/v2_armrot_biclose/config.yaml
T_HP[behave]=$RUNS/behave_full_trust_20260911/hp/human_pose_09111505_behave_hp_20260911/best.pt
T_JOINT[behave]=$RUNS/vc_v5_20260930_ot_behave_v5ar/v2_armrot_biclose/object_trans_v2_09301506_behave_ot_v2_armrot_biclose_20260930

wait_gpu() {
  while :; do
    local busy free
    busy=$(ps -eo args | grep -E "python[^ ]* .*(eval_batch_online|eval_IMUHOI|eval_comparison|train[A-Za-z_/]*\.py)" | grep -vc grep || true)
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [[ $busy -eq 0 && $free -ge 8000 ]]; then return; fi
    echo "[$(date '+%F %T')] waiting for GPU (busy=$busy free=${free}MiB)"
    sleep 60
  done
}

# run_cell <cell> <dataset> <config> <hp> <vc> <ot>
run_cell() {
  local cell=$1 ds=$2 cfg=$3 hp=$4 vc=$5 ot=$6
  local dir=$OUT/$cell json=$OUT/$cell/eval_$2.json
  mkdir -p "$dir"
  if [[ -f $json ]]; then echo "[skip] $json"; return; fi
  for f in "$cfg" "$hp" "$vc" "$ot"; do [[ -f $f ]] || { echo "missing $f"; exit 1; }; done
  wait_gpu
  echo "[$(date '+%F %T')] $cell -> $ds"
  "$PY" eval_batch_online.py --config "$cfg" --dataset "$ds" \
      --hp_ckpt "$hp" --vc_ckpt "$vc" --ot_ckpt "$ot" \
      --velocity_contact_arch v5 --object_trans_arch v2 \
      --simulate_imu_noise --simulate_imu_noise_seed 42 --seed 42 --num_workers 2 \
      --online_batch_size 48 --per_joint_rot_error \
      --output_json "$json" --sequence_records_json "$dir/eval_${ds}_records.json" \
      > "$dir/eval_${ds}.log" 2>&1
  echo "[$(date '+%F %T')] done $cell -> $ds"
}

DATASETS=(pahoi imhd hodome behave)
for ds in "${DATASETS[@]}"; do
  run_cell hp_own__vcot_omomo "$ds" "$O_CFG" "${T_HP[$ds]}" "$O_VC" "$O_OT"
  run_cell hp_omomo__vcot_own "$ds" "${T_CFG[$ds]}" "$O_HP" "${T_JOINT[$ds]}/best_velocity_contact.pt" "${T_JOINT[$ds]}/best_object_trans.pt"
done
for ds in "${DATASETS[@]}"; do
  run_cell hp_own__vc_omomo__ot_own "$ds" "${T_CFG[$ds]}" "${T_HP[$ds]}" "$O_VC" "${T_JOINT[$ds]}/best_object_trans.pt"
  run_cell hp_own__vc_own__ot_omomo "$ds" "${T_CFG[$ds]}" "${T_HP[$ds]}" "${T_JOINT[$ds]}/best_velocity_contact.pt" "$O_OT"
done

# Per-frame error exports for the IMHD grasp-onset analysis (scripts/analyze_cross_dataset_imhd_grasp_onset.py):
# target HP + target VC, with the target OT and with the OMOMO OT. Same metrics as the cells above.
FRAMES=$OUT/frame_errors
mkdir -p "$FRAMES"
for ot in own omomo; do
  npz=$FRAMES/imhd_ot_$ot.npz
  if [[ -f $npz ]]; then echo "[skip] $npz"; continue; fi
  if [[ $ot == own ]]; then ot_ckpt=${T_JOINT[imhd]}/best_object_trans.pt; else ot_ckpt=$O_OT; fi
  wait_gpu
  echo "[$(date '+%F %T')] frame export imhd, OT $ot"
  "$PY" eval_batch_online.py --config "${T_CFG[imhd]}" --dataset imhd \
      --hp_ckpt "${T_HP[imhd]}" --vc_ckpt "${T_JOINT[imhd]}/best_velocity_contact.pt" --ot_ckpt "$ot_ckpt" \
      --velocity_contact_arch v5 --object_trans_arch v2 \
      --simulate_imu_noise --simulate_imu_noise_seed 42 --seed 42 --num_workers 2 \
      --online_batch_size 48 --output_json "$FRAMES/eval_imhd_ot_$ot.json" --frame_errors_npz "$npz" \
      > "$FRAMES/eval_imhd_ot_$ot.log" 2>&1
done
echo "[$(date '+%F %T')] module swap done"
