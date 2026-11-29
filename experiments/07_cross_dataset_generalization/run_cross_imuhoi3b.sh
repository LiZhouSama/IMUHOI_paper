#!/usr/bin/env bash
# OMOMO-trained 3-branch IMUHOI (the IMUHOI row of tab:sota_object_metrics) on the four other datasets, with the
# current code (online HP v_init fix of 2026-11-18), for the side-by-side table with IMUHOI++ in tab:cross_dataset.
#
# The command is the paper_hpfix main__imuhoi__omomo command (same checkpoints, same flags) with --dataset changed.
# The 2026-11-09 run in ../imuhoi3b/ used the same checkpoints with the pre-fix code.
#
# GPU sharing: while the paper_hpfix worker queue is alive, this script holds that queue's per-GPU launch lock, so the
# worker finishes its current job and then waits; jobs here start only when no other eval/train process runs.
#
#   bash experiments/07_cross_dataset_generalization/run_cross_imuhoi3b.sh
set -euo pipefail

ROOT=/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI
PY=${IMUHOI_PYTHON:-/home/l/anaconda3/envs/SAGE/bin/python}
RUNS=$ROOT/outputs/IMUHOI++/RNN_cano
OUT=$RUNS/cross_dataset_omomo_20261109/imuhoi3b_hpfix
CFG=$RUNS/imuhoi3b_20261012_omomo_unified/vc_imuhoi_ot_3branch/config.yaml
JOINT=$RUNS/imuhoi3b_20261012_omomo_unified/vc_imuhoi_ot_3branch/object_trans_IMUHOI_vc_IMUHOI_10121941_omomo_ot_vc_imuhoi_ot_3branch_20261012u
HP=$JOINT/best_human_pose.pt
OT=$JOINT/best_object_trans.pt
VC=$RUNS/imuhoi3b_20261008_omomo/vc_imuhoi/velocity_contact_IMUHOI_10081945_omomo_vc_imuhoi_20261008/best.pt
GATE=$RUNS/paper_hpfix_20261118/queue/locks/gpu0.launch.lock
cd "$ROOT"
mkdir -p "$OUT"
for f in "$CFG" "$HP" "$VC" "$OT"; do [[ -f $f ]] || { echo "missing $f"; exit 1; }; done

if [[ -f $GATE ]]; then
  exec 9>>"$GATE"
  echo "[$(date '+%F %T')] taking the paper_hpfix launch lock"
  flock 9
fi

wait_gpu() {
  while :; do
    local busy free
    busy=$(ps -eo args | grep -E "python[^ ]* .*(eval_batch_online|eval_IMUHOI|eval_comparison|run_job\.py|dump_[a-z_]+\.py|train[A-Za-z_/]*\.py)" | grep -vc grep || true)
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [[ $busy -eq 0 && $free -ge 8000 ]]; then return; fi
    echo "[$(date '+%F %T')] waiting for GPU (busy=$busy free=${free}MiB)"
    sleep 30
  done
}

for ds in imhd pahoi hodome behave; do
  json=$OUT/eval_$ds.json
  if [[ -f $json ]]; then echo "[skip] $json"; continue; fi
  wait_gpu
  echo "[$(date '+%F %T')] IMUHOI 3b (OMOMO) -> $ds"
  "$PY" eval_batch_online.py --config "$CFG" --dataset "$ds" \
      --hp_ckpt "$HP" --vc_ckpt "$VC" --ot_ckpt "$OT" \
      --velocity_contact_arch imuhoi --object_trans_arch imuhoi \
      --simulate_imu_noise --simulate_imu_noise_seed 42 --seed 42 --num_workers 2 --online_batch_size 48 \
      --output_json "$json" --sequence_records_json "$OUT/eval_${ds}_records.json" \
      > "$OUT/eval_$ds.log" 2>&1
  echo "[$(date '+%F %T')] done $ds"
done
echo "[$(date '+%F %T')] all done"
