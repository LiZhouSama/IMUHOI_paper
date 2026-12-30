#!/usr/bin/env bash
# Train one protocol-v3 ("paper") comparison baseline under GP-Paper 7-IMU noise
# and evaluate online on the full-sequence test split.
#
# Environment overrides:
#   PY               Python executable (default: python3)
#   DATASET          omomo | imhd | behave | hodome | pahoi
#   COMPARISON_ROOT  Output directory for <DATASET>/<METHOD>
#   CFG_PATH         Dataset config YAML (relocated for local or Colab)
#   NUM_WORKERS      DataLoader workers (default: 2)
#   PHYSICS_WORKERS  GlobalPose CPU physics pool size (default: 8)
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$WS"

METHOD="$1"
shift
DATASET="${DATASET:?DATASET is required}"
ROOT="${COMPARISON_ROOT:?COMPARISON_ROOT is required}"
CFG_PATH="${CFG_PATH:-configs/IMUHOI_train_rnn.yaml}"
PY="${PY:-python3}"
NUM_WORKERS="${NUM_WORKERS:-2}"
PHYSICS_WORKERS="${PHYSICS_WORKERS:-8}"

HOOK_DIR="$WS/experiments/21_gppaper_maintable/pyhook"
export IMUHOI_NOISE_MODEL="gp_paper"
export PYTHONPATH="$HOOK_DIR:$WS${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

if [ "$DATASET" = "omomo" ]; then
    dataset_args=(--dataset omomo)
else
    dataset_args=(--dataset "$DATASET" --schedule_scale auto)
fi

RUN="$ROOT/$METHOD"
mkdir -p "$RUN"

stamp() { date '+%Y-%m-%dT%H:%M:%S%z'; }
echo "$(stamp) start $METHOD $DATASET cfg=$CFG_PATH py=$PY $*" >> "$RUN/chain.log"

if [ ! -f "$RUN/train.done" ]; then
    resume=()
    if [ -f "$RUN/last.pt" ]; then
        echo "$(stamp) resuming from $RUN/last.pt" >> "$RUN/chain.log"
        resume=(--resume "$RUN/last.pt")
    fi
    "$PY" -m Comparisons.train_comparison \
        --method "$METHOD" \
        --cfg "$CFG_PATH" \
        --save_dir "$ROOT" \
        --run_name "$METHOD" \
        --protocol paper \
        --num_workers "$NUM_WORKERS" \
        --no-pin_memory \
        "${dataset_args[@]}" \
        "${resume[@]}" \
        "$@" >> "$RUN/train.log" 2>&1
    touch "$RUN/train.done"
    echo "$(stamp) trained" >> "$RUN/chain.log"
fi

CKPT="$RUN/selected.pt"
EVAL=("$PY" -m Comparisons.eval_comparison
    --method "$METHOD"
    --cfg "$CFG_PATH"
    --checkpoint "$CKPT"
    --dataset "$DATASET"
    --split test
    --physics_workers "$PHYSICS_WORKERS"
    --simulate_imu_noise
    --simulate_imu_noise_seed 42)

if [ ! -f "$RUN/eval_${DATASET}_test_online.json" ]; then
    "${EVAL[@]}" \
        --output_json "$RUN/eval_${DATASET}_test_online.json" >> "$RUN/eval_full.log" 2>&1
    echo "$(stamp) full test evaluated" >> "$RUN/chain.log"
fi

if [ "$METHOD" = "dip18" ] && [ ! -f "$RUN/eval_${DATASET}_test_online_gtroot.json" ]; then
    "${EVAL[@]}" --gt_root_trans \
        --output_json "$RUN/eval_${DATASET}_test_online_gtroot.json" >> "$RUN/eval_full_gtroot.log" 2>&1
    echo "$(stamp) full test evaluated (GT root translation)" >> "$RUN/chain.log"
fi
