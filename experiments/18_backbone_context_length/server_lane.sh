#!/bin/bash
# Run one experiment-18 chain inside the server container (mmzhou_imuhoi) on an idle GPU.
# GPU choice per attempt: free memory >= NEED_MIB, not claimed by another lane of this
# workspace, lowest utilisation first, then most free memory. A failed chain (run_chain.py
# already retried each stage 5x) releases its GPU, avoids it once and is relaunched;
# run_chain.py skips finished stages, so a relaunch resumes.
# Usage (inside the container):
#   bash experiments/18_backbone_context_length/server_lane.sh <run_dir> <online_batch_size> [NEED_MIB]
# The dataset is the run dir's name prefix (behave_lstm_w60 -> behave, pahoi_mamba2_w120 -> pahoi).
cd /workspace/IMUHOI_ctx18 || exit 1
export IMUHOI_ROOT=/workspace/IMUHOI_ctx18
export IMUHOI_PYTHON=/workspace/envs/IMUHOI/bin/python
RUN=$1
EVAL_BATCH=$2
NEED=${3:-10000}
LANE=$(basename "$RUN")
DATASET=${LANE%%_*}
CLAIMS=/workspace/IMUHOI_ctx18/gpu_claims
mkdir -p "$CLAIMS"
log() { echo "[$(date +%FT%T)] [$LANE] $*"; }

pick_gpu() {
  # prints "<index>" of the best unclaimed GPU with enough free memory, or nothing
  local avoid=$1
  nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
  while IFS=', ' read -r idx free util; do
    [ "$free" -ge "$NEED" ] || continue
    [ "$idx" = "$avoid" ] && continue
    if [ -d "$CLAIMS/gpu$idx" ] && [ "$(cat "$CLAIMS/gpu$idx/lane" 2>/dev/null)" != "$LANE" ]; then continue; fi
    echo "$util $((100000 - free)) $idx"
  done | sort -n -k1,1 -k2,2 | head -1 | awk '{print $3}'
}

AVOID=""
for attempt in 1 2 3 4 5 6; do
  while true; do
    GPU=$(pick_gpu "$AVOID")
    if [ -z "$GPU" ] && [ -n "$AVOID" ]; then GPU=$(pick_gpu ""); fi
    if [ -n "$GPU" ] && mkdir "$CLAIMS/gpu$GPU" 2>/dev/null; then
      echo "$LANE" > "$CLAIMS/gpu$GPU/lane"
      break
    fi
    sleep 120
  done
  log "attempt $attempt on GPU $GPU ($(nvidia-smi -i "$GPU" --query-gpu=name,memory.free,utilization.gpu --format=csv,noheader))"
  CUDA_VISIBLE_DEVICES=$GPU $IMUHOI_PYTHON experiments/18_backbone_context_length/run_chain.py \
      --dataset "$DATASET" --run_dir "$RUN" --online_batch_size "$EVAL_BATCH"
  rc=$?
  rm -rf "$CLAIMS/gpu$GPU"
  log "chain exit $rc on GPU $GPU"
  [ $rc -eq 0 ] && exit 0
  AVOID=$GPU
done
log "giving up"
exit 1
