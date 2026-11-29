#!/usr/bin/env bash
# PAHOI fix campaign, local lane: retrain + evaluate the four protocol-v3 baselines on the fixed PAHOI
# corpus with the published chain script (same command, seed and schedule as all4_cano_20261023).
# At most MAX_JOBS chains run at once and a chain starts only while the GPU has room (WSL pages instead
# of raising OOM).  Re-running skips finished chains; an unfinished training resumes from last.pt.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
ROOT=outputs/pahoifix_20261120/comparisons/pahoi
MAX_JOBS="${1:-2}"
MAX_USED_MIB="${2:-11000}"
SETTLE_S=240
LOG="$ROOT/queue.log"
mkdir -p "$ROOT"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
done_run() {
    local m="$1" last
    last=$(tail -n 1 "$ROOT/$m/chain.log" 2>/dev/null)
    if [ "$m" = dip18 ]; then [[ "$last" == *"(GT root translation)"* ]]; else [[ "$last" == *"full test evaluated" ]]; fi
}
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1; }

log "queue start (max $MAX_JOBS, launch below $MAX_USED_MIB MiB)"
for m in globalpose tip transpose dip18; do
    if done_run "$m"; then log "skip $m (finished)"; continue; fi
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ] || [ "$(gpu_used)" -ge "$MAX_USED_MIB" ]; do sleep 30; done
    log "start $m (GPU used $(gpu_used) MiB)"
    ( COMPARISON_ROOT="$ROOT" DATASET=pahoi scripts/run_comparison_chain_20261023.sh "$m"
      echo "$(date '+%F %T') end $m rc=$?" >> "$ROOT/$m/queue_end.log" ) &
    sleep "$SETTLE_S"
done
wait
log "queue finished"
