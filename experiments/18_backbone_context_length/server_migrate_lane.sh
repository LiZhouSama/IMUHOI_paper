#!/bin/bash
# Host-side: once lane <wait_lane> has finished, move the running chain <move_run> to the GPU
# that lane released. Mamba-2 on a GPU shared with another user's 100 %-util job runs ~5.5x
# slower per step than on an otherwise idle 3090 (Triton launches many small kernels; measured
# 713 vs 129 ms/step on 2026-11-25), so the slow lane is stopped and relaunched; run_chain.py
# resumes every stage from its last.pt (checkpoints are written atomically).
# A chain that is already evaluating is left alone (evaluation does not resume).
# Usage (as llz on the host):
#   setsid nohup bash server_migrate_lane.sh <wait_lane> <move_run> <eval_batch> <need_mib> \
#       >> /disk3/linlizhou/IMUHOI_ctx18/migrate.log 2>&1 < /dev/null &
WS=/disk2/mmzhou/IMUHOI_ctx18
CT=/workspace/IMUHOI_ctx18
REL=outputs/IMUHOI++/RNN_cano/backbone_ctx_20261123
WAIT=$1; MOVE=$2; EVAL_BATCH=$3; NEED=$4
log() { echo "[$(date +%FT%T)] [migrate $MOVE] $*"; }
in_ct() { docker exec mmzhou_imuhoi "$@"; }
# "[b]ehave..." keeps pgrep/pkill from matching their own command line.
PAT="[${MOVE:0:1}]${MOVE:1}"

until grep -qE "chain exit|giving up" "$WS/lane_$WAIT.log"; do sleep 300; done
log "lane $WAIT finished: $(grep -E 'chain exit|giving up' "$WS/lane_$WAIT.log" | tail -1)"
sleep 60  # let the finished lane release its GPU claim

if grep -q "chain exit 0" "$WS/lane_$MOVE.log"; then log "already finished, nothing to move"; exit 0; fi
last_run=$(grep " RUN " "$WS/$REL/$MOVE/chain.log" | tail -1)
case "$last_run" in *"RUN eval"*) log "in evaluation, not moving"; exit 0;; esac
best=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
       awk -F', ' -v need="$NEED" '$2 >= need && $3 <= 20 {print $1}' | head -1)
if [ -z "$best" ]; then log "no GPU with >= $NEED MiB free and <= 20 % util; not moving"; exit 0; fi
log "target GPU $best is idle; stopping the running chain"

in_ct pkill -TERM -f "server_lane.sh .*$PAT"
sleep 2
in_ct pkill -TERM -f "run_chain.py --run_dir .*$PAT"
sleep 2
in_ct pkill -TERM -f "run_suffix $PAT"
for i in $(seq 1 60); do in_ct pgrep -f "$PAT" > /dev/null || break; sleep 5; done
if in_ct pgrep -f "$PAT" > /dev/null; then
  log "still alive after 5 min, sending KILL"; in_ct pkill -KILL -f "$PAT"; sleep 10
fi
for d in "$WS"/gpu_claims/gpu*; do
  [ "$(cat "$d/lane" 2>/dev/null)" = "$MOVE" ] && in_ct rm -rf "$CT/gpu_claims/$(basename "$d")"
done
in_ct bash -c "echo '[$(date +%FT%T)] [$MOVE] stopped by server_migrate_lane.sh, relaunching' >> $CT/lane_$MOVE.log"
docker exec -d -e PYTHONPATH=/tmp/llz_pydeps -e TRITON_CACHE_DIR=/tmp/llz_triton_cache mmzhou_imuhoi \
  bash -c "cd $CT && setsid bash experiments/18_backbone_context_length/server_lane.sh $CT/$REL/$MOVE $EVAL_BATCH $NEED >> lane_$MOVE.log 2>&1 < /dev/null"
sleep 30
log "relaunched: $(tail -n 2 "$WS/lane_$MOVE.log" | head -1)"
