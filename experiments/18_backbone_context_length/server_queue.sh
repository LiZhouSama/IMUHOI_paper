#!/bin/bash
# Sequential server queue (inside the container): runs server_lane.sh for each run dir in
# turn, so the server holds at most one experiment-18 GPU job. The queue file holds one
# run dir (relative to the workspace) per line and is re-read before every chain; a run
# whose chain.log says "chain complete" is skipped, a lane that gives up is not retried.
# Usage (inside the container):
#   setsid nohup bash experiments/18_backbone_context_length/server_queue.sh <queue file> [NEED_MIB] \
#       >> server_queue.log 2>&1 < /dev/null &
cd /workspace/IMUHOI_ctx18 || exit 1
QUEUE=$1
NEED=${2:-10000}
declare -A FAILED
log() { echo "[$(date +%FT%T)] [queue] $*"; }

next_run() {
  local line
  while read -r line; do
    line=${line%%#*}; line=$(echo "$line" | tr -d '[:space:]')
    [ -z "$line" ] && continue
    [ -n "${FAILED[$line]}" ] && continue
    # A run archived to /disk3 is a symlink that dangles inside the container.
    [ -L "$line" ] && [ ! -e "$line" ] && continue
    grep -q "chain complete" "$line/chain.log" 2>/dev/null && continue
    echo "$line"; return
  done < "$QUEUE"
}

while true; do
  run=$(next_run)
  [ -z "$run" ] && break
  log "start $run"
  bash experiments/18_backbone_context_length/server_lane.sh "$run" 48 "$NEED" >> "lane_$(basename "$run").log" 2>&1
  rc=$?
  log "end $run rc=$rc"
  [ $rc -ne 0 ] && FAILED[$run]=1
done
log "queue done"
