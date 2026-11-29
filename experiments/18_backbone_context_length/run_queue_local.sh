#!/bin/bash
# Sequential local queue of experiment-18 cells (one GPU job at a time on the WSL box).
# The queue file holds one "<dataset>:<core>:<W>" per line and is re-read before every
# chain, so pending cells can be reordered or moved to the server by editing it.
# A cell whose eval_<dataset>_best.json exists is skipped; a chain that exits non-zero
# (run_chain.py already retried each stage 5x) is not retried by this queue.
# Launch:
#   setsid nohup bash experiments/18_backbone_context_length/run_queue_local.sh <queue file> \
#       >> outputs/IMUHOI++/RNN_cano/backbone_ctx_20261123/queue_<name>.log 2>&1 < /dev/null &
cd /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI || exit 1
unset TMPDIR
PY=/home/l/anaconda3/envs/SAGE/bin/python
ROOT=outputs/IMUHOI++/RNN_cano/backbone_ctx_20261123
QUEUE=$1
LR=2e-3
EVAL_BATCH=48
declare -A FAILED
log() { echo "[$(date +%FT%T)] $*"; }

next_cell() {
  local line ds core w
  while read -r line; do
    line=${line%%#*}; line=$(echo "$line" | tr -d '[:space:]')
    [ -z "$line" ] && continue
    IFS=: read -r ds core w <<< "$line"
    [ -n "${FAILED[$line]}" ] && continue
    [ -f "$ROOT/${ds}_${core}_w$w/eval_${ds}_best.json" ] && continue
    echo "$line"; return
  done < "$QUEUE"
}

while true; do
  cell=$(next_cell)
  [ -z "$cell" ] && break
  IFS=: read -r DS CORE W <<< "$cell"
  RUN=$ROOT/${DS}_${CORE}_w$W
  if [ ! -f "$RUN/hp_config.yaml" ]; then
    $PY experiments/18_backbone_context_length/make_configs.py --dataset "$DS" --window "$W" \
        --core "$CORE" --lr $LR --run_dir "$RUN" || { FAILED[$cell]=1; log "$cell config FAILED"; continue; }
  fi
  log "$cell chain start"
  $PY experiments/18_backbone_context_length/run_chain.py --dataset "$DS" --run_dir "$RUN" \
      --online_batch_size $EVAL_BATCH
  rc=$?
  log "$cell chain exit $rc"
  [ $rc -ne 0 ] && FAILED[$cell]=1
done
log "queue done"
