#!/bin/bash
# Sequential local queue (one GPU job at a time on WSL): local_queue.sh ds:variant:seed ...
ROOT=/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI
R=$ROOT/outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local
mkdir -p $R
log() { echo "[$(date +%F' '%T)] $*" >> $R/queue.log; }
busy() { pgrep -f "^[^ ]*python[0-9.]* [^ ]*(eval_batch_online|train_object_trans|train_velocity_contact|train_human_pose)\.py" >/dev/null; }
for job in "$@"; do
  IFS=: read DS VAR SEED <<< "$job"
  [ -e $R/STOP ] && { log "stop flag"; exit 0; }
  [ -e $R/$DS/${VAR}_s$SEED ] && { log "exists, skip $job"; continue; }
  while busy; do sleep 60; done
  log "START $job"
  if $ROOT/scripts/ot_combo/launch_local.sh $DS $VAR $SEED; then rc=0; else rc=$?; fi
  find $R/$DS/${VAR}_s$SEED -name 'last*.pt' -delete 2>/dev/null
  log "END $job rc=$rc"
done
log "queue finished"
