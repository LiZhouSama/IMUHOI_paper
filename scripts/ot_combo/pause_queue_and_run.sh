#!/bin/bash
# Run one command alone on the GPU between two queue jobs, then resume the local queue.
#   pause_queue_and_run.sh "<command>"
# Sets the queue STOP flag, waits for the running queue to finish its current job and exit, runs the
# command, then relaunches local_queue.sh with the job list read from $R/resume_jobs.txt at that
# moment (one ds:variant:seed per line; finished jobs are skipped by the queue itself).
ROOT=/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI
R=$ROOT/outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local
CMD=$1
log() { echo "[$(date +%F' '%T)] $*" >> $R/queue.log; }
busy() { pgrep -f "^[^ ]*python[0-9.]* [^ ]*(eval_batch_online|train_object_trans|train_velocity_contact|train_human_pose)\.py" >/dev/null; }
touch $R/STOP
while pgrep -f "^/bin/bash scripts/ot_combo/local_queue\.sh" >/dev/null; do sleep 60; done
while busy; do sleep 60; done
log "PAUSE run: $CMD"
cd $ROOT
bash -c "$CMD" >> $R/logs/extra_evals.log 2>&1
log "PAUSE done rc=$?"
rm -f $R/STOP
JOBS=$(grep -vE '^\s*(#|$)' $R/resume_jobs.txt | tr '\n' ' ')
log "RESUME $JOBS"
nohup setsid /bin/bash scripts/ot_combo/local_queue.sh $JOBS > /dev/null 2>&1 &
