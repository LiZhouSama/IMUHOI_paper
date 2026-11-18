#!/bin/bash
# Single GPU lane for the A3b queue: pops "<dataset> <pipeline> <condition>" lines from queue.txt (top first) and runs
# run_job.sh while holding the shared GPU gate of the VC-ablation lanes, and only once no other GPU python job is
# running (concurrent GPU jobs corrupt or stall on this WSL box). Edit queue.txt to reorder or cancel pending jobs.
#   nohup setsid bash worker.sh > worker.log 2>&1 &
ROOT=/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/vc_contact_oracle_20261105
GATE=/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/RNN_cano/vc_ablation_omomo_20261030/.gpu_gate.lock
NEED_MIB=7000
OTHERS='eval_batch_online|train_velocity_contact|train_object_trans|train_human_pose|train_joint|run_behave_full_pipeline_trust|run_remaining_datasets_comparison|dump_vc_features|dump_contact_oracle|dump_ot_predictions|eval_IMUHOI'
ts() { date +%FT%T; }
next_job() {
  (
    flock 8
    line=$(grep -m1 -v '^[[:space:]]*$' $ROOT/queue.txt)
    if [ -n "$line" ]; then
      awk -v l="$line" '!done && $0 == l {done = 1; next} {print}' $ROOT/queue.txt > $ROOT/queue.tmp \
        && mv $ROOT/queue.tmp $ROOT/queue.txt
    fi
    echo "$line"
  ) 8>$ROOT/.queue.lock
}
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
# Only real interpreter processes (first token ends in python): shells whose command line merely mentions
# these names (e.g. a grep or pgrep run by another session) must not block the lane.
gpu_busy() { pgrep -af '^[^ ]*python[0-9.]* ' | grep -E "$OTHERS"; }
echo "[$(ts)] WORKER START pid $$"
while true; do
  job=$(next_job)
  [ -z "$job" ] && break
  exec 9>"$GATE"
  flock 9
  waited=0
  while [ -n "$(gpu_busy)" ] || [ "$(free_mib)" -lt $NEED_MIB ]; do
    [ $waited = 0 ] && echo "[$(ts)] WAIT $job: $(gpu_busy | head -1 | cut -c1-120) free=$(free_mib)"
    waited=1; sleep 30
  done
  set -- $job
  echo "[$(ts)] START $job"
  timeout 3600 bash $ROOT/run_job.sh $job 9>&-
  rc=$?
  echo "[$(ts)] END $job rc=$rc $(grep -h '\[A3\]' $ROOT/${1}_${2}_${3}.log 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
  flock -u 9
  exec 9>&-
done
echo "[$(ts)] WORKER DONE"
