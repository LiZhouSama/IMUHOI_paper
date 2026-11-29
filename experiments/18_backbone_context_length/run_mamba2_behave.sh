#!/bin/bash
# First Mamba-2 cells on BEHAVE: W=60, then W=240, strictly sequential
# (one GPU job at a time on the WSL box). lr 2e-3 from the HP probe
# (lrprobe/: 2e-3 0.00655 < 1e-3 0.00676 < 5e-4 0.00706), equal to the
# published LSTM lr. run_chain.py skips finished stages, so relaunching resumes.
# Launch: setsid nohup bash experiments/18_backbone_context_length/run_mamba2_behave.sh \
#           > outputs/IMUHOI++/RNN_cano/backbone_ctx_20261123/queue.log 2>&1 < /dev/null &
cd /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI || exit 1
unset TMPDIR
PY=/home/l/anaconda3/envs/SAGE/bin/python
ROOT=outputs/IMUHOI++/RNN_cano/backbone_ctx_20261123
LR=2e-3
for spec in 60:48 240:32; do
  W=${spec%%:*}; EVAL_BATCH=${spec##*:}
  RUN=$ROOT/behave_mamba2_w$W
  if [ ! -f $RUN/hp_config.yaml ]; then
    $PY experiments/18_backbone_context_length/make_configs.py --window $W --core mamba2 --lr $LR --run_dir $RUN
  fi
  echo "[$(date +%FT%T)] W=$W chain start"
  $PY experiments/18_backbone_context_length/run_chain.py --run_dir $RUN --online_batch_size $EVAL_BATCH
  rc=$?
  echo "[$(date +%FT%T)] W=$W chain exit $rc"
done
