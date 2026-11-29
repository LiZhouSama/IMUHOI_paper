#!/bin/bash
# OMOMO cells (README section 3: W=60 and W=120, LSTM and Mamba-2), strictly
# sequential on the local GPU (one GPU job at a time on the WSL box). Order:
# the W=120 pair first, then Mamba W=60, then LSTM W=60. run_chain.py skips
# finished stages, so relaunching resumes; a cell whose eval_omomo_best.json
# exists is skipped.
# Launch: setsid nohup bash experiments/18_backbone_context_length/run_omomo_local.sh \
#           >> outputs/IMUHOI++/RNN_cano/backbone_ctx_20261123/queue_omomo.log 2>&1 < /dev/null &
cd /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI || exit 1
unset TMPDIR
PY=/home/l/anaconda3/envs/SAGE/bin/python
ROOT=outputs/IMUHOI++/RNN_cano/backbone_ctx_20261123
LR=2e-3
EVAL_BATCH=48
for cell in lstm:120 mamba2:120 mamba2:60 lstm:60; do
  CORE=${cell%%:*}; W=${cell##*:}
  RUN=$ROOT/omomo_${CORE}_w$W
  if [ -f $RUN/eval_omomo_best.json ]; then
    echo "[$(date +%FT%T)] $CORE W=$W already evaluated, skipped"; continue
  fi
  if [ ! -f $RUN/hp_config.yaml ]; then
    $PY experiments/18_backbone_context_length/make_configs.py --dataset omomo --window $W --core $CORE --lr $LR --run_dir $RUN
  fi
  echo "[$(date +%FT%T)] $CORE W=$W chain start"
  $PY experiments/18_backbone_context_length/run_chain.py --dataset omomo --run_dir $RUN --online_batch_size $EVAL_BATCH
  rc=$?
  echo "[$(date +%FT%T)] $CORE W=$W chain exit $rc"
done
echo "[$(date +%FT%T)] queue done"
