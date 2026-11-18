#!/bin/bash
# Final online eval of the HP-smoothing retrain with the HP v_init remap (fix protocol).
cd /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI
E=experiments/12_hp_online_vinit_bug
echo "[$(date +%T)] start omomo sm7 fix"
HPINIT_FIX=1 /home/l/anaconda3/envs/SAGE/bin/python $E/scripts/run_eval_hpinit.py $E/smoothing_retrain/argv_omomo_sm7.json \
  $E/smoothing_retrain/results/omomo_sm7_fix.json $E/smoothing_retrain/results/omomo_sm7_fix_records.json \
  > $E/smoothing_retrain/results/omomo_sm7_fix.log 2>&1
echo "[$(date +%T)] end omomo sm7 fix rc=$?"
