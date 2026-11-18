#!/bin/bash
# Sequential GPU evals: published command, with (fix) and without (base) the HP v_init remap.
cd /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI
PY=/home/l/anaconda3/envs/SAGE/bin/python
for ds in omomo behave; do
  for v in base fix; do
    fix=0; [ "$v" = fix ] && fix=1
    echo "[$(date +%T)] start $ds $v"
    HPINIT_FIX=$fix $PY /tmp/claude-1000/-mnt-d-a-WORK-Projects-PhD-tasks-IMUHOI/5650717e-9758-4ab4-95f1-1a0f3f907b06/scratchpad/hpinit/run_eval_hpinit.py /tmp/claude-1000/-mnt-d-a-WORK-Projects-PhD-tasks-IMUHOI/5650717e-9758-4ab4-95f1-1a0f3f907b06/scratchpad/hpinit/argv_$ds.json /tmp/claude-1000/-mnt-d-a-WORK-Projects-PhD-tasks-IMUHOI/5650717e-9758-4ab4-95f1-1a0f3f907b06/scratchpad/hpinit/${ds}_${v}.json /tmp/claude-1000/-mnt-d-a-WORK-Projects-PhD-tasks-IMUHOI/5650717e-9758-4ab4-95f1-1a0f3f907b06/scratchpad/hpinit/${ds}_${v}_records.json > /tmp/claude-1000/-mnt-d-a-WORK-Projects-PhD-tasks-IMUHOI/5650717e-9758-4ab4-95f1-1a0f3f907b06/scratchpad/hpinit/${ds}_${v}.log 2>&1
    echo "[$(date +%T)] end $ds $v rc=$?"
  done
done
