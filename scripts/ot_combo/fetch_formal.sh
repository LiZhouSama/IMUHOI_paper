#!/bin/bash
# Copy the server combo runs' eval JSONs / records / configs / logs (ot_combo_20261110/formal and
# lanes.log) into the local tree, preserving layout. Checkpoints stay on the server.
# usage: scripts/ot_combo/fetch_formal.sh   (needs the SSH helpers in $SSH_HELPER_DIR)
set -e
H=${SSH_HELPER_DIR:-/tmp/claude-1000/-mnt-d-a-WORK-Projects-PhD-tasks-IMUHOI/41134fde-132c-4852-8042-0aedd784d28b/scratchpad}
ROOT=/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI
A=outputs/IMUHOI++/RNN_cano/ot_combo_20261110
T=$(mktemp -d)
timeout 600 $H/ssh_srv.sh "docker exec mmzhou_imuhoi bash -c 'cd /workspace/IMUHOI && find $A/formal $A/lanes.log $A/pool_3090.txt $A/pool_a100.txt \( -name \"eval_*.json\" -o -name lanes.log -o -name \"pool_*.txt\" -o -name config.yaml -o -name orchestrator.log -o -name experiment_manifest.json \) -not -path \"*/object_trans_*/*\" 2>/dev/null | tar czf - -T -'" > $T/f.tgz
cd $ROOT && tar xzf $T/f.tgz && rm -rf $T
echo "fetched $(find $A/formal -name 'eval_*_best_records.json' | wc -l) best-record files"
