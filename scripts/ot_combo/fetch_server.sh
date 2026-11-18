#!/bin/bash
# Copy server eval JSONs (combo runs + final-checkpoint evals of the OT-ablation
# reference rows) into the local tree, preserving layout.
# usage: scripts/ot_combo/fetch_server.sh   (needs the SSH helpers in $SSH_HELPER_DIR)
set -e
H=${SSH_HELPER_DIR:-/tmp/claude-1000/-mnt-d-a-WORK-Projects-PhD-tasks-IMUHOI/41134fde-132c-4852-8042-0aedd784d28b/scratchpad}
ROOT=/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI
A=outputs/IMUHOI++/RNN_cano
timeout 600 $H/ssh_srv.sh "docker exec mmzhou_imuhoi bash -c 'cd /workspace/IMUHOI && find $A/ot_combo_20261110/formal $A/ot_combo_20261110/lanes.log $A/ot_ablation_20261102/omomo/full $A/ot_ablation_20261102/revisions/omomo_biclose_regroup_20261105/formal/learned_gate $A/ot_ablation_20261102/revisions/omomo_biclose_regroup_20261105/formal/no_closedloop $A/ot_ablation_20261102/revisions/remaining4_new_settings_20261107/formal/*/full $A/ot_ablation_20261102/revisions/remaining4_new_settings_20261107/formal/*/learned_gate $A/ot_ablation_20261102/revisions/remaining4_new_settings_20261107/formal/*/no_closedloop \( -name \"eval_*.json\" -o -name lanes.log -o -name config.yaml -o -name experiment_manifest.json \) -not -path \"*/object_trans_*/*\" 2>/dev/null | tar czf - -T -'" > /tmp/combo_fetch.tgz
cd $ROOT && tar xzf /tmp/combo_fetch.tgz && rm -f /tmp/combo_fetch.tgz
echo fetched
