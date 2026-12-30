#!/usr/bin/env bash
set -euo pipefail
VM="${1:?Usage: hotfix_vm.sh <tp1|tp2|tp3>}"
ROOT="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
SSH_CFG="${ROOT}/scripts/colab/ssh_config"
source "${ROOT}/scripts/colab/colab_env.sh"

ssh_retry() {
    for i in 1 2 3 4 5; do
        if ssh -F "${SSH_CFG}" "colab-${VM}" "$@" < /dev/null; then return 0; fi
        sleep 6
    done
    return 1
}

echo "=== [${VM}] tail vc log before hotfix ==="
ssh_retry "tail -n 20 /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/state/vc_*__vc.log 2>/dev/null | tail -n 30 || true"
sleep 5

echo "=== [${VM}] push fixed run_colab_job.py ==="
for i in 1 2 3 4 5; do
    if rsync -az -e "ssh -F ${SSH_CFG}" "${ROOT}/scripts/tpami_20261214/run_colab_job.py" "colab-${VM}:/content/IMUHOI/scripts/tpami_20261214/run_colab_job.py"; then
        break
    fi
    sleep 6
done
sleep 5

echo "=== [${VM}] clear failed/attempt1 markers for vc_*__vc ==="
ssh_retry "rm -f /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/state/vc_*__vc.failed /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/state/vc_*__vc.attempt1 && ls -la /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/state/"
echo "=== [${VM}] HOTFIX DONE ==="
