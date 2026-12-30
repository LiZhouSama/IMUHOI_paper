#!/usr/bin/env bash
# Pre-stage (upload & extract) data_tp3.tar.zst onto a busy strong VM (e.g. tp2 G4)
# while it finishes its current queue, eliminating idle GPU wait before rollover.
# Safely pauses orchestrator SSH sync on TARGET_VM during upload (kernel keepalive stays active).
# Usage: bash scripts/tpami_20261214/prestage_tp3.sh <tp2|tp1>
set -euo pipefail

TARGET_VM="${1:?Usage: prestage_tp3.sh <tp2|tp1>}"
ROOT="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
CAMP="${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab"
SSH_CFG="${ROOT}/scripts/colab/ssh_config"
BUNDLES="/tmp/tpami_20261214_bundles"
PAUSE_FLAG="${CAMP}/PAUSE_SYNC_${TARGET_VM}"
source "${ROOT}/scripts/colab/colab_env.sh"

cleanup() {
    rm -f "${PAUSE_FLAG}"
}
trap cleanup EXIT

touch "${PAUSE_FLAG}"
sleep 5

ssh_run() {
    local attempt=0
    while [ "${attempt}" -lt 8 ]; do
        attempt=$((attempt + 1))
        if ssh -F "${SSH_CFG}" "colab-${TARGET_VM}" "$@" < /dev/null; then
            return 0
        fi
        echo "[prestage->${TARGET_VM}] ssh retry ${attempt}..."
        sleep 10
    done
    return 1
}

rsync_push() {
    local src="$1" dst="$2" extra="${3:-}" attempt=0
    while [ "${attempt}" -lt 8 ]; do
        attempt=$((attempt + 1))
        if rsync -av --partial ${extra} --progress -e "ssh -F ${SSH_CFG}" "${src}" "colab-${TARGET_VM}:${dst}"; then
            return 0
        fi
        echo "[prestage->${TARGET_VM}] rsync retry ${attempt}..."
        sleep 12
    done
    return 1
}

echo "[$(date +%T)] Pre-staging data_tp3.tar.zst (6.5 GB) onto ${TARGET_VM}..."
ssh_run "mkdir -p /content/bundles && df -h /content"
sleep 4

rsync_push "${BUNDLES}/data_tp3.tar.zst" "/content/bundles/data_tp3.tar.zst" "--append-verify"
sleep 4

echo "[$(date +%T)] Extracting data_tp3.tar.zst on ${TARGET_VM}..."
ssh_run "bash -lc '
set -euo pipefail
cd /content/IMUHOI
zstd -d -c /content/bundles/data_tp3.tar.zst | tar -xf -
rm -f /content/bundles/data_tp3.tar.zst
touch /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/PRESTAGED_tp3
ls -d process/IMUHOI++cano/processed_*
'"
echo "[$(date +%T)] PRESTAGE COMPLETE on ${TARGET_VM}!"
