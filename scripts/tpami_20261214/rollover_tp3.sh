#!/usr/bin/env bash
# Rollover jobs_tp3.json onto an existing finished strong VM (tp2 G4 or tp1 A100)
# if tp3 was not separately granted within the 2h strong-GPU hunt timeout.
# Usage: bash scripts/tpami_20261214/rollover_tp3.sh <tp2|tp1>
set -euo pipefail

TARGET_VM="${1:?Usage: rollover_tp3.sh <tp2|tp1>}"
ROOT="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
SSH_CFG="${ROOT}/scripts/colab/ssh_config"
BUNDLES="/tmp/tpami_20261214_bundles"
source "${ROOT}/scripts/colab/colab_env.sh"

ssh_run() {
    local attempt=0
    while [ "${attempt}" -lt 8 ]; do
        attempt=$((attempt + 1))
        if ssh -F "${SSH_CFG}" "colab-${TARGET_VM}" "$@" < /dev/null; then
            return 0
        fi
        echo "[rollover->${TARGET_VM}] ssh retry ${attempt}..."
        sleep 8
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
        echo "[rollover->${TARGET_VM}] rsync retry ${attempt}..."
        sleep 10
    done
    return 1
}

echo "[$(date +%T)] Preparing rollover of tp3 onto ${TARGET_VM}..."
if ssh_run "test -f /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/PRESTAGED_tp3"; then
    echo "[$(date +%T)] PRESTAGED_tp3 found on ${TARGET_VM} — skipping upload & extraction!"
else
    ssh_run "mkdir -p /content/bundles && df -h /content"
    sleep 4
    echo "[$(date +%T)] Uploading data_tp3.tar.zst (6.5 GB) to ${TARGET_VM}..."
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
fi
sleep 4

echo "[$(date +%T)] Launching multi-slot runner for vm=tp3 on ${TARGET_VM}..."
ssh_run "bash -lc '
cd /content/IMUHOI
mkdir -p outputs/IMUHOI++/tpami_rebuttal_20261214/colab
nohup env PYTHONPATH=/content/pydeps:/content/IMUHOI TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONUNBUFFERED=1 \
    python3 scripts/tpami_20261214/colab_multi_runner.py \
        --workspace /content/IMUHOI \
        --queue_dir /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab \
        --vm tp3 \
    > outputs/IMUHOI++/tpami_rebuttal_20261214/colab/launcher_tp3.out 2>&1 < /dev/null &
sleep 3
pgrep -af colab_multi_runner.py
tail -n 10 outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runner_tp3.log 2>/dev/null || true
'"
echo "[$(date +%T)] ROLLOVER COMPLETE: tp3 queue now running on ${TARGET_VM}!"
