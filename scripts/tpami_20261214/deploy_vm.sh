#!/usr/bin/env bash
# Deploy bundles and launch multi-slot runner on an allocated Colab VM (tp1 | tp2 | tp3).
# Usage: bash scripts/tpami_20261214/deploy_vm.sh <tp1|tp2|tp3>
set -euo pipefail

VM="${1:?Usage: deploy_vm.sh <tp1|tp2|tp3>}"
ROOT="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
SSH_CFG="${ROOT}/scripts/colab/ssh_config"
BUNDLES="/tmp/tpami_20261214_bundles"
source "${ROOT}/scripts/colab/colab_env.sh"

ssh_run() {
    local attempt=0
    while [ "${attempt}" -lt 5 ]; do
        attempt=$((attempt + 1))
        if ssh -F "${SSH_CFG}" "colab-${VM}" "$@" < /dev/null; then
            return 0
        fi
        echo "[deploy ${VM}] ssh retry ${attempt}..."
        sleep 6
    done
    return 1
}

rsync_push() {
    local src="$1" dst="$2" extra="${3:-}" attempt=0
    while [ "${attempt}" -lt 5 ]; do
        attempt=$((attempt + 1))
        # No -z: bundles are already zstd-compressed; --partial keeps progress across drops
        if rsync -av --partial ${extra} --progress -e "ssh -F ${SSH_CFG}" "${src}" "colab-${VM}:${dst}"; then
            return 0
        fi
        echo "[deploy ${VM}] rsync retry ${attempt}..."
        sleep 8
    done
    return 1
}

echo "[$(date +%T)] Checking VM ${VM} GPU & tools..."
ssh_run "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader && nproc && mkdir -p /content/IMUHOI /content/pydeps /content/bundles && (which zstd >/dev/null 2>&1 || apt-get -qq update && apt-get -qq install -y zstd)"
sleep 5

echo "[$(date +%T)] Uploading base_code.tar.zst to ${VM}..."
rsync_push "${BUNDLES}/base_code.tar.zst" "/content/bundles/base_code.tar.zst"
sleep 5

echo "[$(date +%T)] Uploading data_${VM}.tar.zst to ${VM}..."
rsync_push "${BUNDLES}/data_${VM}.tar.zst" "/content/bundles/data_${VM}.tar.zst" "--append-verify"
sleep 5

echo "[$(date +%T)] Extracting bundles & materializing symlinks on ${VM}..."
SPLIT_ARG="all"
[ "${VM}" = "tp1" ] && SPLIT_ARG="omomo_iso"
[ "${VM}" = "tp2" ] && SPLIT_ARG="behave_xsub"

ssh_run "bash -lc '
set -euo pipefail
cd /content/IMUHOI
zstd -d -c /content/bundles/base_code.tar.zst | tar -xf -
rm -rf /content/pydeps && cp -a /content/IMUHOI/scripts/colab/pydeps /content/pydeps
zstd -d -c /content/bundles/data_${VM}.tar.zst | tar -xf -
rm -f /content/bundles/base_code.tar.zst /content/bundles/data_${VM}.tar.zst
if [ \"${VM}\" = \"tp1\" ] || [ \"${VM}\" = \"tp2\" ]; then
    python3 scripts/tpami_20261214/prepare_splits.py \
        --root /content/IMUHOI \
        --out_dir /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/splits \
        --from_manifest /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/splits/splits_manifest.json \
        --only ${SPLIT_ARG}
fi
PYTHONPATH=/content/pydeps:/content/IMUHOI TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python3 -c \"import torch, yaml, human_body_prior, pytorch3d.transforms; print(\\\"SMOKE OK\\\", torch.__version__, torch.cuda.get_device_name(0))\"
'"
sleep 5

echo "[$(date +%T)] Launching multi-slot runner on ${VM}..."
ssh_run "bash -lc '
cd /content/IMUHOI
mkdir -p outputs/IMUHOI++/tpami_rebuttal_20261214/colab
nohup env PYTHONPATH=/content/pydeps:/content/IMUHOI TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONUNBUFFERED=1 \
    python3 scripts/tpami_20261214/colab_multi_runner.py \
        --workspace /content/IMUHOI \
        --queue_dir /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab \
        --vm ${VM} \
    > outputs/IMUHOI++/tpami_rebuttal_20261214/colab/launcher_${VM}.out 2>&1 < /dev/null &
sleep 3
pgrep -af colab_multi_runner.py
tail -n 10 outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runner_${VM}.log 2>/dev/null || true
'"
echo "[$(date +%T)] DEPLOY COMPLETE on ${VM}!"
