#!/usr/bin/env bash
set -u
ROOT="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
source "${ROOT}/scripts/colab/colab_env.sh"
echo "=== ALLOCATED VMS ==="
cat "${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/allocated_vms.jsonl" 2>/dev/null || true
echo "=== COLAB SESSIONS ==="
colab sessions < /dev/null 2>&1 || true
echo "=== DEPLOY TP1 TAIL ==="
tail -n 20 "${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/deploy_tp1.log" 2>/dev/null || true
if [ -n "${1:-}" ]; then
    VM="$1"
    echo "=== LIVE CHECK & KEEPALIVE ${VM} ==="
    colab exec -s "${VM}" --timeout 60 <<EOF
import subprocess
out = subprocess.check_output(
    "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader; df -h /content | tail -n 1; echo '--- BUNDLES ---'; ls -lah /content/bundles/ 2>/dev/null || true; echo '--- RUNNER ---'; tail -n 15 /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runner_${VM}.log 2>/dev/null; echo '--- STATE ---'; ls -lt /content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/state/ 2>/dev/null | head -n 12",
    shell=True, text=True
)
print(out)
EOF
fi
