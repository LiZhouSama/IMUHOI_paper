#!/usr/bin/env bash
# Fast Colab GPU allocator for gp1, gp2, gp3.
# Uses COLAB_CLI_ASSIGN_RETRIES=1 so out-of-stock (503) fails fast (~5s) and
# immediately falls through G4 -> H100 -> A100 -> L4 (max 2 per GPU type).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/colab/colab_env.sh"

echo "=== Current Colab sessions ==="
colab sessions || true

alloc_one() {
    local name="$1"
    shift
    local gpus=("$@")
    if colab sessions 2>/dev/null | awk '{print $1}' | grep -qx "$name"; then
        echo "[$name] already exists"
        return 0
    fi
    for gpu in "${gpus[@]}"; do
        echo "[$(date +%H:%M:%S)] [$name] probing --gpu $gpu ..."
        set +e
        out="$(COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=2 timeout 180 colab new -s "$name" --gpu "$gpu" < /dev/null 2>&1)"
        rc=$?
        set -e
        if [ "$rc" -eq 0 ] && ! echo "$out" | grep -qiE "error|refused|failed|unavailable"; then
            echo "$out" | tail -n 5
            echo "[$(date +%H:%M:%S)] [$name] GRANTED GPU=$gpu"
            return 0
        fi
        echo "[$(date +%H:%M:%S)] [$name] $gpu unavailable (rc=$rc): $(echo "$out" | grep -v '^\s*$' | tail -n 2 | tr '\n' ' ' | cut -c1-220)"
        sleep 2
    done
    echo "[$name] ERROR: no GPU available among ${gpus[*]}" >&2
    return 1
}

next_candidates() {
    local sess
    sess="$(colab sessions 2>/dev/null || true)"
    local list=()
    for g in G4 H100 A100 L4; do
        local cnt
        cnt=$(echo "$sess" | grep -cw "$g" || true)
        if [ "$cnt" -lt 2 ]; then
            list+=("$g")
        fi
    done
    echo "${list[@]}"
}

for vm in gp1 gp2 gp3; do
    read -r -a cands <<< "$(next_candidates)"
    alloc_one "$vm" "${cands[@]}"
done

echo "=== Final allocated fleet ==="
colab sessions
for vm in gp1 gp2 gp3; do
    echo "--- $vm hardware ---"
    echo 'import subprocess, os; print("GPU:", subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode().strip(), "| CPUs:", os.cpu_count())' | colab exec -s "$vm" || true
done
