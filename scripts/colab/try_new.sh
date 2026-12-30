#!/usr/bin/env bash
# Retry allocating a Colab GPU runtime until granted or timeout expires.
# Usage: bash scripts/colab/try_new.sh <SESSION_NAME> <GPU_TYPE:L4|A100|G4|H100|T4> [TIMEOUT_MIN=15]
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=colab_env.sh
source "${SCRIPT_DIR}/colab_env.sh"

NAME="${1:?Usage: try_new.sh <SESSION> <GPU> [MINUTES]}"
GPU="${2:?Usage: try_new.sh <SESSION> <GPU> [MINUTES]}"
MINUTES="${3:-15}"
END_TS=$(( $(date +%s) + MINUTES * 60 ))
COLAB_BIN="/home/l/.local/bin/colab"

attempt=0
while [ "$(date +%s)" -lt "${END_TS}" ]; do
    attempt=$((attempt + 1))
    out="$(COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=5 timeout 300 "${COLAB_BIN}" new -s "${NAME}" --gpu "${GPU}" ${EXTRA:-} < /dev/null 2>&1)"
    rc=$?
    summary="$(echo "${out}" | grep -v '^\s*$' | tail -n 3 | tr '\n' ' ' | cut -c1-280)"
    echo "[$(date +%H:%M:%S)] attempt ${attempt} rc=${rc} :: ${summary}"
    if [ "${rc}" -eq 0 ] && ! echo "${out}" | grep -q -i -E 'error|refused|failed'; then
        echo "GRANTED: ${NAME} (${GPU})"
        exit 0
    fi
    sleep 20
done

echo "GAVE_UP after ${MINUTES} min: ${NAME} (${GPU})"
exit 1
