#!/usr/bin/env bash
# Continuously hunt ONE strong Colab GPU (G4 > H100 > A100) and EXIT 0 IMMEDIATELY
# the moment a strong GPU is granted, so the calling agent wakes up within 1 second!
#
# Usage: bash scripts/plan1_20261217/hunt_one_strong_gpu.sh <SESSION_NAME> [TIMEOUT_MIN=360]
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
source "${ROOT}/scripts/colab/colab_env.sh"

NAME="${1:?Usage: hunt_one_strong_gpu.sh <SESSION_NAME> [TIMEOUT_MIN=360]}"
TIMEOUT_MIN="${2:-360}"
END_TS=$(( $(date +%s) + TIMEOUT_MIN * 60 ))
COLAB_BIN="/home/l/.local/bin/colab"
OUT_DIR="${ROOT}/outputs/IMUHOI++/plan1_20261217/colab"
mkdir -p "${OUT_DIR}"
ALLOC_FILE="${OUT_DIR}/allocated_vms.jsonl"
LOG_FILE="${OUT_DIR}/grab_strong_gpus.log"

log() {
    local msg="[$(date +%Y-%m-%dT%H:%M:%S)] $*"
    echo "${msg}" | tee -a "${LOG_FILE}"
}

log "Single-shot strong-GPU hunt started: slot=${NAME} timeout=${TIMEOUT_MIN}m order=G4>H100>A100 (exits immediately on grant)"

attempt=0
while [ "$(date +%s)" -lt "${END_TS}" ]; do
    if [ -f "${OUT_DIR}/STOP_HUNTER" ]; then
        log "STOP_HUNTER detected; exiting."
        exit 2
    fi
    attempt=$((attempt + 1))
    hit_429=0
    for GPU in G4 H100 A100; do
        out="$(COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_RETRY_BACKOFF=2 timeout 90 "${COLAB_BIN}" new -s "${NAME}" --gpu "${GPU}" < /dev/null 2>&1)"
        rc=$?
        summary="$(echo "${out}" | grep -v '^\s*$' | tail -n 3 | tr '\n' ' ' | cut -c1-260)"
        log "hunt[${NAME}] round=${attempt} gpu=${GPU} rc=${rc} :: ${summary}"
        if [ "${rc}" -eq 0 ] && ! echo "${out}" | grep -q -i -E 'error|refused|failed|503|412|Too Many Requests'; then
            echo "{\"name\": \"${NAME}\", \"gpu\": \"${GPU}\", \"granted_at\": \"$(date +%Y-%m-%dT%H:%M:%S)\"}" >> "${ALLOC_FILE}"
            log "GRANTED ${NAME} (${GPU})!"
            echo "GRANTED_RESULT=${NAME}:${GPU}"
            exit 0
        fi
        if echo "${out}" | grep -q -i -E 'Too Many Requests|status[^0-9]*429|HTTP[^0-9]*429'; then
            hit_429=1
            log "RATE LIMIT (429) detected; backing off 60s"
            sleep 60
            break
        fi
        sleep 2
    done
    if [ "${hit_429}" -eq 0 ]; then
        sleep 5
    fi
done

log "hunt[${NAME}] timed out after ${TIMEOUT_MIN}m with no grant."
exit 1
