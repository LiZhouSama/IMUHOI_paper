#!/usr/bin/env bash
# Allocate up to 3 strong Colab GPUs (> L4: G4 -> H100 -> A100) within timeout.
# Optimized safe cadence:
#   - COLAB_CLI_ASSIGN_RETRIES=0 avoids redundant 35s internal double-waits (cuts 503 probe 73s -> ~34s)
#   - 2s inter-GPU / 5s inter-round spacing (~3x faster polling than before)
#   - Automatic 60s backoff if HTTP 429 (rate limit) ever occurs
#   - Respects Colab per-GPU-type cap (<= 2) and total cap (<= 3)
#
# Usage: bash scripts/tpami_20261214/grab_strong_gpus.sh [TARGET_VMS=3] [TIMEOUT_MIN=120]
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
source "${ROOT}/scripts/colab/colab_env.sh"

TARGET="${1:-3}"
TIMEOUT_MIN="${2:-120}"
END_TS=$(( $(date +%s) + TIMEOUT_MIN * 60 ))
COLAB_BIN="/home/l/.local/bin/colab"
OUT_DIR="${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab"
mkdir -p "${OUT_DIR}"
ALLOC_FILE="${OUT_DIR}/allocated_vms.jsonl"
LOG_FILE="${OUT_DIR}/grab_strong_gpus.log"

log() {
    local msg="[$(date +%Y-%m-%dT%H:%M:%S)] $*"
    echo "${msg}" | tee -a "${LOG_FILE}"
}

declare -A GPU_COUNT
GPU_COUNT[G4]=0
GPU_COUNT[H100]=0
GPU_COUNT[A100]=0

GRANTED=0
if [ -f "${ALLOC_FILE}" ]; then
    while IFS= read -r line; do
        [ -z "${line}" ] && continue
        g="$(echo "${line}" | sed -n 's/.*"gpu": *"\([^"]*\)".*/\1/p')"
        if [ -n "${g}" ]; then
            GRANTED=$((GRANTED + 1))
            GPU_COUNT["${g}"]=$(( ${GPU_COUNT["${g}"]:-0} + 1 ))
        fi
    done < "${ALLOC_FILE}"
fi

NAMES=(tp1 tp2 tp3)
log "Strong-GPU hunt (fast safe mode) started: target=${TARGET} already=${GRANTED} timeout=${TIMEOUT_MIN}m retries=0 order=G4>H100>A100"

attempt=0
while [ "${GRANTED}" -lt "${TARGET}" ] && [ "$(date +%s)" -lt "${END_TS}" ]; do
    attempt=$((attempt + 1))
    NAME="${NAMES[${GRANTED}]}"
    got_one=0
    hit_429=0
    for GPU in G4 H100 A100; do
        # Colab enforces 1 active VM per strong-GPU tier (verified: immediate 412 after 1st grant)
        if [ "${GPU_COUNT[${GPU}]:-0}" -ge 1 ]; then
            continue
        fi
        out="$(COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_RETRY_BACKOFF=2 timeout 90 "${COLAB_BIN}" new -s "${NAME}" --gpu "${GPU}" < /dev/null 2>&1)"
        rc=$?
        summary="$(echo "${out}" | grep -v '^\s*$' | tail -n 3 | tr '\n' ' ' | cut -c1-260)"
        log "fast_round=${attempt} slot=${NAME} gpu=${GPU} rc=${rc} :: ${summary}"
        if [ "${rc}" -eq 0 ] && ! echo "${out}" | grep -q -i -E 'error|refused|failed|503|412|Too Many Requests'; then
            echo "{\"name\": \"${NAME}\", \"gpu\": \"${GPU}\", \"granted_at\": \"$(date +%Y-%m-%dT%H:%M:%S)\"}" >> "${ALLOC_FILE}"
            GPU_COUNT["${GPU}"]=$(( ${GPU_COUNT["${GPU}"]:-0} + 1 ))
            GRANTED=$((GRANTED + 1))
            log "GRANTED ${NAME} (${GPU})! Total granted=${GRANTED}/${TARGET}"
            got_one=1
            break
        fi
        if echo "${out}" | grep -q -i -E 'Too Many Requests|status[^0-9]*429|HTTP[^0-9]*429|\b429\b'; then
            hit_429=1
            log "RATE LIMIT (429) detected; backing off 60s"
            sleep 60
            break
        fi
        sleep 2
    done
    if [ "${got_one}" -eq 0 ] && [ "${hit_429}" -eq 0 ]; then
        sleep 5
    elif [ "${got_one}" -eq 1 ]; then
        sleep 3
    fi
done

log "Hunt loop ended: granted=${GRANTED}/${TARGET}"
exit 0
