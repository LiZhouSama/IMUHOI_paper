#!/usr/bin/env bash
# Allocate up to 3 Colab VMs for Plan 1 (p1c -> p1b -> p1a, heaviest queue first!).
# Strategy adapted from TPAMI 2026-12-14 campaign:
#   - Priority: G4 (RTX PRO 6000 96GB) > H100 (80GB) > A100 (40GB)
#   - Respects Colab 1-active-VM-per-strong-tier cap (immediate 412 after 1st grant per tier)
#   - COLAB_CLI_ASSIGN_RETRIES=0 cuts 503 probe latency ~73s -> ~34s
#   - 2s inter-GPU / 5s inter-round spacing; automatic 60s backoff on HTTP 429
#   - Optional L4 fallback ONLY after STRONG_ONLY_MIN (default 18 min) if strong tiers stay out of stock,
#     while still probing G4 > H100 > A100 first in every round.
#
# Usage: bash scripts/plan1_20261217/grab_strong_gpus.sh [TARGET_VMS=3] [TIMEOUT_MIN=120] [STRONG_ONLY_MIN=18]
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
source "${ROOT}/scripts/colab/colab_env.sh"

TARGET="${1:-3}"
TIMEOUT_MIN="${2:-120}"
STRONG_ONLY_MIN="${3:-18}"
START_TS="$(date +%s)"
END_TS=$(( START_TS + TIMEOUT_MIN * 60 ))
L4_UNLOCK_TS=$(( START_TS + STRONG_ONLY_MIN * 60 ))
COLAB_BIN="/home/l/.local/bin/colab"
OUT_DIR="${ROOT}/outputs/IMUHOI++/plan1_20261217/colab"
mkdir -p "${OUT_DIR}"
ALLOC_FILE="${OUT_DIR}/allocated_vms.jsonl"
LOG_FILE="${OUT_DIR}/grab_strong_gpus.log"
DONE_FILE="${OUT_DIR}/GRAB_DONE"
rm -f "${DONE_FILE}"

log() {
    local msg="[$(date +%Y-%m-%dT%H:%M:%S)] $*"
    echo "${msg}" | tee -a "${LOG_FILE}"
}

declare -A GPU_COUNT
GPU_COUNT[G4]=0
GPU_COUNT[H100]=0
GPU_COUNT[A100]=0
GPU_COUNT[L4]=0

declare -A ALLOCATED_NAME
GRANTED=0
if [ -f "${ALLOC_FILE}" ]; then
    while IFS= read -r line; do
        [ -z "${line}" ] && continue
        n="$(echo "${line}" | sed -n 's/.*"name": *"\([^"]*\)".*/\1/p')"
        g="$(echo "${line}" | sed -n 's/.*"gpu": *"\([^"]*\)".*/\1/p')"
        if [ -n "${n}" ] && [ -n "${g}" ]; then
            ALLOCATED_NAME["${n}"]=1
            GRANTED=$((GRANTED + 1))
            GPU_COUNT["${g}"]=$(( ${GPU_COUNT["${g}"]:-0} + 1 ))
        fi
    done < "${ALLOC_FILE}"
fi

# Heaviest queue first so the strongest GPU grabbed first handles the largest workload!
NAMES=(p1c p1b p1a)
log "Plan-1 GPU hunt started: target=${TARGET} already=${GRANTED} timeout=${TIMEOUT_MIN}m strong_only=${STRONG_ONLY_MIN}m order=G4>H100>A100(>L4 fallback)"

attempt=0
while [ "${GRANTED}" -lt "${TARGET}" ] && [ "$(date +%s)" -lt "${END_TS}" ]; do
    if [ -f "${OUT_DIR}/STOP_HUNTER" ]; then
        log "STOP_HUNTER detected; exiting."
        break
    fi
    attempt=$((attempt + 1))
    # Pick next unallocated VM name in priority order
    NAME=""
    for cand in "${NAMES[@]}"; do
        if [ "${ALLOCATED_NAME[${cand}]:-0}" -eq 0 ]; then
            NAME="${cand}"
            break
        fi
    done
    [ -z "${NAME}" ] && break

    got_one=0
    hit_429=0
    NOW_TS="$(date +%s)"
    if [ "${NOW_TS}" -ge "${L4_UNLOCK_TS}" ]; then
        TIERS=(G4 H100 A100 L4)
    else
        TIERS=(G4 H100 A100)
    fi

    for GPU in "${TIERS[@]}"; do
        max_per_tier=1
        [ "${GPU}" = "L4" ] && max_per_tier=2
        if [ "${GPU_COUNT[${GPU}]:-0}" -ge "${max_per_tier}" ]; then
            continue
        fi
        out="$(COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_RETRY_BACKOFF=2 timeout 90 "${COLAB_BIN}" new -s "${NAME}" --gpu "${GPU}" < /dev/null 2>&1)"
        rc=$?
        summary="$(echo "${out}" | grep -v '^\s*$' | tail -n 3 | tr '\n' ' ' | cut -c1-260)"
        log "round=${attempt} slot=${NAME} gpu=${GPU} rc=${rc} :: ${summary}"
        if [ "${rc}" -eq 0 ] && ! echo "${out}" | grep -q -i -E 'error|refused|failed|503|412|Too Many Requests'; then
            echo "{\"name\": \"${NAME}\", \"gpu\": \"${GPU}\", \"granted_at\": \"$(date +%Y-%m-%dT%H:%M:%S)\"}" >> "${ALLOC_FILE}"
            ALLOCATED_NAME["${NAME}"]=1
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
date +%Y-%m-%dT%H:%M:%S > "${DONE_FILE}"
exit 0
