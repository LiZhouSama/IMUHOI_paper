#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SAGE_PYTHON="/home/l/anaconda3/envs/SAGE/bin/python"
FRONTEND_DIR="${SCRIPT_DIR}/frontend"
FRONTEND_DIST="${FRONTEND_DIR}/dist/index.html"

if [[ ! -x "${SAGE_PYTHON}" ]]; then
    echo "[ERROR] WSL Conda SAGE Python not found at ${SAGE_PYTHON}" >&2
    echo "        Please install/verify the WSL SAGE Conda environment." >&2
    exit 1
fi

# Extract CLI ports if overridden so the banner matches actual runtime flags
HTTP_PORT="8765"
WS_PORT="8766"
UDP_PORT="9763"
RELAY_PORT="17900"
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
    case "${ARGS[$i]}" in
        --http-port) HTTP_PORT="${ARGS[$((i+1))]:-${HTTP_PORT}}" ;;
        --ws-port) WS_PORT="${ARGS[$((i+1))]:-${WS_PORT}}" ;;
        --udp-port) UDP_PORT="${ARGS[$((i+1))]:-${UDP_PORT}}" ;;
        --relay-port) RELAY_PORT="${ARGS[$((i+1))]:-${RELAY_PORT}}" ;;
    esac
done

# Auto-build frontend production bundle if dist/index.html is missing or stale (#41)
NEED_FRONTEND_BUILD=0
if [[ ! -f "${FRONTEND_DIST}" ]]; then
    NEED_FRONTEND_BUILD=1
elif [[ -f "${FRONTEND_DIR}/package.json" ]]; then
    STALE_INPUT="$(find \
        "${FRONTEND_DIR}/src" \
        "${FRONTEND_DIR}/package.json" \
        "${FRONTEND_DIR}/index.html" \
        "${FRONTEND_DIR}/vite.config.ts" \
        -type f -newer "${FRONTEND_DIST}" 2>/dev/null | head -n 1 || true)"
    if [[ -n "${STALE_INPUT}" ]]; then
        NEED_FRONTEND_BUILD=1
    fi
fi

if [[ "${NEED_FRONTEND_BUILD}" -eq 1 ]]; then
    if [[ -f "${FRONTEND_DIR}/package.json" ]]; then
        echo "[IMUHOI Studio] Building demo/frontend (dist missing or source updated)..."
        if command -v npm >/dev/null 2>&1; then
            (
                cd "${FRONTEND_DIR}"
                if [[ ! -d "node_modules" ]]; then
                    npm install
                fi
                npm run build
            )
        else
            echo "[WARN] npm not found; skipping frontend build. Static UI may be missing or stale." >&2
        fi
    else
        echo "[WARN] ${FRONTEND_DIR}/package.json not found; starting backend API server only." >&2
    fi
fi

# Detect current WSL eth0 IPv4 address for direct Xsens MVN UDP streaming
WSL_IP="$(ip -4 addr show eth0 2>/dev/null | awk '/inet /{print $2}' | cut -d/ -f1 | head -n1 || true)"
if [[ -z "${WSL_IP}" ]]; then
    WSL_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
fi
WSL_IP="${WSL_IP:-127.0.0.1}"

WIN_REPO_ROOT="${REPO_ROOT}"
if command -v wslpath >/dev/null 2>&1; then
    WIN_REPO_ROOT="$(wslpath -w "${REPO_ROOT}" 2>/dev/null || echo "${REPO_ROOT}")"
fi

echo ""
echo "========================================================================"
echo "  IMUHOI // CAPTURE STUDIO (WSL SAGE Backend)"
echo "========================================================================"
echo "  Studio Web UI (Chrome / Edge):  http://127.0.0.1:${HTTP_PORT}"
echo "  Live WebSocket Server:          ws://127.0.0.1:${WS_PORT}/ws/live"
echo "  Xsens MVN Direct UDP Target:    ${WSL_IP}:${UDP_PORT}"
echo "  WSL Relay TCP Listener:         127.0.0.1:${RELAY_PORT}"
echo "------------------------------------------------------------------------"
echo "  Optional Windows Hardware Relay (PowerShell — COM + Localhost MVN UDP):"
echo "    powershell -ExecutionPolicy Bypass -File \"${WIN_REPO_ROOT}\\demo\\scripts\\win_sensor_relay.ps1\" -ComPort AUTO -UdpPort ${UDP_PORT} -WslPort ${RELAY_PORT}"
echo "------------------------------------------------------------------------"
echo "  Tip: Pass --mock to auto-enable the built-in 6+1 IMU Studio Simulator."
echo "========================================================================"
echo ""

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export PYTHONPATH="${SCRIPT_DIR}:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${REPO_ROOT}"
exec "${SAGE_PYTHON}" -m backend.server "$@"
