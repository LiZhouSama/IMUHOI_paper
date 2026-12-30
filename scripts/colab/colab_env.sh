#!/usr/bin/env bash
# Source this file in non-interactive WSL shells to configure proxy + colab CLI path.
export PATH="/home/l/.local/bin:${PATH}"
if [ -z "${HTTPS_PROXY:-}" ]; then
    _WSL_HOST_IP="$(ip route show default 2>/dev/null | awk '/default/ {print $3; exit}')"
    if [ -n "${_WSL_HOST_IP}" ]; then
        export HTTP_PROXY="http://${_WSL_HOST_IP}:7897"
        export HTTPS_PROXY="http://${_WSL_HOST_IP}:7897"
        export http_proxy="${HTTP_PROXY}"
        export https_proxy="${HTTPS_PROXY}"
        export no_proxy="localhost,127.0.0.1,::1,${_WSL_HOST_IP}"
        export NO_PROXY="${no_proxy}"
    fi
fi
