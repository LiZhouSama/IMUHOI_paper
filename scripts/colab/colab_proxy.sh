#!/usr/bin/env bash
# Guarded SSH ProxyCommand for `Host colab-<name>`:
# Refuses to connect when `<name>` is not an active session on the server,
# preventing `colab ssh --proxy-mode` from silently allocating a new billed VM.
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=colab_env.sh
source "${SCRIPT_DIR}/colab_env.sh"

RAW_HOST="${1:-}"
SESSION="${RAW_HOST#colab-}"
if [ -z "${SESSION}" ]; then
    echo "colab_proxy: missing session name" >&2
    exit 1
fi

COLAB_BIN="/home/l/.local/bin/colab"
SSH_PUB_KEY="${COLAB_SSH_PUB_KEY:-/home/l/.ssh/colab_ed25519.pub}"

for _ in 1 2 3; do
    LISTING="$("${COLAB_BIN}" sessions < /dev/null 2>/dev/null || true)"
    if echo "${LISTING}" | grep -q "^\[${SESSION}\] "; then
        exec "${COLAB_BIN}" ssh --proxy-mode -s "${SESSION}" -i "${SSH_PUB_KEY}"
    fi
    if echo "${LISTING}" | grep -q -E '^\[|[Nn]o (active )?sessions'; then
        echo "colab_proxy: no active session '${SESSION}' (refusing to auto-create billed VM)" >&2
        exit 1
    fi
    sleep 5
done

echo "colab_proxy: failed to query active sessions for '${SESSION}'" >&2
exit 1
