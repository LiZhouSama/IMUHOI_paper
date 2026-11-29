#!/usr/bin/env bash
# Upload one plug-in HP cache (outputs/pahoifix_20261120/cache/pahoi/<method>) to the server workspace.
set -euo pipefail
m=$1
RSSH=/tmp/claude-1000/-mnt-d-a-WORK-Projects-PhD-tasks-IMUHOI/3c76a139-30bb-4848-a4ac-d4016d14f174/scratchpad/ssh/rssh.sh
cd "$(dirname "$0")/../.."
C=outputs/pahoifix_20261120/cache/pahoi/$m
[ -s "$C/manifest.json" ] || { echo "cache $m incomplete"; exit 1; }
sums=$(mktemp)
find "$C" -type f -exec sha256sum {} + > "$sums"
tar -cf - "$C" | "$RSSH" "cd /disk2/mmzhou/IMUHOI_pahoifix && rm -rf $C && tar -xf -"
"$RSSH" "cd /disk2/mmzhou/IMUHOI_pahoifix && sha256sum -c --quiet -" < "$sums"
echo "uploaded cache $m: $(wc -l < "$sums") files verified"
rm -f "$sums"
