#!/usr/bin/env bash
# Copy one finished server training run of the PAHOI fix campaign (train/<job>, possibly archived on
# /disk3 behind a symlink) into the local workspace and verify every checkpoint by sha256.
set -euo pipefail
job=$1
RSSH=/tmp/claude-1000/-mnt-d-a-WORK-Projects-PhD-tasks-IMUHOI/3c76a139-30bb-4848-a4ac-d4016d14f174/scratchpad/ssh/rssh.sh
cd "$(dirname "$0")/../.."
R=outputs/pahoifix_20261120
"$RSSH" "cd /disk2/mmzhou/IMUHOI_pahoifix && tar -chf - $R/train/$job $R/lanes/state/$job.log $R/lanes/state/$job.done" | tar -xf -
sums=$(mktemp)
"$RSSH" "cd /disk2/mmzhou/IMUHOI_pahoifix && find -L $R/train/$job -type f -name '*.pt' -exec sha256sum {} +" > "$sums"
n=$(wc -l < "$sums")
[ "$n" -gt 0 ] || { echo "no checkpoints listed for $job"; exit 1; }
sha256sum -c --quiet "$sums"
echo "fetched $job: $n checkpoints verified"
rm -f "$sums"
