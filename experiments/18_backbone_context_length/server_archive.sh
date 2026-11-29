#!/bin/bash
# Host-side archiver for the server runs (run as llz on the host, not in the container).
# /disk3 is not mounted in the container, so each chain trains on /disk2; once its chain.log
# says "chain complete", the run dir is copied to /disk3/linlizhou, checked file by file
# (relative path + size), removed from /disk2 through the container (files are root-owned)
# and replaced by a symlink (resolves on the host only). After all runs, the uploaded
# BEHAVE train split (or ARCHIVE_DATA) is moved the same way.
# Usage: setsid nohup bash server_archive.sh <run_name> [<run_name> ...] > archive.log 2>&1 &
SRC_ROOT=/disk2/mmzhou/IMUHOI_ctx18
DST_ROOT=/disk3/linlizhou/IMUHOI_ctx18
CT_ROOT=/workspace/IMUHOI_ctx18
REL=outputs/IMUHOI++/RNN_cano/backbone_ctx_20261123
log() { echo "[$(date +%FT%T)] $*"; }

move_dir() {  # move_dir <relative dir>
  local rel=$1 src=$SRC_ROOT/$1 dst=$DST_ROOT/$1
  mkdir -p "$(dirname "$dst")"
  rm -rf "$dst"  # a retry must not nest the copy inside a previous partial one
  cp -r --preserve=timestamps "$src" "$dst" || { log "copy failed: $rel"; return 1; }
  if ! diff <(cd "$src" && find . -type f -printf '%P %s\n' | sort) \
            <(cd "$dst" && find . -type f -printf '%P %s\n' | sort) > /dev/null; then
    log "verify failed: $rel (kept on /disk2)"; return 1
  fi
  docker exec mmzhou_imuhoi bash -c "rm -rf '$CT_ROOT/$rel' && ln -s '$dst' '$CT_ROOT/$rel'" \
    || { log "remove/link failed: $rel"; return 1; }
  log "archived $rel -> $dst ($(du -sh "$dst" | cut -f1))"
}

pending=("$@")
while [ ${#pending[@]} -gt 0 ]; do
  left=()
  for run in "${pending[@]}"; do
    if grep -q "chain complete" "$SRC_ROOT/$REL/$run/chain.log" 2>/dev/null; then
      move_dir "$REL/$run" || left+=("$run")
    else
      left+=("$run")
    fi
  done
  pending=("${left[@]}")
  [ ${#pending[@]} -gt 0 ] && sleep 600
done
# Uploaded data dirs to move once all runs are archived (default: the BEHAVE train split);
# ARCHIVE_DATA="<rel dir> ..." overrides it, ARCHIVE_DATA="" moves none. Already moved = symlink.
for rel in ${ARCHIVE_DATA-process/IMUHOI++cano/processed_split_data_BEHAVE/train}; do
  [ -L "$SRC_ROOT/$rel" ] || move_dir "$rel"
done
log "all archived"
