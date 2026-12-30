#!/usr/bin/env bash
# Build BEHAVE baseline bundle (if missing) + probe all GPU shapes cleanly.
set -euo pipefail
WS="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
OUT="/tmp/gppaper_bundles"
source "$WS/scripts/colab/colab_env.sh"

echo "HTTPS_PROXY=$HTTPS_PROXY"
colab usage < /dev/null || true

if [ ! -s "$OUT/bundle_behave_baselines.tar.zst" ]; then
    echo "[build] $OUT/bundle_behave_baselines.tar.zst ..."
    tar -C "$WS" --exclude='unified' -cf - \
        process/IMUHOI++cano/processed_seg_data_BEHAVE_full/train \
        process/IMUHOI++cano/processed_split_data_BEHAVE/test \
        Comparisons/tip/sbp_cache/IMUHOI++cano/processed_seg_data_BEHAVE_full \
        | zstd -T0 -3 > "$OUT/bundle_behave_baselines.tar.zst.tmp"
    mv "$OUT/bundle_behave_baselines.tar.zst.tmp" "$OUT/bundle_behave_baselines.tar.zst"
    echo "[done]  $OUT/bundle_behave_baselines.tar.zst ($(du -h "$OUT/bundle_behave_baselines.tar.zst" | cut -f1))"
fi
ls -lh "$OUT"
