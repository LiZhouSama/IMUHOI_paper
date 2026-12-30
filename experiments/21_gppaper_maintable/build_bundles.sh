#!/usr/bin/env bash
# Build fast multi-threaded zstd bundles in WSL /tmp/gppaper_bundles for Colab VMs.
# Order: base + pydeps -> imhd_pahoi (smallest) -> omomo -> hodome -> behave_baselines.
set -euo pipefail

WS="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
IMHDFIX="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix"
CAMP="outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
OUT="/tmp/gppaper_bundles"
mkdir -p "$OUT"

echo "=== /tmp free space ==="
df -h /tmp

build_if_missing() {
    local dst="$1"
    shift
    if [ -s "$dst" ]; then
        echo "[skip] $dst already exists ($(du -h "$dst" | cut -f1))"
        return 0
    fi
    echo "[build] $dst ..."
    local tmp="${dst}.tmp"
    rm -f "$tmp"
    "$@" > "$tmp"
    mv "$tmp" "$dst"
    echo "[done]  $dst ($(du -h "$dst" | cut -f1))"
}

# 1. pydeps -> /content/pydeps
build_if_missing "$OUT/pydeps.tar.zst" \
    bash -c "tar -C '$WS/scripts/colab/pydeps' --exclude='__pycache__' -cf - . | zstd -T0 -3"

# 2. base code + configs + SMPL neutral models -> /content/IMUHOI_gppaper
build_if_missing "$OUT/base.tar.zst" \
    bash -c "tar -C '$WS' \
        --exclude='__pycache__' \
        --exclude='*.pyc' \
        --exclude='Comparisons/tip/sbp_cache' \
        -cf - \
        configs \
        dataset \
        model \
        train \
        utils \
        process/*.py \
        eval_IMUHOI.py \
        eval_batch_online.py \
        Comparisons \
        experiments/21_gppaper_maintable \
        '$CAMP/configs' \
        '$CAMP/queue/jobs_all.json' \
        '$CAMP/queue/jobs_c1.json' \
        '$CAMP/queue/jobs_c2.json' \
        '$CAMP/queue/jobs_c3.json' \
        datasets/smpl_models/smplh/neutral/model.npz \
        datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz \
        | zstd -T0 -3"

# 3. IMHD (from IMUHOI_imhdfix!) + PAHOI + SBP caches
if [ ! -s "$OUT/bundle_imhd_pahoi.tar.zst" ]; then
    echo "[build] $OUT/bundle_imhd_pahoi.tar.zst ..."
    STAGE="/tmp/stage_imhd_pahoi"
    rm -rf "$STAGE"
    mkdir -p "$STAGE/process/IMUHOI++cano" "$STAGE/Comparisons/tip/sbp_cache/IMUHOI++cano"
    ln -s "$IMHDFIX/process/IMUHOI++cano/processed_seg_data_IMHD_full" "$STAGE/process/IMUHOI++cano/processed_seg_data_IMHD_full"
    ln -s "$IMHDFIX/process/IMUHOI++cano/processed_split_data_IMHD" "$STAGE/process/IMUHOI++cano/processed_split_data_IMHD"
    ln -s "$WS/process/IMUHOI++cano/processed_split_data_PAHOI_full" "$STAGE/process/IMUHOI++cano/processed_split_data_PAHOI_full"
    ln -s "$WS/Comparisons/tip/sbp_cache/IMUHOI++cano/processed_seg_data_IMHD_full" "$STAGE/Comparisons/tip/sbp_cache/IMUHOI++cano/processed_seg_data_IMHD_full"
    ln -s "$WS/Comparisons/tip/sbp_cache/IMUHOI++cano/processed_split_data_PAHOI_full" "$STAGE/Comparisons/tip/sbp_cache/IMUHOI++cano/processed_split_data_PAHOI_full"
    tar -C "$STAGE" -chf - \
        --exclude='unified' \
        process/IMUHOI++cano/processed_seg_data_IMHD_full/train \
        process/IMUHOI++cano/processed_seg_data_IMHD_full/test \
        process/IMUHOI++cano/processed_split_data_IMHD/test \
        process/IMUHOI++cano/processed_split_data_PAHOI_full/train \
        process/IMUHOI++cano/processed_split_data_PAHOI_full/test \
        Comparisons/tip/sbp_cache/IMUHOI++cano/processed_seg_data_IMHD_full \
        Comparisons/tip/sbp_cache/IMUHOI++cano/processed_split_data_PAHOI_full \
        | zstd -T0 -3 > "$OUT/bundle_imhd_pahoi.tar.zst.tmp"
    mv "$OUT/bundle_imhd_pahoi.tar.zst.tmp" "$OUT/bundle_imhd_pahoi.tar.zst"
    rm -rf "$STAGE"
    echo "[done]  $OUT/bundle_imhd_pahoi.tar.zst ($(du -h "$OUT/bundle_imhd_pahoi.tar.zst" | cut -f1))"
fi

# 4. OMOMO + SBP cache
build_if_missing "$OUT/bundle_omomo.tar.zst" \
    bash -c "tar -C '$WS' --exclude='unified' -cf - \
        process/IMUHOI++cano/processed_split_data_OMOMO_full/train \
        process/IMUHOI++cano/processed_split_data_OMOMO_full/test \
        Comparisons/tip/sbp_cache/IMUHOI++cano/processed_split_data_OMOMO_full \
        | zstd -T0 -3"

# 5. HODome + SBP cache
build_if_missing "$OUT/bundle_hodome.tar.zst" \
    bash -c "tar -C '$WS' --exclude='unified' -cf - \
        process/IMUHOI++cano/processed_seg_data_HODOME_full/train \
        process/IMUHOI++cano/processed_seg_data_HODOME_full/test \
        process/IMUHOI++cano/processed_split_data_HODOME/test \
        Comparisons/tip/sbp_cache/IMUHOI++cano/processed_seg_data_HODOME_full \
        | zstd -T0 -3"

echo "=== Primary bundles ready ==="
ls -lh "$OUT"
