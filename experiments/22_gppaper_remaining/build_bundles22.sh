#!/usr/bin/env bash
# Build Campaign 22 modular zstd bundles in WSL /tmp/c22_bundles (CPU-only, zero GPU).
# Order: pydeps + base22 + c21_prereqs + data_imhd_pahoi (fast boot!) -> data_hodome -> data_behave -> data_omomo.
set -euo pipefail

WS="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
IMHDFIX="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix"
C21="outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
CAMP="outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204"
OUT="/tmp/c22_bundles"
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

# 2. base22 -> /content/IMUHOI_c22 (always refresh so latest Campaign 22 configs/specs/scripts are included)
echo "[build] $OUT/base22.tar.zst (fresh) ..."
tar -C "$WS" \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='Comparisons/tip/sbp_cache/*' \
    -cf - \
    configs \
    dataset \
    model \
    train \
    utils \
    scripts/hp_plugin \
    scripts/vc_probe \
    process/*.py \
    eval_IMUHOI.py \
    eval_batch_online.py \
    Comparisons \
    experiments/21_gppaper_maintable/colab_xfer.py \
    experiments/22_gppaper_remaining \
    "$CAMP/configs" \
    "$CAMP/specs" \
    "$CAMP/queue/jobs_master.json" \
    datasets/smpl_models/smplh/neutral/model.npz \
    datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz \
    | zstd -T0 -3 > "$OUT/base22.tar.zst.tmp"
mv "$OUT/base22.tar.zst.tmp" "$OUT/base22.tar.zst"
echo "[done]  $OUT/base22.tar.zst ($(du -h "$OUT/base22.tar.zst" | cut -f1))"

# 3. c21_prereqs -> /content/IMUHOI_c22 (Campaign 21 checkpoints needed by Module A, Module B, and dumps)
if [ ! -s "$OUT/c21_prereqs.tar.zst" ]; then
    echo "[build] $OUT/c21_prereqs.tar.zst ..."
    LIST="/tmp/c21_prereq_files.txt"
    (
        cd "$WS"
        ls \
            $C21/train/*/hp/*/best.pt \
            $C21/train/*/vc_ours/*/best.pt \
            $C21/train/*/vc_imuhoi/*/best.pt \
            $C21/train/*/ot_full/*/final_velocity_contact.pt \
            $C21/train/*/ot_full/*/final_object_trans.pt \
            $C21/comparisons/*/*/selected.pt
    ) > "$LIST"
    echo "  packing $(wc -l < "$LIST") Campaign 21 prerequisite checkpoints..."
    tar -C "$WS" -cf - -T "$LIST" | zstd -T0 -3 > "$OUT/c21_prereqs.tar.zst.tmp"
    mv "$OUT/c21_prereqs.tar.zst.tmp" "$OUT/c21_prereqs.tar.zst"
    echo "[done]  $OUT/c21_prereqs.tar.zst ($(du -h "$OUT/c21_prereqs.tar.zst" | cut -f1))"
fi

# 4. data_imhd_pahoi (IMHD from imhdfix: seg+split train+test; PAHOI: split train+test)
if [ ! -s "$OUT/data_imhd_pahoi.tar.zst" ]; then
    echo "[build] $OUT/data_imhd_pahoi.tar.zst ..."
    STAGE="/tmp/stage_c22_imhd_pahoi"
    rm -rf "$STAGE"
    mkdir -p "$STAGE/process/IMUHOI++cano"
    ln -s "$IMHDFIX/process/IMUHOI++cano/processed_seg_data_IMHD_full" "$STAGE/process/IMUHOI++cano/processed_seg_data_IMHD_full"
    ln -s "$IMHDFIX/process/IMUHOI++cano/processed_split_data_IMHD" "$STAGE/process/IMUHOI++cano/processed_split_data_IMHD"
    ln -s "$WS/process/IMUHOI++cano/processed_split_data_PAHOI_full" "$STAGE/process/IMUHOI++cano/processed_split_data_PAHOI_full"
    tar -C "$STAGE" -chf - \
        --exclude='unified' \
        process/IMUHOI++cano/processed_seg_data_IMHD_full/train \
        process/IMUHOI++cano/processed_seg_data_IMHD_full/test \
        process/IMUHOI++cano/processed_split_data_IMHD/train \
        process/IMUHOI++cano/processed_split_data_IMHD/test \
        process/IMUHOI++cano/processed_split_data_PAHOI_full/train \
        process/IMUHOI++cano/processed_split_data_PAHOI_full/test \
        | zstd -T0 -3 > "$OUT/data_imhd_pahoi.tar.zst.tmp"
    mv "$OUT/data_imhd_pahoi.tar.zst.tmp" "$OUT/data_imhd_pahoi.tar.zst"
    rm -rf "$STAGE"
    echo "[done]  $OUT/data_imhd_pahoi.tar.zst ($(du -h "$OUT/data_imhd_pahoi.tar.zst" | cut -f1))"
fi

# 5. data_hodome (seg train+test + split train+test)
build_if_missing "$OUT/data_hodome.tar.zst" \
    bash -c "tar -C '$WS' --exclude='unified' -cf - \
        process/IMUHOI++cano/processed_seg_data_HODOME_full/train \
        process/IMUHOI++cano/processed_seg_data_HODOME_full/test \
        process/IMUHOI++cano/processed_split_data_HODOME/train \
        process/IMUHOI++cano/processed_split_data_HODOME/test \
        | zstd -T0 -3"

# 6. data_behave (seg train+test + split train+test)
build_if_missing "$OUT/data_behave.tar.zst" \
    bash -c "tar -C '$WS' --exclude='unified' -cf - \
        process/IMUHOI++cano/processed_seg_data_BEHAVE_full/train \
        process/IMUHOI++cano/processed_seg_data_BEHAVE_full/test \
        process/IMUHOI++cano/processed_split_data_BEHAVE/train \
        process/IMUHOI++cano/processed_split_data_BEHAVE/test \
        | zstd -T0 -3"

# 7. data_omomo (split train+test)
build_if_missing "$OUT/data_omomo.tar.zst" \
    bash -c "tar -C '$WS' --exclude='unified' -cf - \
        process/IMUHOI++cano/processed_split_data_OMOMO_full/train \
        process/IMUHOI++cano/processed_split_data_OMOMO_full/test \
        | zstd -T0 -3"

echo "=== All Campaign 22 bundles ready ==="
ls -lh "$OUT"
