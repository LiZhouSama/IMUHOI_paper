#!/usr/bin/env bash
# Pack lean resume bundles for tp3a (HODome+IMHD + 4 pre-trained VC ckpts) and tp3b (PAHOI only).
set -euo pipefail

ROOT="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
IMHDFIX="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix"
OUT="/tmp/tpami_20261214_bundles"
mkdir -p "${OUT}"

# 1. Repack base_code.tar.zst so it includes jobs_tp3a.json, jobs_tp3b.json, and updated scripts
bash "${ROOT}/scripts/tpami_20261214/pack_bundles.sh"

# 2. Pack resume_vc_tp3a.tar.zst (4 completed VC checkpoints + state/*.done)
echo "[$(date +%T)] Packing resume_vc_tp3a.tar.zst ..."
CAMP_REL="outputs/IMUHOI++/tpami_rebuttal_20261214/colab"
tar -C "${ROOT}" -cf - \
    "${CAMP_REL}/state/vc_direct_hodome__vc.done" \
    "${CAMP_REL}/state/vc_npnc_hodome__vc.done" \
    "${CAMP_REL}/state/vc_direct_imhd__vc.done" \
    "${CAMP_REL}/state/vc_npnc_imhd__vc.done" \
    "${CAMP_REL}/runs/vc_direct_hodome/vc/final.pt" \
    "${CAMP_REL}/runs/vc_direct_hodome/vc/stage.done" \
    "${CAMP_REL}/runs/vc_direct_hodome/vc/config.yaml" \
    "${CAMP_REL}/runs/vc_npnc_hodome/vc/final.pt" \
    "${CAMP_REL}/runs/vc_npnc_hodome/vc/stage.done" \
    "${CAMP_REL}/runs/vc_npnc_hodome/vc/config.yaml" \
    "${CAMP_REL}/runs/vc_direct_imhd/vc/final.pt" \
    "${CAMP_REL}/runs/vc_direct_imhd/vc/stage.done" \
    "${CAMP_REL}/runs/vc_direct_imhd/vc/config.yaml" \
    "${CAMP_REL}/runs/vc_npnc_imhd/vc/final.pt" \
    "${CAMP_REL}/runs/vc_npnc_imhd/vc/stage.done" \
    "${CAMP_REL}/runs/vc_npnc_imhd/vc/config.yaml" \
    | zstd -T0 -3 -f -o "${OUT}/resume_vc_tp3a.tar.zst"
ls -lh "${OUT}/resume_vc_tp3a.tar.zst"

# 3. Pack data_tp3a.tar.zst (HODome + IMHD synth/real ONLY; skips PAHOI)
echo "[$(date +%T)] Packing data_tp3a.tar.zst (HODome + IMHD) ..."
STAGE3A="${OUT}/stage_tp3a"
rm -rf "${STAGE3A}"
mkdir -p "${STAGE3A}/process/IMUHOI++cano/processed_split_data_IMHD_real" \
         "${STAGE3A}/process/IMUHOI++cano/processed_seg_data_IMHD_synth" \
         "${STAGE3A}/process/IMUHOI++cano/processed_split_data_HODOME"
ln -s "${ROOT}/process/IMUHOI++cano/processed_seg_data_HODOME_full" "${STAGE3A}/process/IMUHOI++cano/processed_seg_data_HODOME_full"
ln -s "${ROOT}/process/IMUHOI++cano/processed_split_data_HODOME/test" "${STAGE3A}/process/IMUHOI++cano/processed_split_data_HODOME/test"
ln -s "${IMHDFIX}/process/IMUHOI++cano/processed_seg_data_IMHD_full/train" "${STAGE3A}/process/IMUHOI++cano/processed_seg_data_IMHD_synth/train"
ln -s "${IMHDFIX}/process/IMUHOI++cano/processed_seg_data_IMHD_full/test" "${STAGE3A}/process/IMUHOI++cano/processed_seg_data_IMHD_synth/test"
ln -s "${ROOT}/process/IMUHOI++cano/processed_split_data_IMHD/test" "${STAGE3A}/process/IMUHOI++cano/processed_split_data_IMHD_real/test"
tar -h -C "${STAGE3A}" -cf - process | zstd -T0 -3 -f -o "${OUT}/data_tp3a.tar.zst"
rm -rf "${STAGE3A}"
ls -lh "${OUT}/data_tp3a.tar.zst"

# 4. Pack data_tp3b.tar.zst (PAHOI ONLY — ~350 MB!)
echo "[$(date +%T)] Packing data_tp3b.tar.zst (PAHOI only) ..."
tar -C "${ROOT}" -cf - \
    process/IMUHOI++cano/processed_split_data_PAHOI_full \
    | zstd -T0 -3 -f -o "${OUT}/data_tp3b.tar.zst"
ls -lh "${OUT}/data_tp3b.tar.zst"

echo "[$(date +%T)] RESUME BUNDLES READY:"
ls -lh "${OUT}/base_code.tar.zst" "${OUT}/resume_vc_tp3a.tar.zst" "${OUT}/data_tp3a.tar.zst" "${OUT}/data_tp3b.tar.zst"
