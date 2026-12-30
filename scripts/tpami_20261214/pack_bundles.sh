#!/usr/bin/env bash
# Pack lean .tar.zst bundles in /tmp/tpami_20261214_bundles for fast upload to Colab VMs.
set -euo pipefail

ROOT="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
IMHDFIX="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix"
OUT="/tmp/tpami_20261214_bundles"
mkdir -p "${OUT}"

echo "[$(date +%T)] Packing base_code.tar.zst ..."
STAGE="${OUT}/stage_base"
rm -rf "${STAGE}"
mkdir -p "${STAGE}/inputs/frozen_hp" "${STAGE}/inputs/frozen_vc_imuhoi" "${STAGE}/datasets/smpl_models/smplh/neutral" "${STAGE}/datasets/smpl_models/smplx" \
         "${STAGE}/process" "${STAGE}/scripts/colab" "${STAGE}/outputs/IMUHOI++/tpami_rebuttal_20261214/splits" \
         "${STAGE}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab"

# Code directories & top-level scripts
for d in configs dataset model train utils; do
    cp -a "${ROOT}/${d}" "${STAGE}/${d}"
done
cp -a "${ROOT}/easydict.py" "${ROOT}/eval_IMUHOI.py" "${ROOT}/eval_batch_online.py" "${STAGE}/"
cp -a "${ROOT}"/process/*.py "${STAGE}/process/"
cp -a "${ROOT}/scripts/tpami_20261214" "${STAGE}/scripts/tpami_20261214"
cp -a "${ROOT}/scripts/vc_probe" "${STAGE}/scripts/vc_probe"
cp -a "${ROOT}/scripts/colab/pydeps" "${STAGE}/scripts/colab/pydeps"

# Neutral SMPL models (only 188 MB)
cp -a "${ROOT}/datasets/smpl_models/smplh/neutral/model.npz" "${STAGE}/datasets/smpl_models/smplh/neutral/"
cp -a "${ROOT}/datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz" "${STAGE}/datasets/smpl_models/smplx/"

# 5 frozen HP checkpoints
cp -a "${ROOT}/outputs/IMUHOI++/RNN_cano/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt" "${STAGE}/inputs/frozen_hp/hp_omomo.pt"
cp -a "${ROOT}/outputs/IMUHOI++/RNN_cano/behave_full_trust_20260911/hp/human_pose_09111505_behave_hp_20260911/best.pt" "${STAGE}/inputs/frozen_hp/hp_behave.pt"
cp -a "${ROOT}/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/hp/human_pose_10101550_hodome_hp_remaining3_20261010/best.pt" "${STAGE}/inputs/frozen_hp/hp_hodome.pt"
cp -a "${ROOT}/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/hp/human_pose_10100950_pahoi_hp_remaining3_20261010/best.pt" "${STAGE}/inputs/frozen_hp/hp_pahoi.pt"
cp -a "${IMHDFIX}/outputs/imhdfix_20261202/inputs/hp_imhd/best.pt" "${STAGE}/inputs/frozen_hp/hp_imhd.pt"

# Frozen IMU-HOI VC checkpoints for 4-branch frozen-HP training (IMHD2 + PAHOI)
cp -a "${IMHDFIX}/outputs/imhdfix_20261202/train/vc_imuhoi"/velocity_contact_IMUHOI_*/best.pt "${STAGE}/inputs/frozen_vc_imuhoi/vc_imuhoi_imhd.pt"
cp -a "${ROOT}/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b/vc_imuhoi"/velocity_contact_IMUHOI_*/best.pt "${STAGE}/inputs/frozen_vc_imuhoi/vc_imuhoi_pahoi.pt"

# Split manifests & job queues
cp -a "${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/splits/splits_manifest.json" "${STAGE}/outputs/IMUHOI++/tpami_rebuttal_20261214/splits/"
cp -a "${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab"/jobs_tp*.json "${STAGE}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/"

# Clean __pycache__
find "${STAGE}" -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true

tar -C "${STAGE}" -cf - . | zstd -T0 -3 -f -o "${OUT}/base_code.tar.zst"
rm -rf "${STAGE}"
ls -lh "${OUT}/base_code.tar.zst"

# Data bundle for tp1: OMOMO_full (train + test)
if [ ! -f "${OUT}/data_tp1.tar.zst" ]; then
    echo "[$(date +%T)] Packing data_tp1.tar.zst (OMOMO) ..."
    tar -C "${ROOT}" -cf - \
        process/IMUHOI++cano/processed_split_data_OMOMO_full/train \
        process/IMUHOI++cano/processed_split_data_OMOMO_full/test \
        | zstd -T0 -3 -f -o "${OUT}/data_tp1.tar.zst"
    ls -lh "${OUT}/data_tp1.tar.zst"
fi

# Data bundle for tp2: BEHAVE (seg + split)
if [ ! -f "${OUT}/data_tp2.tar.zst" ]; then
    echo "[$(date +%T)] Packing data_tp2.tar.zst (BEHAVE) ..."
    tar -C "${ROOT}" -cf - \
        process/IMUHOI++cano/processed_seg_data_BEHAVE_full/train \
        process/IMUHOI++cano/processed_seg_data_BEHAVE_full/test \
        process/IMUHOI++cano/processed_split_data_BEHAVE/train \
        process/IMUHOI++cano/processed_split_data_BEHAVE/test \
        | zstd -T0 -3 -f -o "${OUT}/data_tp2.tar.zst"
    ls -lh "${OUT}/data_tp2.tar.zst"
fi

# Data bundle for tp3: HODOME + IMHD (synth train + real test) + PAHOI
if [ ! -f "${OUT}/data_tp3.tar.zst" ]; then
    echo "[$(date +%T)] Packing data_tp3.tar.zst (HODOME + IMHD + PAHOI) ..."
    STAGE3="${OUT}/stage_tp3"
    rm -rf "${STAGE3}"
    mkdir -p "${STAGE3}/process/IMUHOI++cano/processed_split_data_IMHD_real" \
             "${STAGE3}/process/IMUHOI++cano/processed_seg_data_IMHD_synth" \
             "${STAGE3}/process/IMUHOI++cano/processed_split_data_HODOME"
    ln -s "${ROOT}/process/IMUHOI++cano/processed_seg_data_HODOME_full" "${STAGE3}/process/IMUHOI++cano/processed_seg_data_HODOME_full"
    ln -s "${ROOT}/process/IMUHOI++cano/processed_split_data_HODOME/test" "${STAGE3}/process/IMUHOI++cano/processed_split_data_HODOME/test"
    ln -s "${IMHDFIX}/process/IMUHOI++cano/processed_seg_data_IMHD_full/train" "${STAGE3}/process/IMUHOI++cano/processed_seg_data_IMHD_synth/train"
    ln -s "${IMHDFIX}/process/IMUHOI++cano/processed_seg_data_IMHD_full/test" "${STAGE3}/process/IMUHOI++cano/processed_seg_data_IMHD_synth/test"
    ln -s "${ROOT}/process/IMUHOI++cano/processed_split_data_IMHD/test" "${STAGE3}/process/IMUHOI++cano/processed_split_data_IMHD_real/test"
    ln -s "${ROOT}/process/IMUHOI++cano/processed_split_data_PAHOI_full" "${STAGE3}/process/IMUHOI++cano/processed_split_data_PAHOI_full"
    tar -h -C "${STAGE3}" -cf - process | zstd -T0 -3 -f -o "${OUT}/data_tp3.tar.zst"
    rm -rf "${STAGE3}"
    ls -lh "${OUT}/data_tp3.tar.zst"
fi

echo "[$(date +%T)] ALL BUNDLES READY:"
ls -lh "${OUT}"/*.tar.zst
