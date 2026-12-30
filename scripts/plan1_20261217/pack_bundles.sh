#!/usr/bin/env bash
# Pack lean .tar.zst bundles in /tmp/plan1_20261217_bundles for fast upload to Colab VMs (p1c, p1b, p1a).
set -euo pipefail

ROOT="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
IMHDFIX="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix"
OUT="/tmp/plan1_20261217_bundles"
mkdir -p "${OUT}"

echo "[$(date +%T)] Packing base_code.tar.zst ..."
STAGE="${OUT}/stage_base"
rm -rf "${STAGE}"
mkdir -p \
    "${STAGE}/inputs/frozen_hp" \
    "${STAGE}/inputs/frozen_vc_ours" \
    "${STAGE}/inputs/tab6_hp_final" \
    "${STAGE}/datasets/smpl_models/smplh/neutral" \
    "${STAGE}/datasets/smpl_models/smplx" \
    "${STAGE}/process" \
    "${STAGE}/scripts/colab" \
    "${STAGE}/outputs/IMUHOI++/tpami_rebuttal_20261214/splits" \
    "${STAGE}/outputs/IMUHOI++/plan1_20261217/colab"

# Code directories & top-level scripts (includes fixed train/rnn/train_object_trans.py!)
for d in configs dataset model train utils; do
    cp -a "${ROOT}/${d}" "${STAGE}/${d}"
done
cp -a "${ROOT}/easydict.py" "${ROOT}/eval_IMUHOI.py" "${ROOT}/eval_batch_online.py" "${STAGE}/"
cp -a "${ROOT}"/process/*.py "${STAGE}/process/"
cp -a "${ROOT}/scripts/plan1_20261217" "${STAGE}/scripts/plan1_20261217"
cp -a "${ROOT}/scripts/tpami_20261214/prepare_splits.py" "${STAGE}/scripts/plan1_20261217/prepare_splits.py"
cp -a "${ROOT}/scripts/vc_probe" "${STAGE}/scripts/vc_probe"
cp -a "${ROOT}/scripts/colab/pydeps" "${STAGE}/scripts/colab/pydeps"

# Neutral SMPL models (188 MB)
cp -a "${ROOT}/datasets/smpl_models/smplh/neutral/model.npz" "${STAGE}/datasets/smpl_models/smplh/neutral/"
cp -a "${ROOT}/datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz" "${STAGE}/datasets/smpl_models/smplx/"

# 5 shared frozen HP checkpoints (for B1 & B2)
cp -a "${ROOT}/outputs/IMUHOI++/RNN_cano/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt" "${STAGE}/inputs/frozen_hp/hp_omomo.pt"
cp -a "${ROOT}/outputs/IMUHOI++/RNN_cano/behave_full_trust_20260911/hp/human_pose_09111505_behave_hp_20260911/best.pt" "${STAGE}/inputs/frozen_hp/hp_behave.pt"
cp -a "${ROOT}/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/hp/human_pose_10101550_hodome_hp_remaining3_20261010/best.pt" "${STAGE}/inputs/frozen_hp/hp_hodome.pt"
cp -a "${ROOT}/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/hp/human_pose_10100950_pahoi_hp_remaining3_20261010/best.pt" "${STAGE}/inputs/frozen_hp/hp_pahoi.pt"
cp -a "${IMHDFIX}/outputs/imhdfix_20261202/inputs/hp_imhd/best.pt" "${STAGE}/inputs/frozen_hp/hp_imhd.pt"

# 3 frozen Our VC-v5ar checkpoints (for B2: Table 4 Our VC + IMU-HOI OT)
cp -a "${IMHDFIX}/outputs/imhdfix_20261202/train/vc_ours"/velocity_contact_v5_*/best.pt "${STAGE}/inputs/frozen_vc_ours/vc_ours_imhd.pt"
cp -a "${ROOT}/outputs/IMUHOI++/RNN_cano/vc_v5_20260930/behave_v5ar/velocity_contact_v5_09301147_behave_vc_v5ar_20260930/best.pt" "${STAGE}/inputs/frozen_vc_ours/vc_ours_behave.pt"
cp -a "${ROOT}/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/hodome/proposed/vc_v5/velocity_contact_v5_10101621_hodome_vc_v5_remaining3_20261010/best.pt" "${STAGE}/inputs/frozen_vc_ours/vc_ours_hodome.pt"

# 2 Table 6 frozen HP final.pt checkpoints (for B3: omomo_iso & behave_xsub)
cp -a "${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/omomo_iso_shared/hp/final.pt" "${STAGE}/inputs/tab6_hp_final/hp_omomo_iso.pt"
cp -a "${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/behave_xsub_shared/hp/final.pt" "${STAGE}/inputs/tab6_hp_final/hp_behave_xsub.pt"

# Split manifests & job queues
cp -a "${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/splits/splits_manifest.json" "${STAGE}/outputs/IMUHOI++/tpami_rebuttal_20261214/splits/"
cp -a "${ROOT}/outputs/IMUHOI++/plan1_20261217/colab"/jobs_p1*.json "${STAGE}/outputs/IMUHOI++/plan1_20261217/colab/"

find "${STAGE}" -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true

tar -C "${STAGE}" -cf - . | zstd -T0 -3 -f -o "${OUT}/base_code.tar.zst.tmp"
mv -f "${OUT}/base_code.tar.zst.tmp" "${OUT}/base_code.tar.zst"
rm -rf "${STAGE}"
ls -lh "${OUT}/base_code.tar.zst"

# Data bundle for p1c (VM #1): CVPR IMHD + TPAMI IMHD (synth tr + real te) + HODOME + PAHOI
if [ ! -f "${OUT}/data_p1c.tar.zst" ]; then
    echo "[$(date +%T)] Packing data_p1c.tar.zst (CVPR-IMHD + IMHD + HODOME + PAHOI) ..."
    STAGEC="${OUT}/stage_p1c"
    rm -rf "${STAGEC}"
    mkdir -p \
        "${STAGEC}/process/IMUHOI++cano/processed_split_data_IMHD_real" \
        "${STAGEC}/process/IMUHOI++cano/processed_seg_data_IMHD_synth" \
        "${STAGEC}/process/IMUHOI++cano/processed_split_data_HODOME" \
        "${STAGEC}/outputs/IMUHOI++/cvpr_bridge_se2_20261213/data"
    ln -s "${ROOT}/outputs/IMUHOI++/cvpr_bridge_se2_20261213/data/imhd" "${STAGEC}/outputs/IMUHOI++/cvpr_bridge_se2_20261213/data/imhd"
    ln -s "${ROOT}/process/IMUHOI++cano/processed_seg_data_HODOME_full" "${STAGEC}/process/IMUHOI++cano/processed_seg_data_HODOME_full"
    ln -s "${ROOT}/process/IMUHOI++cano/processed_split_data_HODOME/test" "${STAGEC}/process/IMUHOI++cano/processed_split_data_HODOME/test"
    ln -s "${IMHDFIX}/process/IMUHOI++cano/processed_seg_data_IMHD_full/train" "${STAGEC}/process/IMUHOI++cano/processed_seg_data_IMHD_synth/train"
    ln -s "${IMHDFIX}/process/IMUHOI++cano/processed_seg_data_IMHD_full/test" "${STAGEC}/process/IMUHOI++cano/processed_seg_data_IMHD_synth/test"
    ln -s "${ROOT}/process/IMUHOI++cano/processed_split_data_IMHD/test" "${STAGEC}/process/IMUHOI++cano/processed_split_data_IMHD_real/test"
    ln -s "${ROOT}/process/IMUHOI++cano/processed_split_data_PAHOI_full" "${STAGEC}/process/IMUHOI++cano/processed_split_data_PAHOI_full"
    tar -h -C "${STAGEC}" -cf - process outputs | zstd -T0 -3 -f -o "${OUT}/data_p1c.tar.zst.tmp"
    mv -f "${OUT}/data_p1c.tar.zst.tmp" "${OUT}/data_p1c.tar.zst"
    rm -rf "${STAGEC}"
    ls -lh "${OUT}/data_p1c.tar.zst"
fi

# Data bundle for p1b (VM #2): CVPR BEHAVE + TPAMI BEHAVE (seg + split, also serves behave_xsub)
if [ ! -f "${OUT}/data_p1b.tar.zst" ]; then
    echo "[$(date +%T)] Packing data_p1b.tar.zst (CVPR-BEHAVE + TPAMI-BEHAVE) ..."
    tar -C "${ROOT}" -cf - \
        outputs/IMUHOI++/cvpr_bridge_se2_20261213/data/behave/train \
        outputs/IMUHOI++/cvpr_bridge_se2_20261213/data/behave/test \
        outputs/IMUHOI++/cvpr_bridge_se2_20261213/data/behave/eval \
        process/IMUHOI++cano/processed_seg_data_BEHAVE_full/train \
        process/IMUHOI++cano/processed_seg_data_BEHAVE_full/test \
        process/IMUHOI++cano/processed_split_data_BEHAVE/train \
        process/IMUHOI++cano/processed_split_data_BEHAVE/test \
        | zstd -T0 -3 -f -o "${OUT}/data_p1b.tar.zst.tmp"
    mv -f "${OUT}/data_p1b.tar.zst.tmp" "${OUT}/data_p1b.tar.zst"
    ls -lh "${OUT}/data_p1b.tar.zst"
fi

# Data bundle for p1a (VM #3): CVPR OMOMO + TPAMI OMOMO_full (also serves omomo_iso)
if [ ! -f "${OUT}/data_p1a.tar.zst" ]; then
    echo "[$(date +%T)] Packing data_p1a.tar.zst (CVPR-OMOMO + TPAMI-OMOMO) ..."
    tar -C "${ROOT}" -cf - \
        outputs/IMUHOI++/egoimu_split_seed10_omomo_20261016/data/train \
        outputs/IMUHOI++/egoimu_split_seed10_omomo_20261016/data/test \
        process/IMUHOI++cano/processed_split_data_OMOMO_full/train \
        process/IMUHOI++cano/processed_split_data_OMOMO_full/test \
        | zstd -T0 -3 -f -o "${OUT}/data_p1a.tar.zst.tmp"
    mv -f "${OUT}/data_p1a.tar.zst.tmp" "${OUT}/data_p1a.tar.zst"
    ls -lh "${OUT}/data_p1a.tar.zst"
fi

echo "[$(date +%T)] ALL PLAN-1 BUNDLES READY:"
ls -lh "${OUT}"/*.tar.zst
