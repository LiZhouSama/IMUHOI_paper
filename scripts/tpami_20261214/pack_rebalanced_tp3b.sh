#!/usr/bin/env bash
# Fast atomic packer for rebalanced tp3b (PAHOI + IMHD + vc_npnc_imhd VC ckpt) + base_code,
# plus atomic queue trim on already-running tp3a (12 -> 9 jobs).
set -euo pipefail

ROOT="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
IMHDFIX="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix"
CAMP="${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab"
SSH_CFG="${ROOT}/scripts/colab/ssh_config"
OUT="/tmp/tpami_20261214_bundles"
PY="/home/l/anaconda3/envs/SAGE/bin/python"
source "${ROOT}/scripts/colab/colab_env.sh"

mkdir -p "${OUT}"

# 1. Rebalance local jobs_tp3a.json (9 jobs) and jobs_tp3b.json (11 jobs) atomically
echo "[$(date +%T)] Rebalancing local jobs_tp3a.json -> jobs_tp3b.json ..."
"${PY}" -c '
import json
from pathlib import Path
camp = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab")
ja = json.loads((camp / "jobs_tp3a.json").read_text(encoding="utf-8"))
jb = json.loads((camp / "jobs_tp3b.json").read_text(encoding="utf-8"))
move = [j for j in ja if j["id"].startswith("vc_npnc_imhd__")]
ja_new = [j for j in ja if not j["id"].startswith("vc_npnc_imhd__")]
existing_b = {j["id"] for j in jb}
jb_new = jb + [j for j in move if j["id"] not in existing_b]
assert len(ja_new) == 9, f"Expected 9 tp3a jobs, got {len(ja_new)}"
assert len(jb_new) == 11, f"Expected 11 tp3b jobs, got {len(jb_new)}"
(camp / "jobs_tp3a.json.tmp").write_text(json.dumps(ja_new, indent=2), encoding="utf-8")
(camp / "jobs_tp3a.json.tmp").replace(camp / "jobs_tp3a.json")
(camp / "jobs_tp3b.json.tmp").write_text(json.dumps(jb_new, indent=2), encoding="utf-8")
(camp / "jobs_tp3b.json.tmp").replace(camp / "jobs_tp3b.json")
print(f"Rebalanced OK: tp3a={len(ja_new)} jobs, tp3b={len(jb_new)} jobs")
'

# 2. Push trimmed 9-job jobs_tp3a.json atomically to running tp3a
echo "[$(date +%T)] Pushing trimmed 9-job jobs_tp3a.json to tp3a ..."
REMOTE_Q="/content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab"
rsync -av -e "ssh -F ${SSH_CFG}" "${CAMP}/jobs_tp3a.json" "colab-tp3a:${REMOTE_Q}/jobs_tp3a.json.tmp"
ssh -F "${SSH_CFG}" colab-tp3a "mv ${REMOTE_Q}/jobs_tp3a.json.tmp ${REMOTE_Q}/jobs_tp3a.json && wc -l ${REMOTE_Q}/jobs_tp3a.json" < /dev/null

# 3. Pack base_code.tar.zst atomically (only ~15s; includes updated jobs_tp3b.json!)
echo "[$(date +%T)] Packing base_code.tar.zst (atomic) ..."
STAGE="${OUT}/stage_base"
rm -rf "${STAGE}"
mkdir -p "${STAGE}/inputs/frozen_hp" "${STAGE}/inputs/frozen_vc_imuhoi" "${STAGE}/datasets/smpl_models/smplh/neutral" "${STAGE}/datasets/smpl_models/smplx" \
         "${STAGE}/process" "${STAGE}/scripts/colab" "${STAGE}/outputs/IMUHOI++/tpami_rebuttal_20261214/splits" \
         "${STAGE}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab"

for d in configs dataset model train utils; do
    cp -a "${ROOT}/${d}" "${STAGE}/${d}"
done
cp -a "${ROOT}/easydict.py" "${ROOT}/eval_IMUHOI.py" "${ROOT}/eval_batch_online.py" "${STAGE}/"
cp -a "${ROOT}"/process/*.py "${STAGE}/process/"
cp -a "${ROOT}/scripts/tpami_20261214" "${STAGE}/scripts/tpami_20261214"
cp -a "${ROOT}/scripts/vc_probe" "${STAGE}/scripts/vc_probe"
cp -a "${ROOT}/scripts/colab/pydeps" "${STAGE}/scripts/colab/pydeps"
cp -a "${ROOT}/datasets/smpl_models/smplh/neutral/model.npz" "${STAGE}/datasets/smpl_models/smplh/neutral/"
cp -a "${ROOT}/datasets/smpl_models/smplx/SMPLX_NEUTRAL.npz" "${STAGE}/datasets/smpl_models/smplx/"
cp -a "${ROOT}/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/hp/human_pose_10100950_pahoi_hp_remaining3_20261010/best.pt" "${STAGE}/inputs/frozen_hp/hp_pahoi.pt"
cp -a "${IMHDFIX}/outputs/imhdfix_20261202/inputs/hp_imhd/best.pt" "${STAGE}/inputs/frozen_hp/hp_imhd.pt"
cp -a "${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/splits/splits_manifest.json" "${STAGE}/outputs/IMUHOI++/tpami_rebuttal_20261214/splits/"
cp -a "${CAMP}"/jobs_tp*.json "${STAGE}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab/"
find "${STAGE}" -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true

tar -C "${STAGE}" -cf - . | zstd -T0 -3 -f -o "${OUT}/base_code.tar.zst.tmp"
rm -rf "${STAGE}"

# 4. Pack data_tp3b.tar.zst atomically (PAHOI + IMHD synth/real + pre-trained vc_npnc_imhd VC ckpt!)
echo "[$(date +%T)] Packing data_tp3b.tar.zst (PAHOI + IMHD + vc_npnc_imhd VC, atomic) ..."
STAGEB="${OUT}/stage_tp3b"
rm -rf "${STAGEB}"
CAMP_REL="outputs/IMUHOI++/tpami_rebuttal_20261214/colab"
mkdir -p "${STAGEB}/process/IMUHOI++cano/processed_split_data_IMHD_real" \
         "${STAGEB}/process/IMUHOI++cano/processed_seg_data_IMHD_synth" \
         "${STAGEB}/${CAMP_REL}/state" \
         "${STAGEB}/${CAMP_REL}/runs/vc_npnc_imhd/vc"

ln -s "${ROOT}/process/IMUHOI++cano/processed_split_data_PAHOI_full" "${STAGEB}/process/IMUHOI++cano/processed_split_data_PAHOI_full"
ln -s "${IMHDFIX}/process/IMUHOI++cano/processed_seg_data_IMHD_full/train" "${STAGEB}/process/IMUHOI++cano/processed_seg_data_IMHD_synth/train"
ln -s "${IMHDFIX}/process/IMUHOI++cano/processed_seg_data_IMHD_full/test" "${STAGEB}/process/IMUHOI++cano/processed_seg_data_IMHD_synth/test"
ln -s "${ROOT}/process/IMUHOI++cano/processed_split_data_IMHD/test" "${STAGEB}/process/IMUHOI++cano/processed_split_data_IMHD_real/test"
cp -a "${CAMP}/state/vc_npnc_imhd__vc.done" "${STAGEB}/${CAMP_REL}/state/"
cp -a "${CAMP}/runs/vc_npnc_imhd/vc/final.pt" "${CAMP}/runs/vc_npnc_imhd/vc/stage.done" "${CAMP}/runs/vc_npnc_imhd/vc/config.yaml" "${STAGEB}/${CAMP_REL}/runs/vc_npnc_imhd/vc/"

tar -h -C "${STAGEB}" -cf - process outputs | zstd -T0 -3 -f -o "${OUT}/data_tp3b.tar.zst.tmp"
rm -rf "${STAGEB}"

# Atomically publish BOTH bundles so keepalive_sync_resume.py immediately triggers deploy_resume_vm.sh tp3b!
mv "${OUT}/base_code.tar.zst.tmp" "${OUT}/base_code.tar.zst"
mv "${OUT}/data_tp3b.tar.zst.tmp" "${OUT}/data_tp3b.tar.zst"
rm -f "${OUT}/data_imhd.tar.zst"

echo "[$(date +%T)] PUBLISHED REBALANCED TP3B BUNDLES:"
ls -lh "${OUT}/base_code.tar.zst" "${OUT}/data_tp3b.tar.zst"
