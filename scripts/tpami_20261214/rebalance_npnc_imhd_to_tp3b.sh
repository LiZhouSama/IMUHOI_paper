#!/usr/bin/env bash
# Move queued vc_npnc_imhd (ot/joint/eval) from 3-slot A100 tp3a to 4-slot G4 tp3b
# so BOTH VMs complete in 1 single parallel wave (~6h) instead of 2 waves (~13h).
set -euo pipefail

ROOT="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
IMHDFIX="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix"
CAMP="${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab"
SSH_CFG="${ROOT}/scripts/colab/ssh_config"
BUNDLES="/tmp/tpami_20261214_bundles"
PY="/home/l/anaconda3/envs/SAGE/bin/python"
source "${ROOT}/scripts/colab/colab_env.sh"

# 1. Pack lean IMHD-only data bundle (~1.3 GB)
if [ ! -f "${BUNDLES}/data_imhd.tar.zst" ]; then
    echo "[$(date +%T)] Packing data_imhd.tar.zst ..."
    STAGE="${BUNDLES}/stage_imhd"
    rm -rf "${STAGE}"
    mkdir -p "${STAGE}/process/IMUHOI++cano/processed_split_data_IMHD_real" \
             "${STAGE}/process/IMUHOI++cano/processed_seg_data_IMHD_synth"
    ln -s "${IMHDFIX}/process/IMUHOI++cano/processed_seg_data_IMHD_full/train" "${STAGE}/process/IMUHOI++cano/processed_seg_data_IMHD_synth/train"
    ln -s "${IMHDFIX}/process/IMUHOI++cano/processed_seg_data_IMHD_full/test" "${STAGE}/process/IMUHOI++cano/processed_seg_data_IMHD_synth/test"
    ln -s "${ROOT}/process/IMUHOI++cano/processed_split_data_IMHD/test" "${STAGE}/process/IMUHOI++cano/processed_split_data_IMHD_real/test"
    tar -h -C "${STAGE}" -cf - process | zstd -T0 -3 -f -o "${BUNDLES}/data_imhd.tar.zst"
    rm -rf "${STAGE}"
    ls -lh "${BUNDLES}/data_imhd.tar.zst"
fi

# 2. Wait for orchestrator to finish deploying tp3b (typically ~3 min for PAHOI)
echo "[$(date +%T)] Waiting for DEPLOYED_tp3b ..."
for i in $(seq 1 120); do
    if [ -f "${CAMP}/DEPLOYED_tp3b" ]; then
        echo "[$(date +%T)] DEPLOYED_tp3b found!"
        break
    fi
    sleep 5
done
if [ ! -f "${CAMP}/DEPLOYED_tp3b" ]; then
    echo "ERROR: DEPLOYED_tp3b not found after 10 min"
    exit 1
fi
sleep 5

# 3. Upload IMHD data + pre-trained vc_npnc_imhd checkpoint to tp3b
echo "[$(date +%T)] Uploading data_imhd.tar.zst and resume_vc_tp3a.tar.zst to tp3b ..."
rsync -av --partial --append-verify --progress -e "ssh -F ${SSH_CFG}" \
    "${BUNDLES}/data_imhd.tar.zst" "colab-tp3b:/content/bundles/data_imhd.tar.zst"
sleep 4
rsync -av --partial --append-verify --progress -e "ssh -F ${SSH_CFG}" \
    "${BUNDLES}/resume_vc_tp3a.tar.zst" "colab-tp3b:/content/bundles/resume_vc_tp3a.tar.zst"
sleep 4

# 4. Extract on tp3b (only extracts imhd data + vc ckpts; does not touch running PAHOI jobs)
echo "[$(date +%T)] Extracting IMHD data & VC ckpt on tp3b ..."
ssh -F "${SSH_CFG}" colab-tp3b "bash -lc '
set -euo pipefail
cd /content/IMUHOI
zstd -d -c /content/bundles/data_imhd.tar.zst | tar -xf -
zstd -d -c /content/bundles/resume_vc_tp3a.tar.zst | tar -xf - --wildcards "*vc_npnc_imhd*"
rm -f /content/bundles/data_imhd.tar.zst /content/bundles/resume_vc_tp3a.tar.zst
ls -lh outputs/IMUHOI++/tpami_rebuttal_20261214/colab/runs/vc_npnc_imhd/vc/final.pt outputs/IMUHOI++/tpami_rebuttal_20261214/colab/state/vc_npnc_imhd__vc.done
'" < /dev/null
sleep 4

# 5. Update local jobs_tp3a.json (9 jobs) and jobs_tp3b.json (11 jobs) atomically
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

# 6. Atomically push updated queues to tp3a and tp3b
echo "[$(date +%T)] Pushing updated queues to tp3a and tp3b ..."
REMOTE_Q="/content/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/colab"
rsync -av -e "ssh -F ${SSH_CFG}" "${CAMP}/jobs_tp3a.json" "colab-tp3a:${REMOTE_Q}/jobs_tp3a.json.tmp"
ssh -F "${SSH_CFG}" colab-tp3a "mv ${REMOTE_Q}/jobs_tp3a.json.tmp ${REMOTE_Q}/jobs_tp3a.json" < /dev/null
sleep 4
rsync -av -e "ssh -F ${SSH_CFG}" "${CAMP}/jobs_tp3b.json" "colab-tp3b:${REMOTE_Q}/jobs_tp3b.json.tmp"
ssh -F "${SSH_CFG}" colab-tp3b "mv ${REMOTE_Q}/jobs_tp3b.json.tmp ${REMOTE_Q}/jobs_tp3b.json" < /dev/null

# Wait 25s and confirm tp3b picked up vc_npnc_imhd__ot!
sleep 25
echo "[$(date +%T)] Verifying tp3b runner log:"
ssh -F "${SSH_CFG}" colab-tp3b "tail -n 15 ${REMOTE_Q}/runner_tp3b.log" < /dev/null
echo "[$(date +%T)] REBALANCE COMPLETE!"
