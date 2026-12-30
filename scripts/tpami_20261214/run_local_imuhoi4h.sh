#!/usr/bin/env bash
# Run the 2 tiny 4-branch frozen-HP Stage-III OT baselines (IMHD2 & PAHOI) locally on RTX 4080S.
# Uses WSL native Conda SAGE Python and writes directly into the standard colab/runs/ layout.
set -euo pipefail

ROOT="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
IMHDFIX="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix"
PY="/home/l/anaconda3/envs/SAGE/bin/python"
CAMP="${ROOT}/outputs/IMUHOI++/tpami_rebuttal_20261214/colab"
STATE="${CAMP}/state"
mkdir -p "${STATE}"
LOG="${CAMP}/local_imuhoi4h.log"

export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONUNBUFFERED=1

cd "${ROOT}"

echo "[$(date +%T)] Checking local GPU via nvidia-smi..." | tee -a "${LOG}"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total --format=csv,noheader | tee -a "${LOG}"

HP_IMHD="${IMHDFIX}/outputs/imhdfix_20261202/inputs/hp_imhd/best.pt"
VC_IMHD="$(ls "${IMHDFIX}"/outputs/imhdfix_20261202/train/vc_imuhoi/velocity_contact_IMUHOI_*/best.pt | head -n 1)"
IMHD_TRAIN="${IMHDFIX}/process/IMUHOI++cano/processed_seg_data_IMHD_full/train"
IMHD_TEST="${IMHDFIX}/process/IMUHOI++cano/processed_seg_data_IMHD_full/test"
IMHD_EVAL="${ROOT}/process/IMUHOI++cano/processed_split_data_IMHD/test"

HP_PAHOI="${ROOT}/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed/hp/human_pose_10100950_pahoi_hp_remaining3_20261010/best.pt"
VC_PAHOI="$(ls "${ROOT}"/outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b/vc_imuhoi/velocity_contact_IMUHOI_*/best.pt | head -n 1)"
PAHOI_TRAIN="${ROOT}/process/IMUHOI++cano/processed_split_data_PAHOI_full/train"
PAHOI_TEST="${ROOT}/process/IMUHOI++cano/processed_split_data_PAHOI_full/test"

run_step() {
    local jid="$1"
    shift
    echo "[$(date +%T)] === START ${jid} ===" | tee -a "${LOG}"
    "$@" 2>&1 | tee "${STATE}/${jid}.log" | tail -n 15 >> "${LOG}"
    echo "{\"id\": \"${jid}\", \"rc\": 0, \"end\": \"$(date +%Y-%m-%dT%H:%M:%S)\", \"vm\": \"local_4080s\"}" > "${STATE}/${jid}.done"
    echo "[$(date +%T)] === DONE ${jid} ===" | tee -a "${LOG}"
}

# 1. IMHD2 4-branch frozen HP (Stage-III OT + eval_best + eval_final)
run_step "imuhoi4h_frozen_imhd__ot" \
    "${PY}" scripts/tpami_20261214/run_colab_job.py \
        --job_type train_stage --exp_name imuhoi4h_frozen_imhd --dataset_key imhd --ds_name imhd \
        --method imuhoi4h_frozen --vc_variant full --phase ot \
        --save_dir "${CAMP}/runs/imuhoi4h_frozen_imhd/ot" \
        --train_path "${IMHD_TRAIN}" --test_path "${IMHD_TEST}" --eval_path "${IMHD_EVAL}" \
        --hp_ckpt "${HP_IMHD}" --vc_ckpt "${VC_IMHD}"

run_step "imuhoi4h_frozen_imhd__eval_best" \
    "${PY}" scripts/tpami_20261214/run_colab_job.py \
        --job_type eval_online --exp_name imuhoi4h_frozen_imhd_best --dataset_key imhd --ds_name imhd \
        --method imuhoi4h_frozen --vc_variant full \
        --save_dir "${CAMP}/runs/imuhoi4h_frozen_imhd/eval_best" \
        --train_path "${IMHD_TRAIN}" --test_path "${IMHD_EVAL}" --eval_path "${IMHD_EVAL}" \
        --hp_ckpt "${HP_IMHD}" --vc_ckpt "${VC_IMHD}" --ot_ckpt "${CAMP}/runs/imuhoi4h_frozen_imhd/ot/best.pt"

run_step "imuhoi4h_frozen_imhd__eval_final" \
    "${PY}" scripts/tpami_20261214/run_colab_job.py \
        --job_type eval_online --exp_name imuhoi4h_frozen_imhd_final --dataset_key imhd --ds_name imhd \
        --method imuhoi4h_frozen --vc_variant full \
        --save_dir "${CAMP}/runs/imuhoi4h_frozen_imhd/eval_final" \
        --train_path "${IMHD_TRAIN}" --test_path "${IMHD_EVAL}" --eval_path "${IMHD_EVAL}" \
        --hp_ckpt "${HP_IMHD}" --vc_ckpt "${VC_IMHD}" --ot_ckpt "${CAMP}/runs/imuhoi4h_frozen_imhd/ot/final.pt"

# 2. PAHOI 4-branch frozen HP (Stage-III OT + eval_best + eval_final)
run_step "imuhoi4h_frozen_pahoi__ot" \
    "${PY}" scripts/tpami_20261214/run_colab_job.py \
        --job_type train_stage --exp_name imuhoi4h_frozen_pahoi --dataset_key pahoi --ds_name pahoi \
        --method imuhoi4h_frozen --vc_variant full --phase ot \
        --save_dir "${CAMP}/runs/imuhoi4h_frozen_pahoi/ot" \
        --train_path "${PAHOI_TRAIN}" --test_path "${PAHOI_TEST}" --eval_path "${PAHOI_TEST}" \
        --hp_ckpt "${HP_PAHOI}" --vc_ckpt "${VC_PAHOI}"

run_step "imuhoi4h_frozen_pahoi__eval_best" \
    "${PY}" scripts/tpami_20261214/run_colab_job.py \
        --job_type eval_online --exp_name imuhoi4h_frozen_pahoi_best --dataset_key pahoi --ds_name pahoi \
        --method imuhoi4h_frozen --vc_variant full \
        --save_dir "${CAMP}/runs/imuhoi4h_frozen_pahoi/eval_best" \
        --train_path "${PAHOI_TRAIN}" --test_path "${PAHOI_TEST}" --eval_path "${PAHOI_TEST}" \
        --hp_ckpt "${HP_PAHOI}" --vc_ckpt "${VC_PAHOI}" --ot_ckpt "${CAMP}/runs/imuhoi4h_frozen_pahoi/ot/best.pt"

run_step "imuhoi4h_frozen_pahoi__eval_final" \
    "${PY}" scripts/tpami_20261214/run_colab_job.py \
        --job_type eval_online --exp_name imuhoi4h_frozen_pahoi_final --dataset_key pahoi --ds_name pahoi \
        --method imuhoi4h_frozen --vc_variant full \
        --save_dir "${CAMP}/runs/imuhoi4h_frozen_pahoi/eval_final" \
        --train_path "${PAHOI_TRAIN}" --test_path "${PAHOI_TEST}" --eval_path "${PAHOI_TEST}" \
        --hp_ckpt "${HP_PAHOI}" --vc_ckpt "${VC_PAHOI}" --ot_ckpt "${CAMP}/runs/imuhoi4h_frozen_pahoi/ot/final.pt"

echo "[$(date +%T)] Refreshing colab_summary.md ..." | tee -a "${LOG}"
"${PY}" scripts/tpami_20261214/analyze_colab_results.py | tee -a "${LOG}"
echo "[$(date +%T)] ALL LOCAL IMUHOI 4-BRANCH JOBS COMPLETE!" | tee -a "${LOG}"
