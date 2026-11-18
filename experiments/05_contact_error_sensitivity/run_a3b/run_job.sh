#!/bin/bash
# A3b (2026-11-05): one corrupted-contact online eval = (dataset, pipeline, condition); see worker.sh for the queue.
#   pipelines: ours     = IMUHOI++ (VC-v5ar + OT-v2_armrot_biclose), the published pipeline (as ../vc_contact_oracle_20261028/run_a3.sh)
#              imuhoivc = IMU-HOI's VC + our OT and joint stage (row imuhoivc of the VC ablation, experiments/06)
#   conditions: s0 exact GT contact; s<K> uniform shift (+ = late); f<NN> NN % flicker; on<K> / rel<K> onset / release
#               only; shrink<K> onset +K and release -K; extend<K> onset -K and release +K; s0repro = s0 again
#               (reproduction check of the 10-28 runs of `ours`);
#               p<NN> (2026-11-06): no GT, the VC's own prediction inverted on NN % of the frames (the f<NN> mask);
#               p00 = plain evaluation through the same hooks (must reproduce the real-VC eval).
# The VC contact (both hands + object motion) is replaced by the corrupted GT contact inside the online loop
# (scripts/vc_probe/dump_contact_oracle.py); protocol 7/3, test split, IMU noise seed 42, as in run_a3.sh.
#   bash run_job.sh <omomo|behave|imhd|pahoi|hodome> <ours|imuhoivc> <condition>
cd /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI || exit 1
PY=/home/l/anaconda3/envs/SAGE/bin/python
RC=outputs/IMUHOI++/RNN_cano
OUT=$RC/vc_contact_oracle_20261105
ds=$1; pipe=$2; cond=$3; tag=${ds}_${pipe}_${cond}
[ -s $OUT/$tag.json ] && { echo "skip $tag (done)"; exit 0; }
case "$ds" in
  omomo)
    HP=$RC/omomo_cano_20260907/hp/human_pose_09072119_omomo_cano/best.pt
    OURS=$RC/vc_v5_20260930_ot_omomo_v5ar_unified/v2_armrot_biclose
    OURS_STAGE=$OURS/object_trans_v2_10020305_omomo_ot_v2_armrot_biclose_20261002u
    IVC=$RC/vc_ablation_omomo_20261030/imuhoivc/pipeline/v2_armrot_biclose ;;
  behave)
    HP=$RC/behave_full_trust_20260911/hp/human_pose_09111505_behave_hp_20260911/best.pt
    OURS=$RC/vc_v5_20260930_ot_behave_v5ar/v2_armrot_biclose
    OURS_STAGE=$OURS/object_trans_v2_09301506_behave_ot_v2_armrot_biclose_20260930
    IVC=$RC/vc_ablation_behave_20261031/imuhoivc/pipeline/v2_armrot_biclose ;;
  imhd|pahoi|hodome)  # 2026-11-06: published pipelines of the remaining three datasets (orchestrator runs of 10-10)
    R3=$RC/remaining3_v5ar_vs_imuhoi3b_20261010/$ds/proposed
    HP=$(ls $R3/hp/human_pose_*_${ds}_hp_remaining3_20261010/best.pt | tail -1)
    OURS=$R3/v2_armrot_biclose
    OURS_STAGE=$(find $OURS -maxdepth 1 -type d -name 'object_trans_v2_*' | sort | tail -1)
    IVC=$RC/vc_ablation_${ds}_20261101/imuhoivc/pipeline/v2_armrot_biclose ;;
  *) echo "unknown dataset $ds"; exit 2 ;;
esac
case "$pipe" in
  ours)     CFG=$OURS/config.yaml; STAGE=$OURS_STAGE; VCARCH=v5 ;;
  imuhoivc) CFG=$IVC/config.yaml; STAGE=$(ls -d $IVC/object_trans_v2_* | tail -1); VCARCH=imuhoi ;;
  *) echo "unknown pipeline $pipe"; exit 2 ;;
esac
OWN=(); EVAL=(); ORACLE=(--oracle_vc_contact all)
case "$cond" in  # order matters: shrink* before s*
  s0|s0repro) ;;
  p*)      OWN=(--flip_pred_frac 0.${cond#p}); ORACLE=() ;;
  shrink*) k=${cond#shrink}; OWN=(--onset_shift $k --release_shift -$k) ;;
  extend*) k=${cond#extend}; OWN=(--onset_shift -$k --release_shift $k) ;;
  s*)      EVAL=(--oracle_vc_shift ${cond#s}) ;;
  f*)      OWN=(--flip_frac 0.${cond#f}) ;;
  on*)     OWN=(--onset_shift ${cond#on}) ;;
  rel*)    OWN=(--release_shift ${cond#rel}) ;;
  *) echo "unknown condition $cond"; exit 2 ;;
esac
echo "$tag: cfg=$CFG stage=$STAGE vc_arch=$VCARCH own=[${OWN[*]}] eval=[${ORACLE[*]} ${EVAL[*]}]"
[ -n "$DRY_RUN" ] && exit 0
exec $PY scripts/vc_probe/dump_contact_oracle.py "${OWN[@]}" -- --config $CFG --dataset $ds --hp_ckpt $HP \
  --vc_ckpt $STAGE/best_velocity_contact.pt --ot_ckpt $STAGE/best_object_trans.pt \
  --velocity_contact_arch $VCARCH --object_trans_arch v2 \
  --simulate_imu_noise --simulate_imu_noise_seed 42 --seed 42 --num_workers 2 --online_batch_size 48 \
  --human_pose_smoothing_half_width 7 --online_obj_vel_init_diff_frames 3 \
  "${ORACLE[@]}" "${EVAL[@]}" \
  --output_json $OUT/$tag.json --sequence_records_json $OUT/${tag}_records.json > $OUT/$tag.log 2>&1
