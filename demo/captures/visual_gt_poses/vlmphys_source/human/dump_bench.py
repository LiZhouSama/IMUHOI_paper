"""The demo model (IMU-HOI++ unified, same checkpoints and online settings) on a random subset of the five benchmark test sets.
dump_bench.py N   ->  human/bench/<dataset>_<k>.pt  (same keys as the capture dumps plus the ground truth)"""
import os; os.environ.pop('IMUHOI_NOISE_MODEL',None)
import sys, time; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from backend.inference import imuhoi_runner as IR
from dataset.dataset_IMUHOI import IMUDataset
from eval_batch_online import _batched_online_predict_dataset
N=int(sys.argv[1]); O=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human/bench'); O.mkdir(exist_ok=True); dev=torch.device('cuda:0'); model,cfg=IR.load_unified_b2_model(dev)
KEEP=['stage1_p_pred','stage1_root_trans_pred','stage1_pred_joints_global','stage1_pred_palm_glb_pos','p_pred','root_trans_pred','pred_joints_global','pred_palm_glb_pos','pred_obj_trans','obj_vel_input','gating_weights','pred_hand_contact_prob','ot_hand_positions','pose_delta','root_trans_delta','refine_vel_corr_local_xz','refine_step_corr_world_xz','refine_y_delta','pred_lhand_obj_trans','pred_rhand_obj_trans','pred_imu_obj_trans','pred_static_obj_trans','contact_pred']
for ds in ('omomo','behave','hodome','imhd','pahoi'):
    if (O/f'{ds}_done').exists(): continue
    c=cfg.datasets[ds]; te=REPO/'process/IMUHOI++cano/processed_split_data_IMHD/test' if ds=='imhd' else REPO/(c.get('full_sequence_test_path') or c['test_path'])
    D=IMUDataset(data_dir=str(te),window_size=60,debug=False,simulate_imu_noise=True,simulate_imu_noise_seed=42,min_obj_contact_frames=0,full_sequence=True,resolve_bimanual_contact_conflicts=False,require_canonical_skeleton=True)
    n=len(D.sequence_info); keep=sorted(np.random.default_rng(0).permutation(n)[:N]); D.sequence_info=[D.sequence_info[i] for i in keep]; t=time.time(); print(ds,te.name,te.parent.name,n,'sequences, using',len(keep),'median length',int(np.median([i['seq_len'] for i in D.sequence_info])),flush=True)
    with torch.inference_mode(): P,X=_batched_online_predict_dataset(model,D,cfg,dev,online_batch_size=16,online_window=60,online_lookahead=10,use_object_data=True,compute_fk=False,refine_human=True,sort_desc=True,eval_imu_noise=False,eval_imu_noise_seed=None,online_chunk=16)
    for k,s in enumerate(X):
        p=P[s['_cache_key']]; p={a:(v[0] if isinstance(v,torch.Tensor) and v.dim()>=2 and v.shape[0]==1 else v) for a,v in p.items()}; T=min(len(p['p_pred']),len(s['trans'])); o={a:p[a][:T].detach().cpu().float() for a in KEEP if isinstance(p.get(a),torch.Tensor)}
        o['gt']={a:s[a][:T].detach().cpu() for a in ('trans','position_global','pose','human_imu','obj_imu','obj_trans','lhand_contact','rhand_contact','obj_contact') if isinstance(s.get(a),torch.Tensor)}; o['file']=s['_cache_key']; torch.save(o,str(O/f'{ds}_{k:03d}.pt'))
    (O/f'{ds}_done').write_text(str(len(X))); print(ds,'done %.0f s'%(time.time()-t),flush=True)
