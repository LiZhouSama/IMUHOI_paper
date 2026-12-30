"""Online IMU-HOI (unified five-dataset baseline, frozen human-pose module) on capture exports; results in the schema of the IMU-HOI++ *_infer.pt files.
infer_imuhoi.py <input root> <output root> [takes ...]     input: <root>/<take_id>/[exports/]<name>.pt     output: <out>/<take_id>/<name>_infer.pt"""
import sys, time; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
sys.path.insert(0,str(REPO/'scripts/badminton_eval_20261217'))
from run_compare_imuhoi_and_render import load_unified_imuhoi_frozen_hp_model, run_imuhoi_inference
from backend.inference.imuhoi_runner import build_inference_data_dict, _pad_tail_for_lookahead, _torch_load_compat
A,O,names=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:]; dev=torch.device('cuda:0'); model,_=load_unified_imuhoi_frozen_hp_model(dev)
def schema(r,seq,name):
    """IMU-HOI has no output refinement, so the raw and the published object paths are the same."""
    return dict(source_pt=f'{name}.pt',model_name='IMU-HOI Unified 5-DS (frozen HP)',inference_mode='online',online_window=60,online_lookahead=10,num_frames=len(r['obj_trans_pub']),fps=30.0,elapsed_s=r['elapsed_s'],has_object=True,
        pred_obj_trans=r['obj_trans_pub'],pred_obj_trans_raw=r['obj_trans_raw'],pred_obj_rot=r['obj_rot'],pred_contact=r['contact_prob'],pred_joints_24=r['joints24'],pred_palms=r['palms'],pred_trans=r['root_trans'],pred_root_orient=r['root_orient'],pred_pose_body=r['pose_body'],pred_obj_vel=r['obj_vel'],pred_gating_weights=r['gating_weights'])
if __name__=='__main__':
    for f in sorted(p for p in list(A.glob('2026122*/*.pt'))+list(A.glob('2026122*/exports/*.pt')) if not p.stem.endswith('_infer')):
        base=f.stem.split('_center')[0].split('_handle')[0]
        if (base.startswith('badmin') and not f.stem.endswith('_center')) or f.stem.endswith('_handle') or (names and base not in names): continue
        take=f.parent.parent.name if f.parent.name=='exports' else f.parent.name; o=O/take/f'{f.stem}_infer.pt'; o.parent.mkdir(parents=True,exist_ok=True); link=o.with_name(f.name)
        if not link.exists(): link.symlink_to(f.resolve())
        if o.is_file(): continue
        seq=_torch_load_compat(f,'cpu'); dd,_=build_inference_data_dict(seq,device=dev); T=dd['human_imu'].shape[1]; t=time.time(); r=run_imuhoi_inference(model,_pad_tail_for_lookahead(dd,10)); r={k:(v[:T] if isinstance(v,torch.Tensor) else v) for k,v in r.items()}
        torch.save(schema(r,seq,f.stem),str(o)); print(f.stem,T,'%.1f s'%(time.time()-t),flush=True)
