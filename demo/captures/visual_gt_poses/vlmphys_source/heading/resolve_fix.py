"""Translation-only visual solve with a corrected TB100 rotation. Stages 1 and 2 come from the existing caches.
Writes <stem><tag>_visual_gt.pt next to the old results; nothing existing is replaced."""
import sys, json, time, argparse, dataclasses
sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import build_human_motion, load_strict_visual_inputs_with_audit, resolve_mesh_path, resolve_take
from visual_gt.object_masks_depth import load_observations
from visual_gt.pose_optimizer import PoseOptConfig, recover_object_pose, rest_phases_from_rotation
from visual_gt.visualize import artifact_paths, keyframe_quality, render_visual_audit_sheet, save_visual_gt_outputs
import logging; logging.basicConfig(level=logging.WARNING)
OUT=REPO/'demo/captures/visual_gt_poses'
def rotation(R,p):
    return np.einsum('ij,tjk,kl->til',Ry(np.radians(p['psi_deg'])),retime(R,p['a0'],p['rel']),Rn.from_rotvec(np.radians(p['mount_rotvec_deg'])).as_matrix())
def solve(q,p,out,tag,audit_sheet=True):
    dev=torch.device('cuda:0'); t0=time.time(); take=resolve_take(q)
    inp,aud=load_strict_visual_inputs_with_audit(take.pt_path,allow_tb100_rot=True); motion=build_human_motion(inp,dev)
    c=OUT/'.cache'/take.stem; cal=CameraCalibration.from_json(c/'camera_calib.json'); obs=load_observations(c/'obs_stride3.npz',motion,cal,np.arange(0,motion.num_frames,3),dev)
    mesh=resolve_mesh_path(inp['obj_mesh_path']); R=inp['obj_rot'].numpy().astype(float)
    if p is not None: R=rotation(R,p)
    obs,_=rest_phases_from_rotation(obs,R,PoseOptConfig())      # the saved file then states the phases that the solver used
    traj=recover_object_pose(mesh,inp['obj_mesh_scale'],obs,cal,motion,dev,fixed_rot=R); iou,_=keyframe_quality(traj)
    held=np.asarray(obs.kind)==1; src=torch.load(str(take.pt_path),map_location='cpu'); off=100*np.linalg.norm(traj.obj_trans[0]-src['obj_trans_init'].numpy())
    if out is not None:
        w=save_visual_gt_outputs(out,take,inp,aud,cal,obs,traj,dict(stage3=round(time.time()-t0,1)),tag); g=torch.load(str(w['pt']),map_location='cpu')
        g['pose_mode']='fixed_tb100_rot_clock_heading_corrected'; g['rotation_source']='Ry(psi) R_tb100(t + a0 + rel t) Exp(m)'; g['pipeline_version']+='+rotfix-1'; g['diagnostics']['rotation_correction']=p; torch.save(g,str(w['pt']))
        if audit_sheet: render_visual_audit_sheet(artifact_paths(out,take,tag)['visual_audit'],take,mesh,inp['obj_mesh_scale'],motion,cal,obs,traj,dev)
    r=dict(iou=float(np.nanmean(iou)),iou_med=float(np.nanmedian(iou)),iou_held=float(np.nanmean(iou[held])) if np.isfinite(iou[held]).any() else None,t0=float(off),sec=round(time.time()-t0,1)); torch.cuda.empty_cache(); return r
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--params',required=True); ap.add_argument('--takes',nargs='+',required=True); ap.add_argument('--tag',default='_tb100rotfix'); ap.add_argument('--log',required=True); ap.add_argument('--dry',action='store_true'); a=ap.parse_args()
    P=json.load(open(a.params)); log={}
    for q in a.takes:
        r=solve(q,P[q],None if a.dry else OUT,a.tag); take=resolve_take(q)
        old=torch.load(str(OUT/take.obj_cls/f'{take.stem}_tb100rot_visual_gt.pt'),map_location='cpu'); k=old['keyframe_indices'].numpy(); o=old['per_frame_iou'].numpy()[k]; seen=old['mask_conf'].numpy()>0
        s=torch.load(str(take.pt_path),map_location='cpu'); ot0=100*float((old['obj_trans'][0]-s['obj_trans_init']).norm())
        r.update(old_iou=float(np.nanmean(o[seen])),old_iou_med=float(np.nanmedian(o[seen])),old_t0=ot0); log[q]=r; json.dump(log,open(a.log,'w'),indent=1)
        print(f"{q:12s} IoU {r['old_iou']:.3f} -> {r['iou']:.3f}  median {r['old_iou_med']:.3f} -> {r['iou_med']:.3f}   t0 {ot0:5.1f} -> {r['t0']:5.1f} cm   psi {P[q]['psi_deg']:+.1f}  [{r['sec']:.0f} s]",flush=True)
