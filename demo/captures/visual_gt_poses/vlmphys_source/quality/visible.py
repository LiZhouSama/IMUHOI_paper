"""Share of frames with joints outside the image, back views, and stretches without any object observation.  ->  quality/visible.json"""
import json, glob, torch, numpy as np
from pathlib import Path
S=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source'); R=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI'); C=R/'demo/captures'; TAG=json.load(open(S/'heading/gt_tags.json')); M={t['seq_name']:t for t in json.load(open(C/'videos/capture_trimmed/alignment_manifest.json'))['takes']}; out={}
def runs(m): d=np.diff(np.r_[0,m.astype(int),0]); return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))
for q in TAG:
    c=json.load(open(glob.glob(str(C/f'visual_gt_poses/.cache/{q}__*/camera_calib.json'))[0])); g=torch.load(str(R/M[q]['pt_path']),map_location='cpu'); J=g['position_global_full_gt_world'].double().numpy(); T=min(len(J),len(c['world_offset'])); w=np.array(c['world_offset'])[:T]; X=(J[:T]+w[:,None])@np.array(c['R_cw']).T+np.array(c['t_cw']); K=np.array(c['K']); u=X[...,0]/X[...,2]*K[0,0]+K[0,2]; v=X[...,1]/X[...,2]*K[1,1]+K[1,2]; o=(u<0)|(u>1919)|(v<0)|(v>1079)
    f=g['rotation_global'].double().numpy()[:T,0,:,2]@np.array(c['R_cw']).T; back=f[:,2]>0.7                                              # pelvis forward axis points away from the camera
    vg=torch.load(glob.glob(str(C/f'visual_gt_poses/*/{q}__*_tb100rot_visual_gt.pt'))[0],map_location='cpu'); k=vg['keyframe_indices'].numpy(); m=vg['mask_conf'].numpy()<=0; r=runs(m); lg=max([(b-a)*3/30 for a,b in r],default=0)
    out[q]=dict(feet_out=float(o[:,[7,8]].any(1).mean()),hands_out=float(o[:,[20,21]].any(1).mean()),depth=float(np.median(X[:,0,2])),depth_max=float(np.percentile(X[:,0,2],95)),back=float(back.mean()),unseen=float(m.mean()),longest=lg,sync=M[q].get('r_comb',M[q].get('sync_r')))
json.dump(out,open(S/'quality/visible.json','w'),indent=1); print('%-12s feet_out hands_out | depth med p95 | back view | object unseen, longest gap s'%'take')
for q,r in out.items(): print('%-12s %5.0f%% %7.0f%%  | %.1f %.1f m  | %4.0f%% | %4.0f%% %5.1f'%(q,100*r['feet_out'],100*r['hands_out'],r['depth'],r['depth_max'],100*r['back'],100*r['unseen'],r['longest']))
print({k:M['box_002'][k] for k in M['box_002'] if not isinstance(M['box_002'][k],(list,dict))})
