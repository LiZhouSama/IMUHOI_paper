"""Which palm (if any) was at the initial object position, when the object starts to move, and how far the palm is from the object in the recovered GT at t = 0."""
import sys, json, glob, torch, numpy as np; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from pathlib import Path
R=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI'); C=R/'demo/captures'; S=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source'); TAG=json.load(open(S/'heading/gt_tags.json')); GT=json.load(open(S/'quality/gt.json')); out={}
sys.path.insert(0,str(S/'human')); from split import load
for q in TAG:
    d,g,f=load(q); o=g['obj_trans_init'].double().numpy(); J=g['position_global_full_gt_world'].double().numpy(); a=np.linalg.norm(g['obj_imu'][:,:3].numpy(),axis=1); P=J[:,22:24]; D=np.linalg.norm(P-o,axis=2)*100; mv=np.flatnonzero(np.convolve(a>0.8,np.ones(5),'same')>=4); t0=int(mv[0]) if len(mv) else -1; h=int(D[0].argmin()); vh=np.linalg.norm(np.gradient(P[:,h],axis=0),axis=1)*30
    v=torch.load(glob.glob(str(C/f'visual_gt_poses/*/{q}__*_{TAG[q]}_visual_gt.pt'))[0],map_location='cpu'); 
    out[q]=dict(palm=float(D[0].min()),hand='LR'[h],contact=[float(x) for x in g['contact_init']],still=t0/30,speed0=float(vh[:15].mean()*100),t0err=GT[q]['anchor'],o=o.round(2).tolist(),gt0=v['obj_trans'][0].numpy().round(2).tolist())
json.dump(out,open(S/'quality/anchor.json','w'),indent=1)
for q,r in sorted(out.items(),key=lambda t:-t[1]['t0err']): print('%-12s GT offset %4.0f cm | nearest palm %s %5.1f cm from the anchor, palm speed %4.0f cm/s | object still for %5.1f s | contact_init %s | anchor %s GT %s'%(q,r['t0err'],r['hand'],r['palm'],r['speed0'],r['still'],r['contact'],r['o'],r['gt0']))
