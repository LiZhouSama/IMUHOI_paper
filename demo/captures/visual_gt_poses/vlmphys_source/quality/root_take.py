"""Per take: root error of stage 1 against Xsens and against the video-corrected path; Xsens drift against the video without the stride gain; within-take heading of Xsens.  ->  quality/root.json"""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human')
from split import *
G='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/.cache/'; out={}
def align(a,b):   # best planar rotation + shift of a onto b, returns residual and angle
    A,B=a-a.mean(0),b-b.mean(0); th=np.arctan2((A[:,0]*B[:,1]-A[:,1]*B[:,0]).sum(),(A*B).sum()); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); return np.linalg.norm(A@R.T-B,axis=1).mean()*100,np.degrees(th)
for q in TAG:
    d,g,_=load(q); T=len(d['root_trans_pred']); h=[0,2]; gt=g['trans'][:T].double().numpy()[:,h]; c=json.load(open(glob.glob(G+q+'__*/camera_calib.json')[0])); w=np.array(c['world_offset'])[:T][:,h]; k=c['diagnostics']['stride_gain']-1; dr=w-k*(gt-gt.mean(0)); dr-=dr.mean(0); v=gt+w; b=d['stage1_root_trans_pred'].double().numpy()[:,h]; e=lambda a,c_:float(np.linalg.norm(a-c_,axis=1).mean()*100)
    a1,th1=align(b,gt); out[q]=dict(xs=e(b,gt),video=e(b-b[0],v-v[0]),drift=float(np.sqrt((dr**2).sum(1).mean())*100),drift_max=float(np.linalg.norm(dr-dr[0],axis=1).max()*100),aligned=float(a1),yaw=float(th1),path=float(np.linalg.norm(np.diff(gt[::3],axis=0),axis=1).sum()),speed=float(np.percentile(np.linalg.norm(gt[15:]-gt[:-15],axis=1)*2,95)))
json.dump(out,open('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/quality/root.json','w'),indent=1); print('%-12s stage-1 root err vs Xsens | vs video-corrected | after rotation+shift (yaw) | Xsens drift rms, max | path m, p95 speed m/s'%'take')
for q,r in sorted(out.items(),key=lambda t:-t[1]['xs']): print('%-12s %6.1f %6.1f | %5.1f (%+5.1f deg) | %5.1f %5.1f | %5.1f %.2f'%(q,r['xs'],r['video'],r['aligned'],r['yaw'],r['drift'],r['drift_max'],r['path'],r['speed']))
