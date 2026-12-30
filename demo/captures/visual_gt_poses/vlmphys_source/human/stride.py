"""Where does the 15% shorter stride of stage 1 on the captures come from?
fk = root displacement that the mean-shape skeleton produces when the Xsens joint rotations are played with the stance foot fixed."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human')
from split import *
from pathlib import Path
from scipy.ndimage import uniform_filter1d as sm
C0=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures'); h=[0,2]; rows={}; MVN={7:22,8:18,10:23,11:19}; OFF=dict(bag_002=1,bag_003=2,bag_006=4,monitor_006=9)   # raw frames that the export cuts at the start
for q in TAG:
    d,g,f=load(q); T=len(d['root_trans_pred']); J=g['position_global_full_gt_world'][:T].double().numpy(); gt=g['trans'][:T].double().numpy(); b=d['stage1_root_trans_pred'].double().numpy(); Z=np.load(C0/Path(f).parent.parent.name/'raw/mxtp02_pose.npz'); P=Z['segment_positions'].astype(float)[OFF.get(q,0)::2][:T]; T=min(T,len(P)); P=P[:T]; J,gt,b=J[:T],gt[:T],b[:T]
    vr=np.gradient(gt,axis=0)[:,h]*30; vb=np.gradient(b,axis=0)[:,h]*30; pel=np.linalg.norm(np.gradient(P[:,0],axis=0)[:,:2],axis=1).sum()/30*30; path=np.linalg.norm(vr,axis=1).sum()
    num=den=0.; sl=[]; use=np.zeros(T,bool)
    sp={j:np.linalg.norm(np.gradient(P[:,MVN[j]-1],axis=0)*30,axis=1) for j in MVN}; best=np.stack([sp[j] for j in MVN],1); k=best.argmin(1); stance=best.min(1)<0.08                      # the foot point that stands still in the raw Xsens skeleton
    foot=np.stack([J[:,j] for j in MVN],1); vf=np.gradient(foot,axis=0)[np.arange(T),k][:,h]*30; vfk=vr-vf                                                                                      # root velocity if that point did not slide
    m=stance; s=lambda a,c,w=slice(None):float((a[w]*c[w]).sum()/(c[w]*c[w]).sum()); W=15; a=lambda x:sm(x,W,axis=0)
    rows[q]=(s(a(vfk),a(vr),m),s(a(vb),a(vr)),s(a(vb),a(vfk),m),float(m.mean()),float(np.linalg.norm(vf[m],axis=1).mean()*100))
R=np.array(list(rows.values())); print('take          skeleton-only  stage1/Xsens  stage1/skeleton  stance share  foot slide in the GT cm/s')
for q,r in rows.items(): print('%-12s %8.3f %13.3f %13.3f %14.2f %14.1f'%(q,*r))
print('MEAN %15.3f %13.3f %13.3f %14.2f %14.1f'%tuple(R.mean(0))); print('MEDIAN %13.3f %13.3f %13.3f'%tuple(np.median(R,0)[:3])); print('SD   %15.3f %13.3f %13.3f'%tuple(R.std(0)[:3]))
