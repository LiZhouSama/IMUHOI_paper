"""Stage-1 root path before and after the body conversion: speed ratio, error, error after the best planar rotation + shift (yaw), end-point error."""
import sys, json, glob, os, torch, numpy as np
from scipy.ndimage import uniform_filter1d as sm
S='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/'; C='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/'; TAG=json.load(open(S+'heading/gt_tags.json')); h=[0,2]
def al(a,b):
    A,B=a-a.mean(0),b-b.mean(0); th=np.arctan2((A[:,0]*B[:,1]-A[:,1]*B[:,0]).sum(),(A*B).sum()); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); return np.linalg.norm(A@R.T-B,axis=1).mean()*100,np.degrees(th)
OLD=S+'human/pp_tb100only/'; R={}
print('take          speed ratio      root horizontal err   after rotation+shift    yaw')
for q in TAG:
    f=S+f'human/pp/{q}.pt'
    if not os.path.isfile(f): continue
    g=torch.load([x for x in glob.glob(C+f'*/exports/{q}*.pt') if not x.endswith('_infer.pt') and not x.endswith('_handle.pt') and (not q.startswith('badmin') or x.endswith('_center.pt'))][0],map_location='cpu')['trans'].double().numpy(); r=[]
    for d in (OLD+f'{q}.pt',f):
        b=torch.load(d)['stage1_root_trans_pred'].double().numpy(); T=min(len(b),len(g)); x,y=b[:T][:,h],g[:T][:,h]; vx,vy=[np.gradient(sm(z,15,axis=0),axis=0)*30 for z in (x,y)]; a,th=al(x,y); r+=[(float((vx*vy).sum()/(vy*vy).sum()),float(np.linalg.norm(x-y,axis=1).mean()*100),a,th)]
    R[q]=r; print('%-12s %.3f -> %.3f   %6.1f -> %6.1f   %6.1f -> %6.1f   %+5.1f -> %+5.1f'%(q,*[v for i in range(4) for v in (r[0][i],r[1][i])]))
A=np.array(list(R.values())); print('%-12s %.3f -> %.3f   %6.1f -> %6.1f   %6.1f -> %6.1f   |yaw| %4.1f -> %4.1f'%('MEAN',*[v for i in range(3) for v in A[:,:,i].mean(0)],*np.abs(A[:,:,3]).mean(0)))
