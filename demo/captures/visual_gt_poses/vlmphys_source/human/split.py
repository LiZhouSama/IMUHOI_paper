"""Split the body error of IMU-HOI++ on the captures into the three refinement terms.   split.py  ->  human/split.json"""
import sys, json, glob, os, torch, numpy as np
S='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human/'; C='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures_corrected/'; TAG=json.load(open(S+'../heading/gt_tags.json'))
J22=['pelvis','l_hip','r_hip','spine1','l_knee','r_knee','spine2','l_ankle','r_ankle','spine3','l_foot','r_foot','neck','l_collar','r_collar','head','l_shoulder','r_shoulder','l_elbow','r_elbow','l_wrist','r_wrist']
def load(n):
    d=torch.load(S+f'pp/{n}.pt'); f=[x for x in glob.glob(C+f'*/exports/{n}*.pt') if not x.endswith('_infer.pt') and not x.endswith('_handle.pt') and (not n.startswith('badmin') or x.endswith('_center.pt'))][0]; return d,torch.load(f,map_location='cpu'),f
def split(n):
    d,g,f=load(n); T=len(d['root_trans_pred']); gt=g['trans'][:T].double(); jg=g['position_global_full_gt_world'][:T,:22].double(); b=d['stage1_root_trans_pred'].double(); r=d['root_trans_pred'].double(); dl=r-b
    L=lambda x:float(x.norm(dim=-1).mean()*100); rel=lambda j:j[:,:22].double()-j[:,:1].double(); e1=(rel(d['stage1_pred_joints_global'])-rel(jg)).norm(dim=-1); e2=(rel(d['pred_joints_global'])-rel(jg)).norm(dim=-1)
    y=dl*torch.tensor([0,1,0.]); xz=dl*torch.tensor([1,0,1.]); h=[0,2]
    return dict(T=T,mpjpe1=float(e1.mean()*100),mpjpe2=float(e2.mean()*100),joint1=(e1.mean(0)*100).tolist(),joint2=(e2.mean(0)*100).tolist(),
        root1=L(b-gt),root2=L(r-gt),root_y=L(b+y-gt),root_xz=L(b+xz-gt),xz1=L((b-gt)[:,h]),xz2=L((r-gt)[:,h]),y1=float((b-gt)[:,1].abs().mean()*100),y2=float((r-gt)[:,1].abs().mean()*100),
        ybias1=float((b-gt)[:,1].mean()*100),ybias2=float((r-gt)[:,1].mean()*100),dy_mean=float(dl[:,1].mean()*100),dy_std=float(dl[:,1].std()*100),dxz=L(dl[:,h]),dpose=float(d['pose_delta'].abs().mean()))
if __name__=='__main__':
    R={os.path.basename(f)[:-3]:None for f in sorted(glob.glob(S+'pp/*.pt'))}; R={q:split(q) for q in TAG if q in R}; json.dump(R,open(S+'split.json','w'),indent=1); m=lambda k:np.mean([r[k] for r in R.values()])
    print('%-12s %-15s %-29s %-15s %-15s %-15s %s'%('take','MPJPE 1 -> 2','root 1 -> 2 (y only, xz only)','xz 1 -> 2','|y| 1 -> 2','y bias 1 -> 2','dy mean +- std, |dxz|'))
    for q,r in list(R.items())+[('MEAN',{k:m(k) for k in next(iter(R.values())) if k not in ('joint1','joint2')})]: print('%-12s %5.2f -> %5.2f  %6.2f -> %6.2f (%6.2f, %6.2f)  %6.2f -> %6.2f  %5.2f -> %5.2f  %+5.2f -> %+5.2f  %+5.2f +- %4.2f  %5.2f'%(q,r['mpjpe1'],r['mpjpe2'],r['root1'],r['root2'],r['root_y'],r['root_xz'],r['xz1'],r['xz2'],r['y1'],r['y2'],r['ybias1'],r['ybias2'],r['dy_mean'],r['dy_std'],r['dxz']))
    a,b=np.array([r['joint1'] for r in R.values()]).mean(0),np.array([r['joint2'] for r in R.values()]).mean(0); print('joint change (cm):',' '.join(f'{n} {y-x:+.2f}' for n,x,y in sorted(zip(J22,a,b),key=lambda t:t[1]-t[2]) if abs(y-x)>0.005))
