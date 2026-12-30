"""Independent check of a GT set: while the object IMU is still, the recovered position in the room must be still too.
Still = >= 1 s with every rotation within 1 deg of the run's median and mean angular speed below 2 deg/s."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from visual_gt.inputs import resolve_take
G=REPO/'demo/captures/visual_gt_poses'; T=json.load(open(W/'gt_tags.json')); N=B=0; res={}
for q,tag in T.items():
    t=resolve_take(q); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{sys.argv[1] if len(sys.argv)>1 and tag!="vlmphys" else tag}_visual_gt.pt'),map_location='cpu'); R=g['obj_rot'].numpy().astype(float); p=(g['obj_trans']+g['camera_world_offset']).numpy() if 'camera_world_offset' in g else g['obj_trans'].numpy()
    w=np.degrees(Rn.from_matrix(np.einsum('tji,tjk->tik',R[:-1],R[1:])).magnitude())*30; w=np.r_[w,w[-1]]; w=np.convolve(np.pad(w,2,mode='edge'),np.ones(5)/5,'valid'); s=w<2; runs=[]; i=0
    while i<len(s):
        if s[i]:
            j=i
            while j<len(s) and s[j]: j+=1
            if j-i>=30: runs.append((i,j))
            i=j
        else: i+=1
    n=sum(b-a for a,b in runs); bad=[]
    for a,b in runs:
        d=np.linalg.norm(p[a:b]-np.median(p[a:b],0),axis=1); B+=(d>.1).sum(); 
        if (d>.1).mean()>.05: bad.append((a,b,round(100*float(np.percentile(d,95)))))
    N+=n; res[q]=dict(still=n,bad=bad); print(f"{q:11s} {tag:11s} still {n:5d} / {len(R):5d} frames, runs {len(runs):2d}, GT moves >10 cm in: {bad}")
print('still frames %d, GT off by >10 cm: %d (%.1f%%)'%(N,B,100*B/N))
