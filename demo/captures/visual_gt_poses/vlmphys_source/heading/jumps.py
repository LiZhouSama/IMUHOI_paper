"""Short jumps of the GT position: object speed above 3 m/s (0.1 s steps) while neither palm moves faster than 1.5 m/s. All takes."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from visual_gt.inputs import resolve_take
G=REPO/'demo/captures/visual_gt_poses'; TAG=json.load(open(W/'gt_tags.json')); out={}
for q,tag in TAG.items():
    t=resolve_take(q); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{tag}_visual_gt.pt'),map_location='cpu'); s=torch.load(str(t.pt_path),map_location='cpu'); X=g['obj_trans'].numpy().astype(float); J=s['position_global_full_gt_world'].numpy().astype(float)[:len(X),[22,23]]; iou=np.asarray(g['per_frame_iou'],dtype=float) if 'per_frame_iou' in g else np.full(len(X),np.nan)
    v=np.linalg.norm(X[3:]-X[:-3],axis=1)*10; h=(np.linalg.norm(J[3:]-J[:-3],axis=2)*10).max(1); k=np.where((v>3)&(h<1.5)&(v>2.5*h))[0]+1; runs=[]
    for f in k:
        if runs and f-runs[-1][1]<=20: runs[-1][1]=int(f)
        else: runs.append([int(f),int(f)])
    if runs: out[q]=[[a,b,round(float(v[max(a-1,0):b].max()),1),round(float(np.nanmin(iou[a:b+1])),2) if np.isfinite(iou[a:b+1]).any() else None] for a,b in runs]
json.dump(out,open(W/'jumps.json','w'),indent=1)
for q,r in out.items(): print(q,TAG[q],'  '.join(f'{a}-{b} ({v} m/s, min IoU {i})' for a,b,v,i in r))
