"""Runs of frames whose silhouette IoU stays below 0.3 (gaps up to 9 frames bridged, runs of at least 15 frames) -> low_iou.json"""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from visual_gt.inputs import resolve_take
G=REPO/'demo/captures/visual_gt_poses'; TAG=json.load(open(W/'gt_tags.json')); out={}; bad=tot=0
for q,tag in TAG.items():
    if tag=='vlmphys': continue
    t=resolve_take(q); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{tag}_visual_gt.pt'),map_location='cpu'); v=np.asarray(g['per_frame_iou'],dtype=float); k=np.where(np.isfinite(v))[0]; lo=k[v[k]<.3]; bad+=len(lo); tot+=len(k); runs=[]
    for f in lo:
        if runs and f-runs[-1][1]<=9: runs[-1][1]=int(f)
        else: runs.append([int(f),int(f)])
    runs=[r for r in runs if r[1]-r[0]+1>=15]
    if runs: out[q]=runs
json.dump(out,open(W/'low_iou.json','w')); print(out); print(f'{bad} of {tot} frames below 0.3 ({100*bad/tot:.1f} %)')
