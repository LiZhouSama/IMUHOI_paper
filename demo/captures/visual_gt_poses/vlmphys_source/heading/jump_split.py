"""Split every detected jump of the 23 silhouette takes into the viewing direction and the image plane."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take
G=REPO/'demo/captures/visual_gt_poses'; TAG=json.load(open(W/'gt_tags.json')); R=json.load(open(W/'jumps.json')); a=[]
for q,runs in R.items():
    if TAG[q]=='vlmphys': continue
    t=resolve_take(q); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{TAG[q]}_visual_gt.pt'),map_location='cpu'); X=g['obj_trans'].numpy().astype(float); cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json'); C=-cal.R_cw.T@cal.t_cw; w=np.asarray(cal.world_offset)
    for f0,f1,v,i in runs:
        p0,p1=X[max(f0-4,0)]+w[max(f0-4,0)],X[min(f1+4,len(X)-1)]+w[min(f1+4,len(X)-1)]; d=(p0+p1)/2-C; d/=np.linalg.norm(d); D=p1-p0; r=D@d; l=np.linalg.norm(D-r*d); a.append((q,f0,f1,100*r,100*l,i)); print(f'{q:12s} {f0}-{f1}: along the ray {100*r:+5.0f} cm, image plane {100*l:4.0f} cm, min IoU {i}')
x=np.array([[abs(k[3]),k[4]] for k in a]); print(len(a),'jumps in',len(set(k[0] for k in a)),'takes; median ray %.0f, image plane %.0f cm; ray > image plane in %d'%(*np.median(x,0),(x[:,0]>x[:,1]).sum()))
