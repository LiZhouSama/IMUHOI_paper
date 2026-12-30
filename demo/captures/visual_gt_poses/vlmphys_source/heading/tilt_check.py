"""Tilt of the exported object rotation at rest: the world up axis in the object frame during still runs (>= 1 s, < 2 deg/s).
A chair or a monitor that stands, and a box that lies on a face, must have one mesh axis vertical; the remaining angle is a tilt error
of the export (sensor mount or gravity alignment). Heading does not enter."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from visual_gt.inputs import resolve_take
from visual_gt.pose_optimizer import still_runs, PoseOptConfig
TAG=json.load(open(W/'gt_tags.json')); cfg=PoseOptConfig(); out={}
for q in TAG:
    t=resolve_take(q); R=torch.load(str(t.pt_path),map_location='cpu')['obj_rot'].numpy().astype(float); U=R[:,1,:]; rows=[]          # R^T e_y = second row of R
    for a,b in still_runs(R,cfg):
        u=U[a:b].mean(0); u/=np.linalg.norm(u); k=int(np.argmax(np.abs(u))); e=np.zeros(3); e[k]=np.sign(u[k]); w=np.degrees(np.cross(u,e)); rows.append((a,b,'+-'[int(e[k]<0)]+'xyz'[k],float(np.degrees(np.arccos(np.clip(u@e,-1,1)))),u.round(3).tolist()))
    out[q]=rows; print(f'{q:11s}',' '.join(f'[{a}-{b} {ax} {d:.1f}]' for a,b,ax,d,_ in rows))
json.dump(out,open(W/'tilt.json','w'),indent=1)
