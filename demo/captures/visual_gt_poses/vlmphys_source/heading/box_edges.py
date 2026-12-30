"""Hand-measured box heading: horizontal edges of the resting box, both ends projected onto the horizontal plane at the height of that edge.
Points (box_points.json) are undistorted full-image pixels. The answer is the yaw that the exported rotation needs (modulo 90 deg)."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
import trimesh
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take, resolve_mesh_path
G=REPO/'demo/captures/visual_gt_poses'; TAG=json.load(open(W/'gt_tags.json')); PI=json.load(open(W/'params_imu.json')); PG=json.load(open(W/'params_gt23.json'))
E=[(r['take'],r['frame'],r['edge'],r['p0'],r['p1']) for r in json.load(open(W/'box_points.json'))]
out={}; cache={}
for q,f,kind,p0,p1 in E:
    if (q,f) not in cache:
        t=resolve_take(q); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{TAG[q]}_visual_gt.pt'),map_location='cpu'); m=trimesh.load(str(resolve_mesh_path(g['obj_mesh_path'])),process=False,force='mesh'); V=np.asarray(m.vertices)*float(g['obj_mesh_scale']); cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json'); w=np.asarray(cal.world_offset)[f]; Rg,Tg=g['obj_rot'][f].numpy().astype(float),g['obj_trans'][f].numpy().astype(float)
        Y=(V@Rg.T+Tg)[:,1]+w[1]; Re=torch.load(str(t.pt_path),map_location='cpu')['obj_rot'][f].numpy().astype(float); cache[(q,f)]=(cal,Y.min(),Y.max(),Re,Rg)
    cal,lo,hi,Re,Rg=cache[(q,f)]; C=-cal.R_cw.T@cal.t_cw; Ki=np.linalg.inv(cal.K)
    def yaw(dh,R):
        X=[]
        for p in (p0,p1): d=cal.R_cw.T@(Ki@np.array([*p,1.0])); X.append(C+d*((hi if kind=='t' else lo)+dh-C[1])/d[1])
        e=(X[1]-X[0])[[0,2]]; a=np.degrees(np.arctan2(e[1],e[0])); x=R[:,0][[0,2]]; b=np.degrees(np.arctan2(x[1],x[0])); return -((a-b+45)%90-45),100*np.linalg.norm(e)       # rotation about +y is negative in the (x,z) angle
    r,L=yaw(0,Re); s=max(abs(yaw(.05,Re)[0]-r),abs(yaw(-.05,Re)[0]-r)); out.setdefault(q,{}).setdefault(f,[]).append((r,s,L)); print(f'{q} f{f:4d} {"top" if kind=="t" else "bottom"} edge length {L:4.1f} cm | export needs {r:+6.1f} deg (height +-5 cm: +-{s:.1f}) | GT still off by {yaw(0,Rg)[0]:+.1f}')
print(); R={}
for q,d in out.items():
    v=[(float(np.average([x[0] for x in e],weights=[x[2]**2 for x in e])),f) for f,e in d.items()]; R[q]=dict(frames={f:round(a,2) for a,f in v},psi_photo=float(np.mean([a for a,_ in v]))); print(q,'photo',{f:round(a,1) for a,f in v},'mean %.1f'%R[q]['psi_photo'],'| IMU %.1f, silhouette %.1f, used in the GT %.1f'%(PI[q]['psi_deg'],PG[q]['psi_silhouette'],PG[q]['psi_deg']))
json.dump(R,open(W/'box_edges.json','w'),indent=1)
