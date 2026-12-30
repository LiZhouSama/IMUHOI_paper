"""Hand-measured chair pose: leg tips on the floor plane -> rectangle fit (yaw, centre). Independent of masks, silhouettes and the IMU heading.
Points (legs_points.json) are undistorted full-image pixels. Mesh: -x forward, +y right."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
import trimesh
from scipy.optimize import least_squares
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take, resolve_mesh_path
G=REPO/'demo/captures/visual_gt_poses'; TAG=json.load(open(W/'gt_tags.json')); PI=json.load(open(W/'params_imu.json')); PG=json.load(open(W/'params_gt23.json'))
P=[(r['take'],r['frame'],r['points']) for r in json.load(open(W/'legs_points.json'))]
SG=dict(fl=(1,-1),fr=(1,1),rl=(-1,-1),rr=(-1,1))                                   # (forward, right)
B=[]
for q,f,pts in P:
    t=resolve_take(q); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{TAG[q]}_visual_gt.pt'),map_location='cpu'); m=trimesh.load(str(resolve_mesh_path(g['obj_mesh_path'])),process=False,force='mesh'); V=np.asarray(m.vertices)*float(g['obj_mesh_scale']); cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json'); w=np.asarray(cal.world_offset)[f]; C=-cal.R_cw.T@cal.t_cw; Ki=np.linalg.inv(cal.K)
    Rg,Tg=g['obj_rot'][f].numpy().astype(float),g['obj_trans'][f].numpy().astype(float); X={}
    for n,uv in pts.items(): d=cal.R_cw.T@(Ki@np.array([*uv,1.0])); X[n]=(C+d*(w[1]-C[1])/d[1])[[0,2]]
    Re=torch.load(str(t.pt_path),map_location='cpu')['obj_rot'][f].numpy().astype(float); B.append(dict(q=q,f=f,X=X,Rg=Rg,Tg=Tg+w,Re=Re,V=V))
def model(p,X,wd): fw=np.array([np.cos(p[2]),np.sin(p[2])]); rt=np.array([-np.sin(p[2]),np.cos(p[2])]); return {n:p[:2]+SG[n][0]*wd[1]/2*fw+SG[n][1]*wd[0]/2*rt for n in X}       # (x,z) plane, right = forward x up
def axes(R): fw=-R[:,0][[0,2]]; rt=R[:,1][[0,2]]; a=np.arctan2(fw[1],fw[0]); b=np.arctan2(-rt[0],rt[1]); return a,b
x0=np.r_[0.55,0.374,np.concatenate([[*np.mean(list(b['X'].values()),0),axes(b['Rg'])[0]] for b in B])]
def res(x): return np.concatenate([np.concatenate([(model(x[2+3*i:5+3*i],b['X'],x[:2])[n]-b['X'][n]) for n in b['X']]) for i,b in enumerate(B)])
s=least_squares(res,x0,loss='soft_l1',f_scale=0.01); x=s.x; J=np.linalg.inv(s.jac.T@s.jac); r=res(x); sg=np.sqrt((r**2).sum()/(len(r)-len(x))); print('leg rectangle %.1f x %.1f cm, residual rms %.2f cm'%(100*x[0],100*x[1],100*np.sqrt((r**2).mean())))
out={}
for i,b in enumerate(B):
    p=x[2+3*i:5+3*i]; wrap=lambda a:np.degrees((a+np.pi)%(2*np.pi)-np.pi); ae=axes(b['Re']); ag=axes(b['Rg']); dz=lambda a:-wrap(p[2]-a)          # rotation about +y is negative in the (x,z) angle
    e=np.mean([dz(a) for a in ae]); eg=np.mean([dz(a) for a in ag]); lo=b['V'][:,2].min(); foot=(b['V'][b['V'][:,2]<lo+0.015]); foot=(foot.min(0)+foot.max(0))/2; gc=(b['Rg']@foot+b['Tg']); d=100*(gc[[0,2]]-p[:2]); q=b['q']
    out.setdefault(q,[]).append(dict(frame=b['f'],psi_photo=float(e),se=float(np.degrees(sg*np.sqrt(J[4+3*i,4+3*i]))),centre=p[:2].tolist()))
    print(f"{q} f{b['f']:4d} | heading of the export needs {e:+6.1f} +-{np.degrees(sg*np.sqrt(J[4+3*i,4+3*i])):.1f} deg (IMU {PI[q]['psi_deg']:+.1f}, silhouette {PG[q]['psi_silhouette']:+.1f}, used in the GT {PG[q]['psi_deg']:+.1f}) | GT still off by {eg:+.1f} deg | GT foot centre - photo: horizontal {np.hypot(*d):4.0f} cm, feet above floor {100*(gc[1]):+.0f} cm")
json.dump(out,open(W/'legs_fit.json','w'),indent=1)
