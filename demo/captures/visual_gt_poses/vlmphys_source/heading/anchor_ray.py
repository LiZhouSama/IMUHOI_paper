"""GT minus palm-touch anchor at t0, split into along the viewing ray (positive = GT farther from the camera), sideways and up. The anchor is recomputed with the corrected rotation:
the palm touches the sensor, so the sensor position is the measured quantity: p_sensor = obj_trans_init + R_export(0) r, with r = sensor position in the mesh frame.
anchor_ray.py [tag]"""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take
G=REPO/'demo/captures/visual_gt_poses'; TAG=json.load(open(W/'gt_tags.json')); ov=sys.argv[1] if len(sys.argv)>1 else None; A={}
for q in TAG:
    if ov and TAG[q]=='vlmphys': continue
    t=resolve_take(q); s=torch.load(str(t.pt_path),map_location='cpu'); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{ov or TAG[q]}_visual_gt.pt'),map_location='cpu'); c=json.load(open(t.pt_path.parent.parent/'calibration.json')); cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json'); w=np.asarray(cal.world_offset)[0]; C=-cal.R_cw.T@cal.t_cw
    r=np.array(c['r_O_to_S'],float); Re=s['obj_rot'][0].numpy().astype(float); Rg=g['obj_rot'][0].numpy().astype(float); a=s['obj_trans_init'].numpy().astype(float); p=g['obj_trans'][0].numpy().astype(float)
    Sa=a+Re@r; Sg=p+Rg@r; d=Sg-Sa; e=Sa+w-C; D=np.linalg.norm(e); e/=D; up=np.array([0,1.,0]); side=np.cross(e,up); side/=np.linalg.norm(side); v=np.cross(side,e); x=100*np.array([d@e,d@side,d@v]); o=100*(p-a); x0=100*np.array([(p-a)@e,(p-a)@side,(p-a)@v]); A.setdefault(t.obj_cls,[]).append((x,D,x0,q))
    print(f'{q:11s} r {np.round(r,3)} dist {D:.2f} m | sensor point: along ray {x[0]:+5.0f} side {x[1]:+4.0f} up {x[2]:+4.0f} cm ({100*x[0]/100/D:+.1f} %) | object origin: along {x0[0]:+5.0f} side {x0[1]:+4.0f} up {x0[2]:+4.0f}')
for o,k in A.items(): x=np.array([i[0] for i in k]); D=np.array([i[1] for i in k]); print(f'{o:8s} n {len(k)} sensor point: along {np.median(x[:,0]):+.0f} cm (relative {100*np.median(x[:,0]/100/D):+.1f} %) side {np.median(x[:,1]):+.0f} up {np.median(x[:,2]):+.0f} | median |d| {np.median(np.linalg.norm(x,axis=1)):.0f}')
