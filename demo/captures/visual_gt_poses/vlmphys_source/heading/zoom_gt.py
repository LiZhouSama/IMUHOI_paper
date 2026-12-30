"""Magnified photo with the thin GT outline and all visible mesh edges. zoom_gt.py out.jpg take:frame ..."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
import trimesh, cv2
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take, resolve_mesh_path
from visual_gt.visualize import _undistorted_frames
G=REPO/'demo/captures/visual_gt_poses'; TAG=json.load(open(W/'gt_tags.json')); tiles=[]; C=620
for a in sys.argv[2:]:
    q,f=a.split(':'); f=int(f); t=resolve_take(q); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{TAG[q]}_visual_gt.pt'),map_location='cpu'); m=trimesh.load(str(resolve_mesh_path(g['obj_mesh_path'])),process=False,force='mesh'); V=np.asarray(m.vertices)*float(g['obj_mesh_scale']); cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json')
    u=cal.project(V@g['obj_rot'][f].numpy().astype(float).T+g['obj_trans'][f].numpy().astype(float),frame=f); im=next(iter(_undistorted_frames(t,cal,np.array([f]))))[1]; c=(u.min(0)+u.max(0))/2; S=int(1.7*(u.max(0)-u.min(0)).max()); x0,y0=int(np.clip(c[0]-S/2,0,1920-S)),int(np.clip(c[1]-S/2,0,1080-S)); k=C/S; o=cv2.convertScaleAbs(cv2.resize(im[y0:y0+S,x0:x0+S],(C,C),interpolation=cv2.INTER_CUBIC),alpha=1.6,beta=15); M=np.zeros((C,C),np.uint8)
    for tri in np.asarray(m.faces): cv2.fillConvexPoly(M,((u[tri]-[x0,y0])*k).round().astype(np.int32),255)
    cs,_=cv2.findContours(M,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); b=o.copy(); cv2.drawContours(b,cs,-1,(255,90,0),1,cv2.LINE_AA); cv2.putText(b,f'{q} f{f}',(6,20),0,.6,(255,0,0),2,cv2.LINE_AA); tiles.append(np.vstack([o,b]))
cv2.imwrite(sys.argv[1],np.hstack(tiles)[...,::-1],[1,90]); print(sys.argv[1])
