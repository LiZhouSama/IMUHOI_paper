"""Magnified undistorted crop with pixel rulers. crop.py out.jpg take:frame:x0:y0:side [...]  (x0 = -1: crop around the projected GT)"""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
import trimesh, cv2
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take, resolve_mesh_path
from visual_gt.visualize import _undistorted_frames
G=REPO/'demo/captures/visual_gt_poses'; TAG=json.load(open(W/'gt_tags.json')); C=950; out=sys.argv[1]; tiles=[]
for a in sys.argv[2:]:
    q,f,x0,y0,side=a.split(':'); f,x0,y0,side=int(f),int(x0),int(y0),int(side); t=resolve_take(q); cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json'); im=next(iter(_undistorted_frames(t,cal,np.array([f]))))[1]
    g=torch.load(str(G/t.obj_cls/f'{t.stem}_{TAG[q]}_visual_gt.pt'),map_location='cpu'); m=trimesh.load(str(resolve_mesh_path(g['obj_mesh_path'])),process=False,force='mesh'); V=np.asarray(m.vertices)*float(g['obj_mesh_scale']); u=cal.project(V@g['obj_rot'][f].numpy().astype(float).T+g['obj_trans'][f].numpy().astype(float),frame=f)
    if x0<0: c=(u.min(0)+u.max(0))/2; x0,y0=int(np.clip(c[0]-side/2,0,1920-side)),int(np.clip(c[1]-side/2,0,1080-side))
    o=cv2.resize(im[y0:y0+side,x0:x0+side],(C,C),interpolation=cv2.INTER_CUBIC); o=cv2.convertScaleAbs(o,alpha=1.4,beta=15); k=C/side
    for v in range((x0//20+1)*20,x0+side,20): X=int((v-x0)*k); cv2.line(o,(X,0),(X,8 if v%100 else 22),(255,255,0),1); (v%40==0) and cv2.putText(o,str(v),(X-14,34),0,.42,(255,255,0),1,cv2.LINE_AA)
    for v in range((y0//20+1)*20,y0+side,20): Y=int((v-y0)*k); cv2.line(o,(0,Y),(8 if v%100 else 22,Y),(255,255,0),1); (v%40==0) and cv2.putText(o,str(v),(24,Y+4),0,.42,(255,255,0),1,cv2.LINE_AA)
    cv2.putText(o,f'{q} f{f}',(60,60),0,.8,(255,60,0),2,cv2.LINE_AA); tiles.append(o)
if len(tiles)%2: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out,np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)])[...,::-1],[1,92]); print(out)
