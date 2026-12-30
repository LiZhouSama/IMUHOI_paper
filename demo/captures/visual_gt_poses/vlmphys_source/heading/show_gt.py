"""Overlay tiles of one GT version: show_gt.py out.jpg tag take:f1,f2,... [take:...]; 4 tiles per row, wide crop."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
import trimesh, cv2
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take, resolve_mesh_path
from visual_gt.visualize import _undistorted_frames
G=REPO/'demo/captures/visual_gt_poses'; out,tag=sys.argv[1:3]; tiles=[]
for a in sys.argv[3:]:
    q,fr=a.split(':'); F=[int(x) for x in fr.split(',')]; t=resolve_take(q); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{tag}_visual_gt.pt'),map_location='cpu'); m=trimesh.load(str(resolve_mesh_path(g['obj_mesh_path'])),process=False,force='mesh'); V=np.asarray(m.vertices)*float(g['obj_mesh_scale']); cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json')
    for f,im in _undistorted_frames(t,cal,np.array(F)):
        u=cal.project(V@g['obj_rot'][f].numpy().astype(float).T+g['obj_trans'][f].numpy().astype(float),frame=f); c=u.mean(0); h=270; x0=int(np.clip(c[0]-h,0,1920-2*h)); y0=int(np.clip(c[1]-h,0,1080-2*h)); mask=np.zeros(im.shape[:2],np.uint8)
        for tri in np.asarray(m.faces): cv2.fillConvexPoly(mask,u[tri].round().astype(np.int32),255)
        o=im.copy(); cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(o,cs,-1,(255,60,0),3,cv2.LINE_AA); o=cv2.resize(o[y0:y0+2*h,x0:x0+2*h],(480,480),interpolation=cv2.INTER_AREA); cv2.putText(o,f"{q} f{f} iou {float(g['per_frame_iou'][f]):.2f}",(6,22),0,.62,(255,255,0),2,cv2.LINE_AA); tiles.append(o)
tiles+=[np.zeros_like(tiles[0])]*(-len(tiles)%4); cv2.imwrite(out,np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)])[...,::-1],[1,88]); print(out)
