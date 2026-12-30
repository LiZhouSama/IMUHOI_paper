"""First frames: projected palms (green), GT origin (red cross) and the t0 anchor obj_trans_init (magenta circle). t0_view.py out.jpg take:frame ..."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
import cv2
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take
from visual_gt.visualize import _undistorted_frames
G=REPO/'demo/captures/visual_gt_poses'; TAG=json.load(open(W/'gt_tags.json')); tiles=[]; C=470
for a in sys.argv[2:]:
    q,f=a.split(':'); f=int(f); t=resolve_take(q); s=torch.load(str(t.pt_path),map_location='cpu'); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{TAG[q]}_visual_gt.pt'),map_location='cpu'); cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json'); J=s['position_global_full_gt_world'][f].numpy().astype(float)
    P=np.stack([J[22],J[23],g['obj_trans'][f].numpy().astype(float),s['obj_trans_init'].numpy().astype(float)]); u=cal.project(P,frame=f); im=next(iter(_undistorted_frames(t,cal,np.array([f]))))[1]; c=(u.min(0)+u.max(0))/2; S=int(max(230,1.7*(u.max(0)-u.min(0)).max())); x0,y0=int(np.clip(c[0]-S/2,0,1920-S)),int(np.clip(c[1]-S/2,0,1080-S)); k=C/S; o=cv2.convertScaleAbs(cv2.resize(im[y0:y0+S,x0:x0+S],(C,C),interpolation=cv2.INTER_CUBIC if S<C else cv2.INTER_AREA),alpha=1.4,beta=15); p=((u-[x0,y0])*k).round().astype(int); T=lambda i:tuple(int(z) for z in p[i])
    cv2.circle(o,T(0),6,(0,255,0),2); cv2.circle(o,T(1),6,(0,255,0),2); cv2.drawMarker(o,T(2),(255,0,0),cv2.MARKER_CROSS,22,2); cv2.circle(o,T(3),9,(255,0,255),2); d=[100*np.linalg.norm(P[i]-P[3]) for i in (0,1)]; cv2.putText(o,f'{q} f{f} palm-anchor {min(d):.0f} cm',(6,18),0,.5,(255,0,0),2,cv2.LINE_AA); tiles.append(o)
n=4; tiles+=[np.zeros_like(tiles[0])]*(-len(tiles)%n); cv2.imwrite(sys.argv[1],np.vstack([np.hstack(tiles[i:i+n]) for i in range(0,len(tiles),n)])[...,::-1],[1,90]); print(sys.argv[1])
