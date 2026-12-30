"""Blind rating set for the 23 silhouette-based takes: 8 evenly spaced frames per take, orange outline of the GT model on the photo.
The crop always contains the head, both palms, the pelvis and the model, so a real object in the hands is visible even if the model is wrong."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
import trimesh, cv2
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take, resolve_mesh_path
from visual_gt.visualize import _undistorted_frames
G=REPO/'demo/captures/visual_gt_poses'; D=Path(sys.argv[1]) if len(sys.argv)>1 else W.parent/'qa_visual23'; TAG=json.load(open(W/'gt_tags.json')); N=8; C=480; frames={}; size={}
for q in sys.argv[2:] or [x for x in TAG if TAG[x]!='vlmphys']:
    t=resolve_take(q); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{TAG[q]}_visual_gt.pt'),map_location='cpu'); s=torch.load(str(t.pt_path),map_location='cpu'); J=s['position_global_full_gt_world'].numpy().astype(float)
    m=trimesh.load(str(resolve_mesh_path(g['obj_mesh_path'])),process=False,force='mesh'); V=np.asarray(m.vertices)*float(g['obj_mesh_scale']); size[t.obj_cls]=np.sort(np.ptp(V,axis=0))[::-1].round(2).tolist()
    cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json'); n=min(len(g['obj_trans']),len(J)); F=[int((k+.5)*n/N) for k in range(N)]; tiles=[]
    for f,im in _undistorted_frames(t,cal,np.array(F)):
        u=cal.project(V@g['obj_rot'][f].numpy().astype(float).T+g['obj_trans'][f].numpy().astype(float),frame=f); b=cal.project(J[f][[0,15,22,23]],frame=f); p=np.concatenate([u,b]); lo,hi=p.min(0),p.max(0); c=(lo+hi)/2; side=int(np.clip(1.2*(hi-lo).max(),420,1080)); x0=int(np.clip(c[0]-side/2,0,1920-side)); y0=int(np.clip(c[1]-side/2,0,1080-side))
        k=C/side; o=cv2.resize(im[y0:y0+side,x0:x0+side],(C,C),interpolation=cv2.INTER_AREA if side>C else cv2.INTER_CUBIC); o=cv2.convertScaleAbs(o,alpha=1.25,beta=10); M=np.zeros((C,C),np.uint8)
        for tri in np.asarray(m.faces): cv2.fillConvexPoly(M,((u[tri]-[x0,y0])*k).round().astype(np.int32),255)
        cs,_=cv2.findContours(M,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(o,cs,-1,(255,120,0),2,cv2.LINE_AA); cv2.rectangle(o,(0,0),(92,22),(0,0,0),-1); cv2.putText(o,f'f{f:05d}',(4,17),0,.62,(255,255,255),1,cv2.LINE_AA); tiles.append(o)
    frames[q]=[f'f{f:05d}' for f in F]; d=D/q; d.mkdir(parents=True,exist_ok=True); cv2.imwrite(str(d/'sheet_00.jpg'),np.vstack([np.hstack(tiles[i:i+4]) for i in (0,4)])[...,::-1],[1,90])
json.dump(frames,open(D/'frames.json','w'),indent=1); print(len(frames),'takes',sum(map(len,frames.values())),'frames'); print(size)
