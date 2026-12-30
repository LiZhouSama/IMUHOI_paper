"""Native-resolution tiles: green = segmentation mask, red = projected GT. show_mask.py out.jpg tag take:f1,f2,... ; prints the metric offset mask centroid - GT centroid at the GT depth."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
import trimesh, cv2
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take, resolve_mesh_path
from visual_gt.visualize import _undistorted_frames
G=REPO/'demo/captures/visual_gt_poses'; out,tag=sys.argv[1:3]; tiles=[]
for a in sys.argv[3:]:
    q,fr=a.split(':'); F=[int(x) for x in fr.split(',')]; t=resolve_take(q); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{tag}_visual_gt.pt'),map_location='cpu'); m=trimesh.load(str(resolve_mesh_path(g['obj_mesh_path'])),process=False,force='mesh'); V=np.asarray(m.vertices)*float(g['obj_mesh_scale'])
    cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json'); d=torch.load(str(G/'.cache'/t.stem/'obs_stride3.npz')); fk=np.asarray(d['frames'])
    for f,im in _undistorted_frames(t,cal,np.array(F)):
        P=V@g['obj_rot'][f].numpy().astype(float).T+g['obj_trans'][f].numpy().astype(float); u=cal.project(P,frame=f); mask=np.zeros(im.shape[:2],np.uint8)
        for tri in np.asarray(m.faces): cv2.fillConvexPoly(mask,u[tri].round().astype(np.int32),255)
        k=int(np.argmin(np.abs(fk-f))); s=cv2.imdecode(d['obj_soft'][k],cv2.IMREAD_GRAYSCALE); s=cv2.resize(s,(1920,1080),interpolation=cv2.INTER_LINEAR); S=(s>=128).astype(np.uint8)*255
        z=((cal.R_cw@(P.mean(0)+cal.world_offset[f]))+cal.t_cw)[2]; fx=cal.K[0,0]; msg='no mask'
        if S.any(): ys,xs=np.nonzero(S); yg,xg=np.nonzero(mask); msg='mask-GT dx %+.0f cm dy %+.0f cm area ratio %.2f'%(100*(xs.mean()-xg.mean())*z/fx,100*(ys.mean()-yg.mean())*z/fx,len(xs)/len(xg))
        i=min(len(fk)-1,k); print(q,f,'kind',int(d['kind'][i]),'rest',int(d['rest_id'][i]),'conf %.2f'%float(d['mask_conf'][i]),'iou %.2f'%float(g['per_frame_iou'][f]),'z %.2f m'%z,msg)
        pts=np.concatenate([u,np.argwhere(S>0)[:, ::-1]]) if S.any() else u; c=(np.nanmin(pts,0)+np.nanmax(pts,0))/2; h=190; x0=int(np.clip(c[0]-h,0,1920-2*h)); y0=int(np.clip(c[1]-h,0,1080-2*h)); o=cv2.convertScaleAbs(im,alpha=1.6,beta=20)
        for M,col in ((mask,(255,60,0)),(S,(0,255,0))): cs,_=cv2.findContours(M,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(o,cs,-1,col,1,cv2.LINE_AA)
        o=cv2.resize(o[y0:y0+2*h,x0:x0+2*h],(480,480),interpolation=cv2.INTER_LINEAR); cv2.putText(o,f"{q} f{f}",(6,22),cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,0),2); tiles.append(o)
tiles+=[np.zeros_like(tiles[0])]*(-len(tiles)%4); cv2.imwrite(out,np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)])[...,::-1],[1,90]); print(out)
