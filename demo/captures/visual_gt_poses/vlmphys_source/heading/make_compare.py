"""Decision figure: photo | exported rotation | rotation after the IMU-only correction (what a re-export would store).
Both models sit at the recovered GT position (pivot: mesh centre, or the sensor for the mop), so only the rotation differs."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
import trimesh, cv2
from PIL import Image, ImageDraw, ImageFont
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take, resolve_mesh_path
from visual_gt.visualize import _undistorted_frames
G=REPO/'demo/captures/visual_gt_poses'; TAG=json.load(open(W/'gt_tags.json')); P=json.load(open(W/'params_imu.json')); L=lambda p:torch.load(str(p),map_location='cpu'); C=470
FONT=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',21); rows=[]
for a in sys.argv[2:]:
    q,f=a.split(':'); f=int(f); t=resolve_take(q); g=L(G/t.obj_cls/f'{t.stem}_{TAG[q]}_visual_gt.pt'); s=L(t.pt_path); n=L(W/'copies_imu'/t.take_id/t.pt_path.name)
    m=trimesh.load(str(resolve_mesh_path(g['obj_mesh_path'])),process=False,force='mesh'); V=np.asarray(m.vertices)*float(g['obj_mesh_scale']); c=np.zeros(3) if t.obj_cls=='mob' else (V.min(0)+V.max(0))/2; cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json')
    Rg=g['obj_rot'][f].numpy().astype(float); p=Rg@c+g['obj_trans'][f].numpy().astype(float); uv=[cal.project((V-c)@R[f].numpy().astype(float).T+p,frame=f) for R in (s['obj_rot'],n['obj_rot'])]
    im=next(iter(_undistorted_frames(t,cal,np.array([f]))))[1]; b=np.concatenate(uv); o=(b.min(0)+b.max(0))/2; h=max(120,.58*(b.max(0)-b.min(0)).max()); x0,y0=int(np.clip(o[0]-h,0,1920-2*h)),int(np.clip(o[1]-h,0,1080-2*h)); w=int(2*h); row=[]
    for u in (None,*uv):
        k=cv2.resize(im[y0:y0+w,x0:x0+w],(C,C),interpolation=cv2.INTER_AREA if w>C else cv2.INTER_CUBIC)
        if u is not None:
            z=(u-[x0,y0])*C/w; M=np.zeros((C,C),np.uint8)
            for tri in np.asarray(m.faces): cv2.fillConvexPoly(M,z[tri].round().astype(np.int32),255)
            k=k.copy(); k[M>0]=(.6*k[M>0]+.4*np.array([255,140,0])).astype(np.uint8); cs,_=cv2.findContours(M,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(k,cs,-1,(255,50,0),2,cv2.LINE_AA)
        row.append(k)
    e=lambda R:float(np.degrees(np.arccos(np.clip((np.trace(R[f].numpy().astype(float).T@Rg)-1)/2,-1,1))))
    I=Image.fromarray(np.hstack(row)); d=ImageDraw.Draw(I)
    for i,x in enumerate((f'{q} 第 {f} 帧，照片',f'现在的导出旋转（差 {e(s["obj_rot"]):.0f}°）',f'IMU 校正后（差 {e(n["obj_rot"]):.0f}°）')): B=d.textbbox((0,0),x,font=FONT); d.rectangle((i*C,0,i*C+B[2]+14,34),fill=(0,0,0)); d.text((i*C+7,3),x,font=FONT,fill=(255,255,255))
    rows.append(np.asarray(I)); print(q,f,'export %.1f deg, corrected %.1f deg'%(e(s['obj_rot']),e(n['obj_rot'])))
cv2.imwrite(sys.argv[1],np.vstack(rows)[...,::-1],[1,90])
