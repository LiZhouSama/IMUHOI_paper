"""Overlay of the Xsens body without the drift term: does the Xsens root really leave the performer in the video?   drift_view.py NAME t1 t2 ...  ->  quality/drift_NAME.jpg
green: body with the video-corrected root; red: body with the plain Xsens root (camera fitted to the whole take, stride gain kept in both)."""
import sys, json, glob, subprocess, torch, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
S=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source'); R=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI'); C=R/'demo/captures'; M={t['seq_name']:t for t in json.load(open(C/'videos/capture_trimmed/alignment_manifest.json'))['takes']}; F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',34)
q=sys.argv[1]; TS=[float(x) for x in sys.argv[2:]]; c=json.load(open(glob.glob(str(C/f'visual_gt_poses/.cache/{q}__*/camera_calib.json'))[0])); g=torch.load(str(R/M[q]['pt_path']),map_location='cpu'); J=g['position_global_full_gt_world'].double().numpy(); w=np.array(c['world_offset']); T=min(len(J),len(w)); k=c['diagnostics']['stride_gain']-1; r=J[:T,0]*[1,0,1]; dr=w[:T]-k*(r-r.mean(0)); st=w[:T]-dr; st=st+dr.mean(0)
Rcw,tcw,K,D=np.array(c['R_cw']),np.array(c['t_cw']),np.array(c['K']),np.array(c['dist']).ravel(); B=[(0,1),(1,4),(4,7),(0,2),(2,5),(5,8),(0,3),(3,6),(6,9),(9,12),(12,15),(9,16),(16,18),(18,20),(9,17),(17,19),(19,21)]; import cv2
def proj(X): return cv2.projectPoints((X@Rcw.T+tcw).reshape(-1,1,3),np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
I=[]
for t in TS:
    f=min(int(round((t-c.get('time_offset_s',0)*0)*30)),T-1); b=subprocess.run(['ffmpeg','-v','error','-ss','%.3f'%t,'-i',str(R/M[q]['trimmed_video']),'-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout; im=Image.fromarray(np.frombuffer(b,np.uint8).reshape(1080,1920,3)); d=ImageDraw.Draw(im)
    for X,col in ((J[f]+st[f],(255,40,40)),(J[f]+w[f],(40,255,80))):
        u=proj(X)
        for i,j in B: d.line([tuple(u[i]),tuple(u[j])],fill=col,width=6)
    s=f'{q} {t:.0f}s  drift {100*np.linalg.norm((dr[f]-dr.mean(0))[[0,2]]):.0f} cm'; d.rectangle([0,0,d.textlength(s,font=F)+12,44],fill='black'); d.text((6,2),s,font=F,fill='white'); I.append(im.resize((960,540)))
o=Image.new('RGB',(960*2+4,(len(I)+1)//2*544),'white')
for i,im in enumerate(I): o.paste(im,((i%2)*964,(i//2)*544))
o.save(S/f'quality/drift_{q}.jpg',quality=88); print(o.size, 'largest drift at', np.round(np.argsort(-np.linalg.norm((dr-dr.mean(0))[:,[0,2]],axis=1))[:1]/30,1))
