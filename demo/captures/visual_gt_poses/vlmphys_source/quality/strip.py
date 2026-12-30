"""Dense strip of one take.  strip.py NAME t0 t1 n [crop]  ->  quality/strip_NAME_t0.jpg"""
import sys, json, subprocess, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageFont
S=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source'); R=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI'); M={t['seq_name']:t for t in json.load(open(R/'demo/captures/videos/capture_trimmed/alignment_manifest.json'))['takes']}; F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17); W,H=480,270
q,t0,t1,n=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); V=R/M[q]['trimmed_video']
def g(t):
    b=subprocess.run(['ffmpeg','-v','error','-ss','%.3f'%t,'-i',str(V),'-frames:v','1','-vf',f'scale={W}:{H}','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout; im=Image.fromarray(np.frombuffer(b,np.uint8).reshape(H,W,3) if len(b)==W*H*3 else np.zeros((H,W,3),np.uint8)); d=ImageDraw.Draw(im); s=f'{q} {t:.1f}s'; d.rectangle([0,0,d.textlength(s,font=F)+6,22],fill='black'); d.text((3,1),s,font=F,fill='white'); return im
T=np.linspace(t0,t1,n)
with ThreadPoolExecutor(6) as ex: I=list(ex.map(g,T))
c=5; o=Image.new('RGB',(c*(W+2),((n+c-1)//c)*(H+2)),'white')
for i,im in enumerate(I): o.paste(im,((i%c)*(W+2),(i//c)*(H+2)))
f=S/f'quality/strip_{q}_{int(t0)}.jpg'; o.save(f,quality=88); print(f,o.size)
