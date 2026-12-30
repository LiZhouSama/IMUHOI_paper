"""Overview of the trimmed videos: 8 frames per take, one row per take."""
import json, subprocess, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageFont
S=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source'); R=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI'); M=json.load(open(R/'demo/captures/videos/capture_trimmed/alignment_manifest.json'))['takes']; V={t['seq_name']:(R/t['trimmed_video'],None) for t in M}; TAG=json.load(open(S/'heading/gt_tags.json')); RAW=json.load(open(S/'quality/raw.json')); F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',15); N=8; W,H=300,169
def grab(q,k):
    t=(k+0.5)/N*RAW[q]['dur']; b=subprocess.run(['ffmpeg','-v','error','-ss','%.3f'%t,'-i',str(V[q][0]),'-frames:v','1','-vf',f'scale={W}:{H}','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout; return t,(np.frombuffer(b,np.uint8).reshape(H,W,3) if len(b)==W*H*3 else np.zeros((H,W,3),np.uint8))
def row(q):
    o=Image.new('RGB',(N*(W+2),H+2),'white'); 
    for k in range(N):
        t,a=grab(q,k); im=Image.fromarray(a); d=ImageDraw.Draw(im); s=(f'{q} ' if k==0 else '')+'%.0fs'%t; d.rectangle([0,0,d.textlength(s,font=F)+6,20],fill='black'); d.text((3,1),s,font=F,fill='white'); o.paste(im,(k*(W+2),0))
    return o
Q=list(TAG)
with ThreadPoolExecutor(6) as ex: rows=list(ex.map(row,Q))
for i in range(0,33,7):
    r=rows[i:i+7]; o=Image.new('RGB',(r[0].size[0],sum(x.size[1] for x in r)),'white'); y=0
    for x in r: o.paste(x,(0,y)); y+=x.size[1]
    o.save(S/f'quality/sheet_{i//7}.jpg',quality=88); print(i//7,Q[i:i+7],o.size)
