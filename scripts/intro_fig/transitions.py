"""Dense close-up strips around each contact transition, for reading the reference hand labels from video."""
import sys; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
import subprocess, numpy as np; from PIL import Image, ImageDraw
R=Path(__file__).resolve().parents[2]; V=R/"demo/captures/videos/capture_trimmed/bag/bag_003__20261222_234444_277464f4.mp4"
rows=[(85,1330),(310,1130),(585,650),(870,1130),(1255,1290),(1490,1290),(1625,1340)]
def g(a):
    f,x=a; t=f/30; r=subprocess.check_output(["ffmpeg","-v","error","-threads","1","-ss",f"{max(t-2,0):.4f}","-i",str(V),"-ss",f"{min(t,2):.4f}","-frames:v","1","-vf",f"crop=420:420:{x}:330,scale=230:230","-f","rawvideo","-pix_fmt","rgb24","-"])
    im=Image.fromarray(np.frombuffer(r,np.uint8).reshape(230,230,3).copy()); ImageDraw.Draw(im).text((4,4),str(f),fill="yellow"); return im
jobs=[(s+6*k,x) for s,x in rows for k in range(9)]
with ThreadPoolExecutor(6) as e: ims=list(e.map(g,jobs))
S=Image.new("RGB",(230*9,230*len(rows)))
for i,im in enumerate(ims): S.paste(im,(i%9*230,i//9*230))
S.save(sys.argv[1])
