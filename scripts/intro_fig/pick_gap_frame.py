"""Contact sheet of held frames for the hand-object panel: large IMU-HOI gap in the image plane, small IMU-HOI++ gap,
so that the bag orientation can be compared with the video by eye. usage: pick_gap_frame.py out_dir"""
import sys; OD=sys.argv[1]; sys.argv=["x","none"]
from render_intro import *
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
SEG=[(103,347,1),(347,600,0),(600,897,1),(897,1272,0),(1509,1636,0)]     # video-read holding hand: 0 left, 1 right
S0=trimesh.sample.sample_surface(BAG,4000,seed=0)[0]
def gap(m,f,s):
    P=S0@ROT[f].T+OBJ[m][f]; q=PALM[m][f][s]; d=np.linalg.norm(P-q,axis=1)
    v=P-q; ip=np.hypot(v@RIGHT,v[:,1]); return d.min()*100, ip.min()*100
rows=[]
for a,b,s in SEG:
    for f in range(a+12,b-12,5):
        gi,ii=gap("ih",f,s); go,_=gap("ours",f,s)
        # long axis of the bag (mesh y) against the image plane: 1 = broad side to the camera
        ax=ROT[f][:,1]; rows.append((f,s,gi,ii,go,abs(ax@RIGHT)))
rows=np.array(rows); ok=rows[(rows[:,3]>18)&(rows[:,4]<8)]
print("held samples",len(rows),"candidates",len(ok))
sel=[]
for r in ok[np.argsort(-ok[:,3])]:
    if all(abs(r[0]-q[0])>=15 for q in sel): sel.append(r)
    if len(sel)==24: break
sel=sorted(sel,key=lambda r:r[0])
with ThreadPoolExecutor(4) as e: vids=list(e.map(lambda r:video(int(r[0])),sel))
cw,ch=480,470; sh=Image.new("RGB",(cw*6,ch*-(-len(sel)//6)),"white"); d=ImageDraw.Draw(sh)
for k,(r,v) in enumerate(zip(sel,vids)):
    f=int(r[0]); X,Y=k%6*cw,k//6*ch; sh.paste(v.resize((474,266)),(X,Y+14))
    for j,m in enumerate(("ih","ours")):
        q=ROOT[m][f]; sh.paste(render(m,f,234,184,center=np.array([q[0],.93,q[2]]),dist=4.2,h=.55,yfov=26,ss=1,plain=(.957,.965,.973))[0],(X+j*238,Y+282))
    d.text((X+3,Y+1),f"f{f} {'LR'[int(r[1])]} ih {r[2]:.0f}cm (img {r[3]:.0f}) ours {r[4]:.0f}cm",fill="red")
sh.save(OD+"/gap_sheet.png"); print([(int(r[0]),'LR'[int(r[1])],round(r[2]),round(r[3]),round(r[4],1)) for r in sel])
