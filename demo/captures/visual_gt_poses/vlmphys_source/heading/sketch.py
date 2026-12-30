"""Quick 2D check of candidate moments: video crop with the projected bags (gold IMU-HOI, blue IMU-HOI++), palms and hand labels."""
import sys; fs=[int(a) for a in sys.argv[2:]]; OUTF=sys.argv[1]; sys.argv=["x","none"]; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/scripts/intro_fig')
from overlay_lib import *
tiles=[]
for f in fs:
    I=frame(f).copy(); u=project(xsens_body(f),f); L0=I.copy()
    for m,c in (("ih",(240,163,10)),("ours",(29,85,184))):
        v=project(bag_v(m,f),f); 
        for t in (v[BAG.faces]*16).round().astype(np.int32): cv2.fillConvexPoly(L0,t,c,shift=4)
    I=cv2.addWeighted(L0,.6,I,.4,0)
    for m,c in (("ih",(240,163,10)),("ours",(29,85,184))):
        for s in (0,1):
            p=project((PALM[m][f][s]+shift(m,f))[None],f)[0]; cv2.circle(I,tuple(int(v) for v in p),7,c,-1 if C[m][f][s]>.5 else 2)
    x0,x1=u[:,0].min()-170,u[:,0].max()+170; x0,x1=int(max(x0,0)),int(min(x1,1920)); y0,y1=230,1050; c=I[y0:y1,x0:x1]; c=cv2.resize(c,(int(c.shape[1]*600/c.shape[0]),600)); h=held(f) if 'held' in globals() else None
    t=f"f{f} {f/30:.1f}s ih {C['ih'][f][0]:.2f}/{C['ih'][f][1]:.2f} gapL {gap('ih',f,0):.0f} R {gap('ih',f,1):.0f} | ours {C['ours'][f][0]:.2f}/{C['ours'][f][1]:.2f} L {gap('ours',f,0):.0f}"; cv2.rectangle(c,(0,0),(c.shape[1],24),(255,255,255),-1); cv2.putText(c,t,(4,17),cv2.FONT_HERSHEY_SIMPLEX,.45,(180,0,0),1,cv2.LINE_AA); tiles.append(c)
rows=[]; cur=[]; w=0
for c in tiles:
    if w+c.shape[1]>2400 and cur: rows.append(cur); cur=[]; w=0
    cur.append(c); w+=c.shape[1]+6
rows.append(cur); W=max(sum(c.shape[1]+6 for c in r) for r in rows); S=np.full((len(rows)*606,W,3),255,np.uint8)
for i,r in enumerate(rows):
    x=0
    for c in r: S[i*606:i*606+600,x:x+c.shape[1]]=c; x+=c.shape[1]+6
cv2.imwrite(OUTF,S[...,::-1]); print(S.shape)
