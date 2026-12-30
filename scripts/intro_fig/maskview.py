import sys; fs=[int(a) for a in sys.argv[2:]]; OD=sys.argv[1]; sys.argv=["x","none"]
import render_v5 as R; from overlay_lib import *; from PIL import Image
T=[]
for f in fs:
    p,b=R.masks(f); a=np.maximum(p,b); ys,xs=np.where(a>.4); y0,y1,x0,x1=ys.min()-15,ys.max()+15,xs.min()-15,xs.max()+15; I=frame(f)[y0:y1,x0:x1]*a[y0:y1,x0:x1,None]+np.array([255,0,255])*(1-a[y0:y1,x0:x1,None]); T.append(Image.fromarray(I.astype(np.uint8)))
h=820; T=[t.resize((int(t.size[0]*h/t.size[1]),h),3) for t in T]; S=Image.new("RGB",(sum(t.size[0]+6 for t in T),h),"white"); x=0
for t in T: S.paste(t,(x,0)); x+=t.size[0]+6
S.save(OD); print(S.size)
