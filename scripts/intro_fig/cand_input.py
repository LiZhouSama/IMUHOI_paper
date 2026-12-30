"""Contact sheet of candidate input frames with the six used body IMUs marked at the Xsens joints."""
import sys; OD=sys.argv[1]; fs=[int(a) for a in sys.argv[2:]]; sys.argv=["x","none"]
from overlay_lib import *
from PIL import Image, ImageDraw
JX=GT["position_global_full_gt_world"].numpy(); T=[]
for f in fs:
    u=project(xsens_body(f),f); x0,y0=u.min(0); x1,y1=u.max(0); h=(y1-y0)*1.16; w=h*.62; cx,cy=(x0+x1)/2,(y0+y1)/2-6; box=(cx-w/2,cy-h/2,cx+w/2,cy+h/2); s=640/h
    im=Image.fromarray(crop(frame(f),box,s)); d=ImageDraw.Draw(im); d.text((6,6),f"f{f}",fill="yellow"); T.append(im)
n=min(len(T),7); cw=max(t.size[0] for t in T)+6; S=Image.new("RGB",(cw*n,646*-(-len(T)//n)),"white")
for i,t in enumerate(T): S.paste(t,(i%n*cw,i//n*646))
S.save(OD); print(S.size)
