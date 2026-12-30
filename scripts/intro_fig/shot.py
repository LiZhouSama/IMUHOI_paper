"""Full-resolution check of the raw frame next to the overlay of both methods."""
import sys; OD=sys.argv[1]; box=tuple(map(int,sys.argv[2].split(","))); s=float(sys.argv[3]); fs=[int(a) for a in sys.argv[4:]]; sys.argv=["x","none"]
from overlay_lib import *
from PIL import Image, ImageDraw
rows=[]
for f in fs:
    ph=crop(frame(f),box,s).astype(np.float32)/255; o=ph.copy()
    for it,al in (([(body_v("ours",f),FACES,(.25,.52,.93)),(bag_v("ours",f),BAG.faces,(.05,.25,.75))],.6),([(bag_v("ih",f),BAG.faces,(.90,.50,.05))],.75)):
        rgb,a,_=layer(it,f,box,s); a=down(a,2)[...,None]*al; o=o*(1-a)+down(rgb,2)*a
    im=Image.fromarray((np.concatenate([ph,o],1).clip(0,1)*255).astype(np.uint8)); ImageDraw.Draw(im).text((6,6),f"f{f}",fill="yellow"); rows.append(im)
S=Image.new("RGB",(rows[0].size[0],sum(r.size[1] for r in rows))); y=0
for r in rows: S.paste(r,(0,y)); y+=r.size[1]
S.save(OD); print(S.size)
