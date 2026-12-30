import sys; OD=sys.argv[1]; fs=[int(a) for a in sys.argv[2:]]; sys.argv=["x","none"]
from overlay_lib import *
from PIL import Image, ImageDraw
COLS={"xsens":((.55,.6,.68),None),"ours":((.25,.52,.93),(.05,.25,.75)),"ih":((.95,.66,.20),(.85,.42,.02))}
rows=[]
for f in fs:
    u=project(xsens_body(f),f); x0,y0=u.min(0); x1,y1=u.max(0); h=(y1-y0)*1.12; w=max(h*.85,(x1-x0)*1.5); cx,cy=(x0+x1)/2,(y0+y1)/2; box=(cx-w/2,cy-h/2,cx+w/2,cy+h/2); s=420/h
    ph=crop(frame(f),box,s).astype(np.float32)/255; tiles=[ph]
    for m in ("xsens","ours","ih"):
        it=[(body_v(m,f),FACES,COLS[m][0])]+([(bag_v(m,f),BAG.faces,COLS[m][1])] if m!="xsens" else [])
        rgb,a,_=layer(it,f,box,s); a=down(a,2)[...,None]*.62; tiles.append(ph*(1-a)+down(rgb,2)*a)
    row=np.concatenate(tiles,1); im=Image.fromarray((row.clip(0,1)*255).astype(np.uint8)); ImageDraw.Draw(im).text((5,5),f"f{f}  photo | xsens | ours | imu-hoi   root err ours {np.linalg.norm(shift('ours',f))*100:.0f} ih {np.linalg.norm(shift('ih',f))*100:.0f} cm",fill="yellow"); rows.append(im)
n=2; cw=max(r.size[0] for r in rows)+8; ch=428; S=Image.new("RGB",(cw*n,ch*-(-len(rows)//n)),"white")
for i,r in enumerate(rows): S.paste(r,(i%n*cw,i//n*ch))
S.save(OD); print(S.size)
