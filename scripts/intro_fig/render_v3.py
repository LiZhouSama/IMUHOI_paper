"""Teaser v3 assets: portrait video crops for (a), and video / IMU-HOI / IMU-HOI++ triplets for (b)-(d)."""
import sys; sys.argv=["x","none"]
from render_intro import *
from concurrent.futures import ThreadPoolExecutor
F=OUT/"v3"; F.mkdir(exist_ok=True); meta={}
COL["ih"]=((.90,.55,.05),(.62,.26,.01)); COL["ours"]=((.10,.36,.74),(.02,.13,.42))
C={"ours":D["ours"]["pred_contact"].numpy(),"ih":D["ih"]["contact_prob"].numpy()}
def crop(name,f,cx,y0,h,asp,W):
    w=h*asp; im=video(f,tuple(int(round(v)) for v in (cx-w/2,y0,cx+w/2,y0+h))); im.resize((W,round(W/asp)),Image.LANCZOS).save(F/f"{name}.png")
KEY=[(80,1545,265,600),(200,1365,245,560),(480,890,250,760),(740,1440,245,570),(1085,930,245,710),(1360,1420,245,590)]
TRI={"b":(510,850,250,745),"c":(1599,1430,262,515),"d":(1416,1415,250,590)}
with ThreadPoolExecutor(4) as e:
    list(e.map(lambda a:crop(f"key_{a[0]}",a[0],a[1],a[2],a[3],58/86,406),KEY)); list(e.map(lambda k:crop(f"{k}_video",*TRI[k],80/108,640),TRI))
W,H=80*8,108*8; YF=24.5; ball=trimesh.creation.icosphere(3,.05)
for k,dx in (("b",.12),("c",.17),("d",.17)):
    f=TRI[k][0]
    for m in ("ih","ours"):
        q=ROOT["ours" if k=="d" else m][f]; ce=np.array([q[0],1.055,q[2]])+RIGHT*dx
        im,pr=render(m,f,W,H,center=ce,dist=4.2,h=.55,yfov=YF,fade=(.46,.30),ghosts=[(g,.2,"ih") for g in range(1300,1412,14)] if (k,m)==("d","ih") else ())
        img=np.asarray(im,float)/255; P=cam_pose(ce,4.2,.55); r=pyrender.OffscreenRenderer(W,H)
        dots=[(0,(.03,.62,.20))] if k!="d" else []
        if k=="b" and C[m][f][1]>.5: dots.append((1,(.85,.03,.03)))
        for s,col in dots:
            a=r.render(scene([(ball.vertices+PALM[m][f][s],ball.faces,col)],P,math.radians(YF),W/H),flags=pyrender.RenderFlags.RGBA)[0][...,3:]/255.; img=img*(1-.8*a)+np.array(col)**.6*.8*a
        r.delete(); Image.fromarray((img.clip(0,1)*255).astype(np.uint8)).save(F/f"{k}_{m}.png")
        n=lambda p:[round(v/8,1) for v in pr(p)]; meta[f"{k}_{m}"]={"L":n(PALM[m][f][0]),"R":n(PALM[m][f][1]),"obj":n(OBJ[m][f]),"rel":n(OBJ[m][1300])}
json.dump(meta,open(F/"meta.json","w"),indent=1); print(json.dumps(meta))
S=Image.new("RGB",(1980,820),"white")
for i,(f,*_) in enumerate(KEY): S.paste(Image.open(F/f"key_{f}.png").resize((270,400)),(i*280,0))
for i,k in enumerate([a+"_"+m for a in "bcd" for m in ("video","ih","ours")]): S.paste(Image.open(F/f"{k}.png").resize((215,290)),(i*220,420))
S.save(F/"preview.png")
