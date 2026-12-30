"""Teaser v2 assets: (a) state-coloured key poses + state strips, (b)(c) close-ups, (d) HODome top-down paths."""
import sys; sys.argv=["x","none"]
from render_intro import *
import traj_hodome as TH
F=OUT/"v2"; F.mkdir(exist_ok=True); meta={}
CFG=["#96958f","#2a78d6","#eb6834","#1baf7a"]; hx=lambda s:tuple((int(s[i:i+2],16)/255)**1.5 for i in (1,3,5))
def layers(items,P,fy,w,h,r):
    im=r.render(scene(items,P,fy,w/h),flags=pyrender.RenderFlags.RGBA)[0].astype(float)/255; return im[...,:3],im[...,3:]
# (a) key poses, transparent cut-outs at one common scale, coloured by the hand read from the video
W,H=900,760; r=pyrender.OffscreenRenderer(W*2,H*2)
for f,s in ((72,0),(200,2),(480,1),(740,2),(1085,1),(1416,0)):
    c=np.array([ROOT["ours"][f][0],.90,ROOT["ours"][f][2]]); P=cam_pose(c,5,.5); fy=math.radians(21.5)
    rgb,a=layers([(human("ours",f),FACES,hx(CFG[s])),(bag("ours",f),BAG.faces,(.10,.11,.13))],P,fy,W*2,H*2,r)
    im=Image.fromarray((np.dstack([rgb,a]).clip(0,1)*255).astype(np.uint8)).resize((W,H),Image.LANCZOS); x0,_,x1,_=im.getbbox()
    im.crop((x0,0,x1,H)).save(F/f"key_{f}.png"); meta[f"key_{f}"]=[x1-x0,H]
r.delete()
# (b)(c) close-ups; green = hand holding the bag in the video, red = false predicted contact
COL["ih"]=((.90,.55,.05),(.62,.26,.01)); COL["ours"]=((.10,.36,.74),(.02,.13,.42))
W,H=122*7,108*7; ball=trimesh.creation.icosphere(3,.05); C={"ours":D["ours"]["pred_contact"].numpy(),"ih":D["ih"]["contact_prob"].numpy()}
for k,f,dx,cy in (("b",510,.05,1.04),("c",1599,.12,1.02),("d",1416,.12,1.03)):
    for m in ("ih","ours"):
        q=ROOT['ours' if k=='d' else m][f]; ce=np.array([q[0],cy,q[2]])+RIGHT*dx; kw=dict(center=ce,dist=4.2,h=.55,yfov=19.6,fade=(.46,.30),ghosts=[(g_,.2,'ih') for g_ in range(1300,1412,14)] if k=='d' and m=='ih' else ())
        im,pr=render(m,f,W,H,**kw); img=np.asarray(im,float)/255
        P=cam_pose(ce,4.2,.55); r=pyrender.OffscreenRenderer(W,H); dots=[(0,(.03,.62,.20))] if k!='d' else []
        if k=='b' and C[m][f][1]>.5: dots.append((1,(.85,.03,.03)))
        for s,col in dots:
            _,a=layers([(ball.vertices+PALM[m][f][s],ball.faces,col)],P,math.radians(19.6),W,H,r); img=img*(1-.8*a)+np.array(col)**.6*.8*a
        r.delete(); Image.fromarray((img.clip(0,1)*255).astype(np.uint8)).save(F/f"{k}_{m}.png")
        n=lambda p:[round(q/7,1) for q in pr(p)]; meta[f"{k}_{m}"]={"L":n(PALM[m][f][0]),"R":n(PALM[m][f][1]),"obj":n(OBJ[m][f]),"contact":C[m][f].round(2).tolist(),"rel":n(OBJ[m][1300])}
# strips
ref=np.zeros(1712,int)
for a,b,s in [(103,347,2),(347,600,1),(600,897,2),(897,1272,1),(1509,1636,1)]: ref[a:b]=s
S={"ref":ref,**{m:(C[m][:,0]>.5)+2*(C[m][:,1]>.5) for m in ("ih","ours")}}; SW=342
g=lambda s,y:"".join(f'<path fill="{CFG[k]}" d="'+"".join(f"M{a*SW/1712:.2f} {y}H{b*SW/1712:.2f}V{y+13}H{a*SW/1712:.2f}Z" for a,b in zip(np.r_[0,ch],np.r_[ch,1712]) if s[a]==k)+'"/>' for k in range(4) if (s==k).any()) if (ch:=np.flatnonzero(s[1:]!=s[:-1])+1) is not None else ""
open(F/"strips.svg","w").write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{SW}" height="51" viewBox="0 0 {SW} 51">'+"".join(g(S[m],y) for m,y in (("ref",0),("ih",19),("ours",38)))+"</svg>")
# (d)
n="subject09_pan"; gt=TH.b[n][1]; p={"gt":gt,"ih":TH.a[n][0],"ours":TH.b[n][0]}; al=np.vstack([q[:,[0,2]] for q in p.values()]); lo,hi=al.min(0),al.max(0); ex=hi-lo
swap=ex[1]>ex[0]; print("extent",ex,"swap",swap); sc=min(236/ex.max(),128/ex.min())
def pt(q): q=(q[:,[2,0]]-lo[::-1] if swap else q[:,[0,2]]-lo)*sc; return q
wh=(ex[::-1] if swap else ex)*sc
sty={"gt":'stroke="#1f2a33" stroke-width="2.4"',"ih":'stroke="#d98a00" stroke-width="1.3" stroke-dasharray="4 2.4"',"ours":'stroke="#2a78d6" stroke-width="1.8"'}
s="".join(f'<path id="{k}" fill="none" stroke-linejoin="round" stroke-linecap="round" {sty[k]} d="M'+"L".join(f"{x:.1f} {y:.1f}" for x,y in pt(p[k])[::4])+'"/>' for k in ("gt","ih","ours"))
open(F/"traj.svg","w").write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{wh[0]:.1f}" height="{wh[1]:.1f}" viewBox="0 0 {wh[0]:.1f} {wh[1]:.1f}">{s}</svg>')
meta["traj"]={"wh":wh.round(1).tolist(),"units_per_m":round(float(sc),2),"start":pt(gt)[0].round(1).tolist(),"T":len(gt)}
json.dump(meta,open(F/"meta.json","w"),indent=1); print(json.dumps(meta))
S_=Image.new("RGB",(1800,820),"white")
x=0
for f in (72,200,480,740,1085,1416): im=Image.open(F/f"key_{f}.png"); im.thumbnail((300,380)); S_.paste(im,(x,0),im); x+=300
for i,k in enumerate(("b_ih","b_ours","c_ih","c_ours","d_ih","d_ours")): S_.paste(Image.open(F/f"{k}.png").resize((296,262)),(i*300,400))
S_.save(F/"preview.png")
