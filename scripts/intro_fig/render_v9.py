"""Teaser v9: v6 in the arrangement of the grasping-mode mock-up (Figma 397:2), all assets from the final predictions in demo/captures_corrected.

lineup  (a) four grasping modes, each as real cut-out + IMU-HOI++ reconstruction; ghosts are the predicted object poses of earlier frames
photo   (b) time-lapse of bag_003 with both methods; strips (d) contact states; geometry: canvas coordinates of all annotations
Every measured number of the figure is written to v9/numbers.json. Usage: render_v9.py [register|lineup|photo|strips|geometry]
"""
import sys; TODO=[a for a in sys.argv[1:]] or ["register","lineup","photo","strips","geometry"]
from lineup_lib import *; import touch
from PIL import Image
PICKS={"carry":("bag_006",1149,(1131,1113)),"swing":("badmin_005",828,(810,804,799)),"lift":("chair_002",726,(690,682,674,666)),"sweep":("mob_004",1059,(1023,1020))}
DISC={("bag_006",1149):(1146,328,29),("badmin_005",828):(1338,328,25),("chair_002",726):(1077,325,22),("mob_004",1059):(928,399,24)}      # face circles drawn in Figma, video pixels
PPM=230.; T3=(508,446,1706); BASE=1706; REST=1655; TAKE="bag_003"; BOX=(436,255,1912,1000); S=1.7
FACE={508:[(779,315),(795,317),(812,322),(828,328),(838,332),(838,350),(834,362),(822,374),(808,381),(797,377),(788,367),(783,355),(780,340),(778,326)],
      446:[(1150,325),(1165,321),(1185,317),(1198,316),(1203,330),(1201,345),(1194,357),(1183,367),(1172,366),(1163,356),(1155,343),(1151,333)],
      1706:[(1742,400),(1760,401),(1790,418),(1801,425),(1790,436),(1781,444),(1762,449),(1747,449),(1740,436),(1738,418)]}
SHADOW={508:(730,790,1150,1060),446:(1020,715,1720,980)}; REF=(900,1040,1100,1350)
RGB=dict(video=["#eef1f5","#5d6c81","#b6c1ce","#1b2533"],ih=["#eef1f5","#e09a10","#f7d88f","#6b4100"],ours=["#eef1f5","#1d55b8","#a9c8f5","#0a2558"])   # none, left, right, both
HANDS=[(103,347,2),(347,600,1),(600,897,2),(897,1272,1),(1509,1636,1)]       # carrying hand read from the video (1 left, 2 right)
SH=np.array([.16,.24,.38],np.float32); SHINE=lambda c: np.clip(c*1.12+.02,0,1); _T={}
def take(n):
    if n not in _T:
        t=_T[n]=Take(n); R_=json.loads(REGF.read_text()) if REGF.exists() else {}
        for k,v in R_.items():
            a,f,m=k.split(":")
            if a==n: t.reg.setdefault(m,{})[int(f)]=np.array(v)
    return _T[n]
def hide(t,f,poly_,cell=11,sig=5.):
    """Irreversibly blur the face inside the polygon on the source pixels (block averages, then smoothing, person pixels only)."""
    I=t.frame(f).astype(np.float32); p=np.array(poly_,float); x0,y0=(p.min(0)-24).astype(int); x1,y1=(p.max(0)+24).astype(int); C=I[y0:y1,x0:x1]; m=np.zeros(C.shape[:2],np.uint8); cv2.fillPoly(m,[(p-[x0,y0]).astype(np.int32)],1); w=m*(matte(t,f)[0][y0:y1,x0:x1]>.5).astype(np.float32); h,W=w.shape; B=np.zeros_like(C); n=np.zeros((h,W),np.float32)
    for y in range(0,h,cell):
        for x in range(0,W,cell):
            s=np.s_[y:y+cell,x:x+cell]; k=w[s].sum()
            if k>0: B[s]=(C[s]*w[s][...,None]).sum((0,1))/k; n[s]=1.
    g=lambda a: cv2.GaussianBlur(a,(0,0),sig); B=g(B*n[...,None])/np.maximum(g(n),1e-3)[...,None]; a=np.clip(cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1.6),0,1)[...,None]; I=I.copy(); I[y0:y1,x0:x1]=C*(1-a)+B*a; return I.round().clip(0,255).astype(np.uint8)
def disc(c,shrink=1.5): a=np.linspace(0,2*np.pi,72,endpoint=False); return np.c_[c[0]+(c[2]-shrink)*np.cos(a),c[1]+(c[2]-shrink)*np.sin(a)]
def raster(t,V,F,f,b,s,fix=None):
    u=(t.uv(V,f)-np.array(b[:2]))*s; im=np.zeros((int(round((b[3]-b[1])*s)),int(round((b[2]-b[0])*s))),np.uint8)
    for q in (u[F]*16).round().clip(-60000,60000).astype(np.int32): cv2.fillConvexPoly(im,q,255,shift=4)
    return im.astype(np.float32)/255
def flat(V,y): V=V.copy(); V[:,1]=y; return V
def floor_shadow(F,t,f,b,s,items,y):
    """Soft ambient shadow of the whole figure plus a tight contact shadow of everything within 13 cm of the floor."""
    a=np.max([raster(t,flat(v,y),fc,f,b,s)*w for v,fc,w in items],0); c=np.max([raster(t,flat(v,y),fc[v[fc][:,:,1].max(1)<y+.13],f,b,s) for v,fc,_ in items],0); h,w=F.c.shape[:2]; a,c=[np.pad(q,((0,max(h-q.shape[0],0)),(0,max(w-q.shape[1],0))))[:h,:w] for q in (a,c)]; F.put(np.broadcast_to(SH,(h,w,3)),1-(1-ndi.gaussian_filter(a,11)*.34)*(1-ndi.gaussian_filter(c,4)*.34))
def save(F,name,anchor,solid,geo):
    """Trim to the visible pixels; anchor and the extent of the opaque part in output pixels."""
    o=F.out(); ys,xs=np.where(o[...,3]>.012); x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1; Image.fromarray((o[y0:y1,x0:x1]*255).round().astype(np.uint8),"RGBA").save(V9/f"{name}.png"); q=np.where(solid>.4); geo[name]=dict(size=[int(x1-x0),int(y1-y0)],ext=[int(q[1].min()-x0),int(q[0].min()-y0),int(q[1].max()+1-x0),int(q[0].max()+1-y0)],**{k:[float(v[0]-x0),float(v[1]-y0)] for k,v in anchor.items()})
def lineup():
    geo={}; q=V9/"geo_lineup.json"; only=[a for a in sys.argv[2:] if a in PICKS]
    if only: geo=json.loads(q.read_text())
    for name,(n,f,gs) in PICKS.items():
        if only and name not in only: continue
        t=take(n); r=t.reg["ours"][f]; t.reg["ours"].update({g:r for g in gs}); s=scale(t,f,PPM); vb,vo,vx,vg=t.body("ours",f),t.object("ours",f),t.body("xsens",f),gt_object(t,f); O=[t.object("ours",g) for g in gs]; p,o=matte(t,f); fg=np.maximum(p,o); ys,xs=np.where(fg>.3)
        u=np.concatenate([t.uv(v,f) for v in (vb,vo,vx,*O)]+[np.array([[xs.min(),ys.min()],[xs.max(),ys.max()]])]); m=PPM/s; b=(u[:,0].min()-.55*m,u[:,1].min()-.12*m,u[:,0].max()+.55*m,u[:,1].max()+.35*m); W,H=int(round((b[2]-b[0])*s)),int(round((b[3]-b[1])*s)); at=lambda q:(np.asarray(q,float)-np.array(b[:2]))*s
        foot=lambda y: at(t.uv(np.array([[t.xroot[f][0],y,t.xroot[f][2]]]),f)[0])
        F=Fig(W,H); y=vx[:,1].min(); floor_shadow(F,t,f,b,s,[(vx,FACES,1.),(vg,t.mesh.faces,.8)],y); d=DISC[(n,f)]; al=np.clip(crop(fg,b,s),0,1); F.put(SHINE(crop(hide(t,f,disc(d)),b,s).astype(np.float32)/255),al); save(F,f"{name}_real",dict(foot=foot(y),face=at(d[:2])),al,geo); geo[f"{name}_real"]["face_r"]=float(d[2]*s)
        F=Fig(W,H); y=vb[:,1].min(); floor_shadow(F,t,f,b,s,[(vb,FACES,1.),(vo,t.mesh.faces,.8)],y); so=np.zeros((H,W),np.float32); L_=.34
        def fit(a): return np.pad(a,((0,max(H*2-a.shape[0],0)),(0,max(W*2-a.shape[1],0)))+((0,0),)*(a.ndim-2))[:H*2,:W*2]
        for k,v in reversed(list(enumerate(O))): q=layer(t,[(v,t.mesh.faces,BLUE)],f,b,s,**MATTE); a=L_*(.72**k); F.mesh(fit(q[0]),fit(q[1]),a,np.array([.11,.33,.72]),1,ea=min(a*1.5,.6)); so=np.maximum(so,down(fit(q[1]),2))
        for v,fc,c,mat,ew in ((vb,FACES,BLUE,MATTE,1),(vo,t.mesh.faces,BLUE_B,GLOSS,2)): q=layer(t,[(v,fc,c)],f,b,s,**mat); F.mesh(fit(q[0]),fit(q[1]),1.,INK,ew,ea=.85); so=np.maximum(so,down(fit(q[1]),2))
        save(F,f"{name}_recon",dict(foot=foot(y)),so,geo); geo[f"{name}_recon"]["hands"]=["L" if a else "" for a in t.con["ours"][f][:1]>.5]+["R" if a else "" for a in t.con["ours"][f][1:2]>.5]; print(name,W,H,geo[f"{name}_recon"]["hands"],flush=True)
    (V9/"geo_lineup.json").write_text(json.dumps(geo,indent=1))
def lum(a): return a@np.array([.299,.587,.114],np.float32)
def duotone(rgb,dark=(.56,.62,.71),light=(.985,.99,1.),g=.80,keep=.10): L=np.clip(lum(rgb),0,1)[...,None]**g; d=np.array(dark,np.float32); o=d+(np.array(light,np.float32)-d)*np.clip(L*1.18,0,1); return o*(1-keep)+(1-(1-rgb)*.55)*keep
def shadow(t,f,base,soft=90):
    """Relative darkening of the floor around a pasted person, taken from its own frame, with a border that fades out."""
    fg=np.max(matte(t,f),0); a,b=lum(t.frame(f).astype(np.float32)/255),lum(base); w=(~ndi.binary_dilation(fg>.2,iterations=4)).astype(np.float32); B=lambda x: ndi.gaussian_filter(x*w,7)/np.maximum(ndi.gaussian_filter(w,7),1e-3); r=B(a)/np.maximum(B(b),.02); y0,y1,x0,x1=REF; r=np.clip(r/np.median(r[y0:y1,x0:x1]),.45,1); x0,y0,x1,y1=SHADOW[f]; X,Y=np.meshgrid(np.arange(1920),np.arange(1080)); k=smooth(X,x0,x0+soft)*smooth(-X,-x1,-x1+soft)*smooth(Y,y0,y0+soft)*(smooth(-Y,-y1,-y1+soft) if y1<1080 else 1); return ndi.gaussian_filter(1-(1-r)*k,3).astype(np.float32)
def photo():
    t=take(TAKE); base=t.frame(BASE).astype(np.float32)/255; sh=np.ones(base.shape[:2],np.float32)
    for f in SHADOW: sh=np.minimum(sh,shadow(t,f,base))
    img=duotone(base*sh[...,None]**2.)
    for f in T3: a=np.max(matte(t,f),0)[...,None]; img=img*(1-a)+np.clip(hide(t,f,FACE[f]).astype(np.float32)/255*1.08+.015,0,1)*a
    P=crop((img.clip(0,1)*255).astype(np.uint8),BOX,S).astype(np.float32)/255; Image.fromarray((P*255).astype(np.uint8)).save(V9/"photo_plain.png"); H,W=P.shape[:2]
    for f in T3:
        for v,fc,c,al,e,ew,mat in ((t.body("ours",f),FACES,BLUE,.80,INK,1,MATTE),(t.object("ours",f),t.mesh.faces,BLUE_B,.85,INK,2,GLOSS),(t.object("ih",f),t.mesh.faces,GOLD,.93,BROWN,2,GLOSS)):
            rgb,a,_=layer(t,[(v,fc,c)],f,BOX,S,**mat); A=down(a,2)[:H,:W]; E=down(np.clip(ndi.gaussian_filter((ndi.grey_dilation(a,size=(2*ew+1,)*2)-ndi.grey_erosion(a,size=(3,3))),.7),0,1),2)[:H,:W,None]; col=down(np.clip(rgb,0,1)*a[...,None],2)[:H,:W]/np.maximum(A[...,None],1e-3); P=P*(1-A[...,None]*al)+col*A[...,None]*al; P=P*(1-E*.92)+e*E*.92
    Image.fromarray((P.clip(0,1)*255).astype(np.uint8)).save(V9/"photo.png"); print("photo",P.shape)
def states():
    t=take(TAKE); ref=np.zeros(t.T,int)
    for a,b,s in HANDS: ref[a:b]=s
    return {"video":ref,**{m:(t.con[m][:,0]>.5)+2*(t.con[m][:,1]>.5) for m in ("ih","ours")}}
def strips():
    """Run lengths of the contact states, one list of [first frame, last frame + 1, state] per row."""
    o={}
    for n,s in states().items(): c=np.flatnonzero(s[1:]!=s[:-1])+1; o[n]=[[int(a),int(b),int(s[a])] for a,b in zip(np.r_[0,c],np.r_[c,len(s)])]
    (V9/"strips.json").write_text(json.dumps(dict(T=len(s),rows=o,rgb=RGB))); print({n:len(v)-1 for n,v in o.items()})
def geometry():
    """Positions in units of the photo width (0..1 in x, same scale in y) and the measured numbers."""
    t=take(TAKE); k=1/(BOX[2]-BOX[0]); at=lambda X,f: ((t.uv(np.atleast_2d(X),f)-np.array(BOX[:2]))*k).round(5).tolist(); S0=trimesh.sample.sample_surface(t.mesh,20000,seed=0)[0]; G={}; N={}
    f=T3[0]; q=t.palm["ih"][f][0]; v=S0@t.rot["ih"][f].T+t.obj["ih"][f]; d=np.linalg.norm(v-q,axis=1); G["gap"]=[at(p+t.shift("ih",f),f)[0] for p in (q,v[d.argmin()])]; N["gap_cm"]=float(d.min()*100)
    for f in T3: G[f"palms_{f}"]={m:at(t.palm[m][f]+t.shift(m,f),f) for m in ("ih","ours")}; b=t.uv(t.body("ours",f),f); G[f"body_{f}"]=[((b.min(0)-np.array(BOX[:2]))*k).tolist(),((b.max(0)-np.array(BOX[:2]))*k).tolist()]; G[f"bag_{f}"]={m:[(np.r_[u.min(0),u.max(0)].reshape(2,2)-np.array(BOX[:2]))*k for u in [t.uv(t.object(m,f),f)]][0].tolist() for m in ("ih","ours")}; N[f"hands_{f}"]={m:int(s[f]) for m,s in states().items()}; N[f"gap_LR_{f}"]={m:[float(np.linalg.norm(S0@t.rot[m][f].T+t.obj[m][f]-t.palm[m][f][s],axis=1).min()*100) for s in (0,1)] for m in ("ih","ours")}
    f=T3[2]; c=t.mesh.vertices.mean(0); G["drift"]={m:at(np.array([t.rot[m][f]@c+t.obj[m][g]+t.shift(m,f) for g in range(REST,f+1)]),f) for m in ("ih","ours")}; N["drift_cm"]={m:float(np.linalg.norm(t.obj[m][f]-t.obj[m][REST])*100) for m in ("ih","ours")}; N["drift_max_cm"]={m:float(np.linalg.norm(t.obj[m][REST:f+1]-t.obj[m][REST],axis=1).max()*100) for m in ("ih","ours")}
    s=states(); N["switches"]={m:int((v[1:]!=v[:-1]).sum()) for m,v in s.items()}; N["agree"]={m:float((s[m]==s["video"]).mean()) for m in ("ih","ours")}; (V9/"geo_photo.json").write_text(json.dumps(G,indent=1)); (V9/"numbers.json").write_text(json.dumps(N,indent=1)); print(json.dumps(N))
if __name__=="__main__":
    if "register" in TODO:
        R_=json.loads(REGF.read_text()) if REGF.exists() else {}
        for n,f in [(n,f) for n,f,_ in PICKS.values()]+[(TAKE,f) for f in T3]:
            for m in (("ours","ih") if n==TAKE else ("ours",)): R_[f"{n}:{f}:{m}"]=register(take(n),f,m).tolist()
        REGF.write_text(json.dumps(R_,indent=1))
    for k,fn in (("lineup",lineup),("photo",photo),("strips",strips),("geometry",geometry)):
        if k in TODO: fn()
