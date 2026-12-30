"""Figures of the grasp line-up: real cut-out, matte body, object, floor shadow and motion trail of one capture frame, on a transparent ground.

Every figure keeps the perspective of its own video frame and is only scaled by its depth, so that one metre has the same size everywhere.
"""
from cap_lib import *
import pyrender
from scipy import ndimage as ndi
from cutout_any import MK,V9,sil,smooth,gt_object
BLUE,BLUE_B,GOLD=(.10,.41,.96),(.02,.15,.60),(.90,.42,.0); INK,BROWN=np.array([.055,.20,.42]),np.array([.52,.27,.0])
MATTE=dict(rough=1.,amb=.16,lights=(4.0,1.1,.6)); GLOSS=dict(rough=.55,amb=.10,lights=(4.6,.9,2.4))       # same materials as render_v6.py
REGF=V9/"registration.json"
def poly(P):
    im=np.zeros((2160,3840),np.uint8); cv2.fillPoly(im,[(np.array(P)*2*16).round().astype(np.int32)],255,cv2.LINE_AA,4); return ndi.gaussian_filter(cv2.resize(im,(1920,1080),interpolation=cv2.INTER_AREA).astype(np.float32)/255,.7)
ADD,CUT,TRACE={},{},{}                                                     # hand-made touch-ups, {(take, frame): [(channel, polygon), ...]} in video pixels
def matte(t,f,reach=26,reach_o=46):
    """Clean person and object mattes from the stored SAM probabilities."""
    m=np.load(MK/f"{t.name}_{f}.npz")["m"].astype(np.float32)/255; out=[]
    d=ndi.distance_transform_edt(~sil(t,t.body("xsens",f),FACES,f)); g=ndi.distance_transform_edt(~sil(t,gt_object(t,f),t.mesh.faces,f)); m[...,0]*=1-smooth(np.minimum(d,g+8),reach,reach+8); m[...,1]*=1-smooth(g,reach_o,reach_o+8)
    for c,area in ((0,1200),(1,500)):
        lab,n=ndi.label(m[...,c]>.5); sz=ndi.sum(m[...,c]>.5,lab,range(1,n+1)); keep=np.isin(lab,[i+1 for i in range(n) if sz[i]>area]); hole=ndi.binary_fill_holes(keep)&~keep; hl,k=ndi.label(hole); hs=ndi.sum(hole,hl,range(1,k+1)) if k else []; hole=np.isin(hl,[i+1 for i in range(k) if hs[i]<160])
        keep=ndi.binary_dilation(keep,iterations=3); out.append(np.maximum(smooth(m[...,c],.35,.75)*keep,hole.astype(np.float32)))
    for c,p in TRACE.get((t.name,f),[]): out[c]=poly(p)
    for c,p in ADD.get((t.name,f),[]): out[c]=np.maximum(out[c],poly(p))
    for c,p in CUT.get((t.name,f),[]): out[c]=out[c]*(1-poly(p))
    return out
def register(t,f,m="ours"):
    """One translation that fits the method's body to the person in the photo (display alignment, hand-object geometry untouched)."""
    pm,bm=matte(t,f); ys,xs=np.where(pm>.5); box=(xs.min()-90,ys.min()-90,xs.max()+90,ys.max()+90); k=.5; cr=lambda a: cv2.warpAffine((a*255).astype(np.uint8),np.array([[k,0,-box[0]*k],[0,k,-box[1]*k]],float),(int((box[2]-box[0])*k),int((box[3]-box[1])*k)),flags=cv2.INTER_AREA)>127
    M=cr(pm); W=~cr(bm); t.reg.setdefault(m,{}).pop(f,None); X0=t.cam(t.body(m,f),f); c=np.median(X0,0)
    cs=lambda p: c*(1/p[2]-1)+np.array([p[0],p[1],0])*c[2]/p[2]/t.K[0,0]
    def iou(p):
        X=X0+cs(p); u=(X[:,:2]/X[:,2:]*t.K[0,0]+t.K[:2,2]-np.array(box[:2]))*k; im=np.zeros(M.shape,np.uint8)
        for q in (u[FACES]*16).round().astype(np.int32): cv2.fillConvexPoly(im,q,1,shift=4)
        A=ndi.binary_dilation(im>0,iterations=2)&W; B=M&W; return (A&B).sum()/(A|B).sum()
    best=(iou((0,0,1.)),(0,0,1.)); base=best[0]
    for step,ds in ((16,.02),(8,.02),(4,.01),(2,.005)):
        go=True
        while go:
            go=False
            for d in ((step,0,0),(-step,0,0),(0,step,0),(0,-step,0),(0,0,ds),(0,0,-ds)):
                q=tuple(a+b for a,b in zip(best[1],d))
                if not .95<=q[2]<=1.06: continue
                v=iou(q)
                if v>best[0]+1e-4: best=(v,q); go=True
    r=t.Rc.T@cs(best[1]); t.reg[m][f]=r; print(f"{t.name} f{f} {m:4s} IoU {base:.3f} -> {best[0]:.3f} shift {best[1][0]:+.0f},{best[1][1]:+.0f} px scale {best[1][2]:.3f} |t| {np.linalg.norm(r)*100:.1f} cm",flush=True); return r
def layer(t,items,f,box,s,ss=2,rough=.55,amb=.34,lights=(2.5,.9,1.0)):
    """Shaded RGB and alpha of [(vertices, faces, rgb)] in the crop `box` (video pixels) at s output pixels per video pixel."""
    x0,y0,x1,y1=box; W,H=int(round((x1-x0)*s)),int(round((y1-y0)*s)); k=s*ss; fl=np.diag([1.,-1,-1,1])
    cam=pyrender.IntrinsicsCamera(t.K[0,0]*k,t.K[1,1]*k,(t.K[0,2]-x0)*k,(t.K[1,2]-y0)*k,znear=.1,zfar=30); sc=pyrender.Scene(bg_color=(0,0,0,0),ambient_light=[amb]*3); sc.add(cam,pose=np.eye(4))
    for d,i in zip(((-1.2,2.6,1.6),(1.8,.9,1.2),(0,2.0,-2.0)),lights):
        z=np.array(d,float); z/=np.linalg.norm(z); x=np.cross([0,1,0],z); x/=np.linalg.norm(x); P=np.eye(4); P[:3,:3]=np.stack([x,np.cross(z,x),z],1); sc.add(pyrender.DirectionalLight(intensity=i),pose=P)
    for v,fc,c in items: sc.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(t.cam(v,f)@fl[:3,:3],fc,process=False),material=pyrender.MetallicRoughnessMaterial(baseColorFactor=(*c,1),metallicFactor=0.,roughnessFactor=rough,doubleSided=True),smooth=True))
    r=pyrender.OffscreenRenderer(W*ss,H*ss); im,dp=r.render(sc,flags=pyrender.RenderFlags.RGBA); r.delete(); return im[...,:3].astype(np.float32)/255,(im[...,3]>0).astype(np.float32),np.where(dp>0,dp,1e3)
def down(x,ss): h,w=x.shape[:2]; return cv2.resize(x,(w//ss,h//ss),interpolation=cv2.INTER_AREA)
def crop(img,box,s):
    x0,y0,x1,y1=box; return cv2.warpAffine(img,np.array([[s,0,-x0*s],[0,s,-y0*s]],float),(int(round((x1-x0)*s)),int(round((y1-y0)*s))),flags=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def ground(t,f): return min(t.body("ours",f)[:,1].min(),t.body("xsens",f)[:,1].min())
class Fig:
    """Premultiplied RGBA canvas of one figure."""
    def __init__(s,W,H): s.c=np.zeros((H,W,4),np.float32)
    def put(s,rgb,a):
        a=a[...,None] if a.ndim==2 else a; s.c[...,:3]=rgb*a+s.c[...,:3]*(1-a); s.c[...,3:]=a+s.c[...,3:]*(1-a)
    def mesh(s,rgb,a,al,edge,ew,ss=2,ea=.92):
        A=down(a,ss); e=np.clip(ndi.gaussian_filter((ndi.grey_dilation(a,size=(2*ew+1,)*2)-ndi.grey_erosion(a,size=(3,3))),.7),0,1); s.put(down(rgb*a[...,None],ss)/np.maximum(A[...,None],1e-3),A*al); s.put(np.broadcast_to(edge,s.c[...,:3].shape).astype(np.float32),down(e,ss)*ea)
    def out(s): a=s.c[...,3:]; return np.concatenate([s.c[...,:3]/np.maximum(a,1e-4),a],-1).clip(0,1)
def scale(t,f,ppm): return ppm*t.cam(t.xroot[f],f)[2]/t.K[0,0]             # output pixels per video pixel for ppm pixels per metre at the root
