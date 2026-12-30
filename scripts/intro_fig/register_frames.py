"""Display registration: one translation per method and frame that fits the method's own body to the person seen in the photo.

Neither method observes the camera, and both drift in the global frame, so an overlay needs a common anchor. The same silhouette fit is
applied to both methods and the object of each method moves with its own body; the hand-object geometry is therefore untouched.
"""
import sys; fs=[int(a) for a in sys.argv[1:]]; sys.argv=["x","none"]
import render_v5 as R
from overlay_lib import *
from scipy import ndimage as ndi
P=REGFILE; reg=json.loads(P.read_text()) if P.exists() else {}
for f in fs:
    for m in ("ours","ih"):
        REG.get(m,{}).pop(f,None); pm,bm=R.masks(f); ys,xs=np.where(pm>.5); box=(xs.min()-90,ys.min()-90,xs.max()+90,ys.max()+90); k=.5
        M=crop((pm*255).astype(np.uint8),box,k)>127; W=~(crop((bm*255).astype(np.uint8),box,k)>127); X0=to_cam(body_v(m,f),f); c=np.median(X0,0)
        def cam_shift(p): return c*(1/p[2]-1)+np.array([p[0],p[1],0])*c[2]/p[2]/K[0,0]
        def iou(p):
            X=X0+cam_shift(p); u=(X[:,:2]/X[:,2:]*K[0,0]+K[:2,2]-np.array(box[:2]))*k; im=np.zeros(M.shape,np.uint8)
            for t in (u[FACES]*16).round().astype(np.int32): cv2.fillConvexPoly(im,t,1,shift=4)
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
        t=R_CW.T@cam_shift(best[1]); reg.setdefault(m,{})[str(f)]=t.tolist(); print(f"f{f} {m:4s} IoU {base:.3f} -> {best[0]:.3f}  shift {best[1][0]:+.0f},{best[1][1]:+.0f} px scale {best[1][2]:.3f}  |t| {np.linalg.norm(t)*100:.1f} cm")
P.write_text(json.dumps(reg,indent=1))
