"""Teaser v6 = v5 with the real face hidden in every photo and a new input frame (538: frontal, turned slightly to the right like the actions in (a)).

Input photo: the face is covered by a complete solid circle that is an element of the Figma file, not part of the bitmap; the pixels that the
circle hides are blurred so that a published PDF does not carry the face. Overlay photo: the faces under the blue mesh are blurred.
Both work on the source pixels before any cut-out or overlay: block averages over the face, then smoothing, both restricted to the
person, so no clear face remains in the exported bitmaps. The blue body is matte (v5 looked glossy). Body proportions are never edited; the input frame is only a different video frame.
"""
import sys; PARTS=[a for a in sys.argv[1:] if a in ("pano","input","strips")] or ["pano","input","strips"]; sys.argv=["x","none"]
import render_v5 as R; from overlay_lib import *; from PIL import Image
V6=OUT/"v6"; V6.mkdir(exist_ok=True); R.OUTD=V6; R.IN=(538,.207,1.8)
R.MAT_BODY=dict(rough=1.,amb=.16,lights=(4.0,1.1,.6))                          # matte body: no specular lobe and a weak rim light; the bags keep the v5 material
# Hue means method in every panel (gold IMU-HOI, blue IMU-HOI++, neutral reference); in the contact strips shade means hand: none, left, right, both
R.STRIP_RGB=dict(video=["#eef1f5","#5d6c81","#b6c1ce","#1b2533"],ih=["#eef1f5","#e09a10","#f7d88f","#6b4100"],ours=["#eef1f5","#1d55b8","#a9c8f5","#0a2558"])
DISC={538:(758,353,32)}                                                       # frame: (cx, cy, r) of the solid circle that Figma draws over the face, video pixels
FACE={572:[(774,331),(805,330),(840,335),(840,346),(829,362),(824,372),(813,387),(803,395),(785,394),(774,376)],
      1706:[(1742,400),(1760,401),(1790,418),(1801,425),(1790,436),(1781,444),(1762,449),(1747,449),(1740,436),(1738,418)]}      # video pixels, 1156 shows the back of the head
_raw=R.frame; _c={}
def blurred(f,cell=11,sig=5.):
    """Frame f with the face replaced by a disc or irreversibly blurred."""
    if f in _c or (f not in FACE and f not in DISC): return _c.get(f,_raw(f))
    I=_raw(f).astype(np.float32); t=np.linspace(0,2*np.pi,72,endpoint=False); p=np.array(FACE[f]) if f in FACE else np.c_[DISC[f][0]+(DISC[f][2]-3.5)*np.cos(t),DISC[f][1]+(DISC[f][2]-3.5)*np.sin(t)]; x0,y0=(p.min(0)-24).astype(int); x1,y1=(p.max(0)+24).astype(int); C=I[y0:y1,x0:x1]; m=np.zeros(C.shape[:2],np.uint8); cv2.fillPoly(m,[(p-[x0,y0]).astype(np.int32)],1)
    w=m*(R.masks(f)[0][y0:y1,x0:x1]>.5).astype(np.float32); h,W=w.shape; B=np.zeros_like(C); n=np.zeros((h,W),np.float32)
    for y in range(0,h,cell):
        for x in range(0,W,cell):
            s=np.s_[y:y+cell,x:x+cell]; k=w[s].sum()
            if k>0: B[s]=(C[s]*w[s][...,None]).sum((0,1))/k; n[s]=1.
    g=lambda a: cv2.GaussianBlur(a,(0,0),sig); B=g(B*n[...,None])/np.maximum(g(n),1e-3)[...,None]; a=np.clip(cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1.6),0,1)[...,None]
    I[y0:y1,x0:x1]=C*(1-a)+B*a; _c[f]=I.round().clip(0,255).astype(np.uint8); return _c[f]
R.frame=blurred
if __name__=="__main__":
    if "pano" in PARTS: R.pano()
    if "input" in PARTS: (V6/"geo_input.json").write_text(json.dumps(R.inputs(),indent=1))
    if "strips" in PARTS: R.strips()
