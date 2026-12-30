"""Which video frames show the person with naturally good proportions? Ranks frames by the projected Xsens skeleton (no image editing):
leg share of the body height in the image, straight knees, both feet inside the image, facing direction, arms apart from the torso."""
import sys; sys.argv=["x","none"]
from overlay_lib import *
J=GT["position_global_full_gt_world"].numpy(); T=len(J); PEL,LH,RH,LK,RK,LA,RA,HD,LW,RW,LS,RS=0,1,2,4,5,7,8,15,20,21,16,17
def knee(f,h,k,a):
    u,v=J[f,h]-J[f,k],J[f,a]-J[f,k]; return np.degrees(np.arccos(np.clip(u@v/np.linalg.norm(u)/np.linalg.norm(v),-1,1)))
def row(f):
    p=project(J[f],f); top,hip,foot=p[HD,1],p[[LH,RH],1].mean(),p[[LA,RA],1].mean(); c=to_cam(J[f],f)
    side=c[LS]-c[RS]; face=np.degrees(np.arctan2(side[2],side[0]))                    # 0 deg: chest towards the camera (left shoulder on the image right)
    h=foot-top; arm=min(abs(p[LW,0]-p[PEL,0]),abs(p[RW,0]-p[PEL,0]))/h
    return dict(f=f,leg=(foot-hip)/h,h=h,x=p[PEL,0],foot=p[[LA,RA],1].max(),knee=min(knee(f,LH,LK,LA),knee(f,RH,RK,RA)),face=face,arm=arm,z=c[PEL,2])
if __name__=="__main__":
    R=[row(f) for f in range(0,T,4)]; r2=row(200); print("current",{k:round(float(v),2) for k,v in r2.items()})
    ok=[r for r in R if r["foot"]<1060 and 60<r["x"]<1860 and r["knee"]>158 and abs(r["face"])<75 and r["arm"]>.10]
    ok.sort(key=lambda r:-r["leg"]); print(len(ok)); out=[]
    for r in ok:
        if all(abs(r["f"]-o["f"])>12 for o in out): out.append(r)
        if len(out)==16: break
    for r in out: print({k:round(float(v),2) for k,v in r.items()})
    from PIL import Image, ImageDraw; S=Image.new("RGB",(8*240,2*430),"white")
    for i,r in enumerate(out):
        f=r["f"]; h=r["h"]*1.42; y0=project(J[f],f)[HD,1]-r["h"]*.2; w=h*240/430; im=Image.fromarray(crop(frame(f),(r["x"]-w/2,y0,r["x"]+w/2,y0+h),430/h)).resize((238,428)); d=ImageDraw.Draw(im); d.rectangle((0,0,150,14),fill="white"); d.text((3,2),f"f{f} leg {r['leg']:.2f} h{r['h']:.0f}",fill="black"); S.paste(im,((i%8)*240,(i//8)*430))
    S.save("/tmp/claude-1000/s/462370752305/scratchpad/stance.png")
