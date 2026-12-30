"""Image-plane distance between each predicted bag (root-aligned) and the bag seen in the video, to choose the time-lapse moments.

The bag seen in the video comes from the visual object-pose track (demo/captures/visual_gt_poses); it only guides the frame choice.
"""
import sys; a=sys.argv[1:]; sys.argv=["x","none"]
from overlay_lib import *
vg=torch.load("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/bag/bag_003__20261222_234444_277464f4_visual_gt.pt",map_location="cpu")
VT=vg["obj_trans"].numpy(); VR=vg["obj_rot"].numpy(); ctr=S0.mean(0)
HOLD=[(103,347,1),(347,600,0),(600,897,1),(897,1272,0),(1509,1636,0)]
held=lambda f: next((s for p,q,s in HOLD if p<=f<q),None)
def off(m,f):
    p=ROT[f]@ctr+OBJ[m][f]+shift(m,f); q=VR[f]@ctr+VT[f]; z=to_cam(q,f)[2]; d=project(p,f)-project(q,f); return d, np.linalg.norm(d)*z/K[0,0]*100
if __name__=="__main__":
    lo,hi,st=map(int,a)
    for f in range(lo,hi,st):
        s=held(f); o=[off(m,f) for m in ("ih","ours")]; u=project(xsens_body(f),f)
        g="  ".join(f"{gap(m,f,s):5.1f}" for m in ("ih","ours")) if s is not None else "  -      -  "
        print(f"f{f} x {u[:,0].min():.0f}-{u[:,0].max():.0f} y {u[:,1].min():.0f}-{u[:,1].max():.0f} hold {'-' if s is None else 'LR'[s]} ih L/R {C['ih'][f][0]:.2f}/{C['ih'][f][1]:.2f} ours {C['ours'][f][0]:.2f}/{C['ours'][f][1]:.2f} | palm gap ih,ours {g} | image offset ih {o[0][1]:5.1f} cm ({o[0][0][0]:+.0f},{o[0][0][1]:+.0f}) ours {o[1][1]:5.1f} cm ({o[1][0][0]:+.0f},{o[1][0][1]:+.0f}) | root err {np.linalg.norm(shift('ih',f))*100:.0f}/{np.linalg.norm(shift('ours',f))*100:.0f}")
