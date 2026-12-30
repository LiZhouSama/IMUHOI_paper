"""Where the person stands in the image over time, plus per-frame method errors, to choose the time-lapse moments."""
import sys; OD=sys.argv[1]; sys.argv=["x","none"]
from overlay_lib import *
from PIL import Image, ImageDraw
JX=GT["position_global_full_gt_world"].numpy()
HOLD=[(103,347,1),(347,600,0),(600,897,1),(897,1272,0),(1509,1636,0)]
def held(f):
    for a,b,s in HOLD:
        if a<=f<b: return s
    return None
rows=[]
for f in range(0,1712,20):
    u=project(JX[f][:22],f); s=held(f)
    g=[f"{gap(m,f,s):5.1f}" if s is not None else "  -  " for m in ("ih","ours")]
    face=xsens_body(f); j=JX[f]; fw=np.cross(j[16]-j[17],[0,1,0]); fw=fw/np.linalg.norm(fw); view=j[0]-(-R_CW.T@T_CW); view[1]=0; view/=np.linalg.norm(view)
    rows.append((f,u[:,0].min(),u[:,0].max(),u[:,1].min(),u[:,1].max(),float(fw@view)))
    print(f"f{f:4d} t{f/30:5.1f} x {u[:,0].min():6.0f}-{u[:,0].max():6.0f} y {u[:,1].min():5.0f}-{u[:,1].max():5.0f} hold {'RL'[1-s] if s is not None else '-':>1} C_ih {C['ih'][f][0]:.2f}/{C['ih'][f][1]:.2f} C_ours {C['ours'][f][0]:.2f}/{C['ours'][f][1]:.2f} gap ih {g[0]} ours {g[1]} facing_away {fw@view:+.2f}")
