"""Mirrored contact-probability area paths (left hand up, right hand down) for bag_003; prints compact JSON."""
import json, sys; from pathlib import Path; import numpy as np
R=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(R/"demo"))
from backend.inference.imuhoi_runner import _torch_load_compat as L
o=L(R/"demo/captures/20261222_234444_277464f4/exports/bag_003_infer.pt","cpu")["pred_contact"].numpy(); i=L(R/"outputs/intro_fig_20261223/imuhoi/bag_003.pt","cpu")["contact_prob"].numpy()
W,H=350,19
def rdp(p,e):
    if len(p)<3: return p
    a,b=p[0],p[-1]; d=np.abs((b[0]-a[0])*(p[:,1]-a[1])-(b[1]-a[1])*(p[:,0]-a[0]))/max(np.hypot(*(b-a)),1e-9); k=d.argmax()
    return np.vstack([rdp(p[:k+1],e)[:-1],rdp(p[k:],e)]) if d[k]>e else np.array([a,b])
out={}
for n,c in (("ih",i),("ours",o)):
    for h,s in ((0,-1),(1,1)):
        x=np.arange(len(c))/(len(c)-1)*W; p=rdp(np.c_[x,H+s*H*c[:,h]],.12)
        out[f"{n}_{'LR'[h]}"]=f"M 0 {H} "+" ".join(f"L {a:.1f} {b:.1f}" for a,b in p)+f" L {W} {H} Z"
json.dump(out,open(R/"outputs/intro_fig_20261223/final/curves.json","w")); print({k:len(v) for k,v in out.items()}, len(o))
