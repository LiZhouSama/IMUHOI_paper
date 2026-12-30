"""Pick frames on bag_003: palm-to-mesh gap while held, displacement while at rest, contact state per method."""
import sys
from pathlib import Path
import numpy as np, torch, trimesh
from scipy.spatial import cKDTree
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R/"demo"))
from backend.inference.imuhoi_runner import _torch_load_compat as L
ex = R/"demo/captures/20261222_234444_277464f4/exports"
o, i = L(ex/"bag_003_infer.pt","cpu"), L(R/"outputs/intro_fig_20261223/imuhoi/bag_003.pt","cpu")
m = trimesh.load(R/"demo/profiles/meshes/bag.obj", force="mesh", process=False); print("mesh", m.bounds.round(2).tolist(), len(m.vertices))
tree = cKDTree(trimesh.sample.sample_surface(m, 20000, seed=0)[0])
rot = o["pred_obj_rot"].numpy(); T = len(rot)
def gap(palms, obj):
    p = palms.reshape(T,2,3) - obj[:,None]; q = np.einsum("tji,tkj->tki", rot, p); return tree.query(q.reshape(-1,3))[0].reshape(T,2)
co, ci = o["pred_contact"].numpy(), i["contact_prob"].numpy()
go = gap(o["pred_palms"].numpy(), o["pred_obj_trans"].numpy()); gi = gap(i["palms"].numpy(), i["obj_trans_pub"].numpy())
# holding hand read from the synchronized video, transitions excluded with a margin
held = [(130,300,1),(370,590,0),(640,860,1),(960,1250,0),(1530,1630,0)]
A = np.concatenate([np.arange(a,b) for a,b,_ in held]); H = np.concatenate([np.full(b-a,h) for a,b,h in held])
print("held frames", len(A), "gap cm  IH %.1f  ours %.1f"%(gi[A,H].mean()*100, go[A,H].mean()*100), " p90 IH %.1f ours %.1f"%(np.quantile(gi[A,H],.9)*100,np.quantile(go[A,H],.9)*100))
ok = lambda c: ((c[A,H]>.5)&(c[A,1-H]<=.5)).mean()*100
wr = lambda c: ((c[A,H]<=.5)&(c[A,1-H]>.5)).mean()*100
print("correct hand only %%  IH %.1f ours %.1f | wrong hand only IH %.1f ours %.1f"%(ok(ci),ok(co),wr(ci),wr(co)))
po, pi = o["pred_obj_trans"].numpy(), i["obj_trans_pub"].numpy()
for a,b in [(1300,1500)]:
    for n,p in (("IH",pi),("ours",po)):
        d=np.linalg.norm(p[a:b]-p[a],axis=1); print("rest",a,b,n,"max disp %.1f cm end %.1f path %.1f m"%(d.max()*100,d[-1]*100,np.linalg.norm(np.diff(p[a:b],axis=0),axis=1).sum()), (np.argmax(d)+a))
for f in list(range(380,600,10))+list(range(650,860,15))+list(range(960,1250,10)):
    h = 0 if f<600 or f>900 else 1
    print(f,"LR"[h],"IH c",ci[f,:2].round(2),"gap",(gi[f]*100).round(0),"| ours c",co[f,:2].round(2),"gap",(go[f]*100).round(0))
print("--- floating candidates (both hands far from the IMU-HOI bag, ours in hand)")
mg = gi.min(1); sel = [(round(mg[f]*100), f, "LR"[h]) for f,h in zip(A,H) if mg[f]>.2 and go[f,h]<.05]
print(sorted(sel, reverse=True)[:40])
