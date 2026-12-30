"""Search held frames whose IMU-HOI bag is visibly detached in the image plane from both palms."""
import sys; sys.argv=["x","none"]
from render_intro import *
S=trimesh.sample.sample_surface(BAG,1500,seed=0)[0]; ax=np.stack([RIGHT,UP]); c=[]
for a,b,h in [(130,300,1),(370,590,0),(640,860,1),(960,1250,0),(1530,1630,0)]:
    for f in range(a,b):
        d=lambda m,s: np.linalg.norm((S@ROT[f].T+OBJ[m][f]-PALM[m][f][s])@ax.T,axis=1).min()
        d3=np.linalg.norm(S@ROT[f].T+OBJ["ours"][f]-PALM["ours"][f][h],axis=1).min()
        c.append((round(100*min(d("ih",0),d("ih",1))),round(100*d("ih",h)),f,"LR"[h],round(100*d3)))
print(sorted([x for x in c if x[4]<14],reverse=True)[:45])
