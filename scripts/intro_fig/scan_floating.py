"""Clusters of held frames where the IMU-HOI bag is away from BOTH hands while IMU-HOI++ keeps it in the holding hand."""
import sys; sys.argv=["x","none"]
from render_intro import *
S0=trimesh.sample.sample_surface(BAG,3000,seed=0)[0]; C=D["ih"]["contact_prob"].numpy()
SEG=[(103,347,1),(347,600,0),(600,897,1),(897,1272,0),(1509,1636,0)]; out=[]
for a,b,s in SEG:
    for f in range(a+12,b-12):
        P=S0@ROT[f].T; g=[np.linalg.norm(P+OBJ["ih"][f]-PALM["ih"][f][k],axis=1).min()*100 for k in (0,1)]
        go=np.linalg.norm(P+OBJ["ours"][f]-PALM["ours"][f][s],axis=1).min()*100
        if min(g)>22 and go<8: out.append((f,"LR"[s],round(g[0]),round(g[1]),round(go,1),round(float(C[f,0]),2),round(float(C[f,1]),2)))
grp=[]
for o in out:
    if grp and o[0]-grp[-1][-1][0]<=6: grp[-1].append(o)
    else: grp.append([o])
print("frames",len(out)); 
for g in grp: print(len(g),g[0][0],"-",g[-1][0],"best (f,hold,gapL,gapR,ours,pL,pR)",max(g,key=lambda o:min(o[2],o[3])))
