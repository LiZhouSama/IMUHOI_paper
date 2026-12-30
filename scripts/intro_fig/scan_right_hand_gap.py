"""List held frames where IMU-HOI assigns the correct hand but its bag is away from that hand, while IMU-HOI++ keeps it in the hand."""
import sys; sys.argv=["x","none"]
from render_intro import *
S0=trimesh.sample.sample_surface(BAG,3000,seed=0)[0]; C=D["ih"]["contact_prob"].numpy(); CO=D["ours"]["pred_contact"].numpy()
SEG=[(103,347,1),(347,600,0),(600,897,1),(897,1272,0),(1509,1636,0)]; out=[]; n=0; big=0
for a,b,s in SEG:
    for f in range(a+12,b-12):
        n+=1
        if not(C[f,s]>.5 and C[f,1-s]<.5): continue
        v=S0@ROT[f].T+OBJ["ih"][f]-PALM["ih"][f][s]; g=np.linalg.norm(v,axis=1).min()*100; ip=np.hypot(v@RIGHT,v[:,1]).min()*100
        go=np.linalg.norm(S0@ROT[f].T+OBJ["ours"][f]-PALM["ours"][f][s],axis=1).min()*100
        big+=g>20
        if ip>14 and go<8: out.append((f,"LR"[s],round(g),round(ip),round(go,1)))
print("held",n,"correct hand & gap>20cm",big); 
grp=[]
for o in out:
    if grp and o[0]-grp[-1][-1][0]<=6: grp[-1].append(o)
    else: grp.append([o])
for g in grp: print(len(g),g[0][0],"-",g[-1][0],"best",max(g,key=lambda o:o[3]))
