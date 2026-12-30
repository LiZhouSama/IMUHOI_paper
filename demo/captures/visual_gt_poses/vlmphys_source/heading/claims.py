"""Numbers and claims of the intro figure for the original and the corrected object IMU."""
import sys; sys.argv=["x","none"]; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/scripts/intro_fig')
from overlay_lib import *
T=1712; ref=np.zeros(T,int)
for a,b,s in [(103,347,2),(347,600,1),(600,897,2),(897,1272,1),(1509,1636,1)]: ref[a:b]=s
st=lambda c:(c[:,0]>.5)+2*(c[:,1]>.5); sw=lambda s:int((s[1:]!=s[:-1]).sum())
print("data",EX); print("switches",{m:sw(st(C[m])) for m in C},"video",sw(ref),"frames",{m:len(C[m]) for m in C})
print("share of frames with the video's hand state",{m:round(float((st(C[m])[:T]==ref).mean()),3) for m in C})
for f in (572,1156,1706):
    print(f"f{f} {f/30:.1f} s",{m:dict(gap_L=round(gap(m,f,0),1),gap_R=round(gap(m,f,1),1),contact=C[m][f][:2].round(2).tolist()) for m in ("ih","ours")})
dR=np.einsum("tji,tjk->tik",ROT[:-1],ROT[1:]); ang=np.degrees(np.arccos(np.clip((np.trace(dR,axis1=1,axis2=2)-1)/2,-1,1)))*30
for th in (3,5,10):
    k=np.flatnonzero(ang[:1706]>th); s=int(k.max())+1; print(f"bag IMU below {th} deg/s from f{s} ({s/30:.2f} s); moved until f1706:",{m:round(float(np.linalg.norm(OBJ[m][1706]-OBJ[m][s])*100),1) for m in ("ih","ours")})
print("bag speed f1620..1711",ang[1620:1711].round(0).astype(int).tolist())
print("bag rests on the chair f1272-1509: moved",{m:round(float(np.linalg.norm(OBJ[m][1500]-OBJ[m][1290])*100),1) for m in ("ih","ours")})
