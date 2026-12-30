"""When does the bag come to rest on the chair? Read from its own IMU, then measure how far each estimate moves until the last shown frame."""
import sys; sys.argv=["x","none"]
from overlay_lib import *
END=1706
def keys(d,p="",n=0):
    for k,v in d.items():
        if isinstance(v,dict) and n<2: keys(v,p+k+".",n+1)
        elif hasattr(v,"shape"): print(f"{p+k:44s}{tuple(v.shape)}")
if __name__=="__main__":
    keys(GT)
    R=ROT; dR=np.einsum("tji,tjk->tik",R[:-1],R[1:]); ang=np.degrees(np.arccos(np.clip((np.trace(dR,axis1=1,axis2=2)-1)/2,-1,1)))*30
    print("bag angular speed deg/s, f1600..1711:"); print(np.round(ang[1600:1711],0).astype(int).tolist())
    for th in (3,5,10,20):
        k=np.flatnonzero(ang[:END]>th); k=k[k<END]; s=int(k.max())+1; print(f"below {th:2d} deg/s from f{s} ({s/30:.2f} s)  moved until f{END}: "+", ".join(f"{m} {np.linalg.norm(OBJ[m][END]-OBJ[m][s])*100:.1f} cm" for m in ("ih","ours")))
    for s in range(1630,1666,3): print(s, round(s/30,2), {m:round(float(np.linalg.norm(OBJ[m][END]-OBJ[m][s])*100),1) for m in ("ih","ours")}, "contact ih", C["ih"][s][:2].round(2).tolist(), "ours", C["ours"][s][:2].round(2).tolist())
