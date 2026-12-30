"""Input frames in which the person faces the right image side, stands upright and shows the bag's blue LED (parallel over frames)."""
import sys; from multiprocessing import Pool; sys.argv=["x","none"]
from survey_stance import *
def led(f):
    """Largest saturated blue spot near the person, in pixels."""
    r=row(f); I=frame(f).astype(int); x0,x1=int(max(r["x"]-190,0)),int(min(r["x"]+190,1920)); C=I[430:800,x0:x1]; m=(C[...,2]>185)&(C[...,2]-C[...,0]>60)&(C[...,2]-C[...,1]>70); l,n=__import__("scipy.ndimage",fromlist=["x"]).label(m)
    if n==0: return f,0,(0,0)
    s=np.bincount(l.ravel())[1:]; k=int(s.argmax()); y,x=np.where(l==k+1); return f,int(s[k]),(int(x.mean())+x0,int(y.mean())+430)
if __name__=="__main__":
    R=[row(f) for f in range(0,T,4)]; ok=[r for r in R if 18<r["face"]<88 and r["foot"]<1060 and 60<r["x"]<1860 and r["knee"]>140]
    lean=lambda f: np.degrees(np.arccos(np.clip(((J[f,12]-J[f,0])/np.linalg.norm(J[f,12]-J[f,0]))[1],-1,1)))
    ok=[r for r in ok if lean(r["f"])<16]; print("upright and facing right:",len(ok))
    with Pool(8) as p: L=dict((f,(n,c)) for f,n,c in p.map(led,[r["f"] for r in ok],chunksize=4))
    for r in ok:
        n,c=L[r["f"]]
        if n>=5: print(r["f"],"face %.0f leg %.2f knee %.0f lean %.0f z %.2f LED %d at %s"%(r["face"],r["leg"],r["knee"],lean(r["f"]),r["z"],n,c))
