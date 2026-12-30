"""List HODome Obj Err of both methods per sequence; with a name, write the top-down SVG paths and stats."""
import sys, json; import numpy as np; from pathlib import Path
R=Path(__file__).resolve().parents[2]; T=R/"outputs/IMUHOI++/RNN_cano/bev_traj_20261122/hodome"
def load(m):
    z=np.load(T/f"{m}.npz"); o=z["offsets"]; p,g=z["obj_pred"],z["obj_gt"]
    return {str(n):(p[o[i]:o[i+1]],g[o[i]:o[i+1]]) for i,n in enumerate(z["seq_name"])}
a,b=load("imuhoi"),load("ours"); E=lambda x:np.linalg.norm(x[0]-x[1],axis=1).mean()*100
if __name__=="__main__":
    for n in sorted(b,key=lambda n:E(b[n])):
        g=b[n][1]; print(f"{n:24s} T={len(g)} IH {E(a[n]):6.1f} ours {E(b[n]):5.1f} extent {np.ptp(g[:,[0,2]],axis=0).max():.2f} m")
