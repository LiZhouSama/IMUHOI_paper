"""Statistics over all frames in which one hand carries the bag (read from the video), for both methods."""
import sys; sys.argv=["x","none"]; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/scripts/intro_fig')
from overlay_lib import *
SEG=[(103,347,1),(347,600,0),(600,897,1),(897,1272,0),(1509,1636,0)]; S=S0[::10]
G={m:np.stack([np.array([np.linalg.norm(S@ROT[f].T+OBJ[m][f]-PALM[m][f][s],axis=1).min()*100 for f in range(1712)]) for s in (0,1)],1) for m in ("ih","ours")}
np.savez('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading/gaps_corrected.npz',**G)
for m in ("ih","ours"):
    tot=[];w=[]
    for a,b,s in SEG:
        c=C[m][a+10:b-10]; g=G[m][a+10:b-10,s]; own=c[:,s]>.5; oth=c[:,1-s]>.5; wrong=oth&~own
        print(f"{m:4s} f{a}-{b} {'LR'[s]} gap to the carrying hand: median {np.median(g):5.1f} p90 {np.percentile(g,90):5.1f} max {g.max():5.1f} cm | wrong hand only {wrong.mean():.2f} none {(~own&~oth).mean():.2f} both {(own&oth).mean():.2f}"); tot.append(g); w.append(wrong)
    tot=np.concatenate(tot); w=np.concatenate(w); print(f"{m:4s} all held frames: mean gap {tot.mean():.1f} median {np.median(tot):.1f} | >15 cm {np.mean(tot>15):.2f} | wrong hand {w.mean():.2f}")
rest=slice(1290,1500)
for m in ("ih","ours"):
    p=OBJ[m][rest]; print(m,'rest on the chair f1290-1500: path length %.1f cm, max distance from the start %.1f cm, contact share L/R'%(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()*100,np.linalg.norm(p-p[0],axis=1).max()*100),(C[m][rest][:,:2]>.5).mean(0).round(2).tolist())
