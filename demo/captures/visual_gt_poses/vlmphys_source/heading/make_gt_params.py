"""Heading used to re-solve the 23 silhouette-based takes: inverse-variance mean of two independent measurements,
   IMU-only heading + yaw of the sensor mount (one value per object, applied only if it exceeds two standard errors)
   and the silhouette optimum. Clock parameters as before."""
import sys, glob; sys.path[:0]=['/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading','/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/vlm/scripts']
from rotfix import *
P=json.load(open(W/'params_imu.json')); S={}
for f in glob.glob(str(W/'sil_yaw_*.json')):
    for k,v in json.load(open(f)).items(): S[k]=(v['yaw'],v['se'])
OUT={}; WEAK={'chair_003':6.0}; rac=json.load(open(sys.argv[1])) if len(sys.argv)>1 else None
for c in ('box','badmin','bag','chair','monitor'):
    q=[k for k in sorted(S) if k.startswith(c)]; d=np.array([S[k][0]-P[k]['psi_deg'] for k in q if k not in WEAK]); m,se=np.median(d),(1.25*d.std(ddof=1)/np.sqrt(len(d)) if len(d)>1 else np.inf); mount=float(m) if abs(m)>2*se/1.25 else 0.0
    print(f'{c}: silhouette - IMU median {m:+.1f}, se {se/1.25:.1f} -> mount yaw {mount:+.1f}')
    for k in q:
        a,sa=P[k]['psi_deg']+mount,WEAK.get(k,3.0 if c!='bag' else 3.5); b,sb=S[k][0],np.hypot(S[k][1],2.0); w=np.array([sa**-2,sb**-2]); y=(a*w[0]+b*w[1])/w.sum()
        OUT[k]=dict(psi_deg=round(float(y),2),a0=P[k]['a0'],rel=REL,mount_rotvec_deg=rac['mount_rotvec_deg'] if (rac and c=='badmin') else [0.,0.,0.],psi_imu=P[k]['psi_deg'],mount_yaw_deg=round(mount,2),psi_silhouette=round(S[k][0],2),psi_silhouette_se=round(S[k][1],2))
        print(f"   {k:12s} IMU {P[k]['psi_deg']:+6.1f}  silhouette {b:+6.1f} +-{S[k][1]:.1f}  -> {y:+6.1f}")
json.dump(OUT,open(W/'params_gt23.json','w'),indent=1); print(len(OUT))
