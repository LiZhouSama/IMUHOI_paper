"""Joint rotation model of the thin objects from the VLM 2D points and the IMU-only heading.

    R_true(t) = Ry(psi_k) R_tb(t + a0_k + rel t) Exp(m)      k = take, m = one sensor mount per object session

Clock (a0_k, rel): device clocks and gyro matching, fixed here. psi_k: prior = IMU-only heading, sigma 4 deg.
m: prior sigma 10 deg (y, z) and 5 deg (roll about the long axis, not observable from the two end points).
The translation of every labelled frame is eliminated (linear least squares), so only the image direction, the apparent
length and the palm-to-handle distance constrain the rotation.
"""
import argparse, json, sys
sys.path[:0]=['/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading','/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/vlm/scripts']
from rotfix import *
from scipy.optimize import least_squares
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take
import vlm_labels
V=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/vlm')
GEOM={'mob':dict(head=(-0.62,0,-0.0225),butt=(0.57,0,-0.0225),seg=(-0.48,0.57,-0.0225)),
      'badmin':dict(head=(0.11,0,-0.007),butt=(0.65,0,-0.007),seg=(0.46,0.65,-0.007))}
HMAP={'held_right':{1},'held_left':{0},'held_both':{0,1}}
rv=lambda w: Rn.from_rotvec(np.asarray(w)).as_matrix()

def split(rows,holdout,seed=0):
    """Same order of random draws as the solver: one draw per labelled frame."""
    rng=np.random.default_rng(seed); return {r['frame']:bool(rng.random()<holdout) for r in sorted(rows,key=lambda r:r['frame'])}
def imu_heading(q):
    h=HF[q]; e=[(x[0],max(x[1],0.7)) for x in (h['acc'],h['gyro']) if x is not None and x[4]>=3]
    if not e: e=[(x[0],3.0) for x in (h['acc'],h['gyro']) if x is not None]
    w=np.array([1/s**2 for _,s in e]); return float((w*np.array([v for v,_ in e])).sum()/w.sum())
class Take:
    def __init__(s,q,holdout):
        s.q=q; t=resolve_take(q); s.t=t; s.g=GEOM[t.obj_cls]; src=torch.load(str(t.pt_path),map_location='cpu')
        s.R=retime(src['obj_rot'].numpy().astype(float),HF[q]['a0']); s.R_raw=src['obj_rot'].numpy().astype(float); s.J=src['position_global_full_gt_world'].numpy().astype(float)[:,22:24]
        s.cal=CameraCalibration.from_json(REPO/'demo/captures/visual_gt_poses/.cache'/t.stem/'camera_calib.json')
        rows=vlm_labels.load(t.stem,t.obj_cls); ho=split(rows,holdout)
        two=[r for r in rows if len(r['pts'])==2]; s.rows=[r for r in two if not ho[r['frame']]]; s.test=[r for r in two if ho[r['frame']]]
        s.psi0=imu_heading(q)
    def frame(s,r,X):
        g,cal=s.g,s.cal; A=cal.R_cw; f0=cal.K[0,0]; c=cal.K[:2,2]; f=r['frame']; M=[];y=[]
        P=[(np.array(g[k]),r['pts'][k]) for k in ('head','butt')]
        for p,q in P:
            b=A@(X@p+cal.world_offset[f])+cal.t_cw; u,v=(q['uv'][0]-c[0])/f0,(q['uv'][1]-c[1])/f0; n=q['n']; e=np.array([-n[1],n[0]])
            m=np.array([u*A[2]-A[0],v*A[2]-A[1]]); z=np.array([-(u*b[2]-b[0]),-(v*b[2]-b[1])])
            for d,sg in ((n,q['sp']),(e,q['sa'])): M.append(d@m/sg); y.append(d@z/sg)
        t=np.linalg.lstsq(np.array(M),np.array(y),rcond=None)[0]; out=[]; px=[]
        for p,q in P:
            d=cal.project(X@p+t,frame=f)-q['uv']; n=q['n']; e=np.array([-n[1],n[0]]); px.append(np.hypot(*d)); out+=[d@n/q['sp'],d@e/q['sa']]
        a=s.cal.project(X@P[0][0]+t,frame=f)-s.cal.project(X@P[1][0]+t,frame=f); l=P[0][1]['uv']-P[1][1]['uv']; ang=np.degrees(np.arctan2(a[0]*l[1]-a[1]*l[0],a@l))
        grip=[]
        if r['held']:
            hs=HMAP.get(r['gpt_state'],set())|HMAP.get(r['claude_state'],set()); q0,q1,z=g['seg']; a0,a1=X@np.array([q0,0,z])+t,X@np.array([q1,0,z])+t; ab=a1-a0
            for h in hs: p=s.J[f,h]; w=np.clip((p-a0)@ab/(ab@ab),0,1); grip.append(np.linalg.norm(p-a0-w*ab))
        return out,px,ang,grip
def run(names,holdout,sig_psi=4.0,verbose=True):
    T=[Take(q,holdout) for q in names]; n=len(T)
    def res(p,which='rows',full=False):
        m=rv(p[:3]); R=[]; S=[]
        for k,t in enumerate(T):
            Y=Ry(p[3+k])
            for r in getattr(t,which):
                o,px,ang,g=t.frame(r,Y@t.R[r['frame']]@m); R+=o+[max(x-0.10,0)/0.10 for x in g]; S.append((k,*px,ang,np.mean(g) if g else np.nan,r['frame']))
        return np.array(S) if full else np.concatenate([R,p[:3]/np.radians([5,10,10]),(p[3:]-np.radians([t.psi0 for t in T]))/np.radians(sig_psi)])
    best=None
    for m0 in ([0,0,0],[0,0,-0.15],[0,0,0.15],[0,0.15,0],[0,-0.15,0]):
        s=least_squares(res,np.r_[m0,np.radians([t.psi0 for t in T])],loss='soft_l1',max_nfev=60)
        if best is None or s.cost<best.cost: best=s
    p=best.x; H=np.linalg.inv(best.jac.T@best.jac); sd=np.degrees(np.sqrt(np.diag(H)))
    out=dict(mount_rotvec_deg=np.degrees(p[:3]).tolist(),mount_sd=sd[:3].tolist(),takes={})
    if verbose: print('mount rotvec deg',np.degrees(p[:3]).round(1),'+-',sd[:3].round(1))
    S=res(p,'rows',True); Q=res(p,'test',True) if any(t.test for t in T) else np.zeros((0,6))
    raw=[]
    for k,t in enumerate(T):
        a=S[S[:,0]==k]; b=Q[Q[:,0]==k] if len(Q) else Q; z=np.abs([t.frame(r,t.R_raw[r['frame']])[2] for r in t.rows]); bias=float(np.median(a[:,3])); a[:,3]=np.abs(a[:,3]); b=b.copy(); b[:,3]=np.abs(b[:,3]) if len(b) else b[:,3]
        d=dict(psi_deg=float(np.degrees(p[3+k])),psi_sd=float(sd[3+k]),psi_imu=t.psi0,a0=HF[t.q]['a0'],rel=REL,n=len(a),px_med=float(np.median(a[:,1:3])),ang_med=float(np.median(a[:,3])),ang_p90=float(np.percentile(a[:,3],90)),ang_raw_med=float(np.median(z)),ang_bias=bias,lines=int(sum(r['pts']['head']['line'] for r in t.rows)))
        if len(b): d.update(test_n=len(b),test_px_med=float(np.median(b[:,1:3])),test_ang_med=float(np.median(b[:,3])),test_ang_p90=float(np.percentile(b[:,3],90)))
        out['takes'][t.q]=d
        if verbose: print(f"  {t.q:11s} psi {d['psi_deg']:+6.1f} +-{d['psi_sd']:3.1f} (IMU {d['psi_imu']:+6.1f}) | fit n {d['n']:2d} (lines {d['lines']:2d}) px {d['px_med']:4.1f} axis angle med {d['ang_med']:4.1f} p90 {d['ang_p90']:5.1f} bias {d['ang_bias']:+4.1f}  (export as is {d['ang_raw_med']:5.1f})"+(f" | held-out n {d['test_n']} px {d['test_px_med']:.1f} angle {d['test_ang_med']:.1f}/{d['test_ang_p90']:.1f}" if len(b) else ''),flush=True)
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--takes',nargs='+'); ap.add_argument('--holdout',type=float,default=0.2); ap.add_argument('--out'); a=ap.parse_args()
    o=run(a.takes,a.holdout); 
    if a.out: json.dump(o,open(a.out,'w'),indent=1)
