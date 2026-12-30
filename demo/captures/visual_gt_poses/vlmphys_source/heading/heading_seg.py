"""Same heading fit, but the hand reference is the MVN *segment* (mxtp02: what the SMPL ground truth is built from).
Also reports the heading of the hand/forearm trackers relative to their segments."""
import sys, json, glob, warnings; warnings.filterwarnings('ignore')
W='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading'; sys.path.insert(0,W)
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.transform import Rotation as Rn
import imu_heading as IH, heading_fit as HF
from imu_heading import load, lp, FS, samp, Ry
from backend.kinematics.rotations import quat_wxyz_to_rotmat, XSENS_ZUP_TO_SMPL as C
base=HF.base; REL=HF.REL
def seg_signals(d,fc=6.0):
    S=IH.signals(d,fc); cal,pose,tr,tb,tp,tx,tt,info=load(d); t=S['t']; ids=pose['segment_ids'].tolist(); tid=tr['tracker_ids'].tolist()
    head={}
    for name,seg,fore in (('R',11,10),('L',15,14)):
        R=C@quat_wxyz_to_rotmat(pose['segment_quats_wxyz'][:,ids.index(seg)]); P=pose['segment_positions'][:,ids.index(seg)]@C.T
        # resample to a regular 60 Hz grid, then differentiate
        k=np.r_[True,np.diff(tp)>1e-4]; g=np.arange(tp[0],tp[-1],1/60)
        from scipy.spatial.transform import Slerp
        rg=Slerp(tp[k],Rn.from_matrix(R[k]))(np.clip(g,tp[k][0],tp[k][-1])); pg=np.stack([np.interp(g,tp[k],P[k,i]) for i in range(3)],1)
        w=(rg[2:]*rg[:-2].inv()).as_rotvec()*30; w=np.vstack([w[:1],w,w[-1:]]); a=np.gradient(np.gradient(pg,1/60,axis=0),1/60,axis=0)
        w,a=lp(w,60,fc),lp(a,60,fc); f=lambda v:np.stack([np.interp(t,g,v[:,i]) for i in range(3)],1)
        S[name]=dict(S[name],w=f(w),a=f(a))
        for nm,sg in ((name+'hand',seg),(name+'fore',fore)):
            A=C@quat_wxyz_to_rotmat(tr['quat_wxyz'][:,tid.index(sg)]); B=C@quat_wxyz_to_rotmat(pose['segment_quats_wxyz'][:,ids.index(sg)])
            n=min(len(A),len(B)); _,ia,ib=np.intersect1d(tr['sample_counter'],pose['sample_counter'],return_indices=True)
            # tracker->segment mount is constant: world-side residual Q(t) = B(t) M A(t)^T ; use the relative heading between the first 3 s and later
            Q=B[ib]@np.linalg.inv(np.eye(3))@A[ia].swapaxes(-1,-2)   # = B A^T  (contains mount)
            head[nm]=(A[ia],B[ib])
    S['head']=head; return S
def mount_yaw(A,B):
    """Solve B = Ry(d(t)) A M: constant mount M, slowly varying heading d(t)."""
    M=Rn.from_matrix(A.swapaxes(-1,-2)@B).mean().as_matrix(); d=np.zeros(len(A))
    for _ in range(20):
        E=B@(A@M).swapaxes(-1,-2); d=np.arctan2(E[:,0,2]-E[:,2,0],E[:,0,0]+E[:,2,2]); k=np.ones(121)/121
        c=np.convolve(np.pad(np.unwrap(d),60,mode='edge'),k,'valid'); RyT=np.stack([Ry(-x) for x in c]); M=Rn.from_matrix(A.swapaxes(-1,-2)@RyT@B).mean().as_matrix()
    return np.degrees(c),M
def one(d):
    HF.signals=seg_signals; return HF.one(d)
if __name__=='__main__':
    ds=sorted(glob.glob(base+'2026122*'))
    with ProcessPoolExecutor(8) as ex: R=list(ex.map(one,ds))
    old=json.load(open(W+'/heading_fit.json')); out={}
    print('take         | SEG gyro delta | SEG acc delta | tracker gyro | tracker acc')
    for s,a0,g,ac in R:
        k=(g[:,3]>0.85)&(g[:,4]>0.1); G=HF.summarise(g[k,2],g[k,5],g[k,0]) if k.any() else None
        k2=(ac[:,3]>0.7)&(ac[:,6]<1.0) if len(ac) else np.zeros(0,bool); A=HF.summarise(ac[k2,2],ac[k2,5],ac[k2,0]) if k2.any() else None
        fm=lambda z:'        --        ' if z is None else f'{z[0]:+7.1f} +-{z[1]:4.1f} mad{z[2]:4.1f} {z[3]:3d}/{z[4]:2d}'
        o=old[s]; q=lambda z:'  --' if z is None else f'{z[0]:+6.1f}'
        print(f'{s:12s} | {fm(G)} | {fm(A)} | {q(o["gyro"])} | {q(o["acc"])}'); out[s]=dict(gyro=G,acc=A)
    json.dump(out,open(W+'/heading_seg.json','w'))
