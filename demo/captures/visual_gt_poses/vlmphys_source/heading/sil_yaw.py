"""Silhouette evidence for the TB100 heading: energy of the best translation-only fit as a function of the world yaw offset.

For every candidate yaw the object is re-placed freely (3 DoF) on each node, so the curve measures orientation only.
Nothing from the IMU-only heading estimate is used here except the clock correction.
"""
import sys, json, time; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import build_human_motion, load_strict_visual_inputs, resolve_mesh_path, resolve_take
from visual_gt.object_masks_depth import load_observations
from visual_gt.pose_optimizer import PoseOptConfig, _Evidence, _PositionSolver, load_object_model, mean_rotation
dev=torch.device('cuda:0')
def setup(q):
    take=resolve_take(q); inp=load_strict_visual_inputs(take.pt_path,allow_tb100_rot=True); motion=build_human_motion(inp,dev)
    c=REPO/'demo/captures/visual_gt_poses/.cache'/take.stem; cal=CameraCalibration.from_json(c/'camera_calib.json')
    obs=load_observations(c/'obs_stride3.npz',motion,cal,np.arange(0,motion.num_frames,3),dev)
    cfg=PoseOptConfig(); model=load_object_model(resolve_mesh_path(inp['obj_mesh_path']),inp['obj_mesh_scale'],dev,cfg,opaque=True)
    ev=_Evidence(obs,cal,motion,model,dev,cfg); return take,inp,motion,cal,obs,cfg,model,ev
def node_rot(ev,R):
    N=R[ev.frames[[ks[0] for ks in ev.members]]].copy()
    for i in np.flatnonzero([len(ks)>1 for ks in ev.members]): N[i],_=mean_rotation(R[ev.frames[ev.members[i]]])
    return N
def pick(ev,m=60):
    ok=np.flatnonzero(ev.conf>0); held=np.array([bool(ev.held[i]) for i in ok]); h=ok[held]; r=ok[~held]
    n=np.linspace(0,len(h)-1,min(m,len(h))).round().astype(int) if len(h) else []
    return np.unique(np.concatenate([h[n],r[:12]]).astype(int)) if len(h) else r[:m]
def curve(ev,model,cfg,NR,nodes,yaws,steps=25):
    E,I=[],[]
    n=torch.from_numpy(nodes).to(dev)
    for y in yaws:
        s=_PositionSolver(ev,model,cfg,np.einsum('ij,tjk->tik',Ry(np.radians(y)),NR)); s.search_positions(nodes)
        p0=torch.stack([s.hyp[q]['p'][int(s.hyp[q]['E'].argmin())] for q in nodes.tolist()])
        _,_,e,i=s.obj.refine(n,s.R[n],p0,steps,lr_scale=0.5,frozen=True); E.append(e.cpu().numpy()); I.append(i.cpu().numpy())
    return np.array(E),np.array(I)
def optimum(yaws,E,t,B=300):
    """Minimum of the mean capped energy with a parabola, block bootstrap over 4 s blocks."""
    y=np.asarray(yaws,float); base=np.median(E.min(0)); F=np.minimum(E,E.min(0,keepdims=True)+4.0)
    def best(w):
        m=(F*w).sum(1)/w.sum(); k=int(m.argmin())
        if k in (0,len(y)-1): return y[k]
        a,b,c=m[k-1],m[k],m[k+1]; return y[k]+0.5*(a-c)/(a-2*b+c)*(y[k+1]-y[k])
    b=np.floor(t/4).astype(int); u=np.unique(b); rng=np.random.RandomState(0); bs=[]
    for _ in range(B):
        w=np.zeros(len(t)); 
        for x in rng.choice(u,len(u)): w[b==x]+=1
        bs.append(best(w))
    return best(np.ones(len(t))),np.std(bs)
if __name__=='__main__':
    out={}; yaws=np.arange(-40,61,10.0)
    for q in sys.argv[1:]:
        t0=time.time(); take,inp,motion,cal,obs,cfg,model,ev=setup(q); R=inp['obj_rot'].numpy().astype(float); C=retime(R,HF[q]['a0'])
        nodes=pick(ev); tm=ev.frames[[ks[0] for ks in ev.members]][nodes]/30.0; NR=node_rot(ev,C)
        E,I=curve(ev,model,cfg,NR,nodes,yaws); m=np.minimum(E,E.min(0)+4).mean(1); k=yaws[m.argmin()]
        fine=np.arange(k-7.5,k+7.6,2.5); fine=np.array([f for f in fine if f not in yaws]); E2,I2=curve(ev,model,cfg,NR,nodes,fine)
        Y=np.concatenate([yaws,fine]); o=np.argsort(Y); Y,E,I=Y[o],np.concatenate([E,E2])[o],np.concatenate([I,I2])[o]
        lo=(Y>=k-10)&(Y<=k+10); x,se=optimum(Y[lo],E[lo],tm)
        h=HF[q]; imu=h['acc'] or h['gyro']; txt=' '.join(f'{int(a)}:{b:.2f}' for a,b in zip(Y,np.median(I,1)))
        print(f"{q:12s} nodes {len(nodes):3d}  silhouette yaw {x:+6.1f} +-{se:4.1f}   IMU yaw {'--' if imu is None else '%+.1f +-%.1f'%(imu[0],imu[1])}   medIoU(yaw) {txt}   [{time.time()-t0:.0f}s]",flush=True)
        out[q]=dict(yaw=float(x),se=float(se),Y=Y.tolist(),E=E.tolist(),I=I.tolist(),t=tm.tolist()); torch.cuda.empty_cache()
        json.dump(out,open(W/('sil_yaw_%s.json'%sys.argv[1]),'w'))
