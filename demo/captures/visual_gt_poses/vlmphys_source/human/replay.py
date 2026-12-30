"""Offline replay of the human refinement heads of IMU-HOI++ on stored per-frame outputs (same windows as the online run)."""
import sys, os, json, glob, torch, numpy as np; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading'); sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human')
from rotfix import *
from split import load, TAG, S
from backend.inference import imuhoi_runner as IR
W0=60
def get_ot(dev='cpu'):
    m,_=IR.load_unified_b2_model(torch.device(dev)); return m.object_trans_module,m
def base_inputs(d,g):
    T=len(d['root_trans_pred']); return dict(pose=d['stage1_p_pred'][:T],root=d['stage1_root_trans_pred'][:T],obj=d['pred_obj_trans'][:T],vel=d['obj_vel_input'][:T],w=d['gating_weights'][:T],c=d['pred_hand_contact_prob'][:T],lh=d['ot_hand_positions'][:T,0],rh=d['ot_hand_positions'][:T,1],himu=g['human_imu'][:T].float(),oimu=g['obj_imu'][:T].float())
def windows(x):
    T=len(x); idx=torch.arange(T-W0+1)[:,None]+torch.arange(W0)[None]; return x[idx]                 # [T-59, 60, ...], window k ends at frame k+59
@torch.no_grad()
def refine(ot,I,dev='cpu',bs=512):
    """Per-frame refinement terms as published online: frames 0..59 from the first window, later frames from the window that ends there."""
    X={k:windows(v) for k,v in I.items()}; out=[]
    for s in range(0,len(X['pose']),bs):
        b={k:v[s:s+bs].to(dev) for k,v in X.items()}
        o=ot._compute_human_refinement(b['pose'],b['root'],b['obj'],b['vel'],b['w'],b['c'],b['lh'],b['rh'],torch.ones(len(b['pose']),dtype=torch.bool,device=dev),True,human_imu=b['himu'],obj_imu=b['oimu'])
        r={k:o[k].cpu() for k in ('pose_delta','refine_step_corr_world_xz','refine_y_delta','refine_vel_corr_local_xz')}; out.append({k:v[:,-1] for k,v in r.items()})
        if s==0: first={k:v[0] for k,v in r.items()}
    o={k:torch.cat([first[k][:-1]]+[x[k] for x in out]) for k in first}; g=float(ot.refine_leaky_gamma); st=o['refine_step_corr_world_xz'].double(); a=torch.zeros(2,dtype=torch.float64); xz=[]
    for s_ in st: a=g*a+s_; xz.append(a.clone())
    o['dxz']=torch.stack(xz); return o
if __name__=='__main__':
    ot,_=get_ot()
    for n in sys.argv[1:]:
        d,g,f=load(n); o=refine(ot,base_inputs(d,g)); m=lambda a,b:float((a.double()-b.double()).abs().max())
        print(n,'replay vs online: pose %.1e y %.1e cm  xz %.1e cm'%(m(o['pose_delta'],d['pose_delta']),100*m(o['refine_y_delta'],d['refine_y_delta']),100*m(o['dxz'],d['root_trans_delta'][:,[0,2]])),'| size of xz %.1f cm'%(100*float(o['dxz'].norm(dim=-1).max())))
