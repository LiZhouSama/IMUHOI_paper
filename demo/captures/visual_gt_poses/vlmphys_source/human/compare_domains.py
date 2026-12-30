"""Refinement terms on the benchmark test sets and on the captures: what is needed, what is given.   ->  human/domains.json"""
import sys, glob, json; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human')
from split import S, TAG, load
import torch, numpy as np
sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI'); from model.rnn.object_trans import heading_rotation_matrix; from pytorch3d.transforms import rotation_6d_to_matrix; from eval_IMUHOI import _to_smpl24_joint_positions
from scipy.ndimage import uniform_filter1d as sm
def items(ds):
    if ds=='captures':
        for q in TAG: d,g,_=load(q); yield d,g['trans'],g['position_global_full_gt_world'],g['human_imu']
    else:
        for f in sorted(glob.glob(S+f'bench/{ds}_*.pt')): d=torch.load(f); g=d['gt']; yield d,g['trans'],_to_smpl24_joint_positions(g['position_global'].float()),g['human_imu']
def one(d,tr,jg,himu,W=30):
    T=len(d['root_trans_pred']); b=d['stage1_root_trans_pred'].double().numpy(); r=d['root_trans_pred'].double().numpy(); gt=tr[:T].double().numpy(); jg=jg[:T,:22].double(); h=[0,2]
    Y=heading_rotation_matrix(rotation_6d_to_matrix(himu[:T,0,3:9].float())[None])[0].double().numpy(); L=lambda x:float(np.linalg.norm(x,axis=1).mean()*100); rel=lambda j:j[:,:22].double()-j[:,:1].double()
    gate=np.maximum(d['pred_hand_contact_prob'][:,:2].max(1)[0].numpy(),d['gating_weights'][:,:2].sum(1).clamp(0,1).numpy())>.5; W=min(W,T//3)
    loc=lambda v:np.einsum('tji,tj->ti',Y,v)[:,h]*100; need=loc(np.gradient(sm(gt-b,W,axis=0),axis=0)*30); vg=loc(np.gradient(sm(gt,W,axis=0),axis=0)*30); vb=loc(np.gradient(sm(b,W,axis=0),axis=0)*30); got=sm(d['refine_vel_corr_local_xz'].double().numpy()*100,W,axis=0); s=lambda a,c:float((a*c).sum()/(c*c).sum())
    cor=lambda i:float(np.corrcoef(need[gate][:,i],got[gate][:,i])[0,1]) if gate.sum()>60 else np.nan
    return dict(T=T,xz1=L((b-gt)[:,h]),xz2=L((r-gt)[:,h]),y1=float(np.abs((b-gt)[:,1]).mean()*100),y2=float(np.abs((r-gt)[:,1]).mean()*100),yb1=float((b-gt)[:,1].mean()*100),m1=float((rel(d['stage1_pred_joints_global'][:T])-rel(jg)).norm(dim=-1).mean()*100),m2=float((rel(d['pred_joints_global'][:T])-rel(jg)).norm(dim=-1).mean()*100),
        need_f=float(need[gate][:,1].mean()) if gate.any() else np.nan,got_f=float(got[gate][:,1].mean()) if gate.any() else np.nan,need_s=float(need[gate][:,0].mean()) if gate.any() else np.nan,got_s=float(got[gate][:,0].mean()) if gate.any() else np.nan,cor_s=cor(0),cor_f=cor(1),scale=s(vb,vg),speed=float(np.linalg.norm(vg,axis=1).mean()),gate=float(gate.mean()))
if __name__=='__main__':
    R={}
    for ds in ('omomo','behave','hodome','imhd','pahoi','captures'):
        if ds!='captures' and not glob.glob(S+f'bench/{ds}_done'): continue
        R[ds]=[one(*x) for x in items(ds)]; m=lambda k:float(np.nanmean([r[k] for r in R[ds]])); n=np.array([r['need_f'] for r in R[ds]]); 
        print('%-9s n=%2d | MPJPE %.2f -> %.2f | y %.2f -> %.2f (bias %+.2f) | xz %6.2f -> %6.2f | forward: needed %+.2f given %+.2f cm/s, needed>0 in %2d%% | side: needed %+.2f given %+.2f | corr side %+.2f fwd %+.2f | walking scale %.3f speed %.0f cm/s'%(ds,len(R[ds]),m('m1'),m('m2'),m('y1'),m('y2'),m('yb1'),m('xz1'),m('xz2'),m('need_f'),m('got_f'),100*np.nanmean(n>0),m('need_s'),m('got_s'),m('cor_s'),m('cor_f'),m('scale'),m('speed')))
    json.dump(R,open(S+'domains.json','w'))
