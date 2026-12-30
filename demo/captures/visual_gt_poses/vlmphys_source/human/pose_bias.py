"""Pose residual: displacement of the upper body relative to the pelvis (heading frame, cm): what the ground truth asks for and what the residual gives."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human')
from compare_domains import *
JN={12:'neck',15:'head',16:'l_shoulder',17:'r_shoulder',9:'spine3'}
for ds in ('omomo','behave','hodome','imhd','pahoi','captures'):
    if ds!='captures' and not glob.glob(S+f'bench/{ds}_done'): continue
    A=[]
    for d,tr,jg,himu in items(ds):
        T=len(d['root_trans_pred']); Y=heading_rotation_matrix(rotation_6d_to_matrix(himu[:T,0,3:9].float())[None])[0].double().numpy(); q=lambda j:(j[:T,:22].double()-j[:T,:1].double()).numpy(); s1,s2,g=q(d['stage1_pred_joints_global']),q(d['pred_joints_global']),q(jg)
        gate=np.maximum(d['pred_hand_contact_prob'][:,:2].max(1)[0].numpy(),d['gating_weights'][:,:2].sum(1).clamp(0,1).numpy())>.5
        if gate.sum()<30: continue
        f=lambda v:np.einsum('tji,tkj->tki',Y,v)[gate]*100; n=f(g-s1); p=f(s2-s1); A.append([[*n[:,j].mean(0),*p[:,j].mean(0),float((n[:,j]*p[:,j]).sum()/(p[:,j]**2).sum()),float(np.linalg.norm(p[:,j],axis=1).mean())] for j in JN])
    A=np.array(A); m=np.nanmean(A,0); print(ds,len(A))
    for i,j in enumerate(JN): print('   %-10s needed side %+5.2f up %+5.2f fwd %+5.2f | given side %+5.2f up %+5.2f fwd %+5.2f | best gain of the residual %+5.2f | size %.2f cm'%(JN[j],*m[i]))
