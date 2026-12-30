"""Horizontal refinement: predicted velocity correction against the one that the ground truth asks for (heading frame of the pelvis IMU, cm/s)."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human')
from split import *
sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI'); from model.rnn.object_trans import heading_rotation_matrix; from pytorch3d.transforms import rotation_6d_to_matrix
from scipy.ndimage import uniform_filter1d as sm
def series(d,g,W=30):
    T=len(d['root_trans_pred']); Y=heading_rotation_matrix(rotation_6d_to_matrix(g['human_imu'][:T,0,3:9].float())[None])[0].double().numpy(); gt=g['trans'][:T].double().numpy(); b=d['stage1_root_trans_pred'].double().numpy()
    e=np.gradient(sm(gt-b,W,axis=0),axis=0)*30; need=np.einsum('tji,tj->ti',Y,e)[:,[0,2]]*100; got=sm(d['refine_vel_corr_local_xz'].double().numpy()*100,W,axis=0); gate=np.maximum(d['pred_hand_contact_prob'][:,:2].max(1)[0].numpy(),d['gating_weights'][:,:2].sum(1).clamp(0,1).numpy()); return need,got,gate
if __name__=='__main__':
    A=[]; P=[]
    for q in TAG:
        d,g,_=load(q); n,p,k=series(d,g); m=k>.5; n,p=n[m],p[m]; c=[np.corrcoef(n[:,i],p[:,i])[0,1] for i in (0,1)]; A.append([*n.mean(0),*p.mean(0),*n.std(0),*p.std(0),*c]); P.append((n,p))
        print('%-11s needed side %+5.1f fwd %+5.1f | given side %+5.1f fwd %+5.1f | corr side %+.2f fwd %+.2f'%(q,*A[-1][:4],*c))
    A=np.array(A); print('MEAN of takes: needed side %+.2f fwd %+.2f | given side %+.2f fwd %+.2f cm/s | corr side %+.2f fwd %+.2f'%(*A[:,:4].mean(0),*A[:,8:].mean(0))); print('mean |given mean| side %.2f fwd %.2f ; spread of the needed mean over takes side %.2f fwd %.2f'%(*np.abs(A[:,2:4]).mean(0),*A[:,:2].std(0)))
    print('same sign of the take means (needed, given): side %d/33 fwd %d/33; correlation over takes side %.2f fwd %.2f'%((np.sign(A[:,0])==np.sign(A[:,2])).sum(),(np.sign(A[:,1])==np.sign(A[:,3])).sum(),np.corrcoef(A[:,0],A[:,2])[0,1],np.corrcoef(A[:,1],A[:,3])[0,1]))
    n=np.concatenate([x for x,_ in P]); p=np.concatenate([y for _,y in P]); print('all frames: corr side %.2f fwd %.2f | needed std %.1f %.1f given std %.1f %.1f cm/s'%(np.corrcoef(n[:,0],p[:,0])[0,1],np.corrcoef(n[:,1],p[:,1])[0,1],*n.std(0),*p.std(0)))
