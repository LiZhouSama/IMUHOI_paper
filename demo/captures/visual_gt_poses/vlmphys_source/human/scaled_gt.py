"""Does the body-size mismatch of the capture GT decide the comparison?  The Xsens root path is scaled horizontally by the skeleton ratio (0.946) before the error is taken."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human')
from split import *
for s in (1.0,0.946,0.90,0.841):
    A=[]
    for q in TAG:
        d,g,_=load(q); T=len(d['root_trans_pred']); gt=g['trans'][:T].double().numpy().copy(); gt[:,[0,2]]=gt[:1,[0,2]]+s*(gt[:,[0,2]]-gt[:1,[0,2]]); e=lambda x:float(np.linalg.norm(x.double().numpy()-gt,axis=1).mean()*100); A.append((e(d['stage1_root_trans_pred']),e(d['root_trans_pred'])))
    A=np.array(A); print('GT path x %.3f: root IMU-HOI %.2f  IMU-HOI++ %.2f  (++ worse in %d of 33)'%(s,*A.mean(0),(A[:,1]>A[:,0]).sum()))
