"""Horizontal root error of both methods against (a) the Xsens root and (b) the Xsens root corrected with the video (camera_calib world_offset)."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human')
from split import *
G='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/.cache/'; rows=[]
for q in TAG:
    d,g,_=load(q); T=len(d['root_trans_pred']); h=[0,2]; gt=g['trans'][:T].double().numpy()[:,h]; w=np.array(json.load(open(glob.glob(G+q+'__*/camera_calib.json')[0]))['world_offset'])[:T][:,h]; v=gt+w-w[:1]; b=d['stage1_root_trans_pred'].double().numpy()[:,h]; r=d['root_trans_pred'].double().numpy()[:,h]
    e=lambda a,c:float(np.linalg.norm(a-c,axis=1).mean()*100); fit=lambda a,c:float(((a-a.mean(0))*(c-c.mean(0))).sum()/((c-c.mean(0))**2).sum()); rows.append([e(b,gt),e(r,gt),e(b,v),e(r,v),e(gt,v),fit(b,gt),fit(r,gt)])
R=np.array(rows); m=R.mean(0); print('mean over 33 takes, horizontal root error (cm)'); print('  against Xsens:            IMU-HOI %.2f  IMU-HOI++ %.2f  (++ worse in %d)'%(m[0],m[1],(R[:,1]>R[:,0]).sum())); print('  against Xsens + video:    IMU-HOI %.2f  IMU-HOI++ %.2f  (++ worse in %d)'%(m[2],m[3],(R[:,3]>R[:,2]).sum())); print('  Xsens against Xsens+video: %.2f'%m[4]); print('  path scale against Xsens: IMU-HOI %.3f  IMU-HOI++ %.3f'%(m[5],m[6]))
