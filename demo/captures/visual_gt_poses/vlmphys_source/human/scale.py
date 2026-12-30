"""Performer size against the mean-shape body, toe mapping, and the root path of stage 1 against the Xsens path."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human')
from split import *
from pathlib import Path
from scipy.ndimage import uniform_filter1d as sm
from scipy.spatial.transform import Rotation as Rn
C0=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures'); L=lambda a,b:np.linalg.norm(a-b,axis=-1)
def raw(take): return np.load(C0/take/'raw/mxtp02_pose.npz',allow_pickle=True)
if __name__=='__main__':
    q='mob_001'; d,g,f=load(q); z=raw(Path(f).parent.parent.name); P=z['segment_positions'].astype(float); Q=z['segment_quats_wxyz'].astype(float); s=lambda i:P[:,i-1]
    print('segment ids',z['segment_ids'].tolist())
    print('distance foot-toe: 22-23 %.3f  22-19 %.3f  18-19 %.3f  18-23 %.3f m'%(L(s(22),s(23)).mean(),L(s(22),s(19)).mean(),L(s(18),s(19)).mean(),L(s(18),s(23)).mean()))
    R=lambda i:Rn.from_quat(Q[:,i-1][:,[1,2,3,0]]); ang=lambda i,j:np.degrees((R(i).inv()*R(j)).magnitude())
    print('angle foot vs toe segment: 22/23 median %.1f max %.1f | 22/19 median %.1f max %.1f deg'%(np.median(ang(22,23)),ang(22,23).max(),np.median(ang(22,19)),ang(22,19).max()))
    mv=dict(l_thigh=L(s(20),s(21)).mean(),l_shank=L(s(21),s(22)).mean(),r_thigh=L(s(16),s(17)).mean(),r_shank=L(s(17),s(18)).mean(),hip_width=L(s(20),s(16)).mean(),upper_arm=L(s(13),s(14)).mean(),forearm=L(s(14),s(15)).mean(),pelvis_neck=L(s(1),s(6)).max(),neck_head=L(s(6),s(7)).mean())
    J=g['position_global_full_gt_world'].double().numpy(); j=lambda i:J[:,i]; sm_=dict(l_thigh=L(j(1),j(4)).mean(),l_shank=L(j(4),j(7)).mean(),r_thigh=L(j(2),j(5)).mean(),r_shank=L(j(5),j(8)).mean(),hip_width=L(j(1),j(2)).mean(),upper_arm=L(j(16),j(18)).mean(),forearm=L(j(18),j(20)).mean(),pelvis_neck=L(j(0),j(12)).max(),neck_head=L(j(12),j(15)).mean())
    for k in mv: print('%-12s Xsens %.3f m  mean-shape body %.3f m  ratio %.3f'%(k,mv[k],sm_[k],mv[k]/sm_[k]))
    leg=(mv['l_thigh']+mv['l_shank']+mv['r_thigh']+mv['r_shank'])/(sm_['l_thigh']+sm_['l_shank']+sm_['r_thigh']+sm_['r_shank']); print('leg ratio %.3f'%leg)
