"""Correction parameters that need no video: device-clock rate, constant lag, IMU-only heading. No mount term."""
import sys; sys.path[:0]=['/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading','/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/vlm/scripts']
from rotfix import *
from rot_fit import imu_heading
P={q:dict(psi_deg=round(imu_heading(q),2),a0=HF[q]['a0'],rel=REL,mount_rotvec_deg=[0.,0.,0.]) for q in sorted(HF)}
json.dump(P,open(W/'params_imu.json','w'),indent=1); print(len(P)); print({q:(p['psi_deg'],round(1000*p['a0'])) for q,p in P.items()})
