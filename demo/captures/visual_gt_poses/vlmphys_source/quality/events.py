"""Object IMU events per take: strong shocks, and what happens in the video at that time."""
import json, numpy as np
from pathlib import Path
S=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source'); C=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures'); TAG=json.load(open(S/'heading/gt_tags.json')); SUM={r['seq_name']:r for r in json.load(open(C/'online_inference_summary.json'))['takes']}
for q in TAG:
    z=np.load(C/SUM[q]['take_id']/'raw/tb100_imu.npz'); t=(z['device_ts_unwrapped_us']-z['device_ts_unwrapped_us'][0])*1e-6; a=np.linalg.norm(z['acc_g'],axis=1); w=np.degrees(np.linalg.norm(z['gyro_rads'],axis=1)); r=[]; k=np.flatnonzero((np.abs(a-1)>2.5)|(w>700))
    while len(k): i=k[0]; j=k[k<i+67][-1]; r.append('%.1fs (%.1f g, %.0f deg/s)'%(t[i],a[i:j+1].max(),w[i:j+1].max())); k=k[k>j]
    if r: print('%-12s'%q,len(r),'shocks:',', '.join(r[:10]))
