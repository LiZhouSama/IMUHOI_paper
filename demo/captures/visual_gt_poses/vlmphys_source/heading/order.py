"""Takes in recording order: IMU heading minus video heading, camera yaw in the Xsens world."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take
T={r['take']:r for r in json.load(open(W/'table.json'))}; G=REPO/'demo/captures/visual_gt_poses'; rows=[]
for q,r in T.items():
    t=resolve_take(q); s=torch.load(str(t.pt_path),map_location='cpu'); cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json'); d=cal.R_cw.T@np.array([0,0,1.]); keys=[k for k in s if any(x in k.lower() for x in ('time','stamp','start','session','calib'))]
    rows.append((t.stem,q,r['psi_imu']-r['psi_video'],np.degrees(np.arctan2(d[0],d[2])),np.degrees(np.arcsin(-d[1])),r['video_kind'],keys))
rows.sort(key=lambda x:x[0]); print(rows[0][-1])
for st,q,d,y,p,k,_ in rows: print(f'{st:38s} {q:12s} IMU-video {d:+5.1f} ({k:10s}) | camera yaw {y:+7.1f} pitch down {p:5.1f}')
