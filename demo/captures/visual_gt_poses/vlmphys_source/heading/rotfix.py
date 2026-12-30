"""Corrected TB100 rotation of a take: clock fixed with the device clocks, heading fixed with the IMU-only estimate."""
import json, sys
from pathlib import Path
import numpy as np, torch
from scipy.spatial.transform import Rotation as Rn, Slerp
W=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
REPO=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI'); sys.path[:0]=[str(REPO/'demo'),str(REPO)]
REL=json.load(open(W/'clock_session.json'))['rel']; HF=json.load(open(W/'heading_fit.json'))
def pin_export_clock():
    """The captures were exported with the old clock constant; every a0 / rel in params_*.json refers to that export."""
    from backend.kinematics.calibration import fit_tb100_hardware_clock as f
    f.__defaults__=(-2720.0,None)
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def retime(R,a0,rel=None,fps=30.0):
    """R exported at 30 fps; the true rotation at time t is stored at t + a0 + rel t."""
    rel=REL if rel is None else rel; T=len(R); t=np.arange(T)/fps; q=np.clip(t+a0+rel*t,0,(T-1)/fps)
    return Slerp(t,Rn.from_matrix(R))(q).as_matrix()
def corrected(seq,R,delta_deg=None):
    h=HF[seq]; d=(h['acc'] or h['gyro'])[0] if delta_deg is None else delta_deg
    return Ry(np.radians(d))@retime(R,h['a0'])
