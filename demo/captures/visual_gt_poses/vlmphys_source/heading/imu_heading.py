"""IMU-only check of the TB100 heading offset and latency of every take (no video, no labels).

While an object is held, its angular velocity equals that of the hand:  w_hand(t) = Ry(delta) w_obj(t + lag),
with w_obj already in the SMPL world of the export (so delta = 0 and lag = 0 mean "calibration is right").
"""
from __future__ import annotations
import sys, json, glob, os
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation as Rn
REPO=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI'); sys.path.insert(0,str(REPO/'demo')); sys.path.insert(0,str(REPO))
from backend.recording import exporter as EX
from backend.kinematics.calibration import SessionCalibration
from rotfix import pin_export_clock; pin_export_clock()
from backend.kinematics.rotations import quat_wxyz_to_rotmat, XSENS_ZUP_TO_SMPL as C
FS=60.0

def load(take_dir):
    take=Path(take_dir)
    cal=SessionCalibration.from_dict(json.load(open(take/'calibration.json'))) if hasattr(SessionCalibration,'from_dict') else None
    pose,tr,tb=[EX._read_raw(take/'raw'/EX.RAW_FILES[k]) for k in ('mxtp02','mxtp23','tb100')]
    tb=EX._rows(tb, tb['crc_ok'] & (np.linalg.norm(tb['quat_wxyz'],axis=1)>1e-8))
    (tp,tx,tt),_,_,info=EX._clocks(pose,tr,tb,cal)
    return cal,pose,tr,tb,tp,tx,tt,info

def lp(v,rate,fc):
    return sosfiltfilt(butter(4,fc,btype='lowpass',fs=rate,output='sos'),v,axis=0)

def signals(take_dir,fc=6.0):
    cal,pose,tr,tb,tp,tx,tt,info=load(take_dir)
    ids=tr['tracker_ids'].tolist()
    t=np.arange(max(tx[0],tt[0])+0.6,min(tx[-1],tt[-1])-0.6,1/FS)
    Rt=cal.R_smpl_from_tb_world @ quat_wxyz_to_rotmat(tb['quat_wxyz'])
    wo=np.einsum('tij,tj->ti',Rt,tb['gyro_rads'])
    ao=9.794*(np.array([0,-1.,0])-np.einsum('tij,tj->ti',Rt,tb['acc_g']))
    rate_t=1/np.median(np.diff(tt)); rate_x=1/np.median(np.diff(tx))
    wo=lp(wo,rate_t,fc); ao=lp(ao,rate_t,fc)
    out=dict(t=t,tt=tt,wo=wo,ao=ao,Rt=Rt,info=info,cal=cal)
    for name,seg in (('R',11),('L',15)):
        c=ids.index(seg)
        Rh=C@quat_wxyz_to_rotmat(tr['quat_wxyz'][:,c])
        wh=np.einsum('tij,tj->ti',Rh,tr['ang_vel'][:,c]); ah=tr['free_acc'][:,c]@C.T
        wh=lp(wh,rate_x,fc); ah=lp(ah,rate_x,fc)
        f=lambda v:np.stack([np.interp(t,tx,v[:,k]) for k in range(v.shape[1])],1)
        out[name]=dict(w=f(wh),a=f(ah),Rh=Rh,tx=tx)
    return out

def samp(tt,v,t): return np.stack([np.interp(t,tt,v[:,k]) for k in range(v.shape[1])],1)

def yaw(x,y,w=None):
    # least squares x = Ry(d) y
    if w is not None: x=x*w[:,None]
    return np.arctan2((x[:,0]*y[:,2]-x[:,2]*y[:,0]).sum(),(x[:,0]*y[:,0]+x[:,2]*y[:,2]).sum())
def Ry(a):
    c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])

def analyse(take_dir,win=2.0,hop=0.5,lags=np.arange(-0.5,0.501,1/120)):
    s=signals(take_dir); t=s['t']; n=int(win*FS); h=int(hop*FS)
    Yl=np.stack([samp(s['tt'],s['wo'],t+l) for l in lags])      # [L,T,3]
    Ny=np.linalg.norm(Yl,axis=-1)
    rows=[]
    for a in range(0,len(t)-n,h):
        sl=slice(a,a+n)
        for hand in 'RL':
            x=s[hand]['w'][sl]; nx=np.linalg.norm(x,axis=1)
            if nx.std()<0.15: continue
            zx=(nx-nx.mean())/nx.std()
            zy=Ny[:,sl]; zy=(zy-zy.mean(1,keepdims=True))/(zy.std(1,keepdims=True)+1e-9)
            c=(zy*zx).mean(1); k=int(c.argmax())
            y=Yl[k,sl]
            d=yaw(x,y)
            res=x-y@Ry(d).T
            r2=1-(res**2).sum()/((x-0)**2).sum()
            eh=(y[:,[0,2]]**2).sum()/ (y**2).sum()
            # gain: |w_obj| / |w_hand| should be 1 for a rigid grasp
            rows.append((t[a]+win/2,hand,c[k],lags[k],np.degrees(d),r2,eh,np.sqrt((y**2).sum()/(x**2).sum()),np.sqrt((x**2).mean())))
    return s,rows

if __name__=='__main__':
    takes=sys.argv[1:] 
    for d in takes:
        s,rows=analyse(d)
        m=json.load(open(d+'/session_meta.json'))
        g=[r for r in rows if r[2]>0.9 and r[5]>0.7 and r[6]>0.25]
        print('==',m['seq_name'],'windows',len(rows),'good',len(g))
        for r in g: print('  t %5.1f %s corr %.3f lag %+4.0f ms  yaw %+6.1f  R2 %.3f  horiz %.2f gain %.2f rms %.2f'%(r[0],r[1],r[2],1000*r[3],r[4],r[5],r[6],r[7],r[8]))
