"""Corrected copies of capture exports: only object-IMU fields change; the human side stays byte-identical.
Object fields are recomputed from the raw TB100 stream with the exporter's own functions.
The originals are only read. Copies go to <out>/<take_id>/<name>.pt"""
import sys, json, copy, argparse, glob
sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from backend.recording import exporter as EX
from backend.kinematics.calibration import SessionCalibration
CAP=REPO/'demo/captures'; pin_export_clock()
OBJ_KEYS=('obj_imu_real','obj_rot','obj_rot_6d','tb100_acc_smpl','tb100_ori_smpl','tb100_gyro_smpl')
def raw(take,cal):
    pose,tr,tb=[EX._read_raw(take/'raw'/EX.RAW_FILES[k]) for k in ('mxtp02','mxtp23','tb100')]
    cols=[pose['segment_ids'].tolist().index(i) for i in EX.BODY_IDS]
    ok=(np.linalg.norm(pose['segment_quats_wxyz'][:,cols],axis=-1)>1e-8).all(1)&np.isfinite(pose['segment_positions'][:,cols[0]]).all(1); pose=EX._rows(pose,ok)
    tb=EX._rows(tb,tb['crc_ok']&(np.linalg.norm(tb['quat_wxyz'],axis=1)>1e-8)&np.isfinite(tb['acc_g']).all(1)&np.isfinite(tb['gyro_rads']).all(1))
    m,_,n=EX._longest_epoch_mask(tb['reset_epoch']); tb=EX._rows(tb,m) if n>1 else tb
    times,wall,ref,info=EX._clocks(pose,tr,tb,cal,use_tr=True,has_tb=True)
    pose,tp=EX._unique(pose,times[0]); tb,tt=EX._unique(tb,times[2]); tr,tx=EX._unique(tr,times[1])
    return tb,tt,max(tp[0],tt[0],tx[0])
def rebuild(seq,take,p=None):
    """Object fields of one export; p = None reproduces the exporter, otherwise clock, heading and mount are corrected."""
    cal=SessionCalibration.from_dict(seq['calibration']); tb,tt,start=raw(take,cal); n=seq['num_frames']; target=start+np.arange(n)/EX.FPS
    if p is not None:
        # exported stamp = start + t + a0 + rel t   for the sample taken at start + t
        tt=start+(tt-start-p['a0'])/(1+p['rel'])
        d=cal.to_dict(); d['world_yaw_rad']=float(d['world_yaw_rad'])+np.radians(p['psi_deg']); d['gyro_bias_tb']=[0.,0.,0.]
        d['R_smpl_from_tb_world']=(Ry(np.radians(p['psi_deg']))@np.asarray(cal.R_smpl_from_tb_world)).tolist()
        M=Rn.from_rotvec(np.radians(p['mount_rotvec_deg'])).as_matrix(); d['R_sensor_from_obj']=(np.asarray(cal.R_sensor_from_obj)@M).tolist()
        cal=SessionCalibration.from_dict(d)
        assert np.allclose(cal.R_smpl_from_tb_world,d['R_smpl_from_tb_world'],atol=1e-6)
    return EX._object_imu(tb,tt,target,cal,seq['acc_filter_mode'],seq['apply_lever_arm']),cal
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--params'); ap.add_argument('--out'); ap.add_argument('--check',action='store_true'); ap.add_argument('--takes',nargs='*'); a=ap.parse_args()
    P=json.load(open(a.params)) if a.params else {}; worst=0
    for t in sorted(CAP.glob('2026122*')):
        name=json.load(open(t/'session_meta.json'))['seq_name']
        if a.takes and name not in a.takes: continue
        for f in sorted((t/'exports').glob('*.pt')):
            if f.stem.endswith('_infer'): continue
            seq=torch.load(str(f),map_location='cpu')
            if a.check:
                o,_=rebuild(seq,t); e={k:float(np.abs(np.asarray(o[k],np.float32)-seq[k].numpy()).max()) for k in OBJ_KEYS}; worst=max(worst,max(e.values())); print(f"{f.stem:20s} max |rebuilt - exported| = {max(e.values()):.2e}"); continue
            p=P[name]; o,cal=rebuild(seq,t,p); new=dict(seq)
            for k in OBJ_KEYS: new[k]=torch.from_numpy(np.ascontiguousarray(np.asarray(o[k],np.float32)))
            new['obj_imu']=new['obj_imu_real']; new['calibration']=dict(seq['calibration'],world_yaw_rad=cal.world_yaw_rad,R_sensor_from_obj=np.asarray(cal.R_sensor_from_obj).tolist(),R_smpl_from_tb_world=np.asarray(cal.R_smpl_from_tb_world).tolist())
            # origin variants derive their first position from the tip anchor and the object rotation
            off=-np.asarray(seq['calibration']['r_O_to_S'],float) if f.stem!=name else np.zeros(3)
            base=seq['obj_trans_init'].numpy().astype(float)-seq['obj_rot'][0].numpy().astype(float)@off; init=base+np.asarray(o['obj_rot'][0])@off
            new['obj_trans_init']=torch.from_numpy(init.astype(np.float32)); new['obj_trans']=torch.from_numpy(np.tile(init,(seq['num_frames'],1)).astype(np.float32))
            new['rotation_correction']=p; d=Path(a.out)/t.name; d.mkdir(parents=True,exist_ok=True); torch.save(new,str(d/f.name)); print(f.stem,'->',d/f.name,'init shift %.1f cm'%(100*np.linalg.norm(init-seq['obj_trans_init'].numpy())))
    if a.check: print('worst',worst)
if __name__=='__main__': main()
