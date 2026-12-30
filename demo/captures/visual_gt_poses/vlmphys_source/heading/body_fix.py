"""Step 2 of the corrected copies, after fixed_copy.py: the body side.
1. Accelerations of the six body IMUs are moved from the straps to the points used in training (HUMAN_LEVER_ARMS_M in demo/backend/config.py).
2. Left and right toe rotations of the reference body are put back on their own side (old BODY_IDS swapped them).
Both come from the backend itself: every take is exported again from its raw data on the clock of the first export. All other fields must equal the copy (up to float rounding) and are kept, otherwise the script stops.
body_fix.py --src <folder with copies> --out <folder>      copies: <src>/<take_id>/[exports/]<name>.pt     output: <out>/<take_id>/<name>.pt"""
import sys, argparse
sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from backend.recording import exporter as EX
CAP=REPO/'demo/captures'; pin_export_clock(); EX.save_export=lambda take,seq,name:seq
MODEL=str(REPO/'datasets/smpl_models/smplh/neutral/model.npz'); TOES=[10,11]
ACC=('human_imu','human_imu_real'); TOE=('pose','rotation_global','rotation_local_full_gt_list','local_quats_xyzw')
# object fields belong to fixed_copy.py; the rest of this list is bookkeeping
OBJECT=('obj_imu','obj_imu_real','obj_rot','obj_rot_6d','obj_trans','obj_trans_init','obj_trans_valid','obj_vel','obj_vel_init','obj_scale','tb100_acc_smpl','tb100_ori_smpl','tb100_gyro_smpl','contact_init','obj_contact','lhand_contact','rhand_contact','calibration','rotation_correction')
def rest(k,v):
    """The part of a field that must not change."""
    v=v.clone()
    if k in ACC: return v[...,3:]
    if k=='pose': v[:,30:36]=0
    elif k=='rotation_global' or k=='local_quats_xyzw': v[:,TOES]=0
    elif k=='rotation_local_full_gt_list': v[:,60:72]=0
    return v
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--src'); ap.add_argument('--out'); a=ap.parse_args(); files=sorted(p for p in list(Path(a.src).glob('2026122*/*.pt'))+list(Path(a.src).glob('2026122*/exports/*.pt')) if not p.stem.endswith('_infer')); done={}
    for f in files:
        take=f.parent.parent.name if f.parent.name=='exports' else f.parent.name; g=torch.load(str(f),map_location='cpu')
        if take not in done: done={take:EX.export_take_to_imuhoi(CAP/take,MODEL)}
        s=done[take]; new=dict(g); assert s['num_frames']==g['num_frames'],f
        for k,v in g.items():
            if not isinstance(v,torch.Tensor) or k in OBJECT: continue
            # rounding only: positions 2e-7 m, their second differences 2e-4 m/s2; everything else is bit-identical
            assert torch.allclose(rest(k,s[k]).double(),rest(k,v).double(),rtol=0,atol=1e-3 if k=='human_imu_synth' else 1e-5),(f.stem,k)
            if k in ACC+TOE: new[k]=s[k]
        # the swap itself: new left toe = old right toe in the world frame
        assert torch.allclose(new['rotation_global'][:,10],g['rotation_global'][:,11],atol=1e-6) and torch.allclose(new['rotation_global'][:,11],g['rotation_global'][:,10],atol=1e-6) or g.get('human_lever_arm')
        new['human_lever_arm']=True; new['calibration']=dict(g['calibration'],human_lever_arms_m=s['calibration']['human_lever_arms_m'])
        o=Path(a.out)/take/f.name; o.parent.mkdir(parents=True,exist_ok=True); torch.save(new,str(o)); d=(new['human_imu']-g['human_imu'])[...,:3].norm(dim=-1).mean(0); print('%-20s acceleration change per sensor (m/s2): %s'%(f.stem,' '.join('%.2f'%x for x in d)),flush=True)
if __name__=='__main__': main()
