"""Refinement parts switched off, on the benchmark dumps (exact replay of the published output). Metrics: Obj, HOI at GT contact, MPJPE, root.
bench_variants.py  ->  human/bench_variants.json"""
import sys, glob, json, torch, numpy as np
sys.path[:0]=['/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human','/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI']
from eval_IMUHOI import _build_published_object_trans as PUB, _to_smpl24_joint_positions as J24
from utils.hoi_metrics import compute_hoi_error_at_gt_contact as HOI
B='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human/bench/'; NAMES=['none','y','y+pose','y+xz','full']; R={}
def variant(d,v):
    r1=d['stage1_root_trans_pred']; dl=d['root_trans_pred']-r1; sh=torch.zeros_like(dl)
    if v!='none': sh[:,1]=dl[:,1]
    if v in ('y+xz','full'): sh[:,[0,2]]=dl[:,[0,2]]
    pose=v in ('y+pose','full'); r=r1+sh; J=(d['pred_joints_global']-d['root_trans_pred'][:,None] if pose else d['stage1_pred_joints_global']-r1[:,None])+r[:,None]; P1=d['stage1_pred_palm_glb_pos']; P=(d['pred_palm_glb_pos']-d['root_trans_pred'][:,None]+r[:,None]) if pose else P1+sh[:,None]
    raw=d['pred_obj_trans']; o=raw if v=='none' else PUB(raw,P1,P,d['pred_lhand_obj_trans'],d['pred_rhand_obj_trans'],d['pred_imu_obj_trans'],d['pred_static_obj_trans'],d['gating_weights']); return r,J,P,o
for ds in ('omomo','behave','hodome','imhd','pahoi'):
    if not glob.glob(B+ds+'_done'): continue
    R[ds]={v:[] for v in NAMES}
    for f in sorted(glob.glob(B+ds+'_*.pt')):
        d=torch.load(f); g=d['gt']; T=len(d['root_trans_pred']); G=J24(g['position_global'].float())[:T]; gt=g['trans'][:T]; go=g['obj_trans'][:T].float(); l=g['lhand_contact'][:T].bool().reshape(T); r_=g['rhand_contact'][:T].bool().reshape(T); q=lambda J:J[:,:22]-J[:,:1]
        for v in NAMES:
            r,J,P,o=variant(d,v); R[ds][v].append(dict(T=T,obj=float((o-go).norm(dim=-1).mean()*100),hoi=float(HOI(o,go,P,G[:,22:24],l,r_)),mpjpe=float((q(J)-q(G)).norm(dim=-1).mean()*100),root=float((r-gt).norm(dim=-1).mean()*100)))
    for v in NAMES: print('%-7s %-7s'%(ds,v),' '.join('%s %6.2f'%(k,np.nanmean([x[k] for x in R[ds][v]])) for k in ('obj','hoi','mpjpe','root')),flush=True)
json.dump(R,open('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human/bench_variants.json','w'))
