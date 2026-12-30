"""Evaluate predictions against the recovered GT with the metric code of the previous evaluator.
Predictions: stored captures or corrected copies (--pred DIR). GT per take: --gt JSON {take: tag}, or one --tag for all takes."""
import sys, argparse, dataclasses
sys.path[:0]=['/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading','/mnt/c/Users/Lizhou/.gemini/antigravity/brain/0870a5a3-e87a-4984-90cc-975e892a6c30/scratch']
from rotfix import *
import eval_imuhoi_vs_visual_gt as E
RT=E.resolve_take
def run(takes,tags,pred=None):
    def res(q):
        t=RT(q); return t if pred is None else dataclasses.replace(t,pt_path=Path(pred)/t.take_id/t.pt_path.name)
    E.resolve_take=res; rows={}
    for q in takes:
        E.GT_TAG['tag']=tags[q] if isinstance(tags,dict) else tags; r=E.eval_take(q,E.DEFAULT_VARIANT.get(q.split('_')[0],'')); p=r['object']['published']
        rows[q]=dict(obj=p['obj_trans_err'],hoi=p['hoi_err'],t0=p['obj_trans_err_t0'],win30=p['hoi_win30'],static=r['object']['baseline_static_init']['obj_trans_err'],imu=r['object']['imu_integration']['obj_trans_err'],
                     f1=[r['contact_f1_lhand'],r['contact_f1_rhand'],r['contact_f1_obj']],mpjpe=r['mpjpe_cm'],root=r['root_trans_err_cm'],iou=r['gt_visible_iou_mean'],rot_gap=r['pred_rot_vs_tb100_max_deg'],T=r['T'],gtcontact=r['gt_contact_frames'])
    return rows
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--takes',nargs='+'); ap.add_argument('--tag',default='tb100rot'); ap.add_argument('--gt'); ap.add_argument('--pred'); ap.add_argument('--out',required=True); a=ap.parse_args()
    R=run(a.takes or E.ALL_TAKES,json.load(open(a.gt)) if a.gt else a.tag,a.pred); json.dump(R,open(a.out,'w'),indent=1)
    for q,r in R.items(): print(f"{q:12s} Obj {r['obj']:6.1f} HOI {r['hoi']:6.1f} t0 {r['t0']:5.1f} | static {r['static']:6.1f} | F1 {r['f1'][0]:.2f} {r['f1'][1]:.2f} {r['f1'][2]:.2f}")
    print('mean Obj %.2f HOI %.2f'%(np.nanmean([r['obj'] for r in R.values()]),np.nanmean([r['hoi'] for r in R.values()])))
