"""Final evaluation on the 33 captures: IMU-HOI and IMU-HOI++ against the recovered GT with one metric code (eval_imuhoi_vs_visual_gt.py).
eval_methods.py NAME DIR [SUB]  ->  final_NAME.json     DIR/<take_id>/<name>.pt + <name>_infer.pt     (DIR = captures: stored exports)
For demo/captures_corrected SUB is the folder of the predictions: exports (IMU-HOI++) or imuhoi (IMU-HOI); the inputs are always in exports.
Every row also holds the errors without the frames in which the GT itself is known to be wrong (wrong_segments of the report)."""
import sys, dataclasses, tempfile, shutil
sys.path[:0]=['/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading','/mnt/c/Users/Lizhou/.gemini/antigravity/brain/0870a5a3-e87a-4984-90cc-975e892a6c30/scratch']
from rotfix import *
import eval_imuhoi_vs_visual_gt as E
RT=E.resolve_take; TAG=json.load(open(W/'gt_tags.json')); WRONG=json.load(open(REPO/'demo/captures/visual_gt_poses/tb100_heading_latency.json'))['wrong_segments']; SM=E.seq_metrics; cur={}
def seq_metrics(po,go,ph,gh,gl,gr):
    m=SM(po,go,ph,gh,gl,gr); k=torch.ones(len(po),dtype=torch.bool)
    for a,b in WRONG.get(cur['q'],[]): k[a:b+1]=False
    m['obj_clean']=torch.linalg.norm((po-go)[k],dim=-1).mean().item()*100; m['hoi_clean']=E.compute_hoi_error_at_gt_contact(po[k],go[k],ph[k],gh[k],gl[k],gr[k]); return m
E.seq_metrics=seq_metrics
def linked(root,sub):
    """Folder that shows the inputs of <root>/<take>/exports next to the predictions of <root>/<take>/<sub>."""
    o=Path(tempfile.mkdtemp(prefix='eval_')); root=Path(root).resolve()
    for f in root.glob('*/exports/*.pt'):
        if f.stem.endswith('_infer'): continue
        d=o/f.parent.parent.name; d.mkdir(exist_ok=True); (d/f.name).symlink_to(f); i=root/d.name/sub/f'{f.stem}_infer.pt'
        if i.is_file(): (d/i.name).symlink_to(i)
    return o
def run(root):
    E.resolve_take=lambda q:RT(q) if root=='captures' else dataclasses.replace(RT(q),pt_path=Path(root)/RT(q).take_id/RT(q).pt_path.name); rows={}
    for q in E.ALL_TAKES:
        cur['q']=q; E.GT_TAG['tag']=TAG[q]; r=E.eval_take(q,E.DEFAULT_VARIANT.get(q.split('_')[0],'')); p=r['object']['published']
        rows[q]=dict(model=r['model'],obj=p['obj_trans_err'],hoi=p['hoi_err'],obj_clean=p['obj_clean'],hoi_clean=p['hoi_clean'],hoi_bi=p['hoi_err_bimanual'],hoi_single=p['hoi_err_single_hand'],t0=p['obj_trans_err_t0'],obj_jitter=p['obj_jitter'],f1_l=r['contact_f1_lhand'],f1_r=r['contact_f1_rhand'],f1_o=r['contact_f1_obj'],
                     mpjpe=r['mpjpe_cm'],mpjre=r['mpjre_geodesic_deg'],root=r['root_trans_err_cm'],jitter=r['jitter'],static=r['object']['baseline_static_init']['obj_trans_err'],palm_gap=r['pred_palms_vs_joints_max_m'],T=r['T'],contact_frames=r['gt_contact_frames'])
        print(f"{q:12s} Obj {rows[q]['obj']:6.1f} HOI {rows[q]['hoi']:6.1f} | F1 {rows[q]['f1_l']:.2f} {rows[q]['f1_r']:.2f} {rows[q]['f1_o']:.2f} | MPJPE {rows[q]['mpjpe']:4.1f} root {rows[q]['root']:5.1f} | palms vs joints {rows[q]['palm_gap']}",flush=True)
    return rows
if __name__=='__main__':
    n,d=sys.argv[1:3]; l=linked(d,sys.argv[3]) if len(sys.argv)>3 else None; R=run(l or d); l and shutil.rmtree(l); json.dump(R,open(W/f'final_{n}.json','w'),indent=1); f=lambda k:np.nanmean([r[k] for r in R.values()]); print(n,next(iter(R.values()))['model'],'| Obj %.2f HOI %.2f | clean %.2f %.2f | F1 %.3f %.3f %.3f | MPJPE %.2f root %.2f'%tuple(f(k) for k in ('obj','hoi','obj_clean','hoi_clean','f1_l','f1_r','f1_o','mpjpe','root')))
