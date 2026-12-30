"""IMU-HOI++ on the captures with parts of the human refinement switched off (the refinement acts on the published output only, so this is an exact replay).
variants.py  ->  human/variants.json      none: stage-1 body | y: vertical root offset only | y+pose | y+xz | full (as published)"""
import sys, json; NAMES=['none','y','y+pose','y+xz','full']; sys.argv=['x','x','x']; sys.path[:0]=['/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading','/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human']
import eval_methods as M; from eval_methods import *
from split import load
from eval_IMUHOI import _build_published_object_trans as PUB
E=M.E; C=REPO/'demo/captures_corrected'; OUT=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human'); cache={}; GL=E.gt_contact_labels
def labels(*a):
    q=M.cur['q']
    if q not in cache: cache[q]=GL(*a)
    return cache[q]
E.gt_contact_labels=labels
def variant(d,full,base,v):
    T=len(full['pred_obj_trans']); r1=d['stage1_root_trans_pred'][:T]; dl=d['root_trans_pred'][:T]-r1; sh=torch.zeros_like(dl)
    if v in ('y','y+pose','y+xz','full'): sh[:,1]=dl[:,1]
    if v in ('y+xz','full'): sh[:,[0,2]]=dl[:,[0,2]]
    pose=v in ('y+pose','full'); r=r1+sh; J=(d['pred_joints_global'][:T]-d['root_trans_pred'][:T,None] if pose else d['stage1_pred_joints_global'][:T]-r1[:,None])+r[:,None]; P1=d['stage1_pred_palm_glb_pos'][:T]; P=(d['pred_palm_glb_pos'][:T]-d['root_trans_pred'][:T,None]+r[:,None]) if pose else P1+sh[:,None]
    raw=d['pred_obj_trans'][:T]; o=raw if v=='none' else PUB(raw,P1,P,d['pred_lhand_obj_trans'][:T],d['pred_rhand_obj_trans'][:T],d['pred_imu_obj_trans'][:T],d['pred_static_obj_trans'][:T],d['gating_weights'][:T]); f=dict(full); f.update(pred_obj_trans=o,pred_trans=r,root_trans=r,pred_palms=P,pred_joints_24=J)
    if not pose: f['pred_pose_body']=base['pred_pose_body']
    return f
if __name__=='__main__':
    R={v:{} for v in NAMES}
    for q in E.ALL_TAKES:
        t=RT(q); d,_,f=load(q); n=Path(f).stem; full=torch.load(str(C/t.take_id/'exports'/f'{n}_infer.pt'),map_location='cpu'); base=torch.load(str(C/t.take_id/'imuhoi'/f'{n}_infer.pt'),map_location='cpu'); tmp=Path(tempfile.mkdtemp(prefix='var_')); (tmp/f'{n}.pt').symlink_to(C/t.take_id/'exports'/f'{n}.pt'); E.resolve_take=lambda q_:dataclasses.replace(RT(q_),pt_path=tmp/RT(q_).pt_path.name); M.cur['q']=q; E.GT_TAG['tag']=TAG[q]
        for v in NAMES:
            x=variant(d,full,base,v)
            if v=='full': gap=float((x['pred_obj_trans']-full['pred_obj_trans']).abs().max()*100),float((x['pred_joints_24']-full['pred_joints_24']).abs().max()*100)
            torch.save(x,str(tmp/f'{n}_infer.pt')); r=E.eval_take(q,E.DEFAULT_VARIANT.get(q.split('_')[0],'')); p=r['object']['published']; R[v][q]=dict(obj=p['obj_trans_err'],hoi=p['hoi_err'],mpjpe=r['mpjpe_cm'],mpjre=r['mpjre_geodesic_deg'],root=r['root_trans_err_cm'])
        shutil.rmtree(tmp); print('%-12s'%q,' | '.join('%s Obj %5.1f HOI %4.1f'%(v,R[v][q]['obj'],R[v][q]['hoi']) for v in NAMES),'| full replay vs stored %.3f %.3f cm'%gap,flush=True)
    json.dump(R,open(OUT/'variants.json','w'),indent=1); print()
    for v in NAMES: print('%-7s'%v,' '.join('%s %.2f'%(k,np.mean([r[k] for r in R[v].values()])) for k in ('obj','hoi','mpjpe','mpjre','root')))
