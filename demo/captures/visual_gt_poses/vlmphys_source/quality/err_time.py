"""Object error, root error and hold state over time for some takes."""
import sys; T_=sys.argv[1:]; sys.argv=['x','x','x']; sys.path[:0]=['/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading','/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human']
import eval_methods as M; from eval_methods import *
from split import load
E=M.E; keep={}; SM=E.seq_metrics
def cap(po,go,ph,gh,gl,gr):
    if 'x' not in keep: keep['x']=(po.clone(),go.clone(),ph.clone(),gh.clone(),gl.clone(),gr.clone())
    return SM(po,go,ph,gh,gl,gr)
E.seq_metrics=cap; l=M.linked('captures_corrected','exports'); E.resolve_take=lambda q:dataclasses.replace(RT(q),pt_path=l/RT(q).take_id/RT(q).pt_path.name)
for q in T_:
    keep.clear(); M.cur['q']=q; E.GT_TAG['tag']=TAG[q]; E.eval_take(q,E.DEFAULT_VARIANT.get(q.split('_')[0],'')); po,go,ph,gh,gl,gr=keep['x']; d,g,_=load(q); T=len(po); re=(d['root_trans_pred'][:T]-g['trans'][:T]).numpy()*100; e=(po-go).numpy()*100
    print(q,'obj',round(float(np.linalg.norm(e,axis=1).mean()),1),'root',round(float(np.linalg.norm(re,axis=1).mean()),1)); print('   s   |obj err| |root err| |hand err L R| cos(obj,root) hold(GT) hold(pred)')
    for s in range(0,T,150):
        k=slice(s,s+150); a,b=e[k].mean(0),re[k].mean(0); hh=((ph-gh)[k].norm(dim=-1).mean(0)*100).tolist(); print('  %3d %8.0f %9.0f %8.0f %4.0f %10.2f %10.2f %8.2f'%(s/30,np.linalg.norm(e[k],axis=1).mean(),np.linalg.norm(re[k],axis=1).mean(),*hh,float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9)),float((gl|gr)[k].float().mean()),float((d['pred_hand_contact_prob'][:T][k,:2].max(1)[0]>.5).float().mean())))
shutil.rmtree(l)
