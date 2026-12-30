"""Object-motion label: precision / recall of both methods, and how far each published label lags the GT label."""
import sys, dataclasses; sys.path[:0]=['/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading','/mnt/c/Users/Lizhou/.gemini/antigravity/brain/0870a5a3-e87a-4984-90cc-975e892a6c30/scratch']
from rotfix import *
sys.argv=['x','x','x']; import eval_methods as M; E=M.E
RT=M.RT; TAG=json.load(open(W/'gt_tags.json')); keep={}
G=E.gt_contact_labels
def gt(*a,**k): r=G(*a,**k); keep['go']=r[2]; return r
E.gt_contact_labels=gt; out={}
for m,d in (('IMU-HOI','imuhoi'),('IMU-HOI++','exports')):
    l=M.linked('captures_corrected',d); E.resolve_take=lambda q:dataclasses.replace(RT(q),pt_path=l/RT(q).take_id/RT(q).pt_path.name); P=[];C=[];L=[]
    for q in E.ALL_TAKES:
        M.cur['q']=q; E.GT_TAG['tag']=TAG[q]; r=E.eval_take(q,E.DEFAULT_VARIANT.get(q.split('_')[0],'')); P.append((r['contact_precision_obj'],r['contact_recall_obj'],r['contact_f1_obj']))
        t=E.resolve_take(q); v=E.DEFAULT_VARIANT.get(q.split('_')[0],''); v=v and '_'+v.strip('_'); p=torch.load(str(t.pt_path.with_name(t.pt_path.stem+v+'_infer.pt')),map_location='cpu')['pred_contact'][:,2]; g=keep['go'].numpy().astype(bool); T=min(len(g),len(p)); g=g[:T]; p=p[:T].numpy(); C.append([np.mean((p>.5)[g]),np.mean((p>.5)[~g]) if (~g).any() else np.nan,g.mean(),(p>.5).mean()])
        f=lambda k:2*np.sum((p>.5)&np.roll(g,k))/max((p>.5).sum()+g.sum(),1); L.append(max(range(-20,31),key=f))
    P=np.array(P,float); C=np.array(C,float); print(m,'precision %.3f recall %.3f F1 %.3f'%tuple(np.nanmean(P,0)),'| share predicted on: GT on %.2f, GT off %.2f; share on GT %.2f pred %.2f'%tuple(np.nanmean(C,0)),'| median lag that maximises F1 %d frames'%np.median(L),flush=True)
