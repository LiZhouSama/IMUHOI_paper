"""IMU-HOI++ online inference on the corrected captures, keeping every per-frame output (stage-1 body, refinement terms, gates).
dump_pp.py [--takes ...]   ->  human/pp/<name>.pt      The files in demo/captures_corrected are only read."""
import sys, argparse, time; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from backend.inference import imuhoi_runner as IR
ap=argparse.ArgumentParser(); ap.add_argument('--takes',nargs='*'); ap.add_argument('--out',default='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/human/pp'); a=ap.parse_args()
O=Path(a.out); O.mkdir(parents=True,exist_ok=True); dev=torch.device('cuda:0'); model,cfg=IR.load_unified_b2_model(dev)
F=[f for f in sorted((REPO/'demo/captures_corrected').glob('*/exports/*.pt')) if not f.stem.endswith('_infer') and not f.stem.endswith('_handle') and (not f.stem.startswith('badmin') or f.stem.endswith('_center'))]
F.sort(key=lambda f:'000901' not in f.parent.parent.name); name=lambda f:'mob_001' if '000901' in f.parent.parent.name else f.stem.replace('_center','')
for f in F:
    n=name(f)
    if (a.takes and n not in a.takes) or (O/f'{n}.pt').is_file(): continue
    seq=IR._torch_load_compat(f,'cpu'); dd,_=IR.build_inference_data_dict(seq,device=dev); T=dd['human_imu'].shape[1]; t=time.time()
    with torch.inference_mode(): out=model.inference(IR._pad_tail_for_lookahead(dd,10),gt_targets=None,use_object_data=True,compute_fk=False,refine_human=True,inference_mode='online',online_window=60,online_lookahead=10,online_chunk=16)
    torch.save({k:v[0,:T].detach().cpu().float() for k,v in out.items() if isinstance(v,torch.Tensor) and v.dim()>=2 and v.shape[1]>=T},str(O/f'{n}.pt'))
    print(n,T,'%.1f s'%(time.time()-t),flush=True)
