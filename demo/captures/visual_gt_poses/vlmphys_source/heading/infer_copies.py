"""IMU-HOI++ inference on export copies. The capture folders are only read. Results: <dir>/<take_id>/<name>_infer.pt
--originals: rerun a few untouched exports to confirm that this process reproduces the stored *_infer.pt."""
import sys, argparse, time
sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from backend.inference import imuhoi_runner as IR
ap=argparse.ArgumentParser(); ap.add_argument('--dir'); ap.add_argument('--originals',nargs='*'); ap.add_argument('--out'); ap.add_argument('--racket_variants',action='store_true',help='also the tip and handle variants of the racket takes'); ap.add_argument('--device',default='cuda:0'); a=ap.parse_args()
CAP=REPO/'demo/captures'; dev=torch.device(a.device); model,cfg=IR.load_unified_b2_model(dev)
kw=dict(online_window=IR.DEFAULT_ONLINE_WINDOW,online_lookahead=IR.DEFAULT_ONLINE_LOOKAHEAD,online_chunk=IR.DEFAULT_ONLINE_CHUNK); print(kw)
if a.originals:
    for f in sorted(CAP.glob('2026122*/exports/*.pt')):
        if f.stem not in a.originals: continue
        o=Path(a.out)/f.parent.parent.name/f'{f.stem}_infer.pt'; o.parent.mkdir(parents=True,exist_ok=True); t=time.time(); IR.run_imuhoi_inference_on_pt(model,f,o,dev,**kw)
        n=torch.load(str(o),map_location='cpu'); s=torch.load(str(f.with_name(f'{f.stem}_infer.pt')),map_location='cpu')
        print(f.stem,'%.1f s'%(time.time()-t),{k:float((n[k].float()-s[k].float()).abs().max()) for k in ('pred_obj_trans','pred_joints_24','pred_contact','pred_trans')},flush=True)
if a.dir:
    for f in sorted(Path(a.dir).glob('*/*.pt')):
        if f.stem.endswith('_infer') or (not a.racket_variants and (f.stem.endswith('_handle') or (f.stem.startswith('badmin') and not f.stem.endswith('_center')))): continue
        if f.with_name(f'{f.stem}_infer.pt').is_file(): continue
        o=f.with_name(f'{f.stem}_infer.pt'); t=time.time(); IR.run_imuhoi_inference_on_pt(model,f,o,dev,**kw); print(f.stem,'%.1f s'%(time.time()-t),flush=True)
