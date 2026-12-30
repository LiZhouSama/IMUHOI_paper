"""Labelled 2D points with direction-dependent uncertainty, shared by rot_fit.py and solve4.py.

mop    : the pole line fitted in the image (pole_line.py) is precise across the pole; the position along the pole comes
         from the two labelled ends. The cloth centre is only used along the pole, because the cloth hangs or drags.
racket : labelled head centre and handle end as they are.
"""
import json
from pathlib import Path
import numpy as np
V=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/vlm')
MIN_SCORE=6.0; LINE_SIG=2.5
def load(stem,cls):
    """List of rows sorted by frame: consensus row + pts {name: dict(uv, n, sp, sa, line)}; n = unit normal of the axis in the image."""
    rows=sorted(json.loads((V/stem/'consensus.json').read_text()),key=lambda r:r['frame']); pf=V/stem/'pole_consensus.json'
    pole={int(k):v for k,v in json.loads(pf.read_text()).items()} if cls=='mob' and pf.is_file() else {}
    for r in rows:
        r['pts']={}; L=pole.get(r['frame']); L=L if L and L['score']>=MIN_SCORE and L['contrast']>=2.5 else None
        for k in ('head','butt'):
            xy=r.get(k+'_xy')
            if xy is None: continue
            uv=np.array(xy,float); s=8.0+0.5*r.get(k+'_xy_spread_px',0.0); n=np.array([1.0,0.0]); sp=sa=s; line=False
            if cls=='mob':
                sa=max(s,20.0 if k=='head' else 12.0); sp=25.0 if k=='head' else s
                if L is not None:
                    a,b=np.array(L['butt']),np.array(L['head']); u=(b-a)/np.hypot(*(b-a)); n=np.array([-u[1],u[0]]); uv=a+((uv-a)@u)*u; sp=LINE_SIG; line=True
                elif r.get('head_xy') and r.get('butt_xy'): d=np.array(r['head_xy'])-np.array(r['butt_xy']); u=d/np.hypot(*d); n=np.array([-u[1],u[0]])
                else: sa=sp=max(sa,sp)
            r['pts'][k]=dict(uv=uv,n=n,sp=float(sp),sa=float(sa),line=line)
    return rows
