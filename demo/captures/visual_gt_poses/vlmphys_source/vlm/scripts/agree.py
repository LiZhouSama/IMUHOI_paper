"""GPT-Claude agreement per take, including a shuffle test (does a label fit the same frame best?)."""
import json, sys, numpy as np
from pathlib import Path
S=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source')
for d in sorted((S/'label_gpt2').iterdir()):
    q=d.name; pc=S/f'label_claude/{q}/labels.json'
    if not (d/'labels.json').is_file() or not pc.is_file(): continue
    g,c=json.load(open(d/'labels.json')),json.load(open(pc)); n=sorted(g); v=lambda e:np.array((e.get('head_xy') or [np.nan]*2)+(e.get('butt_xy') or [np.nan]*2),float)
    G=np.array([v(g[k]) for k in n]); C=np.array([v(c[k]) for k in n]); off=[]
    for i in range(len(n)):
        with np.errstate(all='ignore'):
            m=np.abs(C-G[i]); d2=np.where(np.isfinite(m).any(1),np.nanmean(np.where(np.isfinite(m),m,np.nan),1),9999)
        if np.isfinite(G[i]).any(): off.append(abs(int(np.argmin(d2))-i)<=0 or d2[i]<=np.min(d2)+8)
    dh=np.hypot(*(G[:,:2]-C[:,:2]).T); db=np.hypot(*(G[:,2:]-C[:,2:]).T); st=[g[k]['state']==c[k]['state'] for k in n]; hl=[g[k]['state'].startswith('held')==c[k]['state'].startswith('held') for k in n]
    print(f"{q:11s} n {len(n)} same state {sum(st)} held/rest {sum(hl)} | head med {np.nanmedian(dh):.0f} p90 {np.nanpercentile(dh,90):.0f} px (n {np.isfinite(dh).sum()}) | butt med {np.nanmedian(db):.0f} p90 {np.nanpercentile(db,90):.0f} (n {np.isfinite(db).sum()}) | best match is the same frame {100*np.mean(off):.0f}%")
