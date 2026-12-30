"""Cross-check of the hand-picked worst takes: mean percentile rank over independent quality indicators (1 = worst)."""
import json, numpy as np
Q='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/quality/'; H='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading/'; J=lambda f:json.load(open(f)); raw,gt,vis,rt,an=J(Q+'raw.json'),J(Q+'gt.json'),J(Q+'visible.json'),J(Q+'root.json'),J(Q+'anchor.json'); TAG=J(H+'gt_tags.json'); T=list(TAG); a,b=J(H+'final_imuhoi_corrected.json'),J(H+'final_ours_corrected.json')
TILT=dict(box=5.9,badmin=2.2,bag=6.6,chair=44.6,mob=106.8,monitor=3.9)
I={'heading':[abs(raw[q]['psi']) for q in T],'tilt':[TILT[q.split('_')[0]] for q in T],'init':[gt[q]['anchor'] for q in T],'object lost':[(vis[q]['unseen']+gt[q]['wrong']) for q in T],'gap':[vis[q]['longest'] for q in T],'xsens drift':[rt[q]['drift_max'] for q in T],'feet out':[vis[q]['feet_out'] for q in T]}
pr=lambda x:np.array([(np.sum(np.array(x)<v)+0.5*np.sum(np.array(x)==v))/len(x) for v in x]); P={k:pr(v) for k,v in I.items()}; s=np.mean(list(P.values()),0)
print('%-12s score |'%'take',' '.join('%11s'%k for k in I),'| speed | IMU-HOI Obj/HOI | ++ Obj/HOI')
for i in np.argsort(-s): q=T[i]; print('%-12s %.2f  |'%(q,s[i]),' '.join('%11.2f'%I[k][i] for k in I),'| %.2f | %5.1f %4.1f | %5.1f %4.1f'%(rt[q]['speed'],a[q]['obj'],a[q]['hoi'],b[q]['obj'],b[q]['hoi']),'*' if TAG[q]=='vlmphys' else '')
g=lambda k:k.split('_')[0]
for c in ('mob','bag','monitor','chair','badmin','box'): print('%-8s mean score %.2f'%(c,np.mean([s[i] for i,q in enumerate(T) if g(q)==c])))
