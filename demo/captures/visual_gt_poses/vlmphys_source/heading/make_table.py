"""Per-take table: heading offset, TB100 lag, effect of the corrected input on the IMU-HOI++ errors (new GT)."""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from visual_gt.inputs import resolve_take
V=W.parent/'vlm'; J=lambda p:json.load(open(p))
P=J(W/'params_imu.json'); G=J(W/'params_gt23.json'); HFj=J(W/'heading_fit.json'); O=J(W/'eval_orig_all.json'); N=J(W/'eval_fix_all.json'); RF={**J(V/'rf_mob_all.json')['takes'],**J(V/'rf_badmin_all.json')['takes']}
MO={}; rows=[]; TAG=J(W/'gt_tags.json')
ang=lambda A,B:np.degrees(np.arccos(np.clip((np.einsum('tij,tij->t',A,B)-1)/2,-1,1)))
for q in O:
    t=resolve_take(q); s=torch.load(str(t.pt_path),map_location='cpu'); g=torch.load(str(REPO/f'demo/captures/visual_gt_poses/{t.obj_cls}/{t.stem}_{TAG[q]}_visual_gt.pt'),map_location='cpu'); n=min(len(s['obj_rot']),len(g['obj_rot'])); A=s['obj_rot'][:n].numpy().astype(float); B=g['obj_rot'][:n].numpy().astype(float)
    C=torch.load(str(W/'copies_imu'/t.take_id/t.pt_path.name),map_location='cpu')['obj_rot'][:n].numpy().astype(float); dur=s['num_frames']/30; p=P[q]; vis,vse=(RF[q]['psi_deg'],RF[q]['psi_sd']) if q in RF else (G[q].get('psi_photo',G[q]['psi_silhouette']),G[q].get('psi_photo_se',G[q]['psi_silhouette_se']))
    k=HFj[q]; nw=max((k['acc'] or [0]*5)[4],(k['gyro'] or [0]*5)[4])
    rows.append(dict(take=q,obj=t.obj_cls,dur=dur,psi_imu=p['psi_deg'],psi_video=vis,psi_video_se=vse,video_kind='points' if q in RF else ('photo' if 'psi_photo' in G[q] else 'silhouette'),blocks=int(nw),lag0=1000*p['a0'],lag1=1000*(p['a0']+p['rel']*dur),rot_before=float(np.median(ang(A,B))),rot_after=float(np.median(ang(C,B))),obj_before=O[q]['obj'],obj_after=N[q]['obj'],hoi_before=O[q]['hoi'],hoi_after=N[q]['hoi'],tag=TAG[q]))
json.dump(rows,open(W/'table.json','w'),indent=1)
f=lambda r:f"{r['take']:11s} {r['dur']:4.0f}s | yaw IMU {r['psi_imu']:+6.1f} video {r['psi_video']:+6.1f}+-{r['psi_video_se']:3.1f} | lag {r['lag0']:+4.0f} -> {r['lag1']:+4.0f} ms | rot err {r['rot_before']:5.1f} -> {r['rot_after']:4.1f} | Obj {r['obj_before']:5.1f} -> {r['obj_after']:5.1f} | HOI {r['hoi_before']:5.1f} -> {r['hoi_after']:5.1f} | {r['tag']}"
for r in rows: print(f(r))
def agg(name,R): print(f"{name:22s} n {len(R):2d} | yaw {min(r['psi_imu'] for r in R):+.0f}..{max(r['psi_imu'] for r in R):+.0f} | lag end {min(r['lag1'] for r in R):.0f}..{max(r['lag1'] for r in R):.0f} | rot {np.mean([r['rot_before'] for r in R]):.1f} -> {np.mean([r['rot_after'] for r in R]):.1f} | Obj {np.mean([r['obj_before'] for r in R]):.1f} -> {np.mean([r['obj_after'] for r in R]):.1f} | HOI {np.nanmean([r['hoi_before'] for r in R]):.1f} -> {np.nanmean([r['hoi_after'] for r in R]):.1f}")
print()
for o in ('mob','bag','monitor','chair','badmin','box'): agg(o,[r for r in rows if r['obj']==o])
agg('10 vlmphys',[r for r in rows if r['tag']=='vlmphys']); agg('23 visual',[r for r in rows if r['tag']!='vlmphys']); agg('all',rows)
for m in ('obj','hoi'):
    d=np.array([r[m+'_after']-r[m+'_before'] for r in rows]); rng=np.random.default_rng(0); b=[np.nanmean(rng.choice(d,len(d))) for _ in range(5000)]; print(m,'mean change %.2f cm, 95%% CI [%.2f, %.2f], improved %d of %d'%(np.nanmean(d),*np.percentile(b,[2.5,97.5]),(d<0).sum(),len(d)))
