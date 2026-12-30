"""IMU-HOI vs IMU-HOI++ on the 33 captures: group means, paired bootstrap over takes, wins."""
import json, numpy as np
H='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading/'; D={n:json.load(open(H+f'final_{n}.json')) for n in ('ours_corrected','imuhoi_corrected','ours_tb100only','imuhoi_tb100only','ours_original','imuhoi_original')}; TAG=json.load(open(H+'gt_tags.json')); Q=list(D['ours_corrected']); rng=np.random.default_rng(0)
def ci(d): d=np.asarray(d); b=d[rng.integers(0,len(d),(20000,len(d)))].mean(1); return d.mean(),*np.percentile(b,[2.5,97.5])
def grp(q): return 'mop' if q.startswith('mob') else {'badmin':'racket'}.get(q.split('_')[0],q.split('_')[0])
S={'all 33':Q,'visual 23':[q for q in Q if TAG[q]!='vlmphys'],'vlmphys 10':[q for q in Q if TAG[q]=='vlmphys'],**{g:[q for q in Q if grp(q)==g] for g in ('box','bag','chair','monitor','mop','racket')}}
if __name__=='__main__':
    print({k:sum(1 for q in Q if TAG[q]==k) for k in set(TAG.values())})
    for inp in ('corrected','tb100only','original'):
        a,b=D['imuhoi_'+inp],D['ours_'+inp]; print('==',inp)
        for n,qs in S.items():
            m=lambda R,k:np.nanmean([R[q][k] for q in qs]); print(f"{n:11s} n={len(qs):2d} Obj {m(a,'obj'):6.2f} -> {m(b,'obj'):6.2f} ({(m(b,'obj')/m(a,'obj')-1)*100:+.0f}%)  HOI {m(a,'hoi'):6.2f} -> {m(b,'hoi'):6.2f} ({(m(b,'hoi')/m(a,'hoi')-1)*100:+.0f}%)  F1 L {m(a,'f1_l'):.2f}/{m(b,'f1_l'):.2f} R {m(a,'f1_r'):.2f}/{m(b,'f1_r'):.2f} O {m(a,'f1_o'):.2f}/{m(b,'f1_o'):.2f} | wins Obj {sum(b[q]['obj']<a[q]['obj'] for q in qs)} HOI {sum(b[q]['hoi']<a[q]['hoi'] for q in qs)}")
        for k in ('obj','hoi','obj_clean','hoi_clean','hoi_bi','hoi_single','f1_l','f1_r','f1_o','mpjpe','mpjre','root','jitter','obj_jitter','static'):
            x=np.array([a[q][k] for q in Q],float); y=np.array([b[q][k] for q in Q],float); ok=np.isfinite(x)&np.isfinite(y); c=ci(y[ok]-x[ok]); print(f"   {k:10s} n={ok.sum():2d} IMU-HOI {x[ok].mean():7.3f} IMU-HOI++ {y[ok].mean():7.3f}  diff {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]  lower in {int((y[ok]<x[ok]).sum())}")
