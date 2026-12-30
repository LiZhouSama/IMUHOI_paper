"""Effect of the body conversion on both methods, and IMU-HOI against IMU-HOI++ on the new input. Paired over takes (Wilcoxon, sign counts, bootstrap interval of the mean)."""
import json, numpy as np
from scipy.stats import wilcoxon
H='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading/'; J=lambda n:json.load(open(H+f'final_{n}.json')); TAG=json.load(open(H+'gt_tags.json')); D={(m,i):J(f'{m}_{i}') for m in ('imuhoi','ours') for i in ('original','tb100only','corrected')}; Q=list(TAG); S=[q for q in Q if TAG[q]!='vlmphys']; V=[q for q in Q if TAG[q]=='vlmphys']; rng=np.random.default_rng(0)
K=('mpjpe','root','obj','hoi','f1_l','f1_r','f1_o','obj_jitter','static'); v=lambda R,k,qs=Q:np.array([R[q][k] if R[q][k] is not None else np.nan for q in qs],float); m=lambda R,k,qs=Q:np.nanmean(v(R,k,qs))
def pair(x,y,up=False):
    ok=np.isfinite(x)&np.isfinite(y); d=(y-x)[ok]; b=d[rng.integers(0,len(d),(20000,len(d)))].mean(1); w=(d>0) if up else (d<0); return '%+.2f [%+.2f, %+.2f] better in %d/%d p=%.4f'%(d.mean(),*np.percentile(b,[2.5,97.5]),w.sum(),len(d),wilcoxon(d).pvalue if np.any(d) else 1)
print('means'); 
for g,qs in (('33',Q),('23',S),('10',V)):
    for (meth,i),R in D.items(): print('%3s %-7s %-9s'%(g,meth,i),' '.join('%s %.3f'%(k,m(R,k,qs)) for k in K))
for meth in ('imuhoi','ours'):
    print('conversion,',meth)
    for k in K[:8]: a,b=v(D[meth,'tb100only'],k),v(D[meth,'corrected'],k); print('  %-10s %7.3f -> %7.3f  %s'%(k,np.nanmean(a),np.nanmean(b),pair(a,b,k.startswith('f1'))),'| worse:',[Q[i] for i in np.flatnonzero((b<a) if k.startswith('f1') else (b>a))] if k in ('root','obj','hoi') else '')
print('IMU-HOI -> IMU-HOI++ on the converted input')
for g,qs in (('33',Q),('23',S),('10',V)):
    for k in K[:8]: a,b=v(D['imuhoi','corrected'],k,qs),v(D['ours','corrected'],k,qs); print('  %s %-10s %7.3f -> %7.3f  %s'%(g,k,np.nanmean(a),np.nanmean(b),pair(a,b,k.startswith('f1'))),'| worse:',[qs[i] for i in np.flatnonzero((b<a) if k.startswith('f1') else (b>a))] if k in ('root','obj','hoi') else '')
