"""Per take: windowed gyro matching -> robust line lag(t) = a + b t (nothing about the clock is assumed)."""
import sys, json, glob, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from imu_heading import analyse
base='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/'
def one(d):
    s=json.load(open(d+'/session_meta.json'))['seq_name']
    _,rows=analyse(d,win=2.0,hop=0.5,lags=np.arange(-0.6,0.7001,1/120))
    r=np.array([(x[0],x[2],x[3],x[8]) for x in rows]) if rows else np.zeros((0,4))
    for th in (0.95,0.9,0.85,0.8):
        g=r[(r[:,1]>th)&(np.abs(r[:,2])<0.65)] if len(r) else r
        if len(g)>=12: break
    if len(g)<5: return s,len(rows),len(g),th,None
    rng=np.random.RandomState(0); best=(-1,)
    for _ in range(4000):
        i,j=rng.choice(len(g),2,replace=False)
        if abs(g[i,0]-g[j,0])<4: continue
        b=(g[i,2]-g[j,2])/(g[i,0]-g[j,0]); a=g[i,2]-b*g[i,0]; n=(np.abs(g[:,2]-a-b*g[:,0])<0.03).sum()
        if n>best[0]: best=(n,a,b)
    if best[0]<4: return s,len(rows),len(g),th,None
    k=np.abs(g[:,2]-best[1]-best[2]*g[:,0])<0.03; b,a=np.polyfit(g[k,0],g[k,2],1); res=g[k,2]-a-b*g[k,0]
    return s,len(rows),len(g),th,(int(k.sum()),a*1000,b*1000,res.std()*1000,g[k,0].min(),g[k,0].max())
if __name__=='__main__':
    ds=sorted(glob.glob(base+'2026122*'))
    with ProcessPoolExecutor(8) as ex: R=list(ex.map(one,ds))
    out={}
    for s,n,g,th,f in R:
        if f is None: print(f'{s:12s} windows {n:3d} good {g:3d} (corr>{th}) -> no line'); continue
        print(f'{s:12s} windows {n:3d} good {g:3d} (corr>{th}) inliers {f[0]:3d}  lag(t) = {f[1]:+7.1f} ms {f[2]:+6.2f} ms/s * t   sd {f[3]:.1f} ms   span {f[4]:.0f}-{f[5]:.0f} s')
        out[s]=f
    json.dump(out,open('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading/lag_fit.json','w'))
    b=np.array([f[2] for f in out.values() if f[0]>=12]); print('takes with >=12 inliers',len(b),'slope median %.2f, IQR %.2f..%.2f'%(np.median(b),*np.percentile(b,[25,75])))
