"""Heading offset delta of the exported obj_rot after fixing the TB100 clock:  v_true_world = Ry(delta) v_exported_world.
(1) gyro: w_hand = Ry(d) w_obj                              (rigid grasp)
(2) acc : a_hand = Ry(d) [a_obj + dw x r + w x (w x r)]     r = grasp point in the sensor frame, solved per window
Both are evaluated on short windows; the take value is a robust average, its error a block bootstrap."""
import sys, json, glob, warnings; warnings.filterwarnings('ignore')
W='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading'; sys.path.insert(0,W)
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from imu_heading import signals, samp, Ry, FS, lp
base='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/'
REL=json.load(open(W+'/clock_session.json'))['rel']; LAG=json.load(open(W+'/lag_fit.json'))
wrap=lambda d:(d+180)%360-180
def skew(v): z=np.zeros(len(v)); return np.stack([np.stack([z,-v[:,2],v[:,1]],-1),np.stack([v[:,2],z,-v[:,0]],-1),np.stack([-v[:,1],v[:,0],z],-1)],-2)

def one(d,win=2.0,hop=1.0):
    s=json.load(open(d+'/session_meta.json'))['seq_name']; S=signals(d); t=S['t']
    # constant part of the lag with the slope fixed by the device clocks; pivot = centre of the inlier span
    f=LAG.get(s); a0=0.0 if f is None or f[0]<9 else (f[1]+f[2]*(f[4]+f[5])/2-1000*REL*(f[4]+f[5])/2)/1000
    # t = 0 of the export is the first MVN sample; exported TB100 stamps = t + a0 + REL t
    tq=t+a0+REL*t
    wo=samp(S['tt'],S['wo'],tq); ao=samp(S['tt'],S['ao'],tq)
    idx=np.clip(np.searchsorted(S['tt'],tq),0,len(S['tt'])-1); Rw=S['Rt'][idx]
    al=np.gradient(wo,1/FS,axis=0); n=int(win*FS); h=int(hop*FS); g=[];ac=[]
    for a in range(0,len(t)-n,h):
        sl=slice(a,a+n)
        for hd in 'RL':
            x=S[hd]['w'][sl]; y=wo[sl]
            if np.sqrt((x**2).sum(1).mean())<0.12: continue
            H=x.T@y; dg=np.arctan2(H[0,2]-H[2,0],H[0,0]+H[2,2]); r2=1-((x-y@Ry(dg).T)**2).sum()/(x**2).sum()
            # energy that actually constrains the heading
            hx=(y[:,[0,2]]**2).sum()
            g.append((t[a]+win/2,'RL'.index(hd),np.degrees(dg),r2,hx/(y**2).sum(),hx/FS))
            if r2<0.8: continue
            A=(skew(al[sl])+skew(wo[sl])@skew(wo[sl]))@Rw[sl]           # [n,3,3] r in sensor frame
            b=S[hd]['a'][sl]; best=None
            Am=A-A.mean(0); M=Am.reshape(-1,3); yo=(ao[sl]-ao[sl].mean(0)); bo=b-b.mean(0)
            P=np.linalg.pinv(M.T@M+1e-3*n*np.eye(3))@M.T
            for dd in np.radians(np.arange(-180,180,3)):
                q=(bo@Ry(dd))-yo                                          # Ry(-d) a_hand - a_obj = A r
                r=P@q.reshape(-1); e=((q-(Am@r))**2).sum()
                if best is None or e<best[0]: best=(e,dd,r)
            for dd in best[1]+np.radians(np.arange(-3,3.01,0.25)):
                q=(bo@Ry(dd))-yo; r=P@q.reshape(-1); e=((q-(Am@r))**2).sum()
                if e<best[0]: best=(e,dd,r)
            ra=1-best[0]/(bo**2).sum(); hx=(yo[:,[0,2]]**2).sum()
            ac.append((t[a]+win/2,'RL'.index(hd),np.degrees(best[1]),ra,hx/(yo**2).sum(),hx/FS,np.linalg.norm(best[2]),*best[2]))
    return s,a0,np.array(g).reshape(-1,6),np.array(ac).reshape(-1,10)

def robust(v,w):
    m=np.angle((w*np.exp(1j*np.radians(v))).sum())
    for _ in range(30):
        r=np.radians(wrap(v-np.degrees(m))); k=w/np.maximum(1,np.abs(r)/np.radians(4)); m=m+(k*r).sum()/k.sum()
    return np.degrees(m)
def summarise(v,w,t):
    if len(v)<3: return None
    m=robust(v,w); rng=np.random.RandomState(0); b=np.floor(t/4).astype(int); u=np.unique(b); bs=[]
    for _ in range(300):
        i=np.concatenate([np.flatnonzero(b==k) for k in rng.choice(u,len(u))]); bs.append(wrap(robust(v[i],w[i])-m))
    r=wrap(v-m); mad=1.4826*np.median(np.abs(r))
    k=np.abs(r)<4*max(mad,2); sl=np.polyfit(t[k],r[k],1,w=np.sqrt(w[k]))[0]*60 if k.sum()>5 and np.ptp(t[k])>12 else np.nan
    return m,np.std(bs),mad,len(v),len(u),sl
if __name__=='__main__':
    ds=sorted(glob.glob(base+'2026122*'))
    with ProcessPoolExecutor(8) as ex: R=list(ex.map(one,ds))
    out={}
    print('take         a0(ms) | GYRO delta  +-se  mad  n/blocks  drift(deg/min) | ACC delta +-se mad n')
    for s,a0,g,ac in R:
        k=(g[:,3]>0.9)&(g[:,4]>0.1); G=summarise(g[k,2],g[k,5],g[k,0]) if k.any() else None
        k2=(ac[:,3]>0.85)&(ac[:,6]<1.0) if len(ac) else np.zeros(0,bool); Ac=summarise(ac[k2,2],ac[k2,5],ac[k2,0]) if k2.any() else None
        fm=lambda z:'   --   ' if z is None else f'{z[0]:+7.1f} +-{z[1]:4.1f} {z[2]:4.1f} {z[3]:3d}/{z[4]:2d} {z[5]:+6.1f}'
        print(f'{s:12s} {1000*a0:+6.0f} | {fm(G)} | {fm(Ac)}')
        out[s]=dict(a0=a0,gyro=G,acc=Ac,g=g.tolist(),ac=ac.tolist())
    json.dump(out,open(W+'/heading_fit.json','w'))
