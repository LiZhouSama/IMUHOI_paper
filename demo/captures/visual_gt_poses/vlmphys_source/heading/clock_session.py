"""Relative rate of the TB100 device clock and the MVN time code over the whole 86 min recording, WSL clock cancelled."""
import numpy as np, glob, json
base='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/'
names=[];dev=[];tc=[];rat=[]
for d in sorted(glob.glob(base+'2026122*')):
    s=json.load(open(d+'/session_meta.json'))['seq_name']
    tb=np.load(d+'/raw/tb100_imu.npz',allow_pickle=True); tr=np.load(d+'/raw/mxtp23_trackers.npz',allow_pickle=True)
    D=tb['device_ts_unwrapped_us']*1e-6; P=tb['perf_ts_s']; T=tr['time_code_ms']*1e-3; Q=tr['perf_ts_s']
    # envelope (earliest arrivals) in 1 s bins of each stream, evaluated on a common perf grid
    def env(h,p):
        lat=p-np.polyval(np.polyfit(h,p,1),h); b=np.floor(h-h[0]).astype(int); i=[np.flatnonzero(b==k)[np.argmin(lat[b==k])] for k in np.unique(b)]
        return h[i],p[i]
    hd,pd=env(D,P); ht,pt=env(T,Q)
    g=np.linspace(max(pd[0],pt[0])+1,min(pd[-1],pt[-1])-1,200)
    a=np.interp(g,np.maximum.accumulate(pd),hd); b=np.interp(g,np.maximum.accumulate(pt),ht)
    k=np.polyfit(a-a[0],b-b[0],1); rat.append(k[0]); names.append(s); dev.append(np.median(a)); tc.append(np.median(b))
dev=np.array(dev); tc=np.array(tc); K=np.polyfit(dev-dev[0],tc-tc[0],1); r=tc-tc[0]-np.polyval(K,dev-dev[0])
print('MVN seconds per TB100 second, session fit: %.7f'%K[0]); print('residual per take (ms):',dict(zip(names,np.round(1000*r).astype(int))))
rat=np.array(rat); print('per-take slopes: mean %.6f sd %.6f min %.6f max %.6f'%(rat.mean(),rat.std(),rat.min(),rat.max()))
print('exporter used 1.002727 -> exported TB100 time runs fast by %.3f ms per second'%(1000*(1.002727/K[0]-1)))
json.dump(dict(slope=float(K[0]),rel=float(1.0027274185/K[0]-1)),open('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading/clock_session.json','w'))
