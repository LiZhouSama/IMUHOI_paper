"""Clock rates against the relay host clock (epoch time) instead of the WSL perf counter."""
import numpy as np, glob, json, sys
sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo'); sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI')
from backend.kinematics.calibration import fit_tb100_hardware_clock, fit_xsens_hardware_clock
from rotfix import pin_export_clock; pin_export_clock()
base='/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/'
print('take         | exporter (perf clock)      | same code on host_ts_s     | relative error of exported TB time -> ms/s, ms at end')
out={}
for d in sorted(glob.glob(base+'2026122*')):
    s=json.load(open(d+'/session_meta.json'))['seq_name']
    tb=np.load(d+'/raw/tb100_imu.npz',allow_pickle=True); tr=np.load(d+'/raw/mxtp23_trackers.npz',allow_pickle=True)
    r={}
    for k in ('perf_ts_s','host_ts_s'):
        _,a=fit_tb100_hardware_clock(tb[k],tb['device_ts_unwrapped_us'],reset_epochs=tb['reset_epoch'])
        _,b=fit_xsens_hardware_clock(tr[k],tr['sample_counter'],tr['time_code_ms'])
        r[k]=(a['slope'],b['slope'],a['p95_latency_s'],b['p95_latency_s'],a['inlier_bins'],b['inlier_bins'])
    p,h=r['perf_ts_s'],r['host_ts_s']
    rel=(p[0]/p[1])/(h[0]/h[1])-1
    dur=(tr['time_code_ms'][-1]-tr['time_code_ms'][0])*1e-3
    out[s]=dict(rel=rel,h=h)
    print(f"{s:12s} | tb {p[0]:.6f} xs {p[1]:.6f} | tb {h[0]:.6f} xs {h[1]:.6f} p95lat {1000*h[2]:.0f}/{1000*h[3]:.0f} ms bins {h[4]}/{h[5]} | {1000*rel:.2f} ms/s, {1000*rel*dur:.0f} ms at {dur:.0f} s")
v=np.array([o['rel'] for o in out.values()]); print('mean %.3f +- %.3f ms/s'%(1000*v.mean(),1000*v.std()))
json.dump({k:v['rel'] for k,v in out.items()},open('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading/clock_rel.json','w'))
