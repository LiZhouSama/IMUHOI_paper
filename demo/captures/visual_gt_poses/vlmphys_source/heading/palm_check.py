"""Palm to mesh surface distance while the object is carried (object origin moves > 0.15 m/s together with a hand). Not used by the silhouette solver except as a loose reach limit.
palm_check.py [tag override]"""
import sys; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
import trimesh
from scipy.spatial import cKDTree
from visual_gt.inputs import resolve_take, resolve_mesh_path
G=REPO/'demo/captures/visual_gt_poses'; TAG=json.load(open(W/'gt_tags.json')); ov=sys.argv[1] if len(sys.argv)>1 else None; O={}
for q in TAG:
    if ov and TAG[q]=='vlmphys': continue
    t=resolve_take(q); g=torch.load(str(G/t.obj_cls/f'{t.stem}_{ov or TAG[q]}_visual_gt.pt'),map_location='cpu'); s=torch.load(str(t.pt_path),map_location='cpu'); J=s['position_global_full_gt_world'].numpy().astype(float)[:,22:24]; R=g['obj_rot'].numpy().astype(float); T=g['obj_trans'].numpy().astype(float); n=min(len(T),len(J))
    m=trimesh.load(str(resolve_mesh_path(g['obj_mesh_path'])),process=False,force='mesh'); P=np.asarray(trimesh.sample.sample_surface(m,20000,seed=0)[0])*float(g['obj_mesh_scale']); tr=cKDTree(P); sm=lambda x:np.apply_along_axis(lambda v:np.convolve(v,np.ones(9)/9,'same'),0,x)
    vh=np.linalg.norm(np.gradient(sm(J[:n].reshape(n,-1)).reshape(n,2,3),axis=0)*30,axis=2); Rt=R[:n]; w=np.array([np.degrees(np.arccos(np.clip((np.trace(Rt[max(i-3,0)].T@Rt[min(i+3,n-1)])-1)/2,-1,1)))*30/6 for i in range(n)])
    held=(w>8)&(vh.max(1)>0.15)                                                       # the known rotation turns and a hand moves: the object is carried
    d=np.stack([tr.query(np.einsum('tji,tj->ti',R[:n],J[:n,h]-T[:n]))[0] for h in (0,1)],1).min(1)[held]; O[q]=(100*np.median(d),100*np.percentile(d,90),int(held.sum()))
    print(f'{q:11s} {TAG[q] if not ov else ov:12s} carried frames {held.sum():4d} | nearest palm to surface: median {O[q][0]:4.1f} p90 {O[q][1]:4.1f} cm | > 15 cm {100*(d>.15).mean():3.0f}%')
for o in ('box','badmin','bag','chair','monitor','mob'):
    k=[v for q,v in O.items() if resolve_take(q).obj_cls==o]; k and print(o,'mean of medians %.1f, of p90 %.1f'%(np.mean([v[0] for v in k]),np.mean([v[1] for v in k])))
