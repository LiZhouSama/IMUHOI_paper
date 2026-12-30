"""Overlay sheets of a GT version: orange model points on the 1 Hz crops, frame name printed in every tile.
qa_sheets.py --takes ... --tag vlmphys [--cell 480 --cols 4 --rows 3]; also prints image-space residuals to the pole lines."""
import argparse, json, sys, cv2, trimesh
sys.path[:0]=['/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading','/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/vlm/scripts']
from rotfix import *
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_mesh_path, resolve_take
from visual_gt.visualize import _undistorted_frames
import vlm_labels
V=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/vlm'); G=REPO/'demo/captures/visual_gt_poses'
AX={'mob':((-0.48,0,-0.0225),(0.57,0,-0.0225)),'badmin':((0.11,0,-0.007),(0.65,0,-0.007))}
def run(q,tag,cell,cols,rows,path=None):
    t=resolve_take(q); g=torch.load(str(path or G/t.obj_cls/f'{t.stem}_{tag}_visual_gt.pt'),map_location='cpu'); cal=CameraCalibration.from_json(G/'.cache'/t.stem/'camera_calib.json'); meta=json.loads((V/t.stem/'meta.json').read_text())
    m=trimesh.load(str(resolve_mesh_path(g['obj_mesh_path'])),process=False,force='mesh'); P=np.asarray(trimesh.sample.sample_surface(m,6000,seed=0)[0])*float(g['obj_mesh_scale']); R,T=g['obj_rot'].numpy().astype(float),g['obj_trans'].numpy().astype(float)
    fr=sorted(int(f) for f in meta['frames'] if int(f)<len(T)); tiles=[]
    for f,im in _undistorted_frames(t,cal,np.array(fr)):
        i=meta['frames'][str(f)]; x0,y0,s=i['x0'],i['y0'],i['side']; c=cv2.resize(im[int(y0):int(y0+s),int(x0):int(x0+s)],(1000,1000),interpolation=cv2.INTER_AREA); uv=(cal.project(P@R[f].T+T[f],frame=f)-[x0,y0])*1000/s; o=c.copy()
        for u,v in uv[(uv>=0).all(1)&(uv<1000).all(1)].astype(int): cv2.circle(o,(int(u),int(v)),2,(255,140,0),-1)
        o=cv2.addWeighted(o,.7,c,.3,0); o=cv2.resize(o,(cell,cell),interpolation=cv2.INTER_AREA); cv2.rectangle(o,(0,0),(92,22),(0,0,0),-1); cv2.putText(o,f'f{f:05d}',(4,17),0,.62,(255,255,255),1,cv2.LINE_AA); tiles.append(o)
    n=cols*rows; d=V/'qa'/f'{q}_{tag}'; d.mkdir(parents=True,exist_ok=True)
    for x in d.glob('*.jpg'): x.unlink()
    for p in range(0,len(tiles),n):
        b=tiles[p:p+n]; b+= [np.zeros_like(b[0])]*(-len(b)%cols); cv2.imwrite(str(d/f'sheet_{p//n:02d}.jpg'),np.vstack([np.hstack(b[k:k+cols]) for k in range(0,len(b),cols)])[...,::-1],[1,88])
    # image-space residual of the model axis against the labelled axis
    a0,a1=(np.array(x) for x in AX[t.obj_cls]); A=[];D=[]
    for r in vlm_labels.load(t.stem,t.obj_cls):
        f=r['frame']
        if len(r['pts'])<2 or f>=len(T): continue
        if t.obj_cls=='mob' and not r['pts']['head']['line']: continue
        h,b=r['pts']['head']['uv'],r['pts']['butt']['uv']; u=(h-b)/np.hypot(*(h-b)); nn=np.array([-u[1],u[0]]); p0,p1=cal.project(R[f]@a0+T[f],frame=f),cal.project(R[f]@a1+T[f],frame=f); e=p0-p1
        A.append(abs(np.degrees(np.arctan2(e[0]*u[1]-e[1]*u[0],e@u)))); z=(cal.R_cw@(T[f]+cal.world_offset[f])+cal.t_cw)[2]; D.append(100*z/cal.K[0,0]*np.mean([abs((p-b)@nn) for p in (p0,p1)]))
    print(f'{q:11s} {tag:12s} {len(tiles)} frames | axis angle in the image med {np.median(A):.1f} p90 {np.percentile(A,90):.1f} deg | distance across the axis med {np.median(D):.1f} p90 {np.percentile(D,90):.1f} cm (n {len(A)})')
    return dict(ang_med=float(np.median(A)),ang_p90=float(np.percentile(A,90)),cm_med=float(np.median(D)),cm_p90=float(np.percentile(D,90)),n=len(A))
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--takes',nargs='+'); ap.add_argument('--tag',default='vlmphys'); ap.add_argument('--cell',type=int,default=480); ap.add_argument('--cols',type=int,default=4); ap.add_argument('--rows',type=int,default=3); ap.add_argument('--out'); a=ap.parse_args()
    O={q:run(q,a.tag,a.cell,a.cols,a.rows) for q in a.takes}
    if a.out: json.dump(O,open(a.out,'w'),indent=1)
