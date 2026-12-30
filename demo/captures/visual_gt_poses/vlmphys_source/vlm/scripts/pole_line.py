"""Photometric refinement of the mop pole: the straight thin pole is located in the undistorted full-resolution image near
the two labelled end points. The cloth centre is not on the pole axis when the cloth hangs or is dragged, the pole is.
Output per frame: two points on the pole line (projections of the labelled butt and head points) and a quality value."""
import argparse, json, sys, cv2
sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading')
from rotfix import *
from visual_gt.camera_calib import CameraCalibration
from visual_gt.inputs import resolve_take
from visual_gt.visualize import _undistorted_frames
V=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/vlm')
def ridge(lab,sig):
    """Ridge strength of a thin line whose colour differs from BOTH sides: -(second derivative) as a vector field in Lab."""
    g=cv2.GaussianBlur(lab,(0,0),sig); return g
def line_scores(g,b,h,w,db,dh,s0=0.10,s1=0.74,n=160,colour=None):
    """Scores of all lines through b + db n and h + dh n (n = normal of the labelled line); w = pole width in px."""
    d=h-b; L=np.hypot(*d); u=d/L; nrm=np.array([-u[1],u[0]]); s=np.linspace(s0,s1,n)
    best=[]; H,W=g.shape[:2]; DB,DH=np.meshgrid(db,dh,indexing='ij')
    off=(1-s)[None,None]*DB[...,None]+s[None,None]*DH[...,None]                     # perpendicular offset along the line
    P=b[None,None,None]+s[None,None,:,None]*d+off[...,None]*nrm
    def smp(k):
        q=P+k*w*nrm; x=q[...,0].astype(np.float32); y=q[...,1].astype(np.float32)
        return cv2.remap(g,x.reshape(-1,n),y.reshape(-1,n),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(*x.shape,3)
    c,l,r=smp(0),smp(-1.1),smp(1.1)
    dl,dr=c-l,c-r                                                                    # colour change to each side
    m=np.minimum(np.linalg.norm(dl,axis=-1),np.linalg.norm(dr,axis=-1)); m=np.where((dl*dr).sum(-1)>0,m,0)      # both sides differ in the same sense
    if colour is not None: m=m*np.exp(-0.5*(np.linalg.norm((c-colour[0])/colour[1],axis=-1)/2.0)**2)
    return np.minimum(m,14).mean(-1),c                                               # capped, so one strong edge cannot win
def refine(img,b,h,width,colour=None,rb=22,rh=70):
    lab=cv2.cvtColor(img,cv2.COLOR_RGB2LAB).astype(np.float32); g=cv2.GaussianBlur(lab,(0,0),max(0.7,width/4)); L=np.hypot(*(h-b)); k=max(L,60)/400
    db=np.arange(-rb*max(k,.6),rb*max(k,.6)+.1,1.5); dh=np.arange(-rh*k,rh*k+.1,2.0)
    S,c=line_scores(g,b,h,width,db,dh,colour=colour); S=S-0.8*(np.abs(dh)/(rh*k))[None]**2; i,j=np.unravel_index(S.argmax(),S.shape)
    db2=db[i]+np.arange(-1.5,1.6,.3); dh2=dh[j]+np.arange(-2,2.1,.4); S2,c2=line_scores(g,b,h,width,db2,dh2,colour=colour); a,e=np.unravel_index(S2.argmax(),S2.shape)
    d=h-b; nrm=np.array([-d[1],d[0]])/np.hypot(*d); med=float(np.median(S)); return b+db2[a]*nrm,h+dh2[e]*nrm,float(S2[a,e]),med,np.median(c2[a,e],0),(float(db2[a]),float(dh2[e]))
def points(t,source):
    meta=json.loads((V/t.stem/'meta.json').read_text()); out={}
    if source=='consensus':
        for r in json.loads((V/t.stem/'consensus.json').read_text()):
            if r['head_xy'] and r['butt_xy']: out[r['frame']]=(np.array(r['butt_xy']),np.array(r['head_xy']))
    else:
        L={}
        for p in sorted((V/'labels').glob(f'{source}__{t.seq_name}__b*.json')): L.update(json.loads(p.read_text()))
        for f,i in meta['frames'].items():
            e=L.get(i['file'])
            if e and e.get('head_xy') and e.get('butt_xy'): out[int(f)]=tuple(np.array([i['x0'],i['y0']])+np.array(e[k],float)*i['side']/1000 for k in ('butt_xy','head_xy'))
    return out,meta
def run(q,source='consensus',draw=True):
    t=resolve_take(q); cal=CameraCalibration.from_json(REPO/'demo/captures/visual_gt_poses/.cache'/t.stem/'camera_calib.json'); J=torch.load(str(t.pt_path),map_location='cpu')['position_global_full_gt_world'].numpy().astype(float)
    pts,meta=points(t,source); fr=np.array(sorted(pts)); imgs={f:im.copy() for f,im in _undistorted_frames(t,cal,fr)}; W={}
    for f in fr: z=(cal.R_cw@(J[f,0]+cal.world_offset[f])+cal.t_cw)[2]; W[f]=max(2.0,0.026*cal.K[0,0]/z)
    first={f:refine(imgs[f],*pts[f],W[f]) for f in fr}
    # pole colour of the take: median colour of the well-defined lines, then a second pass that prefers this colour
    good=[r for r in first.values() if r[2]>6]; C=np.array([r[4] for r in good]); col=(np.median(C,0),np.maximum(1.4826*np.median(np.abs(C-np.median(C,0)),0),np.array([18,5,6]))) if len(good)>=5 else None
    out={}; T=[]
    for f in fr:
        b,h,s,med,c,o=refine(imgs[f],*pts[f],W[f],colour=col); L=np.hypot(*(pts[f][1]-pts[f][0])); a0=np.degrees(np.arctan2(*(pts[f][1]-pts[f][0])[::-1])); a1=np.degrees(np.arctan2(*(h-b)[::-1])); da=(a1-a0+180)%360-180
        out[int(f)]=dict(butt=b.tolist(),head=h.tolist(),score=s,contrast=s-med,width=W[f],len=float(L),dangle=float(da),off=o)
        if draw:
            i=meta['frames'][str(f)]; k=1000/i['side']; im=cv2.resize(imgs[f][int(i['y0']):int(i['y0']+i['side']),int(i['x0']):int(i['x0']+i['side'])],(1000,1000))[...,::-1].copy(); to=lambda p:tuple(int(v) for v in (np.asarray(p)-[i['x0'],i['y0']])*k)
            u=(h-b); im2=im.copy(); cv2.line(im2,to(b-.15*u),to(h+.15*u),(0,255,0),2,cv2.LINE_AA); cv2.circle(im2,to(pts[f][1]),12,(255,0,255),3); cv2.drawMarker(im2,to(pts[f][0]),(255,0,255),cv2.MARKER_TILTED_CROSS,24,3)
            cx,cy=to(.5*(b+h)); r=int(max(230,.62*L*k)); x0,y0=np.clip(cx-r,0,1000-2*r) if 2*r<1000 else 0,np.clip(cy-r,0,1000-2*r) if 2*r<1000 else 0; r=min(r,500)
            v=np.hstack([im[y0:y0+2*r,x0:x0+2*r],im2[y0:y0+2*r,x0:x0+2*r]]); v=cv2.resize(v,(640,320),interpolation=cv2.INTER_AREA); cv2.putText(v,f'{f} s{s:.1f} c{s-med:.1f} d{da:+.1f}',(5,18),0,.55,(0,0,0),3); cv2.putText(v,f'{f} s{s:.1f} c{s-med:.1f} d{da:+.1f}',(5,18),0,.55,(0,255,255),1); T.append(v)
    json.dump(out,open(V/t.stem/f'pole_{source}.json','w'),indent=1)
    if draw:
        n=3
        while len(T)%n: T.append(np.zeros_like(T[0]))
        for p in range(0,len(T),24): cv2.imwrite(str(V/f'pole_{q}_{p//24}.jpg'),np.vstack([np.hstack(T[i:i+n]) for i in range(p,min(p+24,len(T)),n)]),[1,86])
    d=np.array([[o['score'],o['contrast'],abs(o['dangle'])] for o in out.values()]); print(f"{q}: {len(out)} frames, colour {None if col is None else col[0].round(0)}, score med {np.median(d[:,0]):.1f}, |angle change| med {np.median(d[:,2]):.1f} p90 {np.percentile(d[:,2],90):.1f} deg, mean signed {np.mean([o['dangle'] for o in out.values()]):+.1f}")
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--takes',nargs='+'); ap.add_argument('--source',default='consensus'); a=ap.parse_args()
    for q in a.takes: run(q,a.source)
