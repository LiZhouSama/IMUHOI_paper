"""Locate the pelvis tracker in the pelvis frame from back-view video frames, then project it into the input frame 538."""
import sys; sys.argv=["x","none"]
from survey_stance import *
from scipy import ndimage as ndi
from scipy.optimize import least_squares
def basis(f):                                              # SMPL joints: 0 pelvis, 1 left hip, 2 right hip, 3 spine1
    j=np.asarray(J[f]); u=j[3]-j[0]; u/=np.linalg.norm(u); l=j[1]-j[2]; l-=u*(l@u); l/=np.linalg.norm(l); return j[0],np.stack([l,u,np.cross(l,u)],1)
obs={}
for f in range(1128,1200,6):
    I=frame(f).astype(int); p=project(J[f],f)[0]; x,y=int(p[0]),int(p[1]); x0,y0=x-45,y-55; C=I[y0:y+25,x0:x+45]
    m=(C[...,0]>170)&(C[...,0]-C[...,2]>110)&(C[...,0]-C[...,1]>80); n,k=ndi.label(m)
    if not k: continue
    a=ndi.sum(m,n,range(1,k+1)); i=int(np.argmax(a))+1
    if a[i-1]<60: continue
    c=ndi.center_of_mass(m,n,i); obs[f]=(x0+c[1],y0+c[0],int(a[i-1]))
print("back-view observations",{f:tuple(round(v,1) for v in o) for f,o in obs.items()})
def res(o,fs): return np.concatenate([project((basis(f)[0]+basis(f)[1]@o)[None],f)[0]-np.array(obs[f][:2]) for f in fs])
fs=list(obs); r=least_squares(res,[0,.05,-.12],args=(fs,),loss="soft_l1",f_scale=3); e=res(r.x,fs).reshape(-1,2)
print("offset in pelvis frame (left, up, front) cm",np.round(r.x*100,1),"reprojection px median %.1f max %.1f"%(np.median(np.linalg.norm(e,axis=1)),np.linalg.norm(e,axis=1).max()))
b,B=basis(538); q=project((b+B@r.x)[None],538)[0]; print("frame 538: tracker behind the body at px",np.round(q,1),"pelvis joint px",np.round(project(J[538],538)[0],1),"units in the image rect",np.round((q-np.array([607,256]))*.207,1))
